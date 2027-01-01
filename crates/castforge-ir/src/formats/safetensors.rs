//! SafeTensors binary model weight importer and exporter (`SafetensorsImportTranslator`,
//! `SafetensorsExportTranslator`).

use crate::{
    DType, Module, SafetensorsSaveReport, SafetensorsShardOptions, TensorBacking, TensorEntry,
    TensorStore, TensorType,
};
use anyhow::Result;
use indexmap::IndexMap;
use smallvec::SmallVec;
use std::collections::HashMap;

/// Borrowed view over a module's [`TensorStore`] plus any extra inline `stablehlo.constant`
/// entries collected for export without copy-on-write cloning of `module.tensor_store`.
#[derive(Debug)]
pub struct ExportTensorView<'a> {
    base: &'a TensorStore,
    extra: IndexMap<String, TensorEntry>,
}

#[cfg(test)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct DedupStats {
    visited_entries: usize,
    decoded_entries: usize,
}

struct OrigStoreDedupIndex<'a> {
    by_base: HashMap<&'a str, SmallVec<[(&'a str, &'a TensorEntry); 1]>>,
    decoded_f32: HashMap<&'a str, Option<Vec<f32>>>,
    #[cfg(test)]
    stats: DedupStats,
}

impl<'a> OrigStoreDedupIndex<'a> {
    fn new(orig: &'a TensorStore) -> Self {
        let mut by_base: HashMap<&'a str, SmallVec<[(&'a str, &'a TensorEntry); 1]>> =
            HashMap::with_capacity(orig.len());
        for (k, entry) in orig.iter() {
            let key = k.as_str();
            by_base.entry(key).or_default().push((key, entry));
            if let Some((stem, suffix)) = key.rsplit_once('_')
                && !suffix.is_empty()
                && suffix.bytes().all(|b| b.is_ascii_digit())
            {
                by_base.entry(stem).or_default().push((key, entry));
            }
        }
        Self {
            by_base,
            decoded_f32: HashMap::new(),
            #[cfg(test)]
            stats: DedupStats::default(),
        }
    }

    fn has_matching_const(&mut self, base_name: &str, candidate: &TensorEntry) -> bool {
        let Some(matches) = self.by_base.get(base_name) else {
            return false;
        };
        let mut candidate_f32: Option<Option<Vec<f32>>> = None;
        for &(key, existing) in matches {
            #[cfg(test)]
            {
                self.stats.visited_entries += 1;
            }
            if existing.ty.shape != candidate.ty.shape {
                continue;
            }
            match (&existing.backing, &candidate.backing) {
                (
                    TensorBacking::QuantizedI8 {
                        data: a,
                        scale: sa,
                        zero_point: za,
                    },
                    TensorBacking::QuantizedI8 {
                        data: b,
                        scale: sb,
                        zero_point: zb,
                    },
                ) => {
                    if a == b && sa.to_bits() == sb.to_bits() && za == zb {
                        return true;
                    }
                }
                _ => {
                    let cand_vals =
                        candidate_f32.get_or_insert_with(|| candidate.to_f32_vec().ok());
                    let Some(b) = cand_vals.as_deref() else {
                        continue;
                    };
                    let existing_vals = self.decoded_f32.entry(key).or_insert_with(|| {
                        #[cfg(test)]
                        {
                            self.stats.decoded_entries += 1;
                        }
                        existing.to_f32_vec().ok()
                    });
                    if let Some(a) = existing_vals.as_deref()
                        && a.len() == b.len()
                        && a.iter()
                            .zip(b.iter())
                            .all(|(x, y)| x.to_bits() == y.to_bits())
                    {
                        return true;
                    }
                }
            }
        }
        false
    }
}

impl<'a> ExportTensorView<'a> {
    /// Builds a borrowed export view over `module.tensor_store` plus any inline
    /// `stablehlo.constant` `DenseElements` operations not already present in
    /// `module.tensor_store`.
    pub fn from_module(module: &'a Module) -> Self {
        let (view, _) = Self::from_module_inner(module);
        view
    }

    fn from_module_inner(module: &'a Module) -> (Self, Option<OrigStoreDedupIndex<'a>>) {
        let orig_store = &module.tensor_store;
        let mut extra: IndexMap<String, TensorEntry> = IndexMap::new();
        let mut dedup_index: Option<OrigStoreDedupIndex<'a>> = None;
        let mut next_suffix: HashMap<String, usize> = HashMap::new();
        let mut idx = 0usize;

        for op_id in module.live_ops() {
            let op = &module.ops[op_id];
            if !op.is_op("stablehlo", "constant") {
                continue;
            }
            let Some(val_attr @ crate::Attribute::DenseElements { .. }) =
                op.attributes.get("value")
            else {
                continue;
            };
            let Some(&res_val) = op.results.first() else {
                continue;
            };
            let Some(tensor_ty) = module.values[res_val].ty.as_tensor().cloned() else {
                continue;
            };
            let n = tensor_ty.num_elements().unwrap_or(1).max(1) as usize;
            let base_name = module.values[res_val]
                .ssa_name
                .as_deref()
                .map(|s| s.trim_start_matches('%').to_string())
                .unwrap_or_else(|| {
                    idx += 1;
                    format!("const_{idx}.weight")
                });
            let entry = if let DType::QuantUniform {
                scale, zero_point, ..
            } = &tensor_ty.dtype
            {
                let sc = scale.parse::<f32>().unwrap_or(1.0);
                let zp = *zero_point;
                let q_vals = orig_store
                    .resolve_i8_attr(val_attr, n)
                    .unwrap_or_else(|| vec![0; n]);
                TensorEntry {
                    name: base_name.clone(),
                    ty: tensor_ty,
                    backing: TensorBacking::QuantizedI8 {
                        data: q_vals,
                        scale: sc,
                        zero_point: zp,
                    },
                }
            } else {
                let vals = orig_store
                    .resolve_f32_attr(val_attr, n)
                    .unwrap_or_else(|| vec![0.0; n]);
                let keep_dtype = match tensor_ty.dtype {
                    DType::F16 => DType::F16,
                    DType::BF16 => DType::BF16,
                    _ => DType::F32,
                };
                TensorEntry::from_f32(
                    base_name.clone(),
                    TensorType::new(tensor_ty.shape, keep_dtype),
                    vals,
                )
            };
            if !orig_store.is_empty() {
                let index = dedup_index.get_or_insert_with(|| OrigStoreDedupIndex::new(orig_store));
                if index.has_matching_const(&base_name, &entry) {
                    continue;
                }
            }
            let name = if orig_store.get(&base_name).is_none() && !extra.contains_key(&base_name) {
                base_name
            } else {
                let suffix_slot = next_suffix.entry(base_name.clone()).or_insert(1);
                let mut suffix = *suffix_slot;
                loop {
                    let candidate = format!("{base_name}_{suffix}");
                    suffix += 1;
                    if orig_store.get(&candidate).is_none() && !extra.contains_key(&candidate) {
                        *suffix_slot = suffix;
                        break candidate;
                    }
                }
            };
            let mut entry = entry;
            entry.name.clone_from(&name);
            extra.insert(name, entry);
        }

        (
            Self {
                base: orig_store,
                extra,
            },
            dedup_index,
        )
    }

    /// Returns the borrowed base [`TensorStore`].
    pub fn base(&self) -> &'a TensorStore {
        self.base
    }

    /// Returns the owned side map of extra inline `stablehlo.constant` entries.
    pub fn extra(&self) -> &IndexMap<String, TensorEntry> {
        &self.extra
    }

    /// Returns the total number of tensors in the combined export view.
    pub fn len(&self) -> usize {
        self.base.len() + self.extra.len()
    }

    /// Returns `true` if neither the base store nor the extra side map contains any tensors.
    pub fn is_empty(&self) -> bool {
        self.base.is_empty() && self.extra.is_empty()
    }

    /// Returns the aggregate materialized byte budget inherited from `base`.
    pub fn max_bytes(&self) -> usize {
        self.base.max_bytes()
    }

    /// Looks up a tensor by key across `base` and `extra`.
    pub fn get(&self, name: &str) -> Option<&TensorEntry> {
        self.base.get(name).or_else(|| self.extra.get(name))
    }

    /// Iterates over all tensors in export order (`base` entries followed by `extra` entries).
    pub fn iter(&self) -> impl Iterator<Item = (&String, &TensorEntry)> {
        self.base.iter().chain(self.extra.iter())
    }

    /// Materializes this view into an owned [`TensorStore`], returning a shallow `Arc` clone of
    /// `base` when no extra inline constants were collected.
    pub fn into_tensor_store(self) -> TensorStore {
        let mut store = self.base.clone();
        if self.extra.is_empty() {
            return store;
        }
        for (_, entry) in self.extra {
            store.insert(entry);
        }
        store
    }

    /// Streams all non-symbolic tensors in this view directly into `writer` in binary
    /// `.safetensors` format using a two-pass layout-then-stream pipeline.
    pub fn write_safetensors<W: std::io::Write>(
        &self,
        writer: &mut W,
    ) -> Result<(), std::io::Error> {
        TensorStore::write_safetensors_from_iter(self.iter(), self.len(), self.max_bytes(), writer)
    }

    /// Serializes all non-symbolic tensors in this view into binary `.safetensors` bytes using a
    /// single pre-sized output allocation.
    pub fn to_safetensors_bytes(&self) -> Result<Vec<u8>, std::io::Error> {
        TensorStore::to_safetensors_bytes_from_iter(self.iter(), self.len(), self.max_bytes())
    }

    /// Streams all non-symbolic tensors in this view to a `.safetensors` file on disk via an
    /// atomic sibling temporary file.
    pub fn save_safetensors_file(
        &self,
        path: impl AsRef<std::path::Path>,
    ) -> Result<(), std::io::Error> {
        TensorStore::save_safetensors_file_from_iter(
            self.iter(),
            self.len(),
            self.max_bytes(),
            path,
        )
    }

    /// Streams all non-symbolic tensors in this view to disk as either a single `.safetensors`
    /// file or a sharded HuggingFace SafeTensors checkpoint.
    pub fn save_safetensors_sharded(
        &self,
        path: impl AsRef<std::path::Path>,
        options: SafetensorsShardOptions,
    ) -> Result<SafetensorsSaveReport, std::io::Error> {
        TensorStore::save_safetensors_sharded_from_iter(
            self.iter(),
            self.max_bytes(),
            path,
            options,
        )
    }

    pub(crate) fn try_resolve_f32_attr(
        &self,
        attr: &crate::Attribute,
        expected_len: usize,
    ) -> Result<Option<Vec<f32>>, crate::TensorResolveError> {
        if let crate::Attribute::TensorRef { key, .. } = attr {
            let Some(entry) = self.get(key) else {
                return Ok(None);
            };
            return TensorStore::try_resolve_entry_f32_cow(
                key,
                entry,
                expected_len,
                self.max_bytes(),
            )
            .map(|opt| opt.map(std::borrow::Cow::into_owned));
        }
        self.base.try_resolve_f32_attr(attr, expected_len)
    }
}

/// Collects all weight tensors from `module.tensor_store` and any inline `stablehlo.constant`
/// `DenseElements` operations that are not already present in `module.tensor_store`.
pub fn collect_module_tensors(module: &Module) -> TensorStore {
    ExportTensorView::from_module(module).into_tensor_store()
}

/// A-to-B Weight Export Translator (`Ir(Module) -> Bytes(SafeTensors)`).
#[derive(Default)]
pub struct SafetensorsExportTranslator;

impl crate::Translator for SafetensorsExportTranslator {
    fn name(&self) -> &str {
        "export-safetensors"
    }

    fn input_kind(&self) -> &'static str {
        "ir"
    }

    fn output_kind(&self) -> &'static str {
        "bytes"
    }

    fn translate(&mut self, input: crate::Payload) -> Result<crate::Payload> {
        let module = input.into_ir()?;
        let view = ExportTensorView::from_module(&module);
        let bytes = view.to_safetensors_bytes()?;
        Ok(crate::Payload::Bytes(bytes))
    }
}

/// Imports a `.safetensors` binary buffer into a CastForge [`Module`] with a populated
/// [`TensorStore`] and `dense_resource<...>` constants.
pub fn import_safetensors_bytes(bytes: &[u8]) -> Result<Module> {
    let store = TensorStore::from_safetensors_bytes(bytes)?;
    Ok(module_from_tensor_store(store))
}

fn module_from_tensor_store(store: TensorStore) -> Module {
    use crate::{Attribute, Location, OpName, Type};
    let mut module = Module::new(Some("safetensors_model".to_string()));

    let fn_blk = module.create_block(None);
    let fn_reg = module.create_region(vec![fn_blk]);

    let mut return_vals = SmallVec::new();
    let mut return_tys = Vec::new();

    for (idx, (name, entry)) in store.iter().enumerate() {
        let mut attrs = IndexMap::new();
        attrs.insert(
            "value".to_string(),
            Attribute::TensorRef {
                key: name.clone(),
                ty: entry.ty.clone(),
            },
        );
        let ssa_name = sanitize_name(name);
        let ssa = if ssa_name.is_empty() {
            format!("w{idx}")
        } else {
            ssa_name
        };
        let res_ty = Type::Tensor(entry.ty.clone());
        let op_id = module.add_operation(
            fn_blk,
            OpName::new("stablehlo", "constant"),
            SmallVec::new(),
            vec![(Some(ssa), res_ty.clone())],
            attrs,
            Vec::new(),
            true,
            Location::Unknown,
        );
        return_vals.push(module.ops[op_id].results[0]);
        return_tys.push(res_ty);
    }

    module.add_operation(
        fn_blk,
        OpName::new("func", "return"),
        return_vals,
        Vec::new(),
        IndexMap::new(),
        Vec::new(),
        true,
        Location::Unknown,
    );

    let mut fn_attrs = IndexMap::new();
    fn_attrs.insert(
        "sym_name".to_string(),
        Attribute::String("weights".to_string()),
    );
    fn_attrs.insert(
        "function_type".to_string(),
        Attribute::Type(Type::Function {
            inputs: Vec::new(),
            results: return_tys,
        }),
    );
    let root_blk = module.body_block();
    module.add_operation(
        root_blk,
        OpName::new("func", "func"),
        SmallVec::new(),
        Vec::new(),
        fn_attrs,
        vec![fn_reg],
        true,
        Location::Unknown,
    );
    module.tensor_store = store;
    module
}

/// Imports a `.safetensors` file or sharded `.safetensors.index.json` manifest lazily via
/// [`TensorStore::load_safetensors_path`].
pub fn import_safetensors_file(path: impl AsRef<std::path::Path>) -> Result<Module> {
    let mut store = TensorStore::new();
    store.load_safetensors_path(path)?;
    Ok(module_from_tensor_store(store))
}

/// A-to-B Weight Import Translator (`Bytes(SafeTensors) -> Ir(Module)`).
#[derive(Default)]
pub struct SafetensorsImportTranslator {
    /// Optional on-disk SafeTensors file or sharded index manifest path for lazy loading.
    pub source_path: Option<std::path::PathBuf>,
}

impl crate::Translator for SafetensorsImportTranslator {
    fn name(&self) -> &str {
        "import-safetensors"
    }

    fn input_kind(&self) -> &'static str {
        "bytes"
    }

    fn output_kind(&self) -> &'static str {
        "ir"
    }

    fn translate(&mut self, input: crate::Payload) -> Result<crate::Payload> {
        let bytes = input.into_bytes()?;
        let module = match &self.source_path {
            Some(path) => import_safetensors_file(path)?,
            None => import_safetensors_bytes(&bytes)?,
        };
        Ok(crate::Payload::from_ir(module))
    }
}

pub(crate) fn fmt_shape(shape: &[i64]) -> String {
    shape
        .iter()
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join("x")
}

pub(crate) fn sanitize_name(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::gguf::{
        GgmlType, GgufExportOptions, encode_ggml_blocks, export_gguf_bytes,
        export_gguf_file_with_report, export_gguf_writer,
    };
    use crate::{Attribute, Dim, GgmlBlockStorage, Location, OpName, Payload, Translator, Type};
    use std::path::PathBuf;
    use std::sync::Arc;

    fn make_empty_module(name: &str) -> (Module, crate::BlockId) {
        let mut module = Module::new(Some(name.to_string()));
        let fn_blk = module.create_block(None);
        let fn_reg = module.create_region(vec![fn_blk]);
        let mut fn_attrs = IndexMap::new();
        fn_attrs.insert(
            "sym_name".to_string(),
            Attribute::String("main".to_string()),
        );
        fn_attrs.insert(
            "function_type".to_string(),
            Attribute::Type(Type::Function {
                inputs: Vec::new(),
                results: Vec::new(),
            }),
        );
        let root_blk = module.body_block();
        module.add_operation(
            root_blk,
            OpName::new("func", "func"),
            SmallVec::new(),
            Vec::new(),
            fn_attrs,
            vec![fn_reg],
            true,
            Location::Unknown,
        );
        (module, fn_blk)
    }

    fn add_inline_const(
        module: &mut Module,
        blk: crate::BlockId,
        ssa_name: Option<&str>,
        ty: TensorType,
        raw_literal: &str,
    ) {
        let mut attrs = IndexMap::new();
        attrs.insert(
            "value".to_string(),
            Attribute::DenseElements {
                raw_literal: raw_literal.into(),
                ty: ty.clone(),
            },
        );
        module.add_operation(
            blk,
            OpName::new("stablehlo", "constant"),
            SmallVec::new(),
            vec![(ssa_name.map(str::to_string), Type::Tensor(ty))],
            attrs,
            Vec::new(),
            true,
            Location::Unknown,
        );
    }

    #[test]
    fn export_tensor_view_borrows_store_without_cloning_and_matches_bytes() {
        let tmp_dir =
            std::env::temp_dir().join(format!("castforge_export_view_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).expect("create tmp dir");

        // Create a lazy ExternalFile safetensors backing on disk.
        let mut lazy_src = TensorStore::new();
        lazy_src.insert(TensorEntry::from_f32(
            "lazy_w",
            TensorType::new(vec![Dim::Static(4)], DType::F32),
            vec![1.0, 2.0, 3.0, 4.0],
        ));
        let lazy_src_path = tmp_dir.join("lazy_src.safetensors");
        lazy_src
            .save_safetensors_file(&lazy_src_path)
            .expect("save lazy src");

        let (mut module, fn_blk) = make_empty_module("export_view_parity");
        module
            .tensor_store
            .load_safetensors_lazy_file(&lazy_src_path)
            .expect("load lazy");

        // Add eager F32, QuantizedI8, and QuantizedBlocks (Q8_0) tensors.
        module.tensor_store.insert(TensorEntry::from_f32(
            "eager_w",
            TensorType::new(vec![Dim::Static(2), Dim::Static(2)], DType::F32),
            vec![0.5, -0.5, 1.5, -1.5],
        ));
        module.tensor_store.insert(TensorEntry {
            name: "quant_i8".to_string(),
            ty: TensorType::new(
                vec![Dim::Static(4)],
                DType::QuantUniform {
                    storage_type: Box::new(DType::I8),
                    expressed_type: Box::new(DType::F32),
                    scale: "0.25".to_string(),
                    zero_point: 0,
                },
            ),
            backing: TensorBacking::QuantizedI8 {
                data: vec![1, 2, 3, 4],
                scale: 0.25,
                zero_point: 0,
            },
        });
        let q8_vals: Vec<f32> = (0..32).map(|i| i as f32 * 0.1).collect();
        let q8_blocks = encode_ggml_blocks(&q8_vals, GgmlType::Q8_0).expect("encode q8_0");
        module.tensor_store.insert(TensorEntry {
            name: "q8_w".to_string(),
            ty: TensorType::new(vec![Dim::Static(32)], DType::F32),
            backing: TensorBacking::QuantizedBlocks {
                ggml_type: GgmlType::Q8_0,
                storage: GgmlBlockStorage::InMemory(q8_blocks),
            },
        });

        // Inline constant matching `eager_w` (must deduplicate).
        add_inline_const(
            &mut module,
            fn_blk,
            Some("eager_w"),
            TensorType::new(vec![Dim::Static(2), Dim::Static(2)], DType::F32),
            "[[0.5, -0.5], [1.5, -1.5]]",
        );
        // Inline constant with colliding name `eager_w` and new values (must get `eager_w_1`).
        add_inline_const(
            &mut module,
            fn_blk,
            Some("eager_w"),
            TensorType::new(vec![Dim::Static(2), Dim::Static(2)], DType::F32),
            "9.0",
        );
        // Brand new inline constant.
        add_inline_const(
            &mut module,
            fn_blk,
            Some("extra_bias"),
            TensorType::new(vec![Dim::Static(4)], DType::F32),
            "0.25",
        );

        assert_eq!(Arc::strong_count(&module.tensor_store.entries), 1);

        let view = ExportTensorView::from_module(&module);
        // Borrowing must not increment the Arc strong count or clone the map.
        assert_eq!(Arc::strong_count(&module.tensor_store.entries), 1);
        assert!(Arc::ptr_eq(
            &view.base().entries,
            &module.tensor_store.entries
        ));
        assert_eq!(view.extra().len(), 2);
        assert!(view.get("eager_w_1").is_some());
        assert!(view.get("extra_bias").is_some());

        // SafeTensors bytes parity: view vs collect_module_tensors vs SafetensorsExportTranslator.
        let view_st_bytes = view.to_safetensors_bytes().expect("view st bytes");
        let collected = collect_module_tensors(&module);
        let collected_st_bytes = collected
            .to_safetensors_bytes()
            .expect("collected st bytes");
        assert_eq!(view_st_bytes, collected_st_bytes);

        let mut translator = SafetensorsExportTranslator;
        let translated_bytes = translator
            .translate(Payload::from_ir(module.clone()))
            .expect("translate")
            .into_bytes()
            .expect("bytes");
        assert_eq!(view_st_bytes, translated_bytes);

        // Single file and sharded SafeTensors parity.
        let single_view_path = tmp_dir.join("single_view.safetensors");
        view.save_safetensors_file(&single_view_path)
            .expect("save view single");
        assert_eq!(
            std::fs::read(&single_view_path).expect("read single"),
            view_st_bytes
        );

        let shard_view_idx = tmp_dir.join("view_sharded.safetensors.index.json");
        let shard_col_idx = tmp_dir.join("col_sharded.safetensors.index.json");
        let shard_opts = SafetensorsShardOptions { max_shard_size: 32 };
        let rep_view = view
            .save_safetensors_sharded(&shard_view_idx, shard_opts)
            .expect("save view sharded");
        let rep_col = collected
            .save_safetensors_sharded(&shard_col_idx, shard_opts)
            .expect("save col sharded");
        assert_eq!(rep_view.tensor_count, rep_col.tensor_count);
        assert_eq!(rep_view.total_size, rep_col.total_size);
        assert_eq!(rep_view.shard_files.len(), rep_col.shard_files.len());
        for (vf, cf) in rep_view.shard_files.iter().zip(rep_col.shard_files.iter()) {
            assert_eq!(
                std::fs::read(vf).expect("read view shard"),
                std::fs::read(cf).expect("read col shard")
            );
        }

        // GGUF bytes, writer, and file parity (without cloning tensor_store).
        drop(collected);
        drop(view);
        assert_eq!(Arc::strong_count(&module.tensor_store.entries), 1);

        let gguf_bytes = export_gguf_bytes(&module).expect("gguf bytes");
        let mut writer_buf = Vec::new();
        export_gguf_writer(&module, &GgufExportOptions::default(), &mut writer_buf)
            .expect("gguf writer");
        assert_eq!(gguf_bytes, writer_buf);

        let gguf_file_path = tmp_dir.join("model.gguf");
        let _report =
            export_gguf_file_with_report(&module, &gguf_file_path, &GgufExportOptions::default())
                .expect("gguf file");
        assert_eq!(
            std::fs::read(&gguf_file_path).expect("read gguf file"),
            gguf_bytes
        );
        assert_eq!(Arc::strong_count(&module.tensor_store.entries), 1);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn collect_module_tensors_shallow_arc_clone_when_no_extra_constants() {
        let (mut module, fn_blk) = make_empty_module("shallow_clone");
        module.tensor_store.insert(TensorEntry::from_f32(
            "w0",
            TensorType::new(vec![Dim::Static(4)], DType::F32),
            vec![1.0, 1.0, 1.0, 1.0],
        ));
        // Duplicate inline constant that matches `w0` exactly -> no new extra entries.
        add_inline_const(
            &mut module,
            fn_blk,
            Some("w0"),
            TensorType::new(vec![Dim::Static(4)], DType::F32),
            "1.0",
        );

        let collected = collect_module_tensors(&module);
        assert!(
            Arc::ptr_eq(&collected.entries, &module.tensor_store.entries),
            "collect_module_tensors must return a shallow Arc clone when no extra constants exist"
        );
    }

    #[test]
    fn indexed_dedup_prevents_quadratic_scan_and_decodes_colliding_entries_once() {
        let (mut module, fn_blk) = make_empty_module("dedup_regression");

        // 500 unrelated stored tensors, including an ExternalFile with a nonexistent path that
        // must never be touched during deduplication.
        for i in 0..500 {
            let name = format!("unrelated_{i}.weight");
            if i == 0 {
                module.tensor_store.insert(TensorEntry {
                    name,
                    ty: TensorType::new(vec![Dim::Static(4)], DType::F32),
                    backing: TensorBacking::ExternalFile {
                        path: PathBuf::from("/nonexistent/castforge_must_not_read.safetensors"),
                        offset: 0,
                        length: 16,
                    },
                });
            } else {
                module.tensor_store.insert(TensorEntry::from_f32(
                    name,
                    TensorType::new(vec![Dim::Static(4)], DType::F32),
                    vec![i as f32; 4],
                ));
            }
        }

        // Two colliding entries under base name `shared`: `shared` (Q8_0) and `shared_1` (F32).
        let q8_vals: Vec<f32> = vec![0.5; 32];
        let q8_blocks = encode_ggml_blocks(&q8_vals, GgmlType::Q8_0).expect("encode q8_0");
        module.tensor_store.insert(TensorEntry {
            name: "shared".to_string(),
            ty: TensorType::new(vec![Dim::Static(32)], DType::F32),
            backing: TensorBacking::QuantizedBlocks {
                ggml_type: GgmlType::Q8_0,
                storage: GgmlBlockStorage::InMemory(q8_blocks),
            },
        });
        module.tensor_store.insert(TensorEntry::from_f32(
            "shared_1",
            TensorType::new(vec![Dim::Static(32)], DType::F32),
            vec![2.0; 32],
        ));

        // 50 colliding inline constants with base name `shared` (half match `shared_1`, half new)
        // and 50 non-colliding inline constants.
        let ty32 = TensorType::new(vec![Dim::Static(32)], DType::F32);
        for i in 0..50 {
            let lit = if i % 2 == 0 { "2.0" } else { "7.0" };
            add_inline_const(&mut module, fn_blk, Some("shared"), ty32.clone(), lit);
        }
        let ty4 = TensorType::new(vec![Dim::Static(4)], DType::F32);
        for i in 0..50 {
            let name = format!("inline_new_{i}");
            add_inline_const(&mut module, fn_blk, Some(&name), ty4.clone(), "3.0");
        }

        let (view, dedup_index) = ExportTensorView::from_module_inner(&module);
        let stats = dedup_index.expect("dedup index built").stats;

        // With 500+ stored tensors and 100 inline constants, an O(C * T) scan would visit >50,000
        // entries. Indexed lookup visits only the 2 colliding keys for the 50 colliding constants.
        assert!(
            stats.visited_entries <= 100,
            "expected indexed dedup to visit <= 100 entries, visited {}",
            stats.visited_entries
        );
        // Each colliding key (`shared` and `shared_1`) must be decoded at most once.
        assert!(
            stats.decoded_entries <= 2,
            "expected each colliding key to decode at most once, decoded {}",
            stats.decoded_entries
        );
        // 25 non-matching `shared` constants (shared_2..shared_26) + 50 `inline_new_*` constants.
        assert_eq!(view.extra().len(), 75);
        assert!(view.extra().contains_key("shared_2"));
        assert!(view.extra().contains_key("shared_26"));
        assert!(!view.extra().contains_key("shared_27"));
    }

    #[test]
    fn indexed_dedup_handles_underscores_quantized_i8_and_bit_equality() {
        let (mut module, fn_blk) = make_empty_module("dedup_edge_cases");
        let ty4 = TensorType::new(vec![Dim::Static(4)], DType::F32);
        let ty2x2 = TensorType::new(vec![Dim::Static(2), Dim::Static(2)], DType::F32);
        let q_ty = TensorType::new(
            vec![Dim::Static(4)],
            DType::QuantUniform {
                storage_type: Box::new(DType::I8),
                expressed_type: Box::new(DType::F32),
                scale: "0.5".to_string(),
                zero_point: 1,
            },
        );

        module
            .tensor_store
            .insert(TensorEntry::from_f32("foo_1_2", ty4.clone(), vec![1.0; 4]));
        module
            .tensor_store
            .insert(TensorEntry::from_f32("zero_pos", ty4.clone(), vec![0.0; 4]));
        module.tensor_store.insert(TensorEntry {
            name: "q_weight".to_string(),
            ty: q_ty.clone(),
            backing: TensorBacking::QuantizedI8 {
                data: vec![3, 3, 3, 3],
                scale: 0.5,
                zero_point: 1,
            },
        });

        // `foo_1` matches `foo_1_2` -> deduplicated.
        add_inline_const(&mut module, fn_blk, Some("foo_1"), ty4.clone(), "1.0");
        // `foo` must NOT match `foo_1_2` (suffix `1_2` is not all digits) -> inserted as `foo`.
        add_inline_const(&mut module, fn_blk, Some("foo"), ty4.clone(), "1.0");
        // `foo_1_2` with different shape `[2, 2]` vs `[4]` -> must NOT deduplicate (`foo_1_2_1`).
        add_inline_const(&mut module, fn_blk, Some("foo_1_2"), ty2x2, "1.0");
        // `-0.0` vs `+0.0` bit-equality differs -> must NOT deduplicate (`zero_pos_1`).
        add_inline_const(&mut module, fn_blk, Some("zero_pos"), ty4, "-0.0");
        // Matching QuantizedI8 -> deduplicated.
        add_inline_const(&mut module, fn_blk, Some("q_weight"), q_ty, "3");

        let view = ExportTensorView::from_module(&module);
        let extra_keys: Vec<&str> = view.extra().keys().map(String::as_str).collect();
        assert_eq!(extra_keys, vec!["foo", "foo_1_2_1", "zero_pos_1"]);
    }
}
