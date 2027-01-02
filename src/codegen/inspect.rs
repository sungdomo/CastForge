//! Core module and [`TensorStore`] inspection (`ModuleInspectionReport`, `inspect_module`).

use crate::codegen::{analyze_module_cost, build_memory_plan};
use crate::ir::{Attribute, BlockId, Module, TensorStore};
use indexmap::IndexMap;
use serde::Serialize;

/// Summary of a single `func.func` inside an inspected [`Module`].
#[derive(Debug, Clone, Serialize)]
pub struct FunctionSummary {
    pub name: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub num_ops: usize,
}

/// Summary of a single weight tensor inside a [`TensorStore`].
#[derive(Debug, Clone, Serialize)]
pub struct WeightTensorSummary {
    pub name: String,
    pub dtype: String,
    pub shape: String,
    pub num_elements: u64,
    pub bytes: usize,
}

/// Structured inspection report for a model, MLIR module, or `.safetensors` weight file.
#[derive(Debug, Clone, Serialize)]
pub struct ModuleInspectionReport {
    pub name: String,
    pub functions: Vec<FunctionSummary>,
    pub total_ops: usize,
    pub op_histogram: IndexMap<String, usize>,
    pub total_parameters: u64,
    pub total_weight_bytes: usize,
    pub tensor_store_entries: Vec<WeightTensorSummary>,
    pub peak_activation_bytes: usize,
    pub naive_activation_bytes: usize,
    pub reusable_arena_slots: usize,
    pub total_flops: u64,
}

/// Builds a [`ModuleInspectionReport`] from an in-memory [`Module`].
pub fn inspect_module(module: &Module) -> ModuleInspectionReport {
    let name = module
        .name
        .clone()
        .unwrap_or_else(|| "castforge_module".to_string());
    let mut functions = Vec::new();
    let mut op_counts: IndexMap<String, usize> = IndexMap::new();
    let mut total_ops = 0usize;
    let mut inline_params = 0u64;

    for func_id in module.functions() {
        let fn_op = &module.ops[func_id];
        let fn_name = fn_op
            .attributes
            .get("sym_name")
            .and_then(|a| a.as_str())
            .unwrap_or("main")
            .to_string();
        let Some(reg_id) = fn_op.regions.first().copied() else {
            continue;
        };
        let Some(blk_id) = module.regions[reg_id].blocks.first().copied() else {
            continue;
        };
        let block = &module.blocks[blk_id];
        let inputs: Vec<String> = block
            .arguments
            .iter()
            .map(|&arg_id| module.values[arg_id].ty.to_string())
            .collect();
        let mut outputs = Vec::new();
        let mut fn_op_count = 0usize;
        for (b_idx, &b_id) in module.regions[reg_id].blocks.iter().enumerate() {
            inspect_block_ops(
                module,
                b_id,
                b_idx == 0,
                &mut fn_op_count,
                &mut total_ops,
                &mut op_counts,
                &mut inline_params,
                &mut outputs,
            );
        }

        functions.push(FunctionSummary {
            name: fn_name,
            inputs,
            outputs,
            num_ops: fn_op_count,
        });
    }

    let mut hist_pairs: Vec<(String, usize)> = op_counts.into_iter().collect();
    hist_pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let op_histogram: IndexMap<String, usize> = hist_pairs.into_iter().collect();

    let (store_entries, store_params, store_bytes) = summarize_tensor_store(&module.tensor_store);
    let mem_plan = build_memory_plan(module);
    let cost = analyze_module_cost(module);

    ModuleInspectionReport {
        name,
        functions,
        total_ops,
        op_histogram,
        total_parameters: inline_params + store_params,
        total_weight_bytes: mem_plan.total_constant_bytes.max(store_bytes),
        tensor_store_entries: store_entries,
        peak_activation_bytes: mem_plan.total_activation_bytes,
        naive_activation_bytes: mem_plan.naive_activation_bytes,
        reusable_arena_slots: mem_plan.reusable_slot_count,
        total_flops: cost.total_flops,
    }
}

/// Builds a [`ModuleInspectionReport`] for a standalone `.safetensors` [`TensorStore`].
pub fn inspect_tensor_store_only(name: &str, store: &TensorStore) -> ModuleInspectionReport {
    let (entries, total_parameters, total_weight_bytes) = summarize_tensor_store(store);
    ModuleInspectionReport {
        name: name.to_string(),
        functions: Vec::new(),
        total_ops: 0,
        op_histogram: IndexMap::new(),
        total_parameters,
        total_weight_bytes,
        tensor_store_entries: entries,
        peak_activation_bytes: 0,
        naive_activation_bytes: 0,
        reusable_arena_slots: 0,
        total_flops: 0,
    }
}

#[expect(clippy::too_many_arguments)]
fn inspect_block_ops(
    module: &Module,
    blk_id: BlockId,
    is_entry_block: bool,
    fn_op_count: &mut usize,
    total_ops: &mut usize,
    op_counts: &mut IndexMap<String, usize>,
    inline_params: &mut u64,
    outputs: &mut Vec<String>,
) {
    let block = &module.blocks[blk_id];
    for &op_id in &block.ops {
        let op = &module.ops[op_id];
        if op.is_op("func", "return") {
            if is_entry_block {
                for &v in &op.operands {
                    outputs.push(module.values[v].ty.to_string());
                }
            }
            continue;
        }
        if op.is_op("stablehlo", "return") {
            continue;
        }
        *fn_op_count += 1;
        *total_ops += 1;
        let op_key = op.name.full_name();
        *op_counts.entry(op_key).or_insert(0) += 1;

        if op.is_op("stablehlo", "constant")
            && !matches!(
                op.attributes.get("value"),
                Some(Attribute::TensorRef { .. })
            )
            && let Some(&res_id) = op.results.first()
            && let Some(tt) = module.values[res_id].ty.as_tensor()
        {
            *inline_params += tt.num_elements().unwrap_or(1).max(1) as u64;
        }

        for &sub_reg in &op.regions {
            for &sub_blk in &module.regions[sub_reg].blocks {
                inspect_block_ops(
                    module,
                    sub_blk,
                    false,
                    fn_op_count,
                    total_ops,
                    op_counts,
                    inline_params,
                    outputs,
                );
            }
        }
    }
}

fn summarize_tensor_store(store: &TensorStore) -> (Vec<WeightTensorSummary>, u64, usize) {
    let mut entries = Vec::with_capacity(store.len());
    let mut total_params = 0u64;
    let mut total_bytes = 0usize;
    for (_, entry) in store.iter() {
        let elems = entry.ty.num_elements().unwrap_or(1).max(1) as u64;
        let bytes = entry.storage_bytes();
        total_params += elems;
        total_bytes = total_bytes.saturating_add(bytes);
        entries.push(WeightTensorSummary {
            name: entry.name.clone(),
            dtype: entry.storage_dtype_label(),
            shape: entry.ty.to_string(),
            num_elements: elems,
            bytes,
        });
    }
    (entries, total_params, total_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{
        DType, Dim, GgmlBlockStorage, GgmlType, TensorBacking, TensorEntry, TensorType,
        export_gguf_bytes, import_gguf_bytes,
    };

    #[test]
    fn inspect_q4_k_gguf_reports_compressed_bytes_and_ggml_dtype() {
        let mut src_mod = Module::new(Some("q4k_test".to_string()));
        let ty = TensorType::new(vec![Dim::Static(1), Dim::Static(256)], DType::F32);
        src_mod.tensor_store.insert(TensorEntry {
            name: "blk.0.ffn_down.weight".to_string(),
            ty,
            backing: TensorBacking::QuantizedBlocks {
                ggml_type: GgmlType::Q4_K,
                storage: GgmlBlockStorage::InMemory(vec![0u8; 144]),
            },
        });
        let gguf_bytes = export_gguf_bytes(&src_mod).expect("export Q4_K gguf");
        let module = import_gguf_bytes(&gguf_bytes).expect("import Q4_K gguf");

        let plan = build_memory_plan(&module);
        assert_eq!(plan.total_constant_bytes, 144);

        let report = inspect_module(&module);
        assert_eq!(report.total_parameters, 256);
        assert_eq!(report.total_weight_bytes, 144);
        assert_eq!(report.tensor_store_entries.len(), 1);
        let summary = &report.tensor_store_entries[0];
        assert_eq!(summary.name, "blk.0.ffn_down.weight");
        assert_eq!(summary.dtype, "Q4_K");
        assert_eq!(summary.num_elements, 256);
        assert_eq!(summary.bytes, 144);
    }
}
