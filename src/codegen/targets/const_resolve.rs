//! Shared constant value resolution helpers for target emitters.

use crate::ir::{Attribute, TensorStore};
use anyhow::{Result, bail};
use std::borrow::Cow;

pub(in crate::codegen) fn resolve_const_i8_values(
    tensor_store: &TensorStore,
    val_attr: Option<&Attribute>,
    res_len: usize,
) -> Result<Vec<i8>> {
    let resolved = match val_attr {
        Some(a) => tensor_store.try_resolve_i8_attr(a, res_len)?,
        None => None,
    };
    if resolved.is_none()
        && let Some(Attribute::TensorRef { key, .. }) = val_attr
    {
        bail!("Unresolved external weight resource `{key}`");
    }
    Ok(resolved.unwrap_or_else(|| vec![0; res_len]))
}

pub(in crate::codegen) fn resolve_const_f32_values<'a>(
    tensor_store: &'a TensorStore,
    val_attr: Option<&Attribute>,
    res_len: usize,
) -> Result<Cow<'a, [f32]>> {
    let resolved = match val_attr {
        Some(a) => tensor_store.try_resolve_f32_attr_cow(a, res_len)?,
        None => None,
    };
    if resolved.is_none()
        && let Some(Attribute::TensorRef { key, .. }) = val_attr
    {
        bail!("Unresolved external weight resource `{key}`");
    }
    Ok(resolved.unwrap_or_else(|| Cow::Owned(vec![0.0; res_len])))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{DType, Dim, TensorBacking, TensorEntry, TensorType};

    #[test]
    fn test_resolve_const_i8_and_f32_values() {
        let mut store = TensorStore::new();
        let f32_ty = TensorType::new(vec![Dim::Static(3)], DType::F32);
        let q_ty = TensorType::new(
            vec![Dim::Static(3)],
            DType::QuantUniform {
                storage_type: Box::new(DType::I8),
                expressed_type: Box::new(DType::F32),
                scale: "0.5".to_string(),
                zero_point: 0,
            },
        );
        store.insert(TensorEntry::from_f32(
            "w_f32",
            f32_ty.clone(),
            vec![1.5, -2.0, 3.25],
        ));
        store.insert(TensorEntry {
            name: "w_q".to_string(),
            ty: q_ty.clone(),
            backing: TensorBacking::QuantizedI8 {
                data: vec![-4, 0, 7],
                scale: 0.5,
                zero_point: 0,
            },
        });

        let q_ref = Attribute::TensorRef {
            key: "w_q".to_string(),
            ty: q_ty.clone(),
        };
        assert_eq!(
            resolve_const_i8_values(&store, Some(&q_ref), 3).expect("resolve i8"),
            vec![-4, 0, 7]
        );

        let f32_ref = Attribute::TensorRef {
            key: "w_f32".to_string(),
            ty: f32_ty.clone(),
        };
        let f32_vals = resolve_const_f32_values(&store, Some(&f32_ref), 3).expect("resolve f32");
        assert!(
            matches!(f32_vals, Cow::Borrowed(_)),
            "expected zero-copy Cow::Borrowed"
        );
        assert_eq!(f32_vals.as_ref(), &[1.5, -2.0, 3.25]);

        let miss_q = Attribute::TensorRef {
            key: "missing_q".to_string(),
            ty: q_ty,
        };
        let err_q = resolve_const_i8_values(&store, Some(&miss_q), 3)
            .expect_err("missing i8 key must fail");
        assert_eq!(
            err_q.to_string(),
            "Unresolved external weight resource `missing_q`"
        );

        let miss_f32 = Attribute::TensorRef {
            key: "missing_f32".to_string(),
            ty: f32_ty,
        };
        let err_f32 = resolve_const_f32_values(&store, Some(&miss_f32), 3)
            .expect_err("missing f32 key must fail");
        assert_eq!(
            err_f32.to_string(),
            "Unresolved external weight resource `missing_f32`"
        );

        let non_ref = Attribute::String("ignored".to_string());
        assert_eq!(
            resolve_const_i8_values(&store, None, 2).expect("i8 None"),
            vec![0, 0]
        );
        assert_eq!(
            resolve_const_i8_values(&store, Some(&non_ref), 2).expect("i8 fallback"),
            vec![0, 0]
        );
        let fb_none = resolve_const_f32_values(&store, None, 2).expect("f32 None");
        assert!(matches!(fb_none, Cow::Owned(_)));
        assert_eq!(fb_none.as_ref(), &[0.0, 0.0]);
        let fb_str = resolve_const_f32_values(&store, Some(&non_ref), 2).expect("f32 fallback");
        assert!(matches!(fb_str, Cow::Owned(_)));
        assert_eq!(fb_str.as_ref(), &[0.0, 0.0]);
    }
}
