//! Shared IR-construction helper functions used across CastForge passes.

/// Allocates a single-result operation with `custom_syntax = true` and `Location::Unknown`,
/// splices it into `block_id` immediately before `before_op`, and returns its result `ValueId`.
pub(crate) fn insert_op_before(
    module: &mut crate::ir::Module,
    block_id: crate::ir::BlockId,
    before_op: crate::ir::OpId,
    name: crate::ir::OpName,
    operands: &[crate::ir::ValueId],
    attrs: indexmap::IndexMap<String, crate::ir::Attribute>,
    out_ty: crate::ir::Type,
) -> crate::ir::ValueId {
    let op_id = module.insert_operation_before(
        block_id,
        before_op,
        crate::ir::OpDesc {
            operands: smallvec::SmallVec::from_slice(operands),
            result_types: vec![(None, out_ty)],
            attributes: attrs,
            ..crate::ir::OpDesc::new(name)
        },
    );
    module.ops[op_id].results[0]
}

/// Allocates a single-result operation with `custom_syntax = true` and `Location::Unknown`,
/// schedules it for insertion immediately before `before_op` in `rewriter`, and returns its
/// result `ValueId`.
pub(crate) fn rewriter_insert_op_before(
    rewriter: &mut crate::ir::BlockRewriter,
    module: &mut crate::ir::Module,
    before_op: crate::ir::OpId,
    name: crate::ir::OpName,
    operands: &[crate::ir::ValueId],
    attrs: indexmap::IndexMap<String, crate::ir::Attribute>,
    out_ty: crate::ir::Type,
) -> crate::ir::ValueId {
    let op_id = rewriter.create_and_insert_before(
        module,
        before_op,
        crate::ir::OpDesc {
            operands: smallvec::SmallVec::from_slice(operands),
            result_types: vec![(None, out_ty)],
            attributes: attrs,
            ..crate::ir::OpDesc::new(name)
        },
    );
    module.ops[op_id].results[0]
}
