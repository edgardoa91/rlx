// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Round-trip the emitted HLO bytes through prost's decoder and assert
//! on the parsed proto structure.
//!
//! Where `tests/hlo_match.rs` does byte-grep for opcodes (cheap, but
//! brittle if our wire format ever drifts), this file decodes the
//! bytes back into the prost-generated `xla::HloModuleProto` and
//! navigates the message tree to assert programmatically — instruction
//! counts, opcodes, shapes, dim numbers, dot contracting/batch dims,
//! conv window strides, etc. The test set is the same generators used
//! by `hlo_match`, so a failure here pinpoints the structural property
//! that broke.

use prost::Message;
use rlx_ir::op::{Activation, BinaryOp, CmpOp, MaskKind, ReduceOp};
use rlx_ir::{DType, Graph, Shape};

use rlx_tpu::xla;

fn lower_to_proto(g: &Graph) -> xla::HloModuleProto {
    let bytes = rlx_tpu::lower::lower_graph(g).bytes;
    xla::HloModuleProto::decode(bytes.as_slice())
        .expect("emitted HLO must decode cleanly via prost")
}

fn entry(m: &xla::HloModuleProto) -> &xla::HloComputationProto {
    m.computations
        .iter()
        .find(|c| c.id == m.entry_computation_id)
        .expect("entry computation must be present in computations[]")
}

fn opcodes(c: &xla::HloComputationProto) -> Vec<&str> {
    c.instructions.iter().map(|i| i.opcode.as_str()).collect()
}

#[test]
fn module_has_well_formed_header() {
    let mut g = Graph::new("hdr");
    let s = Shape::new(&[4], DType::F32);
    let x = g.input("x", s.clone());
    g.set_outputs(vec![x]);
    let m = lower_to_proto(&g);

    assert_eq!(m.name, "hdr");
    assert_eq!(m.entry_computation_name, "entry");
    assert!(
        m.entry_computation_id != 0,
        "entry_computation_id must be non-zero (proto3 default suppression)"
    );
    assert_eq!(m.computations.len(), 1);
    let e = entry(&m);
    assert_eq!(e.name, "entry");
    assert!(e.root_id != 0, "root_id must be set");
    assert!(
        e.program_shape.is_some(),
        "entry computation must carry a program_shape"
    );
    assert!(
        m.host_program_shape.is_some(),
        "module must carry host_program_shape (XLA requires it)"
    );
}

#[test]
fn dot_general_carries_correct_dim_numbers() {
    // Plain MatMul lowers to HLO `dot` with last-axis contracting on
    // both sides and no batch dims (rank-2 inputs).
    let mut g = Graph::new("mm");
    let f = DType::F32;
    let x = g.input("x", Shape::new(&[4, 3], f));
    let w = g.param("w", Shape::new(&[3, 5], f));
    let y = g.matmul(x, w, Shape::new(&[4, 5], f));
    g.set_outputs(vec![y]);
    let m = lower_to_proto(&g);
    let e = entry(&m);

    let dot = e
        .instructions
        .iter()
        .find(|i| i.opcode == "dot")
        .expect("MatMul must lower to a `dot` instruction");
    let dn = dot
        .dot_dimension_numbers
        .as_ref()
        .expect("dot must carry dot_dimension_numbers");
    assert_eq!(
        dn.lhs_contracting_dimensions,
        vec![1],
        "lhs contracts over axis 1 (last axis of [M, K])"
    );
    assert_eq!(
        dn.rhs_contracting_dimensions,
        vec![0],
        "rhs contracts over axis 0 (first axis of [K, N])"
    );
    assert!(
        dn.lhs_batch_dimensions.is_empty(),
        "rank-2 matmul has no batch dims"
    );
    assert!(dn.rhs_batch_dimensions.is_empty());

    let result_shape = dot.shape.as_ref().expect("dot has output shape");
    assert_eq!(result_shape.dimensions, vec![4, 5]);
}

#[test]
fn batched_matmul_picks_correct_batch_axes() {
    // [B=2, M=3, K=4] × [B=2, K=4, N=5] → [B=2, M=3, N=5].
    let mut g = Graph::new("mm_batched");
    let f = DType::F32;
    let x = g.input("x", Shape::new(&[2, 3, 4], f));
    let w = g.input("w", Shape::new(&[2, 4, 5], f));
    let y = g.matmul(x, w, Shape::new(&[2, 3, 5], f));
    g.set_outputs(vec![y]);
    let m = lower_to_proto(&g);
    let e = entry(&m);
    let dot = e
        .instructions
        .iter()
        .find(|i| i.opcode == "dot")
        .expect("batched MatMul must lower to `dot`");
    let dn = dot.dot_dimension_numbers.as_ref().unwrap();
    assert_eq!(dn.lhs_batch_dimensions, vec![0]);
    assert_eq!(dn.rhs_batch_dimensions, vec![0]);
    assert_eq!(dn.lhs_contracting_dimensions, vec![2]);
    assert_eq!(dn.rhs_contracting_dimensions, vec![1]);
}

#[test]
fn conv_carries_window_and_dim_numbers() {
    let mut g = Graph::new("conv");
    let f = DType::F32;
    let x = g.input("x", Shape::new(&[1, 3, 8, 8], f));
    let w = g.param("w", Shape::new(&[6, 3, 3, 3], f));
    let y = g.add_node(
        rlx_ir::Op::Conv {
            kernel_size: vec![3, 3],
            stride: vec![1, 1],
            padding: vec![1, 1],
            dilation: vec![1, 1],
            groups: 1,
        },
        vec![x, w],
        Shape::new(&[1, 6, 8, 8], f),
    );
    g.set_outputs(vec![y]);
    let m = lower_to_proto(&g);
    let e = entry(&m);
    let conv = e
        .instructions
        .iter()
        .find(|i| i.opcode == "convolution")
        .expect("Conv must lower to `convolution`");
    let cdn = conv
        .convolution_dimension_numbers
        .as_ref()
        .expect("convolution must carry dim numbers");
    assert_eq!(cdn.input_batch_dimension, 0);
    assert_eq!(cdn.input_feature_dimension, 1);
    assert_eq!(cdn.input_spatial_dimensions, vec![2, 3]);
    assert_eq!(cdn.kernel_output_feature_dimension, 0);
    assert_eq!(cdn.kernel_input_feature_dimension, 1);
    assert_eq!(cdn.kernel_spatial_dimensions, vec![2, 3]);

    let win = conv.window.as_ref().expect("convolution must carry window");
    assert_eq!(win.dimensions.len(), 2);
    assert_eq!(win.dimensions[0].size, 3);
    assert_eq!(win.dimensions[0].stride, 1);
    assert_eq!(win.dimensions[0].padding_low, 1);
    assert_eq!(win.dimensions[0].padding_high, 1);
}

#[test]
fn parameter_numbers_are_dense_and_in_order() {
    // Inputs first (parameter_number 0..N), then params (N..N+M).
    let mut g = Graph::new("ord");
    let f = DType::F32;
    let s = Shape::new(&[4], f);
    let x = g.input("x", s.clone());
    let w = g.param("w", s.clone());
    let y = g.input("y", s.clone());
    let xw = g.binary(BinaryOp::Add, x, w, s.clone());
    let z = g.binary(BinaryOp::Add, xw, y, s);
    g.set_outputs(vec![z]);
    let m = lower_to_proto(&g);
    let e = entry(&m);
    let mut params: Vec<i64> = e
        .instructions
        .iter()
        .filter(|i| i.opcode == "parameter")
        .map(|i| i.parameter_number)
        .collect();
    params.sort();
    assert_eq!(
        params,
        vec![0, 1, 2],
        "parameter_numbers must be a dense 0..N range"
    );
}

#[test]
fn compare_carries_direction_string() {
    let mut g = Graph::new("cmp");
    let f = DType::F32;
    let s = Shape::new(&[4], f);
    let a = g.input("a", s.clone());
    let b = g.input("b", s.clone());
    let c = g.add_node(
        rlx_ir::Op::Compare(CmpOp::Lt),
        vec![a, b],
        Shape::new(&[4], DType::Bool),
    );
    g.set_outputs(vec![c]);
    let m = lower_to_proto(&g);
    let e = entry(&m);
    let cmp = e
        .instructions
        .iter()
        .find(|i| i.opcode == "compare")
        .expect("Compare must lower to `compare`");
    assert_eq!(
        cmp.comparison_direction, "LT",
        "comparison_direction must round-trip through field 63"
    );
}

#[test]
fn shapes_have_layout_with_minor_to_major() {
    let mut g = Graph::new("layout");
    let f = DType::F32;
    let x = g.input("x", Shape::new(&[2, 3, 4], f));
    g.set_outputs(vec![x]);
    let m = lower_to_proto(&g);
    let e = entry(&m);
    let p = e
        .instructions
        .iter()
        .find(|i| i.opcode == "parameter")
        .unwrap();
    let sh = p.shape.as_ref().unwrap();
    assert_eq!(sh.dimensions, vec![2, 3, 4]);
    let lay = sh
        .layout
        .as_ref()
        .expect("non-tuple ShapeProto must carry a Layout");
    // Default layout is reverse-rank order (minor-to-major from last to first).
    assert_eq!(lay.minor_to_major, vec![2, 1, 0]);
    assert_eq!(
        lay.tail_padding_alignment_in_elements, 1,
        "JAX/XLA require tail_padding_alignment_in_elements=1"
    );
}

#[test]
fn attention_causal_uses_iota_and_select_with_neg_inf() {
    // Causal attention synthesizes the upper-triangular mask via
    // iota+compare+select with negative-infinity fill.
    let mut g = Graph::new("attn_c");
    let f = DType::F32;
    let q = g.input("q", Shape::new(&[1, 2, 4, 8], f));
    let k = g.input("k", Shape::new(&[1, 2, 4, 8], f));
    let v = g.input("v", Shape::new(&[1, 2, 4, 8], f));
    let out = g.attention_kind(
        q,
        k,
        v,
        2,
        8,
        MaskKind::Causal,
        Shape::new(&[1, 2, 4, 8], f),
    );
    g.set_outputs(vec![out]);
    let m = lower_to_proto(&g);
    let e = entry(&m);
    let codes = opcodes(e);
    for needed in ["iota", "compare", "select", "dot", "exponential"] {
        assert!(
            codes.contains(&needed),
            "causal attention missing `{needed}` (got {:?})",
            codes
        );
    }
}

#[test]
fn reduce_carries_called_computation_id() {
    let mut g = Graph::new("red");
    let f = DType::F32;
    let x = g.input("x", Shape::new(&[3, 4], f));
    let y = g.add_node(
        rlx_ir::Op::Reduce {
            op: ReduceOp::Sum,
            axes: vec![1],
            keep_dim: false,
        },
        vec![x],
        Shape::new(&[3], f),
    );
    g.set_outputs(vec![y]);
    let m = lower_to_proto(&g);
    let e = entry(&m);
    let red = e
        .instructions
        .iter()
        .find(|i| i.opcode == "reduce")
        .expect("Reduce must lower to `reduce`");
    assert_eq!(
        red.called_computation_ids.len(),
        1,
        "reduce must reference exactly one reducer subcomputation"
    );
    let red_comp_id = red.called_computation_ids[0];
    let red_comp = m
        .computations
        .iter()
        .find(|c| c.id == red_comp_id)
        .expect("called reducer subcomputation must exist in module");
    assert!(
        red_comp.instructions.iter().any(|i| i.opcode == "add"),
        "reducer body for ReduceOp::Sum must contain an `add` instruction"
    );
    assert_eq!(
        red.dimensions,
        vec![1],
        "reduce.dimensions must list the axes being reduced"
    );
}

#[test]
fn instruction_ids_are_globally_unique() {
    // Across all computations: every instruction id must be unique.
    let mut g = Graph::new("ids");
    let f = DType::F32;
    let x = g.input("x", Shape::new(&[3, 4], f));
    let y = g.add_node(
        rlx_ir::Op::Reduce {
            op: ReduceOp::Sum,
            axes: vec![1],
            keep_dim: false,
        },
        vec![x],
        Shape::new(&[3], f),
    );
    g.set_outputs(vec![y]);
    let m = lower_to_proto(&g);
    let mut all_ids: Vec<i64> = m
        .computations
        .iter()
        .flat_map(|c| c.instructions.iter().map(|i| i.id))
        .collect();
    all_ids.sort();
    let unique = {
        let mut deduped = all_ids.clone();
        deduped.dedup();
        deduped.len()
    };
    assert_eq!(
        all_ids.len(),
        unique,
        "instruction ids must be globally unique across computations \
                (XLA validator requires this)"
    );
}

#[test]
fn host_program_shape_matches_entry_signature() {
    let mut g = Graph::new("hps");
    let f = DType::F32;
    let s = Shape::new(&[6], f);
    let x = g.input("x", s.clone());
    let y = g.input("y", s.clone());
    let z = g.binary(BinaryOp::Add, x, y, s);
    g.set_outputs(vec![z]);
    let m = lower_to_proto(&g);
    let ps = m.host_program_shape.as_ref().unwrap();
    assert_eq!(ps.parameters.len(), 2);
    assert_eq!(ps.parameter_names, vec!["x".to_string(), "y".to_string()]);
    let res = ps.result.as_ref().unwrap();
    assert_eq!(res.dimensions, vec![6]);
}

#[test]
fn output_tuple_root_lists_each_output() {
    let mut g = Graph::new("two_outs");
    let s = Shape::new(&[4], DType::F32);
    let x = g.input("x", s.clone());
    let y = g.input("y", s.clone());
    let a = g.binary(BinaryOp::Add, x, y, s.clone());
    let mb = g.binary(BinaryOp::Mul, x, y, s);
    g.set_outputs(vec![a, mb]);
    let m = lower_to_proto(&g);
    let e = entry(&m);
    let root = e.instructions.iter().find(|i| i.id == e.root_id).unwrap();
    assert_eq!(
        root.opcode, "tuple",
        "multi-output entry must root at a `tuple` instruction"
    );
    assert_eq!(
        root.operand_ids.len(),
        2,
        "tuple root must list one operand per declared output"
    );
}

/// Element size and payload size in bytes of a constant's literal, for the
/// element types these tests use. `None` means the type is not modelled here.
fn literal_sizes(literal: &xla::LiteralProto) -> Option<(usize, usize)> {
    let element = xla::PrimitiveType::try_from(literal.shape.as_ref()?.element_type).ok()?;
    Some(match element {
        xla::PrimitiveType::Pred => (1, literal.preds.len()),
        xla::PrimitiveType::S32 => (4, literal.s32s.len() * 4),
        xla::PrimitiveType::S64 => (8, literal.s64s.len() * 8),
        xla::PrimitiveType::F16 => (2, literal.f16s.len()),
        xla::PrimitiveType::F32 => (4, literal.f32s.len() * 4),
        xla::PrimitiveType::F64 => (8, literal.f64s.len() * 8),
        xla::PrimitiveType::Bf16 => (2, literal.bf16s.len()),
        _ => return None,
    })
}

/// PJRT rejects a constant whose payload is not exactly `elements × element
/// size` bytes, so every literal must carry a payload typed like its shape.
fn assert_constants_carry_a_typed_payload(c: &xla::HloComputationProto) {
    for i in &c.instructions {
        if i.opcode != "constant" {
            continue;
        }
        let literal = i.literal.as_ref().expect("constant carries a literal");
        let shape = literal.shape.as_ref().expect("literal carries a shape");
        let (element_bytes, payload) = literal_sizes(literal).expect("modelled element type");
        let elements = shape
            .dimensions
            .iter()
            .map(|&d| d as u64)
            .product::<u64>()
            .max(1) as usize;
        assert_eq!(
            payload,
            elements * element_bytes,
            "constant {} is tagged {:?} with a {}-byte payload for {elements} elements",
            i.name,
            xla::PrimitiveType::try_from(shape.element_type),
            payload
        );
    }
}

#[test]
fn every_constant_literal_is_typed_like_its_shape() {
    let mut g = Graph::new("constants");
    let x = g.input("x", Shape::new(&[4], DType::F32));
    let a = g.activation(Activation::Relu, x, Shape::new(&[4], DType::F32));
    let b = g.activation(Activation::Sigmoid, a, Shape::new(&[4], DType::F32));
    g.set_outputs(vec![b]);
    assert_constants_carry_a_typed_payload(entry(&lower_to_proto(&g)));
}

#[test]
fn relu_at_bf16_builds_its_zero_as_an_f32_literal_and_converts_it() {
    // Regression: the zero used to be tagged with the op's element type while
    // holding an f32 payload, and PJRT refused the whole module
    // (`data<bfloat16>().size() * sizeof(bfloat16) == s.size()`).
    let mut g = Graph::new("relu_bf16");
    let s = Shape::new(&[4], DType::BF16);
    let x = g.input("x", s.clone());
    let y = g.activation(Activation::Relu, x, s);
    g.set_outputs(vec![y]);
    let m = lower_to_proto(&g);
    let e = entry(&m);
    assert_constants_carry_a_typed_payload(e);

    let zero = e
        .instructions
        .iter()
        .find(|i| i.opcode == "constant")
        .expect("relu lowers through a zero constant");
    let zero_type = zero
        .literal
        .as_ref()
        .unwrap()
        .shape
        .as_ref()
        .unwrap()
        .element_type;
    assert_eq!(zero_type, xla::PrimitiveType::F32 as i32);
    let converted = e
        .instructions
        .iter()
        .find(|i| i.opcode == "convert" && i.operand_ids.contains(&zero.id))
        .expect("the zero is converted to the op's element type");
    assert_eq!(
        converted.shape.as_ref().unwrap().element_type,
        xla::PrimitiveType::Bf16 as i32
    );
}

#[test]
fn broadcasts_list_one_dimension_per_operand_dimension() {
    // Regression: an elementwise region's "scalar" input kept its declared
    // rank (a `[1, 1]` bias), and the lowering broadcast it with an empty
    // `broadcast_dimensions`, which the HLO verifier rejects
    // (`operand_shape.dimensions().size() == broadcast->dimensions().size()`).
    let mut g = Graph::new("region_scalar_bias");
    let x = g.input("x", Shape::new(&[4, 2], DType::F32));
    let w = g.param("w", Shape::new(&[2, 3], DType::F32));
    let b = g.param("b", Shape::new(&[1, 3], DType::F32));
    let out = Shape::new(&[4, 3], DType::F32);
    let y = g.matmul(x, w, out.clone());
    let z = g.binary(BinaryOp::Add, y, b, out.clone());
    let b2 = g.param("b2", Shape::new(&[1, 1], DType::F32));
    let t = g.binary(BinaryOp::Add, z, b2, out.clone());
    let r = g.activation(Activation::Relu, t, out);
    g.set_outputs(vec![r]);
    let prepared = rlx_tpu::ir_passes::prepare_graph_for_hlo(g);
    let nodes = prepared.nodes();
    assert!(
        nodes
            .iter()
            .any(|n| matches!(n.op, rlx_ir::Op::ElementwiseRegion { .. })),
        "the add/relu chain is marked as an elementwise region"
    );
    let module = lower_to_proto(&prepared);
    let c = entry(&module);
    let mut broadcasts = 0;
    for i in &c.instructions {
        if i.opcode != "broadcast" {
            continue;
        }
        broadcasts += 1;
        let operand = c
            .instructions
            .iter()
            .find(|p| p.id == i.operand_ids[0])
            .expect("broadcast operand is in the computation");
        let rank = operand.shape.as_ref().unwrap().dimensions.len();
        assert_eq!(
            i.dimensions.len(),
            rank,
            "{}: broadcast_dimensions vs operand {}",
            i.name,
            operand.name
        );
    }
    assert!(broadcasts > 0, "the biases are broadcast");
}

#[test]
fn broadcasts_never_expand_a_size_one_operand_dimension() {
    // Regression: a rank-1 `[1]` operand expanded to `[4, 3]` was emitted as
    // `broadcast(x, dimensions={1})`, relying on the size-1 axis growing.
    // The HLO verifier requires equal sizes for every mapped pair:
    // `broadcast->shape().dimensions(output_dimension) ==
    //  operand_shape.dimensions(operand_dimension)`.
    let f = DType::F32;
    let mut g = Graph::new("expand_one");
    let x = g.input("x", Shape::new(&[4, 3], f));
    let one = g.add_node(
        rlx_ir::Op::Constant {
            data: 0f32.to_le_bytes().to_vec(),
        },
        vec![],
        Shape::new(&[1], f),
    );
    let flat = g.add_node(
        rlx_ir::Op::Expand {
            target_shape: vec![4, 3],
        },
        vec![one],
        Shape::new(&[4, 3], f),
    );
    let row = g.add_node(
        rlx_ir::Op::Constant {
            data: [0f32; 3].iter().flat_map(|v| v.to_le_bytes()).collect(),
        },
        vec![],
        Shape::new(&[3], f),
    );
    let bias = g.add_node(
        rlx_ir::Op::Expand {
            target_shape: vec![4, 3],
        },
        vec![row],
        Shape::new(&[4, 3], f),
    );
    let a = g.binary(BinaryOp::Add, x, flat, Shape::new(&[4, 3], f));
    let b = g.binary(BinaryOp::Add, a, bias, Shape::new(&[4, 3], f));
    g.set_outputs(vec![b]);
    let module = lower_to_proto(&g);
    let c = entry(&module);
    let out_dims = [4i64, 3];
    let mut checked = 0;
    for i in &c.instructions {
        if i.opcode != "broadcast" {
            continue;
        }
        let operand = c
            .instructions
            .iter()
            .find(|p| p.id == i.operand_ids[0])
            .expect("broadcast operand is in the computation");
        let operand_dims = &operand.shape.as_ref().unwrap().dimensions;
        assert_eq!(
            i.dimensions.len(),
            operand_dims.len(),
            "{} vs operand {}",
            i.name,
            operand.name
        );
        for (operand_dim, output_dim) in operand_dims.iter().zip(&i.dimensions) {
            assert_eq!(
                *operand_dim, out_dims[*output_dim as usize],
                "{}: operand {} maps a size-1 axis onto a larger one",
                i.name, operand.name
            );
        }
        checked += 1;
    }
    assert_eq!(checked, 2, "both expanded constants are broadcast");
}
