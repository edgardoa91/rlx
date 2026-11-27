// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `LowerBackwardOps` rewrites backward ops into primitives and builds scalar
//! constants on the way. A backend reads `Op::Constant` bytes at the tagged
//! dtype's width, so a bf16 zero has to be two bytes, not an f32's four.

use rlx_fusion::lower_backward_ops::LowerBackwardOps;
use rlx_fusion::pass::Pass;
use rlx_ir::infer::GraphExt;
use rlx_ir::op::Activation;
use rlx_ir::{DType, Graph, Op, Shape};

fn lowered_constant_sizes(dtype: DType) -> Vec<(DType, usize, usize)> {
    let mut g = Graph::new("backward_constants");
    let s = Shape::new(&[4], dtype);
    let x = g.input("x", s.clone());
    let dy = g.input("dy", s.clone());
    let relu = g.relu_backward(x, dy);
    let z = g.activation(Activation::Sigmoid, x, s.clone());
    let sigmoid = g.activation_backward(Activation::Sigmoid, x, dy);
    let sum = g.add(relu, sigmoid);
    let scaled = g.mul(sum, z);
    g.set_outputs(vec![scaled]);
    let lowered = LowerBackwardOps.run(g);
    lowered
        .nodes()
        .iter()
        .filter_map(|node| match &node.op {
            Op::Constant { data } => {
                let elements = node
                    .shape
                    .dims()
                    .iter()
                    .map(|d| d.unwrap_static())
                    .product::<usize>()
                    .max(1);
                Some((node.shape.dtype(), elements, data.len()))
            }
            _ => None,
        })
        .collect()
}

#[test]
fn scalar_constants_are_encoded_at_the_graph_dtype() {
    for dtype in [DType::F32, DType::BF16, DType::F16, DType::F64] {
        let constants = lowered_constant_sizes(dtype);
        assert!(
            !constants.is_empty(),
            "{dtype:?}: the rewrites build constants"
        );
        for (tag, elements, bytes) in constants {
            assert_eq!(tag, dtype);
            assert_eq!(
                bytes,
                elements * dtype.size_bytes(),
                "{dtype:?}: a constant tagged {tag:?} carries {bytes} bytes for {elements} element(s)"
            );
        }
    }
}
