// RUN: torch-mlir-opt --eliminate-reshape-before-reduce -split-input-file %s | FileCheck %s

// Unsqueeze (增維) + ArgMax, keep_dim = false. Reshape [4,8] -> [1,4,8] dropped,
// argmax rebuilt on %arg0 with dim remapped 2 -> 1; the inserted unit dim drops
// out and the whole Tuple/Output/func result chain is retyped.

// CHECK-LABEL: func.func @argmax_unsqueeze(
// CHECK-SAME:      %[[ARG0:.*]]: tensor<4x8xf16>
// CHECK-SAME:      -> tuple<tensor<4xi64>> {
// CHECK-NOT:     tx8be.Reshape
// CHECK:         %[[A:.*]] = "tx8be.ArgMax"(%[[ARG0]]) {dim = 1 : i64, keep_dim = false{{.*}}} : (tensor<4x8xf16>) -> tensor<4xi64>
// CHECK:         %[[T:.*]] = "tx8be.Tuple"(%[[A]]){{.*}} -> tuple<tensor<4xi64>>
// CHECK:         %[[O:.*]] = "tx8be.Output"(%[[T]]){{.*}} -> tuple<tensor<4xi64>>
// CHECK:         return %[[O]] : tuple<tensor<4xi64>>
func.func @argmax_unsqueeze(%arg0: tensor<4x8xf16>) -> tuple<tensor<1x4xi64>> {
  %r = "tx8be.Reshape"(%arg0) {target_shape = [1, 4, 8], layout_str = "NTensor"} : (tensor<4x8xf16>) -> tensor<1x4x8xf16>
  %a = "tx8be.ArgMax"(%r) {dim = 2 : i64, keep_dim = false, layout_str = "NTensor"} : (tensor<1x4x8xf16>) -> tensor<1x4xi64>
  %t = "tx8be.Tuple"(%a) {input_nums = 1 : i64, layout_str = "Tuple"} : (tensor<1x4xi64>) -> tuple<tensor<1x4xi64>>
  %o = "tx8be.Output"(%t) {layout_str = "Tuple"} : (tuple<tensor<1x4xi64>>) -> tuple<tensor<1x4xi64>>
  return %o : tuple<tensor<1x4xi64>>
}

// -----

// Squeeze (降維) + ArgMax, keep_dim = true. Reshape [2,1,3] -> [2,3] dropped;
// removing it brings back the middle unit dim, so dim is remapped 1 -> 2 and
// (keep_dim) the reduced axis is kept as size 1 -> [2,1,1].

// CHECK-LABEL: func.func @argmax_squeeze_keepdim(
// CHECK-SAME:      %[[ARG0:.*]]: tensor<2x1x3xf16>
// CHECK-SAME:      -> tuple<tensor<2x1x1xi64>> {
// CHECK-NOT:     tx8be.Reshape
// CHECK:         "tx8be.ArgMax"(%[[ARG0]]) {dim = 2 : i64, keep_dim = true{{.*}}} : (tensor<2x1x3xf16>) -> tensor<2x1x1xi64>
func.func @argmax_squeeze_keepdim(%arg0: tensor<2x1x3xf16>) -> tuple<tensor<2x1xi64>> {
  %r = "tx8be.Reshape"(%arg0) {target_shape = [2, 3], layout_str = "Tensor"} : (tensor<2x1x3xf16>) -> tensor<2x3xf16>
  %a = "tx8be.ArgMax"(%r) {dim = 1 : i64, keep_dim = true, layout_str = "Tensor"} : (tensor<2x3xf16>) -> tensor<2x1xi64>
  %t = "tx8be.Tuple"(%a) {input_nums = 1 : i64, layout_str = "Tuple"} : (tensor<2x1xi64>) -> tuple<tensor<2x1xi64>>
  %o = "tx8be.Output"(%t) {layout_str = "Tuple"} : (tuple<tensor<2x1xi64>>) -> tuple<tensor<2x1xi64>>
  return %o : tuple<tensor<2x1xi64>>
}

// -----

// Reduce op family: array `dimensions` attr, multi-dim, rank-preserving (axes
// kept as size 1). Unsqueeze [64,112,112] -> [1,64,112,112], reduce dims [2,3]
// remapped to [1,2]; the leading unit dim drops out.

// CHECK-LABEL: func.func @reduce_multidim(
// CHECK-SAME:      %[[ARG0:.*]]: tensor<64x112x112xf16>
// CHECK-SAME:      -> tuple<tensor<64x1x1xf16>> {
// CHECK-NOT:     tx8be.Reshape
// CHECK:         "tx8be.Reduce"(%[[ARG0]]) {dimensions = [1, 2]{{.*}}} : (tensor<64x112x112xf16>) -> tensor<64x1x1xf16>
func.func @reduce_multidim(%arg0: tensor<64x112x112xf16>) -> tuple<tensor<1x64x1x1xf16>> {
  %r = "tx8be.Reshape"(%arg0) {target_shape = [1, 64, 112, 112], layout_str = "NTensor"} : (tensor<64x112x112xf16>) -> tensor<1x64x112x112xf16>
  %a = "tx8be.Reduce"(%r) {dimensions = [2, 3], reduce_type = #tx8be<reduce_type SUM>, layout_str = "NTensor"} : (tensor<1x64x112x112xf16>) -> tensor<1x64x1x1xf16>
  %t = "tx8be.Tuple"(%a) {input_nums = 1 : i64, layout_str = "Tuple"} : (tensor<1x64x1x1xf16>) -> tuple<tensor<1x64x1x1xf16>>
  %o = "tx8be.Output"(%t) {layout_str = "Tuple"} : (tuple<tensor<1x64x1x1xf16>>) -> tuple<tensor<1x64x1x1xf16>>
  return %o : tuple<tensor<1x64x1x1xf16>>
}

// -----

// Guard: not a pure squeeze/unsqueeze (the reshape splits dim 4 into 2x2), so
// the pass is a no-op and the reshape is preserved.

// CHECK-LABEL: func.func @split_noop(
// CHECK-SAME:      -> tuple<tensor<2x2xi64>> {
// CHECK:         "tx8be.Reshape"
// CHECK:         "tx8be.ArgMax"
func.func @split_noop(%arg0: tensor<4x8xf16>) -> tuple<tensor<2x2xi64>> {
  %r = "tx8be.Reshape"(%arg0) {target_shape = [2, 2, 8], layout_str = "NTensor"} : (tensor<4x8xf16>) -> tensor<2x2x8xf16>
  %a = "tx8be.ArgMax"(%r) {dim = 2 : i64, keep_dim = false, layout_str = "NTensor"} : (tensor<2x2x8xf16>) -> tensor<2x2xi64>
  %t = "tx8be.Tuple"(%a) {input_nums = 1 : i64, layout_str = "Tuple"} : (tensor<2x2xi64>) -> tuple<tensor<2x2xi64>>
  %o = "tx8be.Output"(%t) {layout_str = "Tuple"} : (tuple<tensor<2x2xi64>>) -> tuple<tensor<2x2xi64>>
  return %o : tuple<tensor<2x2xi64>>
}

// -----

// Bypass (reshape kept): the reshape result is reduced by ArgMax AND exported
// directly as its own graph output, but it is fed by the graph input %arg0, so
// it must stay (forwarding would alias a graph input). The ArgMax is still
// rewired onto %arg0 (dim 1 -> 2, keep_dim regains the unit dim).

// CHECK-LABEL: func.func @bypass_reshape_kept(
// CHECK-SAME:      %[[ARG0:.*]]: tensor<1x16x4xbf16>
// CHECK-SAME:      -> tuple<tensor<16x4xbf16>, tensor<1x16x1xi64>> {
// CHECK:         %[[R:.*]] = "tx8be.Reshape"(%[[ARG0]]){{.*}} -> tensor<16x4xbf16>
// CHECK:         %[[A:.*]] = "tx8be.ArgMax"(%[[ARG0]]) {dim = 2 : i64, keep_dim = true{{.*}}} : (tensor<1x16x4xbf16>) -> tensor<1x16x1xi64>
// CHECK:         "tx8be.Tuple"(%[[R]], %[[A]]){{.*}} -> tuple<tensor<16x4xbf16>, tensor<1x16x1xi64>>
func.func @bypass_reshape_kept(%arg0: tensor<1x16x4xbf16>) -> tuple<tensor<16x4xbf16>, tensor<16x1xi64>> {
  %r = "tx8be.Reshape"(%arg0) {target_shape = [16, 4], layout_str = "Tensor"} : (tensor<1x16x4xbf16>) -> tensor<16x4xbf16>
  %a = "tx8be.ArgMax"(%r) {dim = 1 : i64, keep_dim = true, layout_str = "Tensor"} : (tensor<16x4xbf16>) -> tensor<16x1xi64>
  %t = "tx8be.Tuple"(%r, %a) {input_nums = 2 : i64, layout_str = "Tuple"} : (tensor<16x4xbf16>, tensor<16x1xi64>) -> tuple<tensor<16x4xbf16>, tensor<16x1xi64>>
  %o = "tx8be.Output"(%t) {layout_str = "Tuple"} : (tuple<tensor<16x4xbf16>, tensor<16x1xi64>>) -> tuple<tensor<16x4xbf16>, tensor<16x1xi64>>
  return %o : tuple<tensor<16x4xbf16>, tensor<16x1xi64>>
}

// -----

// Forward + multi-output preservation: the reshape result is exported AND fed
// by another op (%in, not a graph input), so the reshape is deleted entirely —
// the ArgMax reads %in and the first output slot returns %in directly (becoming
// the pre-reshape shape). An unrelated third slot (%keep) is left untouched,
// and the rebuilt tuple/output/func types span both changed and unchanged
// operands.

// CHECK-LABEL: func.func @forward_and_preserve(
// CHECK-SAME:      %[[ARG0:.*]]: tensor<1x16x4xbf16>,
// CHECK-SAME:      %[[ARG1:.*]]: tensor<2x3xf16>
// CHECK-SAME:      -> tuple<tensor<1x16x4xbf16>, tensor<1x16x1xi64>, tensor<2x3xf16>> {
// CHECK-NOT:     tx8be.Reshape
// CHECK-DAG:     %[[IN:.*]] = "tx8be.Negate"(%[[ARG0]]){{.*}} : (tensor<1x16x4xbf16>) -> tensor<1x16x4xbf16>
// CHECK-DAG:     %[[A:.*]] = "tx8be.ArgMax"(%[[IN]]) {dim = 2 : i64, keep_dim = true{{.*}}} : (tensor<1x16x4xbf16>) -> tensor<1x16x1xi64>
// CHECK-DAG:     %[[KEEP:.*]] = "tx8be.Negate"(%[[ARG1]]){{.*}} : (tensor<2x3xf16>) -> tensor<2x3xf16>
// CHECK:         "tx8be.Tuple"(%[[IN]], %[[A]], %[[KEEP]]){{.*}} -> tuple<tensor<1x16x4xbf16>, tensor<1x16x1xi64>, tensor<2x3xf16>>
func.func @forward_and_preserve(%arg0: tensor<1x16x4xbf16>, %arg1: tensor<2x3xf16>) -> tuple<tensor<16x4xbf16>, tensor<16x1xi64>, tensor<2x3xf16>> {
  %in = "tx8be.Negate"(%arg0) {layout_str = "NTensor"} : (tensor<1x16x4xbf16>) -> tensor<1x16x4xbf16>
  %r = "tx8be.Reshape"(%in) {target_shape = [16, 4], layout_str = "Tensor"} : (tensor<1x16x4xbf16>) -> tensor<16x4xbf16>
  %a = "tx8be.ArgMax"(%r) {dim = 1 : i64, keep_dim = true, layout_str = "Tensor"} : (tensor<16x4xbf16>) -> tensor<16x1xi64>
  %keep = "tx8be.Negate"(%arg1) {layout_str = "Tensor"} : (tensor<2x3xf16>) -> tensor<2x3xf16>
  %t = "tx8be.Tuple"(%r, %a, %keep) {input_nums = 3 : i64, layout_str = "Tuple"} : (tensor<16x4xbf16>, tensor<16x1xi64>, tensor<2x3xf16>) -> tuple<tensor<16x4xbf16>, tensor<16x1xi64>, tensor<2x3xf16>>
  %o = "tx8be.Output"(%t) {layout_str = "Tuple"} : (tuple<tensor<16x4xbf16>, tensor<16x1xi64>, tensor<2x3xf16>>) -> tuple<tensor<16x4xbf16>, tensor<16x1xi64>, tensor<2x3xf16>>
  return %o : tuple<tensor<16x4xbf16>, tensor<16x1xi64>, tensor<2x3xf16>>
}

// -----

// AllGather between the reshape and the reduce (Gemm -> Reshape -> AllGather ->
// ArgMax). The reshape unsqueezes [4,8] -> [1,4,8]; the AllGather concats dim 1
// (x2 -> [1,8,8]) and the ArgMax reduces dim 2. Dropping the reshape rebuilds
// the AllGather on the Gemm result with its gather dim remapped 1 -> 0
// ([4,8] -> [8,8]) and the ArgMax with dim remapped 2 -> 1; the inserted unit
// dim drops out of the whole Tuple/Output/func result chain.

// CHECK-LABEL: func.func @argmax_allgather_unsqueeze(
// CHECK-SAME:      -> tuple<tensor<8xi64>> {
// CHECK-NOT:     tx8be.Reshape
// CHECK:         %[[G:.*]] = "tx8be.Gemm"
// CHECK:         %[[AG:.*]] = "tx8be.AllGather"(%[[G]]) {all_gather_dim = 0 : i32{{.*}}} : (tensor<4x8xf16>) -> tensor<8x8xf16>
// CHECK:         %[[A:.*]] = "tx8be.ArgMax"(%[[AG]]) {dim = 1 : i64, keep_dim = false{{.*}}} : (tensor<8x8xf16>) -> tensor<8xi64>
// CHECK:         %[[T:.*]] = "tx8be.Tuple"(%[[A]]){{.*}} -> tuple<tensor<8xi64>>
// CHECK:         return %{{.*}} : tuple<tensor<8xi64>>
func.func @argmax_allgather_unsqueeze(%argL: tensor<4x6xf16>, %argR: tensor<6x8xf16>) -> tuple<tensor<1x8xi64>> {
  %n0 = "tx8be.None"() : () -> none
  %n1 = "tx8be.None"() : () -> none
  %g = "tx8be.Gemm"(%argL, %argR, %n0, %n1) {layout_str = "Tensor", op_mode = #tx8be<GemmMode Normal>, sparse_en = false, transL = false, transR = false} : (tensor<4x6xf16>, tensor<6x8xf16>, none, none) -> tensor<4x8xf16>
  %r = "tx8be.Reshape"(%g) {target_shape = [1, 4, 8], layout_str = "NTensor"} : (tensor<4x8xf16>) -> tensor<1x4x8xf16>
  %ag = "tx8be.AllGather"(%r) {all_gather_dim = 1 : i32, comm_rank = #tx8be<rankscope_mode CHIP>, comm_region_id = dense<[[0, 1]]> : tensor<1x2xi64>, comm_region_num = 1 : i32, comm_region_x = 1 : i32, comm_region_y = 2 : i32, layout_str = "NTensor"} : (tensor<1x4x8xf16>) -> tensor<1x8x8xf16>
  %a = "tx8be.ArgMax"(%ag) {dim = 2 : i64, keep_dim = false, layout_str = "NTensor"} : (tensor<1x8x8xf16>) -> tensor<1x8xi64>
  %t = "tx8be.Tuple"(%a) {input_nums = 1 : i64, layout_str = "Tuple"} : (tensor<1x8xi64>) -> tuple<tensor<1x8xi64>>
  %o = "tx8be.Output"(%t) {layout_str = "Tuple"} : (tuple<tensor<1x8xi64>>) -> tuple<tensor<1x8xi64>>
  return %o : tuple<tensor<1x8xi64>>
}

// -----

// AllGather result exported as its own graph output too: it feeds both the
// ArgMax and the Tuple (Gemm -> Reshape -> AllGather -> {ArgMax, Output}). The
// reshape is dropped, the single AllGather is rebuilt on the Gemm result, and
// both the ArgMax result and the exported AllGather slot lose the inserted unit
// dim (tensor<1x8x8> -> tensor<8x8>, tensor<1x8> -> tensor<8>).

// CHECK-LABEL: func.func @argmax_allgather_output(
// CHECK-SAME:      -> tuple<tensor<8x8xf16>, tensor<8xi64>> {
// CHECK-NOT:     tx8be.Reshape
// CHECK:         %[[G:.*]] = "tx8be.Gemm"
// CHECK:         %[[AG:.*]] = "tx8be.AllGather"(%[[G]]) {all_gather_dim = 0 : i32{{.*}}} : (tensor<4x8xf16>) -> tensor<8x8xf16>
// CHECK:         %[[A:.*]] = "tx8be.ArgMax"(%[[AG]]) {dim = 1 : i64, keep_dim = false{{.*}}} : (tensor<8x8xf16>) -> tensor<8xi64>
// CHECK:         "tx8be.Tuple"(%[[AG]], %[[A]]){{.*}} -> tuple<tensor<8x8xf16>, tensor<8xi64>>
func.func @argmax_allgather_output(%argL: tensor<4x6xf16>, %argR: tensor<6x8xf16>) -> tuple<tensor<1x8x8xf16>, tensor<1x8xi64>> {
  %n0 = "tx8be.None"() : () -> none
  %n1 = "tx8be.None"() : () -> none
  %g = "tx8be.Gemm"(%argL, %argR, %n0, %n1) {layout_str = "Tensor", op_mode = #tx8be<GemmMode Normal>, sparse_en = false, transL = false, transR = false} : (tensor<4x6xf16>, tensor<6x8xf16>, none, none) -> tensor<4x8xf16>
  %r = "tx8be.Reshape"(%g) {target_shape = [1, 4, 8], layout_str = "NTensor"} : (tensor<4x8xf16>) -> tensor<1x4x8xf16>
  %ag = "tx8be.AllGather"(%r) {all_gather_dim = 1 : i32, comm_rank = #tx8be<rankscope_mode CHIP>, comm_region_id = dense<[[0, 1]]> : tensor<1x2xi64>, comm_region_num = 1 : i32, comm_region_x = 1 : i32, comm_region_y = 2 : i32, layout_str = "NTensor"} : (tensor<1x4x8xf16>) -> tensor<1x8x8xf16>
  %a = "tx8be.ArgMax"(%ag) {dim = 2 : i64, keep_dim = false, layout_str = "NTensor"} : (tensor<1x8x8xf16>) -> tensor<1x8xi64>
  %t = "tx8be.Tuple"(%ag, %a) {input_nums = 2 : i64, layout_str = "Tuple"} : (tensor<1x8x8xf16>, tensor<1x8xi64>) -> tuple<tensor<1x8x8xf16>, tensor<1x8xi64>>
  %o = "tx8be.Output"(%t) {layout_str = "Tuple"} : (tuple<tensor<1x8x8xf16>, tensor<1x8xi64>>) -> tuple<tensor<1x8x8xf16>, tensor<1x8xi64>>
  return %o : tuple<tensor<1x8x8xf16>, tensor<1x8xi64>>
}

// -----

// Guard: the AllGather concats the reshape-inserted unit dim (dim 0), which has
// no counterpart in the pre-reshape shape, so the reshape cannot be remapped
// onto %arg0 and the pass is a no-op — reshape, AllGather and ArgMax all stay.

// CHECK-LABEL: func.func @allgather_unit_dim_noop(
// CHECK-SAME:      -> tuple<tensor<2x4xi64>> {
// CHECK:         "tx8be.Reshape"
// CHECK:         "tx8be.AllGather"
// CHECK:         "tx8be.ArgMax"
func.func @allgather_unit_dim_noop(%arg0: tensor<4x8xf16>) -> tuple<tensor<2x4xi64>> {
  %r = "tx8be.Reshape"(%arg0) {target_shape = [1, 4, 8], layout_str = "NTensor"} : (tensor<4x8xf16>) -> tensor<1x4x8xf16>
  %ag = "tx8be.AllGather"(%r) {all_gather_dim = 0 : i32, comm_rank = #tx8be<rankscope_mode CHIP>, comm_region_id = dense<[[0, 1]]> : tensor<1x2xi64>, comm_region_num = 1 : i32, comm_region_x = 1 : i32, comm_region_y = 2 : i32, layout_str = "NTensor"} : (tensor<1x4x8xf16>) -> tensor<2x4x8xf16>
  %a = "tx8be.ArgMax"(%ag) {dim = 2 : i64, keep_dim = false, layout_str = "NTensor"} : (tensor<2x4x8xf16>) -> tensor<2x4xi64>
  %t = "tx8be.Tuple"(%a) {input_nums = 1 : i64, layout_str = "Tuple"} : (tensor<2x4xi64>) -> tuple<tensor<2x4xi64>>
  %o = "tx8be.Output"(%t) {layout_str = "Tuple"} : (tuple<tensor<2x4xi64>>) -> tuple<tensor<2x4xi64>>
  return %o : tuple<tensor<2x4xi64>>
}
