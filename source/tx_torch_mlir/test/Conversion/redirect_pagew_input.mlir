// RUN: torch-mlir-opt --redirect-pagew-input -split-input-file %s | FileCheck %s

// A chain of two PageW ops on the same cache: the second PageW's input is the
// first PageW's output. Both should be redirected to the graph input (the
// tx8be.Input op wrapping %arg0).

// CHECK-LABEL: func.func @chained_pagew(
// CHECK-SAME:      %[[ARG0:.*]]: tensor<840x64x512xbf16>,
// CHECK:         %[[NONE:.*]] = "tx8be.None"
// CHECK:         %[[IN:.*]] = "tx8be.Input"(%[[ARG0]])
// CHECK:         %[[PW1:.*]] = "tx8be.PageW"(%[[IN]],
// CHECK:         %[[PW2:.*]] = "tx8be.PageW"(%[[IN]],
// CHECK:         return %[[PW2]]
func.func @chained_pagew(%arg0: tensor<840x64x512xbf16>,
                         %arg1: tensor<1x4096xi64>,
                         %arg2: tensor<1x4096xi64>,
                         %u0: tensor<1x4096x512xbf16>,
                         %u1: tensor<1x4096x512xbf16>) -> tensor<840x64x512xbf16> {
  %none = "tx8be.None"() : () -> none
  %cache = "tx8be.Input"(%arg0) {layout_str = "NTensor"} : (tensor<840x64x512xbf16>) -> tensor<840x64x512xbf16>
  %pw1 = "tx8be.PageW"(%cache, %arg1, %u0, %none) {block_size = 64 : i64, inserted_window_dims = [1], mode = 2 : i64} : (tensor<840x64x512xbf16>, tensor<1x4096xi64>, tensor<1x4096x512xbf16>, none) -> tensor<840x64x512xbf16>
  %pw2 = "tx8be.PageW"(%pw1, %arg2, %u1, %none) {block_size = 64 : i64, inserted_window_dims = [1], mode = 2 : i64} : (tensor<840x64x512xbf16>, tensor<1x4096xi64>, tensor<1x4096x512xbf16>, none) -> tensor<840x64x512xbf16>
  return %pw2 : tensor<840x64x512xbf16>
}

// -----

// A chain of three PageW ops: every PageW's input should be recursively
// redirected back to the single graph input.

// CHECK-LABEL: func.func @deep_chain(
// CHECK-SAME:      %[[ARG0:.*]]: tensor<8x4xf32>,
// CHECK:         %[[IN:.*]] = "tx8be.Input"(%[[ARG0]])
// CHECK:         %[[PW1:.*]] = "tx8be.PageW"(%[[IN]],
// CHECK:         %[[PW2:.*]] = "tx8be.PageW"(%[[IN]],
// CHECK:         %[[PW3:.*]] = "tx8be.PageW"(%[[IN]],
// CHECK:         return %[[PW3]]
func.func @deep_chain(%arg0: tensor<8x4xf32>, %i: tensor<1x4xi64>, %u: tensor<1x4x4xf32>) -> tensor<8x4xf32> {
  %none = "tx8be.None"() : () -> none
  %c = "tx8be.Input"(%arg0) {layout_str = "NTensor"} : (tensor<8x4xf32>) -> tensor<8x4xf32>
  %pw1 = "tx8be.PageW"(%c,   %i, %u, %none) {block_size = 4 : i64, inserted_window_dims = [1], mode = 2 : i64} : (tensor<8x4xf32>, tensor<1x4xi64>, tensor<1x4x4xf32>, none) -> tensor<8x4xf32>
  %pw2 = "tx8be.PageW"(%pw1, %i, %u, %none) {block_size = 4 : i64, inserted_window_dims = [1], mode = 2 : i64} : (tensor<8x4xf32>, tensor<1x4xi64>, tensor<1x4x4xf32>, none) -> tensor<8x4xf32>
  %pw3 = "tx8be.PageW"(%pw2, %i, %u, %none) {block_size = 4 : i64, inserted_window_dims = [1], mode = 2 : i64} : (tensor<8x4xf32>, tensor<1x4xi64>, tensor<1x4x4xf32>, none) -> tensor<8x4xf32>
  return %pw3 : tensor<8x4xf32>
}

// -----

// Give-up case: the PageW input is produced by a non-PageW op (tx8be.Negate),
// so the search stops and the operand is left unchanged.

// CHECK-LABEL: func.func @give_up(
// CHECK:         %[[NEG:.*]] = "tx8be.Negate"
// CHECK:         %[[PW:.*]] = "tx8be.PageW"(%[[NEG]],
// CHECK:         return %[[PW]]
func.func @give_up(%arg0: tensor<8x4xf32>, %i: tensor<1x4xi64>, %u: tensor<1x4x4xf32>) -> tensor<8x4xf32> {
  %none = "tx8be.None"() : () -> none
  %c = "tx8be.Input"(%arg0) {layout_str = "NTensor"} : (tensor<8x4xf32>) -> tensor<8x4xf32>
  %n = "tx8be.Negate"(%c) {layout_str = "NTensor"} : (tensor<8x4xf32>) -> tensor<8x4xf32>
  %pw = "tx8be.PageW"(%n, %i, %u, %none) {block_size = 4 : i64, inserted_window_dims = [1], mode = 2 : i64} : (tensor<8x4xf32>, tensor<1x4xi64>, tensor<1x4x4xf32>, none) -> tensor<8x4xf32>
  return %pw : tensor<8x4xf32>
}

// -----

// Already a graph input: PageW reads directly from the tx8be.Input op, so the
// pass leaves it unchanged.

// CHECK-LABEL: func.func @already_graph_input(
// CHECK-SAME:      %[[ARG0:.*]]: tensor<8x4xf32>,
// CHECK:         %[[IN:.*]] = "tx8be.Input"(%[[ARG0]])
// CHECK:         %[[PW:.*]] = "tx8be.PageW"(%[[IN]],
// CHECK:         return %[[PW]]
func.func @already_graph_input(%arg0: tensor<8x4xf32>, %i: tensor<1x4xi64>, %u: tensor<1x4x4xf32>) -> tensor<8x4xf32> {
  %none = "tx8be.None"() : () -> none
  %c = "tx8be.Input"(%arg0) {layout_str = "NTensor"} : (tensor<8x4xf32>) -> tensor<8x4xf32>
  %pw = "tx8be.PageW"(%c, %i, %u, %none) {block_size = 4 : i64, inserted_window_dims = [1], mode = 2 : i64} : (tensor<8x4xf32>, tensor<1x4xi64>, tensor<1x4x4xf32>, none) -> tensor<8x4xf32>
  return %pw : tensor<8x4xf32>
}

// -----

// A PageW feeds the $kv_initial_sparse_cache operand (index 10) of a
// FusedKvCompress, whose result then feeds another PageW. FusedKvCompress is a
// "transparent" handled op, so the downstream PageW's input should be redirected
// all the way back through FusedKvCompress and the upstream PageW to the
// original tx8be.Input.

// CHECK-LABEL: func.func @pagew_compress_pagew(
// CHECK-SAME:      %[[ARG0:.*]]: tensor<8x4x16xbf16>,
// CHECK:         %[[IN:.*]] = "tx8be.Input"(%[[ARG0]])
// CHECK:         %[[PW1:.*]] = "tx8be.PageW"(%[[IN]],
// CHECK:         %[[FKC:.*]] = "tx8be.FusedKvCompress"
// CHECK:         %[[PW2:.*]] = "tx8be.PageW"(%[[IN]],
// CHECK:         return %[[PW2]]
func.func @pagew_compress_pagew(%arg0: tensor<8x4x16xbf16>,
                                %i1: tensor<1x4xi64>,
                                %u1: tensor<1x4x16xbf16>,
                                %i2: tensor<1x4xi64>,
                                %u2: tensor<1x4x16xbf16>,
                                %sbt: tensor<1x4xi32>,
                                %ape: tensor<4x16xf32>,
                                %qlens: tensor<1x1xi32>,
                                %pos: tensor<4x1xi64>,
                                %rmsw: tensor<16xf32>,
                                %kvs: tensor<8x1x4xf32>,
                                %slo: tensor<1x4xi64>,
                                %cos: tensor<32x4xf32>,
                                %sin: tensor<32x4xf32>) -> tensor<8x4x16xbf16> {
  %none = "tx8be.None"() : () -> none
  %cache = "tx8be.Input"(%arg0) {layout_str = "NTensor"} : (tensor<8x4x16xbf16>) -> tensor<8x4x16xbf16>
  %pw1 = "tx8be.PageW"(%cache, %i1, %u1, %none) {block_size = 4 : i64, inserted_window_dims = [1], mode = 2 : i64} : (tensor<8x4x16xbf16>, tensor<1x4xi64>, tensor<1x4x16xbf16>, none) -> tensor<8x4x16xbf16>
  %fkc = "tx8be.FusedKvCompress"(%sbt, %ape, %qlens, %pos, %rmsw, %kvs, %none, %slo, %cos, %sin, %pw1) {compress_ratio = 4 : i64, overlap = 1 : i64, rms_norm_epsilon = 9.99999997E-7 : f32, rope_head_dim = 4 : i64} : (tensor<1x4xi32>, tensor<4x16xf32>, tensor<1x1xi32>, tensor<4x1xi64>, tensor<16xf32>, tensor<8x1x4xf32>, none, tensor<1x4xi64>, tensor<32x4xf32>, tensor<32x4xf32>, tensor<8x4x16xbf16>) -> tensor<8x4x16xbf16>
  %pw2 = "tx8be.PageW"(%fkc, %i2, %u2, %none) {block_size = 4 : i64, inserted_window_dims = [1], mode = 2 : i64} : (tensor<8x4x16xbf16>, tensor<1x4xi64>, tensor<1x4x16xbf16>, none) -> tensor<8x4x16xbf16>
  return %pw2 : tensor<8x4x16xbf16>
}
