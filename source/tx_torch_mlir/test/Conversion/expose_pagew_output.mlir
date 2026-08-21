// RUN: torch-mlir-opt --expose-pagew-output -split-input-file %s | FileCheck %s

// A multi-output function whose output tuple only contains the first PageW
// result. The second PageW result must be appended to the tuple, the tuple /
// output ops rebuilt, and the function result type extended.

// CHECK-LABEL: func.func @expose_appends_missing(
// CHECK-SAME:      %{{.*}}: tensor<8x4xf32>,
// CHECK-SAME:      -> tuple<tensor<8x4xf32>, tensor<8x4xf32>> {
// CHECK:         %[[PW1:.*]] = "tx8be.PageW"
// CHECK:         %[[PW2:.*]] = "tx8be.PageW"
// CHECK:         %[[TUPLE:.*]] = "tx8be.Tuple"(%[[PW1]], %[[PW2]]){{.*}}input_nums = 2
// CHECK:         %[[OUT:.*]] = "tx8be.Output"(%[[TUPLE]])
// CHECK:         return %[[OUT]] : tuple<tensor<8x4xf32>, tensor<8x4xf32>>
func.func @expose_appends_missing(%arg0: tensor<8x4xf32>, %i: tensor<1x4xi64>, %u: tensor<1x4x4xf32>) -> tuple<tensor<8x4xf32>> {
  %none = "tx8be.None"() : () -> none
  %c = "tx8be.Input"(%arg0) {layout_str = "NTensor"} : (tensor<8x4xf32>) -> tensor<8x4xf32>
  %pw1 = "tx8be.PageW"(%c, %i, %u, %none) {block_size = 4 : i64, inserted_window_dims = [1], mode = 2 : i64} : (tensor<8x4xf32>, tensor<1x4xi64>, tensor<1x4x4xf32>, none) -> tensor<8x4xf32>
  %pw2 = "tx8be.PageW"(%c, %i, %u, %none) {block_size = 4 : i64, inserted_window_dims = [1], mode = 2 : i64} : (tensor<8x4xf32>, tensor<1x4xi64>, tensor<1x4x4xf32>, none) -> tensor<8x4xf32>
  %t = "tx8be.Tuple"(%pw1) {input_nums = 1 : i64, layout_str = "Tuple"} : (tensor<8x4xf32>) -> tuple<tensor<8x4xf32>>
  %o = "tx8be.Output"(%t) {layout_str = "Tuple"} : (tuple<tensor<8x4xf32>>) -> tuple<tensor<8x4xf32>>
  return %o : tuple<tensor<8x4xf32>>
}

// -----

// Every PageW result is already part of the output tuple: the pass must leave
// the tuple unchanged (no duplicate operands, same arity).

// CHECK-LABEL: func.func @expose_noop_all_present(
// CHECK-SAME:      -> tuple<tensor<8x4xf32>> {
// CHECK:         %[[PW1:.*]] = "tx8be.PageW"
// CHECK:         %[[TUPLE:.*]] = "tx8be.Tuple"(%[[PW1]]){{.*}}input_nums = 1
// CHECK:         %[[OUT:.*]] = "tx8be.Output"(%[[TUPLE]])
// CHECK:         return %[[OUT]] : tuple<tensor<8x4xf32>>
func.func @expose_noop_all_present(%arg0: tensor<8x4xf32>, %i: tensor<1x4xi64>, %u: tensor<1x4x4xf32>) -> tuple<tensor<8x4xf32>> {
  %none = "tx8be.None"() : () -> none
  %c = "tx8be.Input"(%arg0) {layout_str = "NTensor"} : (tensor<8x4xf32>) -> tensor<8x4xf32>
  %pw1 = "tx8be.PageW"(%c, %i, %u, %none) {block_size = 4 : i64, inserted_window_dims = [1], mode = 2 : i64} : (tensor<8x4xf32>, tensor<1x4xi64>, tensor<1x4x4xf32>, none) -> tensor<8x4xf32>
  %t = "tx8be.Tuple"(%pw1) {input_nums = 1 : i64, layout_str = "Tuple"} : (tensor<8x4xf32>) -> tuple<tensor<8x4xf32>>
  %o = "tx8be.Output"(%t) {layout_str = "Tuple"} : (tuple<tensor<8x4xf32>>) -> tuple<tensor<8x4xf32>>
  return %o : tuple<tensor<8x4xf32>>
}

// -----

// Single-output function (the graph output is wrapped directly by tx8be.Output
// without a tuple). Appending a PageW result forces creation of a tx8be.Tuple,
// preserving the original output value as the first element.

// CHECK-LABEL: func.func @expose_builds_tuple_for_single(
// CHECK-SAME:      -> tuple<tensor<8x4xf32>, tensor<8x4xf32>> {
// CHECK:         %[[NEG:.*]] = "tx8be.Negate"
// CHECK:         %[[PW:.*]] = "tx8be.PageW"
// CHECK:         %[[TUPLE:.*]] = "tx8be.Tuple"(%[[NEG]], %[[PW]]){{.*}}input_nums = 2
// CHECK:         %[[OUT:.*]] = "tx8be.Output"(%[[TUPLE]])
// CHECK:         return %[[OUT]] : tuple<tensor<8x4xf32>, tensor<8x4xf32>>
func.func @expose_builds_tuple_for_single(%arg0: tensor<8x4xf32>, %i: tensor<1x4xi64>, %u: tensor<1x4x4xf32>) -> tensor<8x4xf32> {
  %none = "tx8be.None"() : () -> none
  %c = "tx8be.Input"(%arg0) {layout_str = "NTensor"} : (tensor<8x4xf32>) -> tensor<8x4xf32>
  %n = "tx8be.Negate"(%c) {layout_str = "NTensor"} : (tensor<8x4xf32>) -> tensor<8x4xf32>
  %pw = "tx8be.PageW"(%c, %i, %u, %none) {block_size = 4 : i64, inserted_window_dims = [1], mode = 2 : i64} : (tensor<8x4xf32>, tensor<1x4xi64>, tensor<1x4x4xf32>, none) -> tensor<8x4xf32>
  %o = "tx8be.Output"(%n) {layout_str = "NTensor"} : (tensor<8x4xf32>) -> tensor<8x4xf32>
  return %o : tensor<8x4xf32>
}
