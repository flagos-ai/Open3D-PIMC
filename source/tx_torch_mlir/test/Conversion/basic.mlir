// RUN: torch-mlir-opt -pass-pipeline='builtin.module(torch-to-tx8be-backend-pipeline)' -split-input-file -verify-diagnostics %s | FileCheck %s


// CHECK-LABEL:  func.func @torch.vtensor.literal$basic(
// CHECK-SAME:                                          )  -> tensor<1x16x32xf32> {
// CHECK:          %[[VAL_0:.*]] = "tx8be.Constant"() {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>, values = dense_resource<torch_tensor_1_16_32_torch.float32> : tensor<1x16x32xf32>} : () -> tensor<1x16x32xf32>
// CHECK:          %[[VAL_1:.*]] = "tx8be.Output"(%[[VAL_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x16x32xf32>) -> tensor<1x16x32xf32>
// CHECK:          return %[[VAL_1]] : tensor<1x16x32xf32>
// CHECK:        }
func.func @torch.vtensor.literal$basic() -> !torch.vtensor<[1,16,32],f32> {
  %0 = torch.vtensor.literal(dense_resource<torch_tensor_1_16_32_torch.float32> : tensor<1x16x32xf32>) : !torch.vtensor<[1, 16, 32],f32>
  return %0 : !torch.vtensor<[1,16,32],f32>
}

// CHECK-LABEL:  func.func @torch.vtensor.tuple$basic(
// CHECK-SAME:                                        ) -> tuple<tensor<1x16x32xf32>, tensor<16x32xf16>> {
// CHECK:          %[[VAL_0:.*]] = "tx8be.Constant"() {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>, values = dense_resource<torch_tensor_1_16_32_torch.float32> : tensor<1x16x32xf32>} : () -> tensor<1x16x32xf32>
// CHECK:          %[[VAL_1:.*]] = "tx8be.Constant"() {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>, values = dense_resource<torch_tensor_8_32_F16> : tensor<16x32xf16>} : () -> tensor<16x32xf16>
// CHECK:          %[[VAL_2:.*]] = "tx8be.Tuple"(%[[VAL_0]], %[[VAL_1]]) {input_nums = 2 : i64, layout_str = "Tuple"} : (tensor<1x16x32xf32>, tensor<16x32xf16>) -> tuple<tensor<1x16x32xf32>, tensor<16x32xf16>>
// CHECK:          %[[VAL_3:.*]] = "tx8be.Output"(%[[VAL_2]]) {layout_str = "Tuple", mem_scope = #tx8be<memscope_mode DDR>} : (tuple<tensor<1x16x32xf32>, tensor<16x32xf16>>) -> tuple<tensor<1x16x32xf32>, tensor<16x32xf16>>
// CHECK:          return %[[VAL_3]] : tuple<tensor<1x16x32xf32>, tensor<16x32xf16>>
// CHECK:        }
func.func @torch.vtensor.tuple$basic() -> (!torch.vtensor<[1,16,32],f32>, !torch.vtensor<[16,32],f16>) {
  %0 = torch.vtensor.literal(dense_resource<torch_tensor_1_16_32_torch.float32> : tensor<1x16x32xf32>) : !torch.vtensor<[1, 16, 32],f32>
  %1 = torch.vtensor.literal(dense_resource<torch_tensor_8_32_F16> : tensor<16x32xf16>) : !torch.vtensor<[16,32],f16>
  return %0, %1 : !torch.vtensor<[1,16,32],f32>, !torch.vtensor<[16,32],f16>
}

// CHECK-LABEL:  func.func @torch.aten.linear$basic(
// CHECK-SAME:                                      %[[ARG_0:.*]]: tensor<1x3x4xf32>) -> tensor<1x3x2xf32> {
// CHECK:          %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x3x4xf32>) -> tensor<1x3x4xf32>
// CHECK:          %[[VAL_1:.*]] = "tx8be.Constant"() {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>, values = dense_resource<torch_tensor_2_4_torch.float32> : tensor<2x4xf32>} : () -> tensor<2x4xf32>
// CHECK:          %[[VAL_2:.*]] = "tx8be.None"() : () -> none
// CHECK:          %[[VAL_3:.*]] = "tx8be.None"() : () -> none
// CHECK:          %[[VAL_4:.*]] = "tx8be.Gemm"(%[[VAL_0]], %[[VAL_1]], %[[VAL_3]], %[[VAL_2]]) {layout_str = "NTensor", op_mode = #tx8be<GemmMode Normal>, scale_group_size = 0 : i64, sparse_en = false, transL = false, transR = true} : (tensor<1x3x4xf32>, tensor<2x4xf32>, none, none) -> tensor<1x3x2xf32>
// CHECK:          %[[VAL_5:.*]] = "tx8be.Output"(%[[VAL_4]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x3x2xf32>) -> tensor<1x3x2xf32>
// CHECK:          return %[[VAL_5]] : tensor<1x3x2xf32>
// CHECK:        }
func.func @torch.aten.linear$basic(%arg0: !torch.vtensor<[1,3,4],f32> ) -> !torch.vtensor<[1,3,2],f32> {
  %0 = torch.vtensor.literal(dense_resource<torch_tensor_2_4_torch.float32> : tensor<2x4xf32>) : !torch.vtensor<[2, 4],f32>
  %none = torch.constant.none
  %1 = torch.aten.linear %arg0, %0, %none : !torch.vtensor<[1,3,4],f32>, !torch.vtensor<[2,4],f32>, !torch.none -> !torch.vtensor<[1,3,2],f32>
  return %1 : !torch.vtensor<[1,3,2],f32>
}


// CHECK-LABEL:   func.func @torch.rpu.rms_norm$basic(
// CHECK-SAME:                                        %[[ARG_0:.*]]: tensor<8x40x128xf16>) -> tensor<8x40x128xf16> {
// CHECK:           %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<8x40x128xf16>) -> tensor<8x40x128xf16>
// CHECK:           %[[VAL_1:.*]] = "tx8be.Constant"() {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>, values = dense_resource<torch_tensor_128_torch.float16> : tensor<128xf16>} : () -> tensor<128xf16>
// CHECK:           %[[VAL_2:.*]] = "tx8be.Constant"() {layout_str = "Unknown", mem_scope = #tx8be<memscope_mode DDR>, values = dense<9.99999997E-7> : tensor<1xf32>} : () -> tensor<1xf32>
// CHECK:           %[[VAL_3:.*]] = "tx8be.RMSNorm"(%[[VAL_0]], %[[VAL_1]], %[[VAL_2]]) {layout_str = "NTensor"} : (tensor<8x40x128xf16>, tensor<128xf16>, tensor<1xf32>) -> tensor<8x40x128xf16>
// CHECK:           %[[VAL_4:.*]] = "tx8be.Output"(%[[VAL_3]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<8x40x128xf16>) -> tensor<8x40x128xf16>
// CHECK:           return %[[VAL_4:.*]] : tensor<8x40x128xf16>
// CHECK:         }
func.func @torch.rpu.rms_norm$basic(%arg0: !torch.vtensor<[8,40,128],f16>) -> !torch.vtensor<[8,40,128],f16> {
  %0 = torch.vtensor.literal(dense_resource<torch_tensor_128_torch.float16> : tensor<128xf16>) : !torch.vtensor<[128],f16>
  %float9.999990e-07 = torch.constant.float 9.9999999999999995E-7
  %weight_bias = torch.constant.float 0.0
  %1 = torch.rpu.rms_norm_op %arg0, %0, %float9.999990e-07, %weight_bias: !torch.vtensor<[8,40,128],f16>, !torch.vtensor<[128],f16>, !torch.float, !torch.float -> !torch.vtensor<[8,40,128],f16>
  return %1 : !torch.vtensor<[8,40,128],f16>
}


// CHECK-LABEL:   func.func @torch.rpu.rms_norm$no_weight(
// CHECK-SAME:                                             %[[ARG_0:.*]]: tensor<8x40x128xf16>) -> tensor<8x40x128xf16> {
// CHECK:           %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<8x40x128xf16>) -> tensor<8x40x128xf16>
// CHECK:           %[[VAL_1:.*]] = "tx8be.None"() : () -> none
// CHECK:           %[[VAL_2:.*]] = "tx8be.Constant"() {layout_str = "Unknown", mem_scope = #tx8be<memscope_mode DDR>, values = dense<9.99999997E-7> : tensor<1xf32>} : () -> tensor<1xf32>
// CHECK:           %[[VAL_3:.*]] = "tx8be.RMSNorm"(%[[VAL_0]], %[[VAL_1]], %[[VAL_2]]) {layout_str = "NTensor"} : (tensor<8x40x128xf16>, none, tensor<1xf32>) -> tensor<8x40x128xf16>
// CHECK:           %[[VAL_4:.*]] = "tx8be.Output"(%[[VAL_3]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<8x40x128xf16>) -> tensor<8x40x128xf16>
// CHECK:           return %[[VAL_4:.*]] : tensor<8x40x128xf16>
// CHECK:         }
func.func @torch.rpu.rms_norm$no_weight(%arg0: !torch.vtensor<[8,40,128],f16>) -> !torch.vtensor<[8,40,128],f16> {
  %float9.999990e-07 = torch.constant.float 9.9999999999999995E-7
  %none = torch.constant.none
  %weight_bias = torch.constant.float 0.0
  %1 = torch.rpu.rms_norm_op %arg0, %none, %float9.999990e-07, %weight_bias: !torch.vtensor<[8,40,128],f16>, !torch.none, !torch.float, !torch.float -> !torch.vtensor<[8,40,128],f16>
  return %1 : !torch.vtensor<[8,40,128],f16>
}

// CHECK-LABEL:   func.func @torch.aten.embedding$basic(
// CHECK-SAME:                                        %[[ARG_0:.*]]: tensor<1x5xi64>) -> tensor<1x5x32xf16> {
// CHECK:           %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x5xi64>) -> tensor<1x5xi64>
// CHECK:           %[[VAL_1:.*]] = "tx8be.Constant"() {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>, values = dense_resource<torch_tensor_10_32_torch.float16> : tensor<10x32xf16>} : () -> tensor<10x32xf16>
// CHECK:           %[[VAL_2:.*]] = "tx8be.Constant"() {layout_str = "Unknown", mem_scope = #tx8be<memscope_mode DDR>, values = dense<false> : tensor<1xi1>} : () -> tensor<1xi1>
// CHECK:           %[[VAL_3:.*]] = "tx8be.Constant"() {layout_str = "Unknown", mem_scope = #tx8be<memscope_mode DDR>, values = dense<true> : tensor<1xi1>} : () -> tensor<1xi1>
// CHECK:           %[[VAL_4:.*]] = "tx8be.Constant"() {layout_str = "Unknown", mem_scope = #tx8be<memscope_mode DDR>, values = dense<-1> : tensor<1xi64>} : () -> tensor<1xi64>
// CHECK:           %[[VAL_5:.*]] = "tx8be.Embedding"(%[[VAL_1]], %[[VAL_4]], %[[VAL_2]], %[[VAL_3]], %[[VAL_0]]) {layout_str = "NTensor"} : (tensor<10x32xf16>, tensor<1xi64>, tensor<1xi1>, tensor<1xi1>, tensor<1x5xi64>) -> tensor<1x5x32xf16>
// CHECK:           %[[VAL_6:.*]] = "tx8be.Output"(%[[VAL_5]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x5x32xf16>) -> tensor<1x5x32xf16>
// CHECK:           return %[[VAL_6:.*]]  : tensor<1x5x32xf16>
// CHECK:         }
func.func @torch.aten.embedding$basic(%arg0: !torch.vtensor<[1,5],si64>) -> !torch.vtensor<[1,5,32],f16> {
  %0 = torch.vtensor.literal(dense_resource<torch_tensor_10_32_torch.float16> : tensor<10x32xf16>) : !torch.vtensor<[10,32],f16>
  %int-1 = torch.constant.int -1
  %false = torch.constant.bool false
  %true = torch.constant.bool true
  %1 = torch.aten.embedding %0, %arg0, %int-1, %false, %true : !torch.vtensor<[10,32],f16>, !torch.vtensor<[1,5],si64>, !torch.int, !torch.bool, !torch.bool -> !torch.vtensor<[1,5,32],f16>
  return %1 : !torch.vtensor<[1,5,32],f16>
}

// CHECK-LABEL:   func.func @torch.aten.embedding2$basic(
// CHECK-SAME:                                        %[[ARG_0:.*]]: tensor<1x5xi64>) -> tensor<1x5x32xf16> {
// CHECK:           %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x5xi64>) -> tensor<1x5xi64>
// CHECK:           %[[VAL_1:.*]] = "tx8be.Constant"() {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>, values = dense_resource<torch_tensor_10_32_torch.float16> : tensor<10x32xf16>} : () -> tensor<10x32xf16>
// CHECK:           %[[VAL_2:.*]] = "tx8be.Constant"() {layout_str = "Unknown", mem_scope = #tx8be<memscope_mode DDR>, values = dense<false> : tensor<1xi1>} : () -> tensor<1xi1>
// CHECK:           %[[VAL_3:.*]] = "tx8be.Constant"() {layout_str = "Unknown", mem_scope = #tx8be<memscope_mode DDR>, values = dense<-1> : tensor<1xi64>} : () -> tensor<1xi64>
// CHECK:           %[[VAL_4:.*]] = "tx8be.Embedding"(%[[VAL_1]], %[[VAL_3]], %[[VAL_2]], %[[VAL_2]], %[[VAL_0]]) {layout_str = "NTensor"} : (tensor<10x32xf16>, tensor<1xi64>, tensor<1xi1>, tensor<1xi1>, tensor<1x5xi64>) -> tensor<1x5x32xf16>
// CHECK:           %[[VAL_5:.*]] = "tx8be.Output"(%[[VAL_4]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x5x32xf16>) -> tensor<1x5x32xf16>
// CHECK:           return %[[VAL_5:.*]]  : tensor<1x5x32xf16>
// CHECK:         }
func.func @torch.aten.embedding2$basic(%arg0: !torch.vtensor<[1,5],si64>) -> !torch.vtensor<[1,5,32],f16> {
  %0 = torch.vtensor.literal(dense_resource<torch_tensor_10_32_torch.float16> : tensor<10x32xf16>) : !torch.vtensor<[10,32],f16>
  %int-1 = torch.constant.int -1
  %false = torch.constant.bool false
  %1 = torch.aten.embedding %0, %arg0, %int-1, %false, %false : !torch.vtensor<[10,32],f16>, !torch.vtensor<[1,5],si64>, !torch.int, !torch.bool, !torch.bool -> !torch.vtensor<[1,5,32],f16>
  return %1 : !torch.vtensor<[1,5,32],f16>
}

// CHECK-LABEL:   func.func @torch.rpu.transpose_head$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<409x4096xf16>) -> tensor<1x32x409x128xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<409x4096xf16>) -> tensor<409x4096xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Reshape"(%[[VAL_0]]) {layout_str = "NTensor", target_shape = [1, 409, 32, 128]} : (tensor<409x4096xf16>) -> tensor<1x409x32x128xf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.transpose"(%[[VAL_1]]) {layout_str = "NTensor", permutation = dense<[0, 2, 1, 3]> : tensor<4xi64>} : (tensor<1x409x32x128xf16>) -> tensor<1x32x409x128xf16>
// CHECK:         %[[VAL_3:.*]] = "tx8be.Output"(%[[VAL_2]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x32x409x128xf16>) -> tensor<1x32x409x128xf16>
// CHECK:         return  %[[VAL_3:.*]] : tensor<1x32x409x128xf16>
// CHECK:}

func.func @torch.rpu.transpose_head$basic(%arg0: !torch.vtensor<[409,4096],f16>) -> !torch.vtensor<[1,32,409,128],f16> {
  %int128 = torch.constant.int 128
  %0 = torch.rpu.transpose_head_op %arg0, %int128 : !torch.vtensor<[409,4096],f16>, !torch.int -> !torch.vtensor<[1,32,409,128],f16>
  return %0 : !torch.vtensor<[1,32,409,128],f16>
}

// CHECK-LABEL:   func.func @torch.aten.transpose.int$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<409x4096xf16>) -> tensor<4096x409xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<409x4096xf16>) -> tensor<409x4096xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.transpose"(%[[VAL_0]]) {layout_str = "Tensor", permutation = dense<[1, 0]> : tensor<2xi64>} : (tensor<409x4096xf16>) -> tensor<4096x409xf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Output"(%[[VAL_1]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<4096x409xf16>) -> tensor<4096x409xf16>
// CHECK:         return %[[VAL_2:.*]] : tensor<4096x409xf16>
// CHECK:  }

func.func @torch.aten.transpose.int$basic(%arg0: !torch.vtensor<[409,4096],f16>) -> !torch.vtensor<[4096,409],f16> {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %0 = torch.aten.transpose.int %arg0, %int0, %int1 : !torch.vtensor<[409,4096],f16>, !torch.int, !torch.int -> !torch.vtensor<[4096,409],f16>
  return %0 : !torch.vtensor<[4096,409],f16>
}

// CHECK-LABEL: func.func @torch.aten.permute$basic(
// CHECK-SAME:  %[[ARG_0:.*]]: tensor<409x4096xf16>) -> tensor<4096x409xf16> {
// CHECK:       %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<409x4096xf16>) -> tensor<409x4096xf16>
// CHECK:       %[[VAL_1:.*]] = "tx8be.transpose"(%[[VAL_0]]) {layout_str = "Unknown", permutation = dense<[1, 0]> : tensor<2xi64>} : (tensor<409x4096xf16>) -> tensor<4096x409xf16>
// CHECK:       %[[VAL_2:.*]] = "tx8be.Output"(%[[VAL_1]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<4096x409xf16>) -> tensor<4096x409xf16>
// CHECK:       return %[[VAL_2:.*]] : tensor<4096x409xf16>
// CHECK:  }

func.func @torch.aten.permute$basic(%arg0: !torch.vtensor<[409,4096],f16>) -> !torch.vtensor<[4096,409],f16> {
  %int-1 = torch.constant.int -1
  %int0 = torch.constant.int 0
  %0 = torch.prim.ListConstruct %int-1, %int0 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.aten.permute %arg0, %0 : !torch.vtensor<[409,4096],f16>, !torch.list<int> -> !torch.vtensor<[4096,409],f16>
  return %1 : !torch.vtensor<[4096,409],f16>
}

// CHECK-LABEL:   func.func @torch.aten.softmax$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<128x1024xf16>) -> tensor<128x1024xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<128x1024xf16>) -> tensor<128x1024xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Softmax"(%[[VAL_0]]) {axis = 1 : i64, layout_str = "Tensor", use_fp32 = false} : (tensor<128x1024xf16>) -> tensor<128x1024xf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Output"(%[[VAL_1]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<128x1024xf16>) -> tensor<128x1024xf16>
// CHECK:         return %[[VAL_2:.*]] : tensor<128x1024xf16>
// CHECK:         }

func.func @torch.aten.softmax$basic(%arg0: !torch.vtensor<[128,1024],f16>) -> !torch.vtensor<[128,1024],f16> {
  %int1 = torch.constant.int 1
  %none = torch.constant.none
  %0 = torch.aten.softmax.int %arg0, %int1, %none : !torch.vtensor<[128,1024],f16>, !torch.int, !torch.none -> !torch.vtensor<[128,1024],f16>
  return %0 : !torch.vtensor<[128,1024],f16>
}

// CHECK-LABEL:   func.func @torch.rpu.softmax_f32_op$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<128x1024xf16>) -> tensor<128x1024xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<128x1024xf16>) -> tensor<128x1024xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Softmax"(%[[VAL_0]]) {axis = 1 : i64, layout_str = "Tensor", use_fp32 = true} : (tensor<128x1024xf16>) -> tensor<128x1024xf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Output"(%[[VAL_1]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<128x1024xf16>) -> tensor<128x1024xf16>
// CHECK:         return %[[VAL_2:.*]] : tensor<128x1024xf16>
// CHECK:         }

func.func @torch.rpu.softmax_f32_op$basic(%arg0: !torch.vtensor<[128,1024],f16>) -> !torch.vtensor<[128,1024],f16> {
  %int1 = torch.constant.int 1
  %0 = torch.rpu.softmax_f32_op %arg0, %int1 : !torch.vtensor<[128,1024],f16>, !torch.int -> !torch.vtensor<[128,1024],f16>
  return %0 : !torch.vtensor<[128,1024],f16>
}

// CHECK-LABEL:   func.func @torch.aten.silu$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<1x2x16xf16>) -> tensor<1x2x16xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x2x16xf16>) -> tensor<1x2x16xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.SiLU"(%[[VAL_0]]) {layout_str = "NTensor"} : (tensor<1x2x16xf16>) -> tensor<1x2x16xf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Output"(%[[VAL_1]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x2x16xf16>) -> tensor<1x2x16xf16>
// CHECK:         return %[[VAL_2:.*]] : tensor<1x2x16xf16>
// CHECK:  }

func.func @torch.aten.silu$basic(%arg0: !torch.vtensor<[1,2,16],f16>) -> !torch.vtensor<[1,2,16],f16> {
  %0 = torch.aten.silu %arg0 : !torch.vtensor<[1,2,16],f16> -> !torch.vtensor<[1,2,16],f16>
  return %0 : !torch.vtensor<[1,2,16],f16>
}

// CHECK-LABEL:   func.func @torch.rpu.apply_rotary_pos_op$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<2x8x40x128xf16>, %[[ARG_1:.*]]:  tensor<40x128xf16>, %[[ARG_2:.*]]: tensor<40x128xf16>) -> tensor<2x8x40x128xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x8x40x128xf16>) -> tensor<2x8x40x128xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Input"(%[[ARG_1]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<40x128xf16>) -> tensor<40x128xf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Input"(%[[ARG_2]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<40x128xf16>) -> tensor<40x128xf16>
// CHECK:         %[[VAL_3:.*]] = "tx8be.RoPE"(%[[VAL_0]], %[[VAL_1]], %[[VAL_2]]) {has_gather = 1 : i64, head_dim_offset = 0 : i64, layout_str = "NTensor", rope_head_dim = -1 : i64, rope_mode = #tx8be<RoPE_Mode Vector>} : (tensor<2x8x40x128xf16>, tensor<40x128xf16>, tensor<40x128xf16>) -> tensor<2x8x40x128xf16>
// CHECK:         %[[VAL_4:.*]] = "tx8be.Output"(%[[VAL_3]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x8x40x128xf16>) -> tensor<2x8x40x128xf16>
// CHECK:         return %[[VAL_4:.*]] : tensor<2x8x40x128xf16>
// CHECK:  }

func.func @torch.rpu.apply_rotary_pos_op$basic(%arg0: !torch.vtensor<[2,8,40,128],f16>, %arg1: !torch.vtensor<[40,128],f16>, %arg2: !torch.vtensor<[40,128],f16>) -> !torch.vtensor<[2,8,40,128],f16> {
  %0 = torch.rpu.apply_rotary_pos_op %arg0, %arg1, %arg2 : !torch.vtensor<[2,8,40,128],f16>, !torch.vtensor<[40,128],f16>, !torch.vtensor<[40,128],f16> -> !torch.vtensor<[2,8,40,128],f16>
  return %0 : !torch.vtensor<[2,8,40,128],f16>
}

// CHECK-LABEL:   func.func @torch.rpu.apply_rotary_pos_op2$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<1x16x12x64xf16>, %[[ARG_1:.*]]: tensor<1x1x12x64xf16>, %[[ARG_2:.*]]: tensor<1x1x12x64xf16>) -> tensor<1x16x12x64xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x16x12x64xf16>) -> tensor<1x16x12x64xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Input"(%[[ARG_1]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x1x12x64xf16>) -> tensor<1x1x12x64xf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Input"(%[[ARG_2]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x1x12x64xf16>) -> tensor<1x1x12x64xf16>
// CHECK:         %[[VAL_3:.*]] = "tx8be.MRope"(%[[VAL_0]], %[[VAL_1]], %[[VAL_2]]) {layout_str = "NTensor"} : (tensor<1x16x12x64xf16>, tensor<1x1x12x64xf16>, tensor<1x1x12x64xf16>) -> tensor<1x16x12x64xf16>
// CHECK:         %[[VAL_4:.*]] = "tx8be.Output"(%[[VAL_3]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x16x12x64xf16>) -> tensor<1x16x12x64xf16>
// CHECK:         return %[[VAL_4:.*]] : tensor<1x16x12x64xf16>
// CHECK:  }

func.func @torch.rpu.apply_rotary_pos_op2$basic(%arg0: !torch.vtensor<[1,16,12,64],f16>, %arg1: !torch.vtensor<[1,1,12,64],f16>, %arg2: !torch.vtensor<[1,1,12,64],f16>) -> !torch.vtensor<[1,16,12,64],f16> {
  %0 = torch.rpu.apply_rotary_pos_op %arg0, %arg1, %arg2 : !torch.vtensor<[1,16,12,64],f16>, !torch.vtensor<[1,1,12,64],f16>, !torch.vtensor<[1,1,12,64],f16> -> !torch.vtensor<[1,16,12,64],f16>
  return %0 : !torch.vtensor<[1,16,12,64],f16>
}


// CHECK-LABEL:   func.func @torch.rpu.set_paged_kv$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<16x8x256x128xbf16>, %[[ARG_1:.*]]: tensor<1x8x4096x128xbf16>, %[[ARG_2:.*]]: tensor<1x4096xi64>) -> tensor<16x8x256x128xbf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<16x8x256x128xbf16>) -> tensor<16x8x256x128xbf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Input"(%[[ARG_1]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x8x4096x128xbf16>) -> tensor<1x8x4096x128xbf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Input"(%[[ARG_2]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x4096xi64>) -> tensor<1x4096xi64>
// CHECK:         %[[VAL_3:.*]] = "tx8be.None"() : () -> none
// CHECK:         %[[VAL_4:.*]] = "tx8be.PageW"(%[[VAL_0]], %[[VAL_2]], %[[VAL_1]], %[[VAL_3]]) {block_size = 256 : i64, inserted_window_dims = [2], is_kv_cache_cx = false, layout_str = "Unknown", mode = 2 : i64} : (tensor<16x8x256x128xbf16>, tensor<1x4096xi64>, tensor<1x8x4096x128xbf16>, none) -> tensor<16x8x256x128xbf16>
// CHECK:         %[[VAL_5:.*]] = "tx8be.Output"(%[[VAL_4]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<16x8x256x128xbf16>) -> tensor<16x8x256x128xbf16>
// CHECK:         return %[[VAL_5:.*]] : tensor<16x8x256x128xbf16>
// CHECK:  }
func.func @torch.rpu.set_paged_kv$basic(%arg0: !torch.vtensor<[16,8,256,128],bf16>, %arg1:!torch.vtensor<[1,8,4096,128],bf16>, %arg2:!torch.vtensor<[1,4096],si64>, %arg3:!torch.vtensor<[1,1],si64>) -> !torch.vtensor<[16,8,256,128],bf16> {
  %0 = torch.rpu.set_paged_kv_op %arg0, %arg1, %arg2, %arg3 : !torch.vtensor<[16,8,256,128],bf16>, !torch.vtensor<[1,8,4096,128], bf16>, !torch.vtensor<[1,4096],si64>, !torch.vtensor<[1,1],si64> -> !torch.vtensor<[16,8,256,128],bf16>
  return %0 : !torch.vtensor<[16,8,256,128],bf16>
}

// CHECK-LABEL:   func.func @torch.rpu.paged_attention$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<1x32x4096x128xbf16>, %[[ARG_1:.*]]: tensor<16x8x256x128xbf16>, %[[ARG_2:.*]]: tensor<16x8x256x128xbf16>, %[[ARG_3:.*]]: tensor<1x16xi64>, %[[ARG_4:.*]]: tensor<1x1xi64>, %[[ARG_5:.*]]: tensor<1x1xi64>) -> tensor<1x4096x4096xbf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x32x4096x128xbf16>) -> tensor<1x32x4096x128xbf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Input"(%[[ARG_1]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<16x8x256x128xbf16>) -> tensor<16x8x256x128xbf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Input"(%[[ARG_2]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<16x8x256x128xbf16>) -> tensor<16x8x256x128xbf16>
// CHECK:         %[[VAL_3:.*]] = "tx8be.Input"(%[[ARG_3]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x16xi64>) -> tensor<1x16xi64>
// CHECK:         %[[VAL_4:.*]] = "tx8be.Input"(%[[ARG_4]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x1xi64>) -> tensor<1x1xi64>
// CHECK:         %[[VAL_5:.*]] = "tx8be.Input"(%[[ARG_5]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x1xi64>) -> tensor<1x1xi64>
// CHECK:         %[[VAL_6:.*]] = "tx8be.None"() : () -> none
// CHECK:         %[[VAL_7:.*]] = "tx8be.None"() : () -> none
// CHECK:         %[[VAL_8:.*]] = "tx8be.PageR"(%[[VAL_1]], %[[VAL_6]], %[[VAL_7]], %[[VAL_4]], %[[VAL_3]]) {block_size = 256 : i64, is_kv_cache_cx = false, last_window_len = 0 : i64, layout_str = "Unknown", mode = 2 : i64} : (tensor<16x8x256x128xbf16>, none, none, tensor<1x1xi64>, tensor<1x16xi64>) -> tensor<1x8x4096x128xbf16>
// CHECK:         %[[VAL_9:.*]] = "tx8be.Reshape"(%[[VAL_8]]) {layout_str = "Unknown", target_shape = [1, 8, 1, 4096, 128]} : (tensor<1x8x4096x128xbf16>) -> tensor<1x8x1x4096x128xbf16>
// CHECK:         %[[VAL_10:.*]] = "tx8be.BroadcastInShape"(%[[VAL_9]]) {ascend_dimensions = [2], layout_str = "Unknown"} : (tensor<1x8x1x4096x128xbf16>) -> tensor<1x8x4x4096x128xbf16>
// CHECK:         %[[VAL_11:.*]] = "tx8be.Reshape"(%[[VAL_10]]) {layout_str = "Unknown", target_shape = [1, 32, 4096, 128]} : (tensor<1x8x4x4096x128xbf16>) -> tensor<1x32x4096x128xbf16>
// CHECK:         %[[VAL_12:.*]] = "tx8be.None"() : () -> none
// CHECK:         %[[VAL_13:.*]] = "tx8be.None"() : () -> none
// CHECK:         %[[VAL_14:.*]] = "tx8be.PageR"(%[[VAL_2]], %[[VAL_12]], %[[VAL_13]], %[[VAL_4]], %[[VAL_3]]) {block_size = 256 : i64, is_kv_cache_cx = false, last_window_len = 0 : i64, layout_str = "Unknown", mode = 2 : i64} : (tensor<16x8x256x128xbf16>, none, none, tensor<1x1xi64>, tensor<1x16xi64>) -> tensor<1x8x4096x128xbf16>
// CHECK:         %[[VAL_15:.*]] = "tx8be.Reshape"(%[[VAL_14]]) {layout_str = "Unknown", target_shape = [1, 8, 1, 4096, 128]} : (tensor<1x8x4096x128xbf16>) -> tensor<1x8x1x4096x128xbf16>
// CHECK:         %[[VAL_16:.*]] = "tx8be.BroadcastInShape"(%[[VAL_15]]) {ascend_dimensions = [2], layout_str = "Unknown"} : (tensor<1x8x1x4096x128xbf16>) -> tensor<1x8x4x4096x128xbf16>
// CHECK:         %[[VAL_17:.*]] = "tx8be.Reshape"(%[[VAL_16]]) {layout_str = "Unknown", target_shape = [1, 32, 4096, 128]} : (tensor<1x8x4x4096x128xbf16>) -> tensor<1x32x4096x128xbf16>
// CHECK:         %[[VAL_18:.*]] = "tx8be.Constant"() {layout_str = "Unknown", mem_scope = #tx8be<memscope_mode DDR>, values = dense<0.0838833451> : tensor<1xf32>} : () -> tensor<1xf32>
// CHECK:         %out_o, %out_l = "tx8be.AttnFwd"(%[[VAL_0]], %[[VAL_11]], %[[VAL_17]], %[[VAL_18]], %[[VAL_4]], %[[VAL_5]]) {inverted_scale = 1 : i8, layout_str = "Unknown", mode = 0 : i8, start_seq_mode = 1 : i32, v_head_dim = 0 : i32} : (tensor<1x32x4096x128xbf16>, tensor<1x32x4096x128xbf16>, tensor<1x32x4096x128xbf16>, tensor<1xf32>, tensor<1x1xi64>, tensor<1x1xi64>) -> (tensor<1x32x4096x128xbf16>, tensor<1x32x4096xf32>)
// CHECK:         %[[VAL_19:.*]] = "tx8be.TupleSelect"(%out_o, %out_l) {layout_str = "Unknown", select_idx = 0 : i64} : (tensor<1x32x4096x128xbf16>, tensor<1x32x4096xf32>) -> tensor<1x32x4096x128xbf16>
// CHECK:         %[[VAL_20:.*]] = "tx8be.transpose"(%[[VAL_19]]) {layout_str = "Unknown", permutation = dense<[0, 2, 1, 3]> : tensor<4xi64>} : (tensor<1x32x4096x128xbf16>) -> tensor<1x4096x32x128xbf16>
// CHECK:         %[[VAL_21:.*]] = "tx8be.Reshape"(%[[VAL_20]]) {layout_str = "Unknown", target_shape = [1, 4096, 4096]} : (tensor<1x4096x32x128xbf16>) -> tensor<1x4096x4096xbf16>
// CHECK:         %[[VAL_22:.*]] = "tx8be.Output"(%[[VAL_21]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x4096x4096xbf16>) -> tensor<1x4096x4096xbf16>
// CHECK:         return %[[VAL_22]] : tensor<1x4096x4096xbf16>
// CHECK: }

func.func @torch.rpu.paged_attention$basic(%arg0:!torch.vtensor<[1,32,4096,128],bf16>, %arg1: !torch.vtensor<[16,8,256,128],bf16>, %arg2: !torch.vtensor<[16,8,256,128],bf16>, %arg3:!torch.vtensor<[1,16],si64>, %arg4:!torch.vtensor<[1,1], si64>, %arg5:!torch.vtensor<[1,1], si64>) -> !torch.vtensor<[1,4096,4096], bf16> {
  %float8.838830e-02 = torch.constant.float 0.083883347648318433
  %int0 = torch.constant.int 0
  %0 = torch.rpu.paged_attention_op %arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %float8.838830e-02, %int0 : !torch.vtensor<[1,32,4096,128],bf16>, !torch.vtensor<[16,8,256,128],bf16>, !torch.vtensor<[16,8,256,128],bf16>, !torch.vtensor<[1,16],si64>, !torch.vtensor<[1,1],si64>, !torch.vtensor<[1,1],si64>, !torch.float, !torch.int -> !torch.vtensor<[1,4096,4096],bf16>
  return %0 : !torch.vtensor<[1,4096,4096],bf16>
}

// CHECK-LABEL:   func.func @torch.aten.mul.Tensor$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<2x3xf16>, %[[ARG_1:.*]]: tensor<2x3xf16>) -> tensor<2x3xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x3xf16>) -> tensor<2x3xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Input"(%[[ARG_1]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x3xf16>) -> tensor<2x3xf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.mul"(%[[VAL_0]], %[[VAL_1]]) {layout_str = "Tensor"} : (tensor<2x3xf16>, tensor<2x3xf16>) -> tensor<2x3xf16>
// CHECK:         %[[VAL_3:.*]] = "tx8be.Output"(%[[VAL_2]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x3xf16>) -> tensor<2x3xf16>
// CHECK:         return %[[VAL_3:.*]] : tensor<2x3xf16>
// CHECK: }

func.func @torch.aten.mul.Tensor$basic(%arg0: !torch.vtensor<[2,3],f16>, %arg1: !torch.vtensor<[2,3],f16>) -> !torch.vtensor<[2,3],f16> {
  %0 = torch.aten.mul.Tensor %arg0, %arg1 : !torch.vtensor<[2,3],f16>, !torch.vtensor<[2,3],f16> -> !torch.vtensor<[2,3],f16>
  return %0 : !torch.vtensor<[2,3],f16>
}


// CHECK-LABEL:   func.func @torch.aten.add$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<1x2x16xf16>, %[[ARG_1:.*]]: tensor<1x2x16xf16>) -> tensor<1x2x16xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x2x16xf16>) -> tensor<1x2x16xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Input"(%[[ARG_1]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x2x16xf16>) -> tensor<1x2x16xf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.add"(%[[VAL_0]], %[[VAL_1]]) {layout_str = "NTensor"} : (tensor<1x2x16xf16>, tensor<1x2x16xf16>) -> tensor<1x2x16xf16>
// CHECK:         %[[VAL_3:.*]] = "tx8be.Output"(%[[VAL_2]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x2x16xf16>) -> tensor<1x2x16xf16>
// CHECK:         return  %[[VAL_3:.*]] : tensor<1x2x16xf16>
// CHECK:  }

func.func @torch.aten.add$basic(%arg0: !torch.vtensor<[1,2,16],f16>, %arg1: !torch.vtensor<[1,2,16],f16>) -> !torch.vtensor<[1,2,16],f16> {
  %int1 = torch.constant.int 1
  %0 = torch.aten.add.Tensor %arg0, %arg1, %int1 : !torch.vtensor<[1,2,16],f16>, !torch.vtensor<[1,2,16],f16>, !torch.int -> !torch.vtensor<[1,2,16],f16>
  return %0 : !torch.vtensor<[1,2,16],f16>
}

// CHECK-LABEL:   func.func @torch.aten.sub$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<1x2x16xf16>, %[[ARG_1:.*]]: tensor<1x2x16xf16>) -> tensor<1x2x16xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x2x16xf16>) -> tensor<1x2x16xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Input"(%[[ARG_1]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x2x16xf16>) -> tensor<1x2x16xf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.sub"(%[[VAL_0]], %[[VAL_1]]) {layout_str = "NTensor"} : (tensor<1x2x16xf16>, tensor<1x2x16xf16>) -> tensor<1x2x16xf16>
// CHECK:         %[[VAL_3:.*]] = "tx8be.Output"(%[[VAL_2]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x2x16xf16>) -> tensor<1x2x16xf16>
// CHECK:         return %[[VAL_3:.*]] : tensor<1x2x16xf16>
// CHECK:  }

func.func @torch.aten.sub$basic(%arg0: !torch.vtensor<[1,2,16],f16>, %arg1: !torch.vtensor<[1,2,16],f16>) -> !torch.vtensor<[1,2,16],f16> {
    %int1 = torch.constant.int 1
    %0 = torch.aten.sub.Tensor %arg0, %arg1, %int1 : !torch.vtensor<[1,2,16],f16>, !torch.vtensor<[1,2,16],f16>, !torch.int -> !torch.vtensor<[1,2,16],f16>
    return %0 : !torch.vtensor<[1,2,16],f16>
  }

// CHECK-LABEL:   func.func @torch.rpu.gather_cache$basic(
// CHECK-SAME:                                        %[[ARG_0:.*]]: tensor<3x5xf32>, %[[ARG_1:.*]]: tensor<4xi64>) -> tensor<4x5xf32> {
// CHECK:           %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<3x5xf32>) -> tensor<3x5xf32>
// CHECK:           %[[VAL_1:.*]] = "tx8be.Input"(%[[ARG_1]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<4xi64>) -> tensor<4xi64>
// CHECK:           %[[VAL_2:.*]] = "tx8be.None"() : () -> none
// CHECK:           %[[VAL_3:.*]] = "tx8be.gather"(%[[VAL_0]], %[[VAL_2]], %[[VAL_1]], %[[VAL_1]]) {dimension_numbers = #tx8be.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, gather_type = 0 : i32, indices_are_sorted = false, layout_str = "Unknown", slice_sizes = dense<[1, 5]> : tensor<2xi64>} : (tensor<3x5xf32>, none, tensor<4xi64>, tensor<4xi64>) -> tensor<4x5xf32>
// CHECK:           %[[VAL_4:.*]] = "tx8be.Output"(%[[VAL_3]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<4x5xf32>) -> tensor<4x5xf32>
// CHECK:           return %[[VAL_4:.*]] : tensor<4x5xf32>
// CHECK:         }
func.func @torch.rpu.gather_cache$basic(%arg0: !torch.vtensor<[3,5],f32>, %arg1: !torch.vtensor<[4],si64>) -> !torch.vtensor<[4,5],f32> {
  %int0 = torch.constant.int 0
  %0 = torch.rpu.gather_cache_op %arg0, %arg1, %int0 : !torch.vtensor<[3,5],f32>, !torch.vtensor<[4],si64>, !torch.int -> !torch.vtensor<[4,5],f32>
  return %0 : !torch.vtensor<[4,5],f32>
}

// CHECK-LABEL:   func.func @torch.rpu.gather_cache2$basic(
// CHECK-SAME:                                        %[[ARG_0:.*]]: tensor<1x128x32xf32>, %[[ARG_1:.*]]: tensor<2xi64>) -> tensor<1x2x32xf32> {
// CHECK:           %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x128x32xf32>) -> tensor<1x128x32xf32>
// CHECK:           %[[VAL_1:.*]] = "tx8be.Input"(%[[ARG_1]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2xi64>) -> tensor<2xi64>
// CHECK:           %[[VAL_2:.*]] = "tx8be.None"() : () -> none
// CHECK:           %[[VAL_3:.*]] = "tx8be.gather"(%[[VAL_0]], %[[VAL_2]], %[[VAL_1]], %[[VAL_1]]) {dimension_numbers = #tx8be.gather<offset_dims = [1], collapsed_slice_dims = [1], start_index_map = [0], index_vector_dim = 1>, gather_type = 0 : i32, indices_are_sorted = false, layout_str = "Unknown", slice_sizes = dense<[1, 32]> : tensor<2xi64>} : (tensor<1x128x32xf32>, none, tensor<2xi64>, tensor<2xi64>) -> tensor<1x2x32xf32>
// CHECK:           %[[VAL_4:.*]] = "tx8be.Output"(%[[VAL_3]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x2x32xf32>) -> tensor<1x2x32xf32>
// CHECK:           return %[[VAL_4:.*]] : tensor<1x2x32xf32>
// CHECK:         }

func.func @torch.rpu.gather_cache2$basic(%arg0: !torch.vtensor<[1,128,32],f32>, %arg1: !torch.vtensor<[2],si64>) -> !torch.vtensor<[1,2,32],f32> {
  %int1 = torch.constant.int 1
  %0 = torch.rpu.gather_cache_op %arg0, %arg1, %int1 : !torch.vtensor<[1,128,32],f32>, !torch.vtensor<[2],si64>, !torch.int -> !torch.vtensor<[1,2,32],f32>
  return %0 : !torch.vtensor<[1,2,32],f32>
}


// CHECK-LABEL:   func.func @torch.aten.unsqueeze$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<2x3xf16>) -> tensor<2x3x1xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x3xf16>) -> tensor<2x3xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Reshape"(%[[VAL_0]]) {layout_str = "NTensor", target_shape = [2, 3, 1]} : (tensor<2x3xf16>) -> tensor<2x3x1xf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Output"(%[[VAL_1]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x3x1xf16>) -> tensor<2x3x1xf16>
// CHECK:         return %[[VAL_2:.*]] : tensor<2x3x1xf16>
// CHECK: }

func.func @torch.aten.unsqueeze$basic(%arg0: !torch.vtensor<[2,3],f16>) -> !torch.vtensor<[2,3,1],f16> {
  %int-1 = torch.constant.int -1
  %0 = torch.aten.unsqueeze %arg0, %int-1 : !torch.vtensor<[2,3],f16>, !torch.int -> !torch.vtensor<[2,3,1],f16>
  return %0 : !torch.vtensor<[2,3,1],f16>
}

// CHECK-LABEL:   func.func @torch.aten.squeeze$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<2x1x3xf16>) -> tensor<2x3xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x1x3xf16>) -> tensor<2x1x3xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Reshape"(%[[VAL_0]]) {layout_str = "Tensor", target_shape = [2, 3]} : (tensor<2x1x3xf16>) -> tensor<2x3xf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Output"(%[[VAL_1]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x3xf16>) -> tensor<2x3xf16>
// CHECK:         return %[[VAL_2:.*]] : tensor<2x3xf16>
// CHECK: }

func.func @torch.aten.squeeze$basic(%arg0: !torch.vtensor<[2,1,3],f16>) -> !torch.vtensor<[2,3],f16> {
  %0 = torch.aten.squeeze %arg0 : !torch.vtensor<[2,1,3],f16> -> !torch.vtensor<[2,3],f16>
  return %0 : !torch.vtensor<[2,3],f16>
}

// CHECK-LABEL:   func.func @torch.aten.squeeze.dim$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<2x1x3xf16>) -> tensor<2x3xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x1x3xf16>) -> tensor<2x1x3xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Reshape"(%[[VAL_0]]) {layout_str = "Tensor", target_shape = [2, 3]} : (tensor<2x1x3xf16>) -> tensor<2x3xf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Output"(%[[VAL_1]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x3xf16>) -> tensor<2x3xf16>
// CHECK:         return %[[VAL_2:.*]] : tensor<2x3xf16>
// CHECK: }

func.func @torch.aten.squeeze.dim$basic(%arg0: !torch.vtensor<[2,1,3],f16>) -> !torch.vtensor<[2,3],f16> {
  %int1 = torch.constant.int 1
  %0 = torch.aten.squeeze.dim %arg0, %int1 : !torch.vtensor<[2,1,3],f16>, !torch.int -> !torch.vtensor<[2,3],f16>
  return %0 : !torch.vtensor<[2,3],f16>
}

// CHECK-LABEL:   func.func @torch.rpu.linear_w8a8$basic(
// CHECK-SAME:    ) -> tensor<2x32xbf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Constant"() {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>, values = dense_resource<torch_tensor_32_torch.bfloat16> : tensor<32xbf16>} : () -> tensor<32xbf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.BroadcastInDim"(%[[VAL_0]]) {broadcast_dimensions = dense<1> : tensor<1xi64>, layout_str = "Unknown"} : (tensor<32xbf16>) -> tensor<2x32xbf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Output"(%[[VAL_1]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x32xbf16>) -> tensor<2x32xbf16>
// CHECK:         return %[[VAL_2:.*]] : tensor<2x32xbf16>
// CHECK: }

func.func @torch.rpu.linear_w8a8$basic(%arg0: !torch.vtensor<[2,16],bf16>) -> !torch.vtensor<[2,32],bf16> {
  %0 = torch.vtensor.literal(dense_resource<torch_tensor_16_32_torch.int8> : tensor<16x32xsi8>) : !torch.vtensor<[16,32],si8>
  %1 = torch.vtensor.literal(dense<1.250000e+00> : tensor<1xbf16>) : !torch.vtensor<[1],bf16>
  %2 = torch.vtensor.literal(dense_resource<torch_tensor_32_torch.bfloat16> : tensor<32xbf16>) : !torch.vtensor<[32],bf16>
  %none = torch.constant.none
  %none_0 = torch.constant.none
  %none_1 = torch.constant.none
  %3 = torch.rpu.linear_w8a8 %arg0, %0, %1, %2, %none, %none_0, %none_1 : !torch.vtensor<[2,16],bf16>, !torch.vtensor<[16,32],si8>, !torch.vtensor<[1],bf16>, !torch.vtensor<[32],bf16>, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[2,32],bf16>
  return %3 : !torch.vtensor<[2,32],bf16>
}

// CHECK-LABEL:   func.func @torch.rpu.linear_w8a16$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<1x4x128xbf16>) -> tensor<1x4x16xbf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x4x128xbf16>) -> tensor<1x4x128xbf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Constant"() {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>, values = dense_resource<torch_tensor_128_4_torch.int32> : tensor<128x4xsi32>} : () -> tensor<128x4xi32>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Constant"() {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>, values = dense_resource<torch_tensor_1_4_torch.int32> : tensor<1x4xsi32>} : () -> tensor<1x4xi32>
// CHECK:         %[[VAL_3:.*]] = "tx8be.Constant"() {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>, values = dense_resource<torch_tensor_1_16_torch.bfloat16> : tensor<1x16xbf16>} : () -> tensor<1x16xbf16>
// CHECK:         %[[VAL_4:.*]] = "tx8be.None"() : () -> none
// CHECK:         %[[VAL_5:.*]] = "tx8be.unpack"(%[[VAL_1]], %[[VAL_2]], %[[VAL_3]]) {compress_ratio = 4 : i32, group_size = 128 : i32, in_feature = 128 : i32, layout_str = "Unknown", out_feature = 16 : i32} : (tensor<128x4xi32>, tensor<1x4xi32>, tensor<1x16xbf16>) -> tensor<128x16xbf16>
// CHECK:         %[[VAL_6:.*]] = "tx8be.None"() : () -> none
// CHECK:         %[[VAL_7:.*]] = "tx8be.Gemm"(%[[VAL_0]], %[[VAL_5]], %[[VAL_6]], %[[VAL_4]]) {layout_str = "NTensor", op_mode = #tx8be<GemmMode Normal>, scale_group_size = 0 : i64, sparse_en = false, transL = false, transR = false} : (tensor<1x4x128xbf16>, tensor<128x16xbf16>, none, none) -> tensor<1x4x16xbf16>
// CHECK:         %[[VAL_8:.*]] = "tx8be.Output"(%[[VAL_7]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x4x16xbf16>) -> tensor<1x4x16xbf16>
// CHECK:         return %[[VAL_8:.*]] : tensor<1x4x16xbf16>
// CHECK: }

func.func @torch.rpu.linear_w8a16$basic(%arg0: !torch.vtensor<[1,4,128],bf16>) -> !torch.vtensor<[1,4,16],bf16> {
  %0 = torch.vtensor.literal(dense_resource<torch_tensor_128_4_torch.int32> : tensor<128x4xsi32>) : !torch.vtensor<[128,4],si32>
  %1 = torch.vtensor.literal(dense_resource<torch_tensor_1_4_torch.int32> : tensor<1x4xsi32>) : !torch.vtensor<[1,4],si32>
  %2 = torch.vtensor.literal(dense_resource<torch_tensor_1_16_torch.bfloat16> : tensor<1x16xbf16>) : !torch.vtensor<[1,16],bf16>
  %none = torch.constant.none
  %false = torch.constant.bool false
  %3 = torch.rpu.linear_w8a16 %arg0, %0, %1, %2, %none, %false : !torch.vtensor<[1,4,128],bf16>, !torch.vtensor<[128,4],si32>, !torch.vtensor<[1,4],si32>, !torch.vtensor<[1,16],bf16>, !torch.none, !torch.bool -> !torch.vtensor<[1,4,16],bf16>
  return %3 : !torch.vtensor<[1,4,16],bf16>
}

// CHECK-LABEL:   func.func @torch.aten.matmul$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<2x3xf16>, %[[ARG_1:.*]]: tensor<3x4xf16>) -> tensor<2x4xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x3xf16>) -> tensor<2x3xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Input"(%[[ARG_1]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<3x4xf16>) -> tensor<3x4xf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.None"() : () -> none
// CHECK:         %[[VAL_3:.*]] = "tx8be.None"() : () -> none
// CHECK:         %[[VAL_4:.*]] = "tx8be.Gemm"(%[[VAL_0]], %[[VAL_1]], %[[VAL_3]], %[[VAL_2]]) {layout_str = "Tensor", op_mode = #tx8be<GemmMode Normal>, scale_group_size = 0 : i64, sparse_en = false, transL = false, transR = false} : (tensor<2x3xf16>, tensor<3x4xf16>, none, none) -> tensor<2x4xf16>
// CHECK:         %[[VAL_5:.*]] = "tx8be.Output"(%[[VAL_4]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x4xf16>) -> tensor<2x4xf16>
// CHECK:         return %[[VAL_5:.*]] : tensor<2x4xf16>
// CHECK: }

func.func @torch.aten.matmul$basic(%arg0: !torch.vtensor<[2,3],f16>, %arg1: !torch.vtensor<[3,4],f16>) -> !torch.vtensor<[2,4],f16> {
  %0 = torch.aten.matmul %arg0, %arg1 : !torch.vtensor<[2,3],f16>, !torch.vtensor<[3,4],f16> -> !torch.vtensor<[2,4],f16>
  return %0 : !torch.vtensor<[2,4],f16>
}

// CHECK-LABEL:   func.func @torch.aten.view$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<2x8xf16>) -> tensor<2x2x4xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x8xf16>) -> tensor<2x8xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Reshape"(%[[VAL_0]]) {layout_str = "NTensor", target_shape = [2, 2, 4]} : (tensor<2x8xf16>) -> tensor<2x2x4xf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Output"(%[[VAL_1]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x2x4xf16>) -> tensor<2x2x4xf16>
// CHECK:         return %[[VAL_2:.*]] : tensor<2x2x4xf16>
// CHECK: }

func.func @torch.aten.view$basic(%arg0: !torch.vtensor<[2,8],f16>) -> !torch.vtensor<[2,2,4],f16> {
  %int-1 = torch.constant.int -1
  %int2 = torch.constant.int 2
  %int4 = torch.constant.int 4
  %0 = torch.prim.ListConstruct %int-1, %int2, %int4 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.aten.view %arg0, %0 : !torch.vtensor<[2,8],f16>, !torch.list<int> -> !torch.vtensor<[2,2,4],f16>
  return %1 : !torch.vtensor<[2,2,4],f16>
}

// CHECK-LABEL:   func.func @torch.rpu.reshape$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<1536x64xf16>) -> tensor<3x512x64xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1536x64xf16>) -> tensor<1536x64xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Reshape"(%[[VAL_0]]) {dyn_axis = 1 : i64, layout_str = "Unknown", target_shape = [3, -1, 64]} : (tensor<1536x64xf16>) -> tensor<3x512x64xf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Output"(%[[VAL_1]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<3x512x64xf16>) -> tensor<3x512x64xf16>
// CHECK:         return %[[VAL_2:.*]] : tensor<3x512x64xf16>
// CHECK: }
func.func @torch.rpu.reshape$basic(%arg0: !torch.vtensor<[1536,64],f16>) -> !torch.vtensor<[3,512,64],f16> {
  %int3 = torch.constant.int 3
  %int-1 = torch.constant.int -1
  %int64 = torch.constant.int 64
  %0 = torch.prim.ListConstruct %int3, %int-1, %int64 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %int1 = torch.constant.int 1
  %1 = torch.rpu.reshape_op %arg0, %0, %int1 : !torch.vtensor<[1536,64],f16>, !torch.list<int>, !torch.int -> !torch.vtensor<[3,512,64],f16>
  return %1 : !torch.vtensor<[3,512,64],f16>
}

// CHECK-LABEL: func.func @rpu.expert_mlp{{(\$basic)?}}(
// CHECK-SAME: %[[ARG0:.*]]: tensor<1x4x256xf16>, %[[ARG1:.*]]: tensor<1x4x2xi32>) -> tensor<1x8x256xf16> {
// CHECK: %[[IN:.*]] = "tx8be.Input"(%[[ARG0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x4x256xf16>) -> tensor<1x4x256xf16>
// CHECK: %[[EID:.*]] = "tx8be.Input"(%[[ARG1]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x4x2xi32>) -> tensor<1x4x2xi32>
// CHECK: %[[UP:.*]] = "tx8be.Constant"() {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>, values = dense<{{.*}} : tensor<8x64x256xf16>} : () -> tensor<8x64x256xf16>
// CHECK: %[[GATE:.*]] = "tx8be.Constant"() {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>, values = dense<{{.*}} : tensor<8x64x256xf16>} : () -> tensor<8x64x256xf16>
// CHECK: %[[DOWN:.*]] = "tx8be.Constant"() {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>, values = dense<{{.*}} : tensor<8x256x64xf16>} : () -> tensor<8x256x64xf16>
// CHECK: %[[OUT0:.*]] = "tx8be.ExpertKernel"(%[[IN]], %[[EID]], %[[UP]], %[[GATE]], %[[DOWN]]) {down_w_trans = true, expert_select_num = 2 : i64, expert_total_num = 8 : i64, group_size = 0 : i32, high_precision = 0 : i32, layout_str = "NTensor", swiglu_limit = 0.000000e+00 : f32, up_w_trans = true, ver_str = "Version2"} : (tensor<1x4x256xf16>, tensor<1x4x2xi32>, tensor<8x64x256xf16>, tensor<8x64x256xf16>, tensor<8x256x64xf16>) -> tensor<1x8x256xf16>
// CHECK: %[[OUT:.*]] = "tx8be.Output"(%[[OUT0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x8x256xf16>) -> tensor<1x8x256xf16>
// CHECK: return %[[OUT]] : tensor<1x8x256xf16>
// CHECK: }

func.func @rpu.expert_mlp(%arg0: !torch.vtensor<[1,4,256],f16>, %arg1: !torch.vtensor<[1,4,2],si32>) -> !torch.vtensor<[1,8,256],f16> {
  %0 = torch.vtensor.literal(dense<0.0> : tensor<8x64x256xf16>) : !torch.vtensor<[8,64,256],f16>
  %1 = torch.vtensor.literal(dense<0.0> : tensor<8x64x256xf16>) : !torch.vtensor<[8,64,256],f16>
  %2 = torch.vtensor.literal(dense<0.0> : tensor<8x256x64xf16>) : !torch.vtensor<[8,256,64],f16>
  %int8 = torch.constant.int 8
  %int2 = torch.constant.int 2
  %int0 = torch.constant.int 0
  %float0.000000e00 = torch.constant.float 0.000000e+00
  %3 = torch.rpu.expert_mlp_op %arg0, %arg1, %0, %1, %2, %int8, %int2, %float0.000000e00, %int0
      : !torch.vtensor<[1,4,256],f16>, !torch.vtensor<[1,4,2],si32>,
        !torch.vtensor<[8,64,256],f16>, !torch.vtensor<[8,64,256],f16>,
        !torch.vtensor<[8,256,64],f16>, !torch.int, !torch.int, !torch.float, !torch.int
        -> !torch.vtensor<[1,8,256],f16>
  return %3 : !torch.vtensor<[1,8,256],f16>
}

// CHECK-LABEL:   func.func @torch.aten.argsort$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<128xf16>) -> tensor<128xi64> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<128xf16>) -> tensor<128xf16>
// CHECK:         %values, %indices = "tx8be.TopK"(%[[VAL_0]]) {k = 128 : i64, largest = false, layout_str = "Unknown"} : (tensor<128xf16>) -> (tensor<128xf16>, tensor<128xi64>)
// CHECK:         %[[VAL_1:.*]] = "tx8be.TupleSelect"(%values, %indices) {select_idx = 1 : i64} : (tensor<128xf16>, tensor<128xi64>) -> tensor<128xi64>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Output"(%[[VAL_1]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<128xi64>) -> tensor<128xi64>
// CHECK:         return %[[VAL_2:.*]] : tensor<128xi64>
// CHECK: }

func.func @torch.aten.argsort$basic(%arg0: !torch.vtensor<[128],f16>) -> !torch.vtensor<[128],si64> {
  %false = torch.constant.bool false
  %int-1 = torch.constant.int -1
  %values, %indices = torch.aten.sort %arg0, %int-1, %false : !torch.vtensor<[128],f16>, !torch.int, !torch.bool -> !torch.vtensor<[128],f16>, !torch.vtensor<[128],si64>
  return %indices : !torch.vtensor<[128],si64>
}

// CHECK-LABEL:   func.func @torch.aten.argmax$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<2x3xf16>) -> tensor<2xi64> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x3xf16>) -> tensor<2x3xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.ArgMax"(%[[VAL_0]]) {dim = 1 : i64, keep_dim = false, layout_str = "Tensor"} : (tensor<2x3xf16>) -> tensor<2xi64>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Output"(%[[VAL_1]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2xi64>) -> tensor<2xi64>
// CHECK:         return %[[VAL_2:.*]] : tensor<2xi64>
// CHECK: }

func.func @torch.aten.argmax$basic(%arg0: !torch.vtensor<[2,3],f16>) -> !torch.vtensor<[2],si64> {
  %int1 = torch.constant.int 1
  %false = torch.constant.bool false
  %0 = torch.aten.argmax %arg0, %int1, %false : !torch.vtensor<[2,3],f16>, !torch.int, !torch.bool -> !torch.vtensor<[2],si64>
  return %0 : !torch.vtensor<[2],si64>
}

// CHECK-LABEL:  func.func @torch.rpu.paged_mla_attention$basic(
// CHECK-SAME:  %arg0: tensor<1x128x4096x64xf16>, %arg1: tensor<1x128x4096x512xf16>, %arg2: tensor<16x256x64xf16>, %arg3: tensor<16x256x512xf16>, %arg4: tensor<1x16xi64>, %arg5: tensor<1x1xi64>, %arg6: tensor<1x1xi64>) -> tensor<1x128x4096x512xf16> {
// CHECK:    %0 = "tx8be.Input"(%arg0) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x128x4096x64xf16>) -> tensor<1x128x4096x64xf16>
// CHECK:    %1 = "tx8be.Input"(%arg1) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x128x4096x512xf16>) -> tensor<1x128x4096x512xf16>
// CHECK:    %2 = "tx8be.Input"(%arg2) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<16x256x64xf16>) -> tensor<16x256x64xf16>
// CHECK:    %3 = "tx8be.Input"(%arg3) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<16x256x512xf16>) -> tensor<16x256x512xf16>
// CHECK:    %4 = "tx8be.Input"(%arg4) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x16xi64>) -> tensor<1x16xi64>
// CHECK:    %5 = "tx8be.Input"(%arg5) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x1xi64>) -> tensor<1x1xi64>
// CHECK:    %6 = "tx8be.Input"(%arg6) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x1xi64>) -> tensor<1x1xi64>
// CHECK:    %7 = "tx8be.None"() : () -> none
// CHECK:    %8 = "tx8be.None"() : () -> none
// CHECK:    %9 = "tx8be.PageR"(%2, %7, %8, %5, %4) {block_size = 256 : i64, is_kv_cache_cx = false, last_window_len = 0 : i64, layout_str = "Unknown", mode = 2 : i64} : (tensor<16x256x64xf16>, none, none, tensor<1x1xi64>, tensor<1x16xi64>) -> tensor<1x4096x64xf16>
// CHECK:    %10 = "tx8be.Reshape"(%9) {layout_str = "Unknown", target_shape = [1, 1, 4096, 64]} : (tensor<1x4096x64xf16>) -> tensor<1x1x4096x64xf16>
// CHECK:    %11 = "tx8be.None"() : () -> none
// CHECK:    %12 = "tx8be.None"() : () -> none
// CHECK:    %13 = "tx8be.PageR"(%3, %11, %12, %5, %4) {block_size = 256 : i64, is_kv_cache_cx = false, last_window_len = 0 : i64, layout_str = "Unknown", mode = 2 : i64} : (tensor<16x256x512xf16>, none, none, tensor<1x1xi64>, tensor<1x16xi64>) -> tensor<1x4096x512xf16>
// CHECK:    %14 = "tx8be.Reshape"(%13) {layout_str = "Unknown", target_shape = [1, 1, 4096, 512]} : (tensor<1x4096x512xf16>) -> tensor<1x1x4096x512xf16>
// CHECK:    %15 = "tx8be.Constant"() {layout_str = "Unknown", mem_scope = #tx8be<memscope_mode DDR>, values = dense<0.0883883461> : tensor<1xf32>} : () -> tensor<1xf32>
// CHECK:    %16 = "tx8be.Concatenate"(%1, %0) {dimension = 3 : i64, layout_str = "Unknown"} : (tensor<1x128x4096x512xf16>, tensor<1x128x4096x64xf16>) -> tensor<1x128x4096x576xf16>
// CHECK:    %17 = "tx8be.Concatenate"(%14, %10) {dimension = 3 : i64, layout_str = "Unknown"} : (tensor<1x1x4096x512xf16>, tensor<1x1x4096x64xf16>) -> tensor<1x1x4096x576xf16>
// CHECK:    %out_o, %out_l = "tx8be.AttnFwd"(%16, %17, %17, %15, %5, %6) {inverted_scale = 1 : i8, layout_str = "Unknown", mode = 0 : i8, start_seq_mode = 1 : i32, v_head_dim = 512 : i32} : (tensor<1x128x4096x576xf16>, tensor<1x1x4096x576xf16>, tensor<1x1x4096x576xf16>, tensor<1xf32>, tensor<1x1xi64>, tensor<1x1xi64>) -> (tensor<1x128x4096x512xf16>, tensor<1x128x4096xf32>)
// CHECK:    %18 = "tx8be.TupleSelect"(%out_o, %out_l) {layout_str = "Unknown", select_idx = 0 : i64} : (tensor<1x128x4096x512xf16>, tensor<1x128x4096xf32>) -> tensor<1x128x4096x512xf16>
// CHECK:    %19 = "tx8be.Output"(%18) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x128x4096x512xf16>) -> tensor<1x128x4096x512xf16>
// CHECK:    return %19 : tensor<1x128x4096x512xf16>
// CHECK:  }

func.func @torch.rpu.paged_mla_attention$basic(%arg0: !torch.vtensor<[1,128,4096,64],f16>, %arg1: !torch.vtensor<[1,128,4096,512],f16>, %arg2: !torch.vtensor<[16,256,64],f16>, %arg3: !torch.vtensor<[16,256,512],f16>, %arg4: !torch.vtensor<[1,16],si64>, %arg5: !torch.vtensor<[1,1],si64>, %arg6: !torch.vtensor<[1,1],si64>) -> !torch.vtensor<[1,128,4096,512],f16> {
  %float8.838830e-02 = torch.constant.float 0.088388347648318433
  %0 = torch.rpu.paged_mla_attention_op %arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %arg6, %float8.838830e-02 : !torch.vtensor<[1,128,4096,64],f16>, !torch.vtensor<[1,128,4096,512],f16>, !torch.vtensor<[16,256,64],f16>, !torch.vtensor<[16,256,512],f16>, !torch.vtensor<[1,16],si64>, !torch.vtensor<[1,1],si64>, !torch.vtensor<[1,1],si64>, !torch.float -> !torch.vtensor<[1,128,4096,512],f16>
  return %0 : !torch.vtensor<[1,128,4096,512],f16>
}

// CHECK-LABEL:   func.func @torch.rpu.combine_expert$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<1x16x16xf32>) -> tensor<1x2x16xf32> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%arg0) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x16x16xf32>) -> tensor<1x16x16xf32>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Constant"() {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>, values = dense_resource<torch_tensor_1_2_8_torch.float16> : tensor<1x2x8xf16>} : () -> tensor<1x2x8xf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.CombineReduce"(%0, %1) {expert_select_num = 8 : i64, layout_str = "Unknown"} : (tensor<1x16x16xf32>, tensor<1x2x8xf16>) -> tensor<1x2x16xf32>
// CHECK:         %[[VAL_3:.*]] = "tx8be.Output"(%2) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x2x16xf32>) -> tensor<1x2x16xf32>
// CHECK:         return %[[VAL_3:.*]] : tensor<1x2x16xf32>
// CHECK:  }

func.func @torch.rpu.combine_expert$basic(%arg0: !torch.vtensor<[1,16,16],f32>) -> !torch.vtensor<[1,2,16],f32> {
  %0 = torch.vtensor.literal(dense_resource<torch_tensor_1_2_8_torch.float16> : tensor<1x2x8xf16>) : !torch.vtensor<[1,2,8],f16>
  %int8 = torch.constant.int 8
  %1 = torch.rpu.combine_expert_op %arg0, %0, %int8 : !torch.vtensor<[1,16,16],f32>, !torch.vtensor<[1,2,8],f16>, !torch.int -> !torch.vtensor<[1,2,16],f32>
  return %1 : !torch.vtensor<[1,2,16],f32>
}

// CHECK-LABEL:   func.func @torch.rpu.gate_topk_op$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<1x1x256xbf16>) -> tuple<tensor<1x1x8xbf16>, tensor<1x1x8xi32>> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x1x256xbf16>) -> tensor<1x1x256xbf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Constant"() {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>, values = dense_resource<torch_tensor_256_torch.float32> : tensor<256xf32>} : () -> tensor<256xf32>
// CHECK:         %[[WEIGHTS:.*]], %[[INDICES:.*]] = "tx8be.GateTopK"(%[[VAL_0]], %[[VAL_1]]) {layout_str = "Unknown", n_groups = 8 : i64, route_scale = 2.500000e+00 : f32, score_func = 0 : i64, topk = 8 : i64, topk_groups = 4 : i64} : (tensor<1x1x256xbf16>, tensor<256xf32>) -> (tensor<1x1x8xbf16>, tensor<1x1x8xi32>)
// CHECK:         %[[VAL_2:.*]] = "tx8be.Tuple"(%[[WEIGHTS]], %[[INDICES]]) {input_nums = 2 : i64, layout_str = "Tuple"} : (tensor<1x1x8xbf16>, tensor<1x1x8xi32>) -> tuple<tensor<1x1x8xbf16>, tensor<1x1x8xi32>>
// CHECK:         %[[VAL_3:.*]] = "tx8be.Output"(%[[VAL_2]]) {layout_str = "Tuple", mem_scope = #tx8be<memscope_mode DDR>} : (tuple<tensor<1x1x8xbf16>, tensor<1x1x8xi32>>) -> tuple<tensor<1x1x8xbf16>, tensor<1x1x8xi32>>
// CHECK:         return %[[VAL_3:.*]] : tuple<tensor<1x1x8xbf16>, tensor<1x1x8xi32>>
// CHECK: }

func.func @torch.rpu.gate_topk_op$basic(%arg0: !torch.vtensor<[1,1,256],bf16>) -> (!torch.vtensor<[1,1,8],bf16>, !torch.vtensor<[1,1,8],si32>) {
    %0 = torch.vtensor.literal(dense_resource<torch_tensor_256_torch.float32> : tensor<256xf32>) : !torch.vtensor<[256],f32>
    %int8 = torch.constant.int 8
    %int4 = torch.constant.int 4
    %int8_0 = torch.constant.int 8
    %float2.500000e00 = torch.constant.float 2.500000e+00
    %result0, %result1 = torch.rpu.gate_topk_op %arg0, %0, %int8, %int4, %int8_0, %float2.500000e00 : !torch.vtensor<[1,1,256],bf16>, !torch.vtensor<[256],f32>, !torch.int, !torch.int, !torch.int, !torch.float -> !torch.vtensor<[1,1,8],bf16>, !torch.vtensor<[1,1,8],si32>
    return %result0, %result1 : !torch.vtensor<[1,1,8],bf16>, !torch.vtensor<[1,1,8],si32>
  }

// CHECK-LABEL:   func.func @torch.aten.sigmoid$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<1x2x16xf16>) -> tensor<1x2x16xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x2x16xf16>) -> tensor<1x2x16xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Sigmoid"(%[[VAL_0]]) {layout_str = "Unknown"} : (tensor<1x2x16xf16>) -> tensor<1x2x16xf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Output"(%[[VAL_1]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x2x16xf16>) -> tensor<1x2x16xf16>
// CHECK:         return %[[VAL_2:.*]] : tensor<1x2x16xf16>
// CHECK:  }
func.func @torch.aten.sigmoid$basic(%arg0: !torch.vtensor<[1,2,16],f16>) -> !torch.vtensor<[1,2,16],f16> {
  %0 = torch.aten.sigmoid %arg0 : !torch.vtensor<[1,2,16],f16> -> !torch.vtensor<[1,2,16],f16>
  return %0 : !torch.vtensor<[1,2,16],f16>
}
  
// CHECK-LABEL:   func.func @torch.aten.cat$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<2x3xf16>, %[[ARG_1:.*]]: tensor<2x3xf16>) -> tensor<2x6xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x3xf16>) -> tensor<2x3xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Input"(%[[ARG_1]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x3xf16>) -> tensor<2x3xf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Concatenate"(%[[VAL_0]], %[[VAL_1]]) {dimension = 1 : i64, layout_str = "Tensor"} : (tensor<2x3xf16>, tensor<2x3xf16>) -> tensor<2x6xf16>
// CHECK:         %[[VAL_3:.*]] = "tx8be.Output"(%[[VAL_2]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x6xf16>) -> tensor<2x6xf16>
// CHECK:         return %[[VAL_3:.*]] : tensor<2x6xf16>
// CHECK: }

func.func @torch.aten.cat$basic(%arg0: !torch.vtensor<[2,3],f16>, %arg1: !torch.vtensor<[2,3],f16>) -> !torch.vtensor<[2,6],f16> {
  %int-1 = torch.constant.int -1
  %0 = torch.prim.ListConstruct %arg0, %arg1 : (!torch.vtensor<[2,3],f16>, !torch.vtensor<[2,3],f16>) -> !torch.list<vtensor>
  %1 = torch.aten.cat %0, %int-1 : !torch.list<vtensor>, !torch.int -> !torch.vtensor<[2,6],f16>
  return %1 : !torch.vtensor<[2,6],f16>
}

// CHECK-LABEL:   func.func @torch.aten.sin$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<2x3xf16>) -> tensor<2x3xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x3xf16>) -> tensor<2x3xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.sine"(%[[VAL_0]]) {layout_str = "Tensor"} : (tensor<2x3xf16>) -> tensor<2x3xf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Output"(%[[VAL_1]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x3xf16>) -> tensor<2x3xf16>
// CHECK:         return %[[VAL_2:.*]] : tensor<2x3xf16>
// CHECK: }

func.func @torch.aten.sin$basic(%arg0: !torch.vtensor<[2,3],f16>) -> !torch.vtensor<[2,3],f16> {
  %0 = torch.aten.sin %arg0 : !torch.vtensor<[2,3],f16> -> !torch.vtensor<[2,3],f16>
  return %0 : !torch.vtensor<[2,3],f16>
}

// CHECK-LABEL:   func.func @torch.aten.cos$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<2x3xf16>) -> tensor<2x3xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x3xf16>) -> tensor<2x3xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.cosine"(%[[VAL_0]]) {layout_str = "Tensor"} : (tensor<2x3xf16>) -> tensor<2x3xf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Output"(%[[VAL_1]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x3xf16>) -> tensor<2x3xf16>
// CHECK:         return %[[VAL_2:.*]] : tensor<2x3xf16>
// CHECK: }

func.func @torch.aten.cos$basic(%arg0: !torch.vtensor<[2,3],f16>) -> !torch.vtensor<[2,3],f16> {
  %0 = torch.aten.cos %arg0 : !torch.vtensor<[2,3],f16> -> !torch.vtensor<[2,3],f16>
  return %0 : !torch.vtensor<[2,3],f16>
}

// CHECK-LABEL:  func.func @torch.rpu.window$modal(
// CHECK-SAME:                                    %[[ARG_0:.*]]:  tensor<1x3xi32>) -> tuple<tensor<2691xi32>, tensor<1x10764x10764xf16>, tensor<1x10764x10764xf16>> {
// CHECK:          %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x3xi32>) -> tensor<1x3xi32>
// CHECK:          %window_index, %attention_mask, %full_window_mask = "tx8be.WindowAttentionIndexAndMask2D"(%[[VAL_0]]) {layout_str = "Unknown", seq_len = 10764 : i64, spatial_merge_size = 2 : i64, spatial_merge_unit = 4 : i64, vit_merger_window_size = 4 : i64, window_index_size = 2691 : i64} : (tensor<1x3xi32>) -> (tensor<2691xi32>, tensor<1x10764x10764xf16>, tensor<1x10764x10764xf16>)
// CHECK:          %[[VAL_1:.*]] = "tx8be.Tuple"(%window_index, %attention_mask, %full_window_mask) {input_nums = 3 : i64, layout_str = "Tuple"} : (tensor<2691xi32>, tensor<1x10764x10764xf16>, tensor<1x10764x10764xf16>) -> tuple<tensor<2691xi32>, tensor<1x10764x10764xf16>, tensor<1x10764x10764xf16>>
// CHECK:          %[[VAL_2:.*]] = "tx8be.Output"(%[[VAL_1]]) {layout_str = "Tuple", mem_scope = #tx8be<memscope_mode DDR>} : (tuple<tensor<2691xi32>, tensor<1x10764x10764xf16>, tensor<1x10764x10764xf16>>) -> tuple<tensor<2691xi32>, tensor<1x10764x10764xf16>, tensor<1x10764x10764xf16>>
// CHECK:          return %[[VAL_2]] : tuple<tensor<2691xi32>, tensor<1x10764x10764xf16>, tensor<1x10764x10764xf16>>
// CHECK:        }

func.func @torch.rpu.window$modal(%arg0: !torch.vtensor<[1],f16>, %arg1: !torch.vtensor<[1,3],si32>) -> (!torch.vtensor<[2691],si32>, !torch.vtensor<[1,10764,10764],f16>, !torch.vtensor<[1,10764,10764],f16>) {
  %int4 = torch.constant.int 4
  %int2 = torch.constant.int 2
  %int10764 = torch.constant.int 10764
  %int2691 = torch.constant.int 2691
  %window_index, %attention_mask, %full_window_mask = torch.rpu.get_window_index_and_mask2D_op %arg1, %int4, %int2, %int4, %arg0, %int10764, %int2691 : !torch.vtensor<[1,3],si32>, !torch.int, !torch.int, !torch.int, !torch.vtensor<[1],f16>, !torch.int, !torch.int -> !torch.vtensor<[2691],si32>, !torch.vtensor<[1,10764,10764],f16>, !torch.vtensor<[1,10764,10764],f16>
  return %window_index, %attention_mask, %full_window_mask : !torch.vtensor<[2691],si32>, !torch.vtensor<[1,10764,10764],f16>, !torch.vtensor<[1,10764,10764],f16>
}

// CHECK-LABEL:   func.func @torch.aten.gelu$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<1x2x16xf16>) -> tensor<1x2x16xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x2x16xf16>) -> tensor<1x2x16xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Gelu"(%[[VAL_0]]) {layout_str = "NTensor"} : (tensor<1x2x16xf16>) -> tensor<1x2x16xf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Output"(%[[VAL_1]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x2x16xf16>) -> tensor<1x2x16xf16>
// CHECK:         return %[[VAL_2:.*]] : tensor<1x2x16xf16>
// CHECK:  }

func.func @torch.aten.gelu$basic(%arg0: !torch.vtensor<[1,2,16],f16>) -> !torch.vtensor<[1,2,16],f16> {
  %str = torch.constant.str "none"
  %0 = torch.aten.gelu %arg0, %str : !torch.vtensor<[1,2,16],f16>, !torch.str -> !torch.vtensor<[1,2,16],f16>
  return %0 : !torch.vtensor<[1,2,16],f16>
}

// CHECK-LABEL:   func.func @torch.aten.conv3d$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<11520x3x2x14x14xf16>) -> tensor<11520x1280x1x1x1xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<11520x3x2x14x14xf16>) -> tensor<11520x3x2x14x14xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Constant"() {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>, values = dense_resource<torch_tensor_1280_3_2_14_14_torch.float16> : tensor<1280x3x2x14x14xf16>} : () -> tensor<1280x3x2x14x14xf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.None"() : () -> none
// CHECK:         %[[VAL_3:.*]] = "tx8be.None"() : () -> none
// CHECK:         %[[VAL_4:.*]] = "tx8be.Conv3dForward"(%[[VAL_0]], %[[VAL_1]], %[[VAL_2]], %[[VAL_3]]) {dilation = [1, 1, 1], group = 0 : i64, insert = [0, 0, 0], kernel_shape = [2, 14, 14], layout_str = "NCTHW-OITHW-NCTHW", pads = [0, 0, 0, 0, 0, 0], relu_en = false, sparse_en = false, strides = [2, 14, 14]} : (tensor<11520x3x2x14x14xf16>, tensor<1280x3x2x14x14xf16>, none, none) -> tensor<11520x1280x1x1x1xf16>
// CHECK:         %[[VAL_5:.*]] = "tx8be.Output"(%[[VAL_4]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<11520x1280x1x1x1xf16>) -> tensor<11520x1280x1x1x1xf16>
// CHECK:         return %[[VAL_5:.*]] : tensor<11520x1280x1x1x1xf16>
// CHECK:  }
func.func @torch.aten.conv3d$basic(%arg0: !torch.vtensor<[11520,3,2,14,14],f16>) -> !torch.vtensor<[11520,1280,1,1,1],f16> {
  %int1 = torch.constant.int 1
  %int0 = torch.constant.int 0
  %0 = torch.vtensor.literal(dense_resource<torch_tensor_1280_3_2_14_14_torch.float16> : tensor<1280x3x2x14x14xf16>) : !torch.vtensor<[1280,3,2,14,14],f16>
  %none = torch.constant.none
  %int2 = torch.constant.int 2
  %int14 = torch.constant.int 14
  %1 = torch.prim.ListConstruct %int2, %int14, %int14 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %2 = torch.prim.ListConstruct %int0, %int0, %int0 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %3 = torch.prim.ListConstruct %int1, %int1, %int1 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %4 = torch.aten.conv3d %arg0, %0, %none, %1, %2, %3, %int1 : !torch.vtensor<[11520,3,2,14,14],f16>, !torch.vtensor<[1280,3,2,14,14],f16>, !torch.none, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.int -> !torch.vtensor<[11520,1280,1,1,1],f16>
  return %4 : !torch.vtensor<[11520,1280,1,1,1],f16>
}

// CHECK-LABEL:   func.func @torch.aten.conv1d$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<1x8192x100xf16>) -> tensor<1x8192x103xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x8192x100xf16>) -> tensor<1x8192x100xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Constant"() {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>, values = dense_resource<torch_tensor_8192_1_4_torch.float16> : tensor<8192x1x4x1xf16>} : () -> tensor<8192x1x4x1xf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Reshape"(%[[VAL_0]]) {layout_str = "NTensor", target_shape = [1, 8192, 100, 1]} : (tensor<1x8192x100xf16>) -> tensor<1x8192x100x1xf16>
// CHECK:         %[[VAL_3:.*]] = "tx8be.None"() : () -> none
// CHECK:         %[[VAL_4:.*]] = "tx8be.None"() : () -> none
// CHECK:         %[[VAL_5:.*]] = "tx8be.DpConv2dForward"(%[[VAL_2]], %[[VAL_1]], %[[VAL_3]], %[[VAL_4]]) {dilation = [1, 1], group = 8192 : i64, insert = [0, 0], kernel_shape = [4, 1], layout_str = "NCHW-OIHW-NCHW", pads = [3, 3, 0, 0], relu_en = false, sparse_en = false, strides = [1, 1]} : (tensor<1x8192x100x1xf16>, tensor<8192x1x4x1xf16>, none, none) -> tensor<1x8192x103x1xf16>
// CHECK:         %[[VAL_6:.*]] = "tx8be.Reshape"(%[[VAL_5]]) {layout_str = "NTensor", target_shape = [1, 8192, 103, 1]} : (tensor<1x8192x103x1xf16>) -> tensor<1x8192x103xf16>
// CHECK:         %[[VAL_7:.*]] = "tx8be.Output"(%[[VAL_6]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x8192x103xf16>) -> tensor<1x8192x103xf16>
// CHECK:         return %[[VAL_7:.*]] : tensor<1x8192x103xf16>
// CHECK:  }
func.func @torch.aten.conv1d$basic(%arg0: !torch.vtensor<[1,8192,100],f16>) -> !torch.vtensor<[1,8192,103],f16> {
  %0 = torch.vtensor.literal(dense_resource<torch_tensor_8192_1_4_torch.float16> : tensor<8192x1x4xf16>) : !torch.vtensor<[8192,1,4],f16>
  %none = torch.constant.none
  %int1 = torch.constant.int 1
  %1 = torch.prim.ListConstruct %int1 : (!torch.int) -> !torch.list<int>
  %int3 = torch.constant.int 3
  %2 = torch.prim.ListConstruct %int3 : (!torch.int) -> !torch.list<int>
  %int1_0 = torch.constant.int 1
  %3 = torch.prim.ListConstruct %int1_0 : (!torch.int) -> !torch.list<int>
  %int8192 = torch.constant.int 8192
  %4 = torch.aten.conv1d %arg0, %0, %none, %1, %2, %3, %int8192 : !torch.vtensor<[1,8192,100],f16>, !torch.vtensor<[8192,1,4],f16>, !torch.none, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.int -> !torch.vtensor<[1,8192,103],f16>
  return %4 : !torch.vtensor<[1,8192,103],f16>
}

// CHECK-LABEL:   func.func @torch.aten.Softplus$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<3xf16>) -> tensor<3xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<3xf16>) -> tensor<3xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Softplus"(%[[VAL_0]]) {beta = 1 : i64, layout_str = "Tensor", threshold = 20 : i64} : (tensor<3xf16>) -> tensor<3xf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Output"(%[[VAL_1]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<3xf16>) -> tensor<3xf16>
// CHECK:         return %[[VAL_2:.*]] : tensor<3xf16>
// CHECK:  }
func.func @torch.aten.Softplus$basic(%arg0: !torch.vtensor<[3],f16>) -> !torch.vtensor<[3],f16> {
  %int1 = torch.constant.int 1
  %int20 = torch.constant.int 20
  %0 = torch.aten.softplus %arg0, %int1, %int20 : !torch.vtensor<[3],f16>, !torch.int, !torch.int -> !torch.vtensor<[3],f16>
  return %0 : !torch.vtensor<[3],f16>
}

// CHECK-LABEL:   func.func @torch.aten.mul.Scalar$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<2x3xf16>) -> tensor<2x3xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x3xf16>) -> tensor<2x3xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Constant"() {layout_str = "Unknown", mem_scope = #tx8be<memscope_mode DDR>, values = dense<2.500000e+00> : tensor<1xf32>} : () -> tensor<1xf32>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Convert"(%[[VAL_0]]) {layout_str = "Unknown", rndMode = 0 : i64} : (tensor<2x3xf16>) -> tensor<2x3xf32>
// CHECK:         %[[VAL_3:.*]] = "tx8be.mul"(%[[VAL_2]], %[[VAL_1]]) {layout_str = "Tensor"} : (tensor<2x3xf32>, tensor<1xf32>) -> tensor<2x3xf32>
// CHECK:         %[[VAL_4:.*]] = "tx8be.Convert"(%[[VAL_3]]) {layout_str = "Tensor", rndMode = 0 : i64} : (tensor<2x3xf32>) -> tensor<2x3xf16>
// CHECK:         %[[VAL_5:.*]] = "tx8be.Output"(%[[VAL_4]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x3xf16>) -> tensor<2x3xf16>
// CHECK:         return %[[VAL_5:.*]] : tensor<2x3xf16>
// CHECK:  }
func.func @torch.aten.mul.Scalar$basic(%arg0: !torch.vtensor<[2,3],f16>) -> !torch.vtensor<[2,3],f16> {
  %float2.500000e00 = torch.constant.float 2.500000e+00
  %0 = torch.aten.mul.Scalar %arg0, %float2.500000e00 : !torch.vtensor<[2,3],f16>, !torch.float -> !torch.vtensor<[2,3],f16>
  return %0 : !torch.vtensor<[2,3],f16>
}

// CHECK-LABEL:   func.func @torch.aten.div.Scalar$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<2x3xf16>) -> tensor<2x3xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x3xf16>) -> tensor<2x3xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Constant"() {layout_str = "Unknown", mem_scope = #tx8be<memscope_mode DDR>, values = dense<2.500000e+00> : tensor<1xf32>} : () -> tensor<1xf32>
// CHECK:         %[[VAL_2:.*]] = "tx8be.div"(%[[VAL_0]], %[[VAL_1]]) {layout_str = "Tensor"} : (tensor<2x3xf16>, tensor<1xf32>) -> tensor<2x3xf16>
// CHECK:         %[[VAL_3:.*]] = "tx8be.Output"(%[[VAL_2]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x3xf16>) -> tensor<2x3xf16>
// CHECK:         return %[[VAL_3:.*]] : tensor<2x3xf16>
// CHECK:  }
func.func @torch.aten.div.Scalar$basic(%arg0: !torch.vtensor<[2,3],f16>) -> !torch.vtensor<[2,3],f16> {
  %float2.500000e00 = torch.constant.float 2.500000e+00
  %0 = torch.aten.div.Scalar %arg0, %float2.500000e00 : !torch.vtensor<[2,3],f16>, !torch.float -> !torch.vtensor<[2,3],f16>
  return %0 : !torch.vtensor<[2,3],f16>
}

// CHECK-LABEL:   func.func @torch.aten.slice.Tensor$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<1x8x16x32xf16>) -> tensor<1x8x12x32xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x8x16x32xf16>) -> tensor<1x8x16x32xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.slice"(%[[VAL_0]]) {limit_indices = [1, 8, 14, 32], start_indices = [0, 0, 2, 0], strides = [1, 1, 1, 1]} : (tensor<1x8x16x32xf16>) -> tensor<1x8x12x32xf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Output"(%[[VAL_1]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x8x12x32xf16>) -> tensor<1x8x12x32xf16>
// CHECK:         return %[[VAL_2:.*]] : tensor<1x8x12x32xf16>
// CHECK:  }

func.func @torch.aten.slice.Tensor$basic(%arg0: !torch.vtensor<[1,8,16,32],f16>) -> !torch.vtensor<[1,8,12,32],f16> {
  %int2 = torch.constant.int 2
  %int14 = torch.constant.int 14
  %int1 = torch.constant.int 1
  %0 = torch.aten.slice.Tensor %arg0, %int2, %int2, %int14, %int1 : !torch.vtensor<[1,8,16,32],f16>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[1,8,12,32],f16>
  return %0 : !torch.vtensor<[1,8,12,32],f16>
}

// CHECK-LABEL:   func.func @torch.aten.slice.Tensor2$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<1x6144x512xf16>) -> tensor<1x6144x4xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0:.*]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x6144x512xf16>) -> tensor<1x6144x512xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Constant"() {layout_str = "Unknown", mem_scope = #tx8be<memscope_mode DDR>, values = dense<0> : tensor<1xi64>} : () -> tensor<1xi64>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Constant"() {layout_str = "Unknown", mem_scope = #tx8be<memscope_mode DDR>, values = dense<0> : tensor<1xi64>} : () -> tensor<1xi64>
// CHECK:         %[[VAL_3:.*]] = "tx8be.Constant"() {layout_str = "Unknown", mem_scope = #tx8be<memscope_mode DDR>, values = dense<-1> : tensor<1xi64>} : () -> tensor<1xi64>
// CHECK:         %[[VAL_4:.*]] = "tx8be.DynamicSlice"(%[[VAL_0:.*]], %[[VAL_1:.*]], %[[VAL_2:.*]], %[[VAL_3:.*]]) {layout_str = "NTensor", slice_sizes = [1, 6144, 4]} : (tensor<1x6144x512xf16>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<1x6144x4xf16>
// CHECK:         %[[VAL_5:.*]] = "tx8be.Output"(%[[VAL_4:.*]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x6144x4xf16>) -> tensor<1x6144x4xf16>
// CHECK:         return %[[VAL_5:.*]] : tensor<1x6144x4xf16>
// CHECK:  }

func.func @torch.aten.slice.Tensor2$basic(%arg0: !torch.vtensor<[1,6144,512],f16>) -> !torch.vtensor<[1,6144,4],f16> {
    %int512 = torch.constant.int 512
    %int-4 = torch.constant.int -4
    %int2 = torch.constant.int 2
    %int1 = torch.constant.int 1
    %0 = torch.aten.slice.Tensor %arg0, %int2, %int-4, %int512, %int1 : !torch.vtensor<[1,6144,512],f16>, !torch.int, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[1,6144,4],f16>
    return %0 : !torch.vtensor<[1,6144,4],f16>
  }


// CHECK-LABEL:   func.func @torch.aten.index.Tensor$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<100x64xf16>, %[[ARG_1:.*]]: tensor<2xi64>) -> tensor<2x64xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<100x64xf16>) -> tensor<100x64xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Input"(%[[ARG_1]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2xi64>) -> tensor<2xi64>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Convert"(%[[VAL_1]]) {layout_str = "Unknown", rndMode = 0 : i64} : (tensor<2xi64>) -> tensor<2xi32>
// CHECK:         %[[VAL_3:.*]] = "tx8be.None"() : () -> none
// CHECK:         %[[VAL_4:.*]] = "tx8be.gather"(%[[VAL_0]], %[[VAL_3]], %[[VAL_2]], %[[VAL_2]]) {dimension_numbers = #tx8be.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, gather_type = 0 : i32, indices_are_sorted = false, layout_str = "Unknown", slice_sizes = dense<[1, 64]> : tensor<2xi64>} : (tensor<100x64xf16>, none, tensor<2xi32>, tensor<2xi32>) -> tensor<2x64xf16>
// CHECK:         %[[VAL_5:.*]] = "tx8be.Output"(%[[VAL_4]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x64xf16>) -> tensor<2x64xf16>
// CHECK:         return %[[VAL_5:.*]] : tensor<2x64xf16>
// CHECK:  }

func.func @torch.aten.index.Tensor$basic(%arg0: !torch.vtensor<[100,64],f16>, %arg1: !torch.vtensor<[2],si64>) -> !torch.vtensor<[2,64],f16> {
  %0 = torch.prim.ListConstruct %arg1 : (!torch.vtensor<[2],si64>) -> !torch.list<optional<vtensor>>
  %1 = torch.aten.index.Tensor %arg0, %0 : !torch.vtensor<[100,64],f16>, !torch.list<optional<vtensor>> -> !torch.vtensor<[2,64],f16>
  return %1 : !torch.vtensor<[2,64],f16>
}

// CHECK-LABEL:   func.func @torch.aten.index.Tensor2$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<100x100x64xf16>,  %[[ARG_1:.*]]: tensor<2xi64>) -> tensor<2x100x64xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<100x100x64xf16>) -> tensor<100x100x64xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Input"(%[[ARG_1]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2xi64>) -> tensor<2xi64>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Convert"(%[[VAL_1]]) {layout_str = "Unknown", rndMode = 0 : i64} : (tensor<2xi64>) -> tensor<2xi32>
// CHECK:         %[[VAL_3:.*]] = "tx8be.None"() : () -> none
// CHECK:         %[[VAL_4:.*]] = "tx8be.gather"(%[[VAL_0]], %[[VAL_3]], %[[VAL_2]], %[[VAL_2]]) {dimension_numbers = #tx8be.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, gather_type = 0 : i32, indices_are_sorted = false, layout_str = "Unknown", slice_sizes = dense<[1, 64]> : tensor<2xi64>} : (tensor<100x100x64xf16>, none, tensor<2xi32>, tensor<2xi32>) -> tensor<2x100x64xf16>
// CHECK:         %[[VAL_5:.*]] = "tx8be.Output"(%[[VAL_4]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x100x64xf16>) -> tensor<2x100x64xf16>
// CHECK:         return %[[VAL_5:.*]] : tensor<2x100x64xf16>
// CHECK:  }

func.func @torch.aten.index.Tensor2$basic(%arg0: !torch.vtensor<[100,100,64],f16>, %arg1: !torch.vtensor<[2],si64>) -> !torch.vtensor<[2,100,64],f16> {
    %0 = torch.prim.ListConstruct %arg1 : (!torch.vtensor<[2],si64>) -> !torch.list<optional<vtensor>>
    %1 = torch.aten.index.Tensor %arg0, %0 : !torch.vtensor<[100,100,64],f16>, !torch.list<optional<vtensor>> -> !torch.vtensor<[2,100,64],f16>
    return %1 : !torch.vtensor<[2,100,64],f16>
}

// CHECK-LABEL:   func.func @torch.aten.rsqrt$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<2x3xf16>) -> tensor<2x3xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x3xf16>) -> tensor<2x3xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Rsqrt"(%[[VAL_0]]) {layout_str = "Tensor"} : (tensor<2x3xf16>) -> tensor<2x3xf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Output"(%[[VAL_1]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x3xf16>) -> tensor<2x3xf16>
// CHECK:         return %[[VAL_2:.*]] : tensor<2x3xf16>
// CHECK:  }
func.func @torch.aten.rsqrt$basic(%arg0: !torch.vtensor<[2,3],f16>) -> !torch.vtensor<[2,3],f16> {
  %0 = torch.aten.rsqrt %arg0 : !torch.vtensor<[2,3],f16> -> !torch.vtensor<[2,3],f16>
  return %0 : !torch.vtensor<[2,3],f16>
}

// CHECK-LABEL:   func.func @torch.aten.exp$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<2x3xf16>) -> tensor<2x3xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x3xf16>) -> tensor<2x3xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Exp"(%[[VAL_0]]) {layout_str = "Tensor"} : (tensor<2x3xf16>) -> tensor<2x3xf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Output"(%[[VAL_1]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x3xf16>) -> tensor<2x3xf16>
// CHECK:         return %[[VAL_2:.*]] : tensor<2x3xf16>
// CHECK:  }
func.func @torch.aten.exp$basic(%arg0: !torch.vtensor<[2,3],f16>) -> !torch.vtensor<[2,3],f16> {
  %0 = torch.aten.exp %arg0 : !torch.vtensor<[2,3],f16> -> !torch.vtensor<[2,3],f16>
  return %0 : !torch.vtensor<[2,3],f16>
}

// CHECK-LABEL:   func.func @torch.aten.neg$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<2x3xf16>) -> tensor<2x3xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x3xf16>) -> tensor<2x3xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Negate"(%[[VAL_0]]) {layout_str = "Tensor"} : (tensor<2x3xf16>) -> tensor<2x3xf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Output"(%[[VAL_1]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x3xf16>) -> tensor<2x3xf16>
// CHECK:         return %[[VAL_2:.*]] : tensor<2x3xf16>
// CHECK:  }
func.func @torch.aten.neg$basic(%arg0: !torch.vtensor<[2,3],f16>) -> !torch.vtensor<[2,3],f16> {
  %0 = torch.aten.neg %arg0 : !torch.vtensor<[2,3],f16> -> !torch.vtensor<[2,3],f16>
  return %0 : !torch.vtensor<[2,3],f16>
}

// CHECK-LABEL:   func.func @torch.aten.add.Scalar$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<2x3xf16>) -> tensor<2x3xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x3xf16>) -> tensor<2x3xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Constant"() {layout_str = "Unknown", mem_scope = #tx8be<memscope_mode DDR>, values = dense<2.500000e+00> : tensor<1xf32>} : () -> tensor<1xf32>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Convert"(%[[VAL_0]]) {layout_str = "Unknown", rndMode = 0 : i64} : (tensor<2x3xf16>) -> tensor<2x3xf32>
// CHECK:         %[[VAL_3:.*]] = "tx8be.add"(%[[VAL_2]], %[[VAL_1]]) {layout_str = "Tensor"} : (tensor<2x3xf32>, tensor<1xf32>) -> tensor<2x3xf32>
// CHECK:         %[[VAL_4:.*]] = "tx8be.Convert"(%[[VAL_3]]) {layout_str = "Unknown", rndMode = 0 : i64} : (tensor<2x3xf32>) -> tensor<2x3xf16>
// CHECK:         %[[VAL_5:.*]] = "tx8be.Output"(%[[VAL_4]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x3xf16>) -> tensor<2x3xf16>
// CHECK:         return %[[VAL_5:.*]] : tensor<2x3xf16>
// CHECK:  }
func.func @torch.aten.add.Scalar$basic(%arg0: !torch.vtensor<[2,3],f16>) -> !torch.vtensor<[2,3],f16> {
  %float2.500000e00 = torch.constant.float 2.500000e+00
  %int1 = torch.constant.int 1
  %0 = torch.aten.add.Scalar %arg0, %float2.500000e00, %int1 : !torch.vtensor<[2,3],f16>, !torch.float, !torch.int -> !torch.vtensor<[2,3],f16>
  return %0 : !torch.vtensor<[2,3],f16>
}

// CHECK-LABEL:   func.func @torch.aten.to.dtype$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<2x3xbf16>) -> tensor<2x3xf32> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0:.*]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x3xbf16>) -> tensor<2x3xbf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Convert"(%[[VAL_0:.*]]) {layout_str = "Unknown", rndMode = 0 : i64} : (tensor<2x3xbf16>) -> tensor<2x3xf32>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Output"(%[[VAL_1:.*]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x3xf32>) -> tensor<2x3xf32>
// CHECK:         return %[[VAL_2:.*]] : tensor<2x3xf32>
// CHECK:  }

func.func @torch.aten.to.dtype$basic(%arg0: !torch.vtensor<[2,3],bf16>) -> !torch.vtensor<[2,3],f32> {
  %int6 = torch.constant.int 6
  %false = torch.constant.bool false
  %none = torch.constant.none
  %0 = torch.aten.to.dtype %arg0, %int6, %false, %false, %none : !torch.vtensor<[2,3],bf16>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[2,3],f32>
  return %0 : !torch.vtensor<[2,3],f32>
}

// CHECK-LABEL:   func.func @torch.aten.to.dtype2$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<2x3xf32>) -> tensor<2x3xbf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0:.*]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x3xf32>) -> tensor<2x3xf32>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Convert"(%[[VAL_0:.*]]) {layout_str = "Unknown", rndMode = 0 : i64} : (tensor<2x3xf32>) -> tensor<2x3xbf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Output"(%[[VAL_1:.*]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x3xbf16>) -> tensor<2x3xbf16>
// CHECK:         return %[[VAL_2:.*]] : tensor<2x3xbf16>
// CHECK:  }

func.func @torch.aten.to.dtype2$basic(%arg0: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],bf16> {
  %int15 = torch.constant.int 15
  %false = torch.constant.bool false
  %none = torch.constant.none
  %0 = torch.aten.to.dtype %arg0, %int15, %false, %false, %none : !torch.vtensor<[2,3],f32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[2,3],bf16>
  return %0 : !torch.vtensor<[2,3],bf16>
}

// CHECK-LABEL:   func.func @torch.aten.layer.Norm$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<8x40x128xf16>) -> tensor<8x40x128xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<8x40x128xf16>) -> tensor<8x40x128xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Constant"() {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>, values = dense_resource<torch_tensor_128_torch.float16_1> : tensor<128xf16>} : () -> tensor<128xf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Constant"() {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>, values = dense_resource<torch_tensor_128_torch.float16> : tensor<128xf16>} : () -> tensor<128xf16>
// CHECK:         %[[VAL_3:.*]] = "tx8be.Constant"() {layout_str = "Unknown", mem_scope = #tx8be<memscope_mode DDR>, values = dense<9.99999974E-6> : tensor<1xf32>} : () -> tensor<1xf32>
// CHECK:         %[[VAL_4:.*]] = "tx8be.LayerNorm"(%[[VAL_0]], %[[VAL_2]], %[[VAL_3]], %[[VAL_1]]) {layout_str = "NTensor", norm_size = -1 : i64} : (tensor<8x40x128xf16>, tensor<128xf16>, tensor<1xf32>, tensor<128xf16>) -> tensor<8x40x128xf16>
// CHECK:         %[[VAL_5:.*]] = "tx8be.Output"(%[[VAL_4]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<8x40x128xf16>) -> tensor<8x40x128xf16>
// CHECK:         return %[[VAL_5:.*]] : tensor<8x40x128xf16>
// CHECK:  }
func.func @torch.aten.layer.Norm$basic(%arg0: !torch.vtensor<[8,40,128],f16>) -> !torch.vtensor<[8,40,128],f16> {
    %true = torch.constant.bool true
    %float1.000000e-05 = torch.constant.float 1.000000e-05
    %0 = torch.vtensor.literal(dense_resource<torch_tensor_128_torch.float16_1> : tensor<128xf16>) : !torch.vtensor<[128],f16>
    %1 = torch.vtensor.literal(dense_resource<torch_tensor_128_torch.float16> : tensor<128xf16>) : !torch.vtensor<[128],f16>
    %int128 = torch.constant.int 128
    %2 = torch.prim.ListConstruct %int128 : (!torch.int) -> !torch.list<int>
    %3 = torch.aten.layer_norm %arg0, %2, %1, %0, %float1.000000e-05, %true : !torch.vtensor<[8,40,128],f16>, !torch.list<int>, !torch.vtensor<[128],f16>, !torch.vtensor<[128],f16>, !torch.float, !torch.bool -> !torch.vtensor<[8,40,128],f16>
    return %3 : !torch.vtensor<[8,40,128],f16>
}

// CHECK-LABEL:   func.func @torch.rpu.interleaved_rope$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<3x16x128xf16>) -> tensor<16x128xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0:.*]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<3x16x128xf16>) -> tensor<3x16x128xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.InterLeavedRope"(%[[VAL_0:.*]]) {layout_str = "Tensor", sections = [16, 24, 24]} : (tensor<3x16x128xf16>) -> tensor<16x128xf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Output"(%[[VAL_1:.*]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<16x128xf16>) -> tensor<16x128xf16>
// CHECK:         return %[[VAL_2:.*]] : tensor<16x128xf16>
// CHECK:   }

func.func @torch.rpu.interleaved_rope$basic(%arg0: !torch.vtensor<[3,16,128],f16>) -> !torch.vtensor<[16,128],f16> {
    %int16 = torch.constant.int 16
    %int24 = torch.constant.int 24
    %0 = torch.prim.ListConstruct %int16, %int24, %int24 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
    %1 = torch.rpu.interleaved_rope_op %arg0, %0 : !torch.vtensor<[3,16,128],f16>, !torch.list<int> -> !torch.vtensor<[16,128],f16>
    return %1 : !torch.vtensor<[16,128],f16>
}

// CHECK-LABEL:   func.func @torch.rpu.matrix_inv$basic(
// CHECK-SAME:                                        %[[ARG_0:.*]]: tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16> {
// CHECK:           %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16>
// CHECK:           %[[VAL_1:.*]] = "tx8be.MatrixInv"(%[[VAL_0]]) {layout_str = "NTensor"} : (tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16>
// CHECK:           %[[VAL_2:.*]] = "tx8be.Output"(%[[VAL_1]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x16x4x4xf16>) -> tensor<1x16x4x4xf16>
// CHECK:           return %[[VAL_2:.*]] : tensor<1x16x4x4xf16>
// CHECK:         }
func.func @torch.rpu.matrix_inv$basic(%arg0: !torch.vtensor<[1,16,4,4],f16>) -> !torch.vtensor<[1,16,4,4],f16> {
  %1 = torch.rpu.matrix_inv_op %arg0: !torch.vtensor<[1,16,4,4],f16> -> !torch.vtensor<[1,16,4,4],f16>
  return %1 : !torch.vtensor<[1,16,4,4],f16>
}

// CHECK-LABEL:   func.func @torch.rpu.fuesd_topk_op$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<1x1x256xbf16>) -> tuple<tensor<1x1x8xbf16>, tensor<1x1x8xi32>> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x1x256xbf16>) -> tensor<1x1x256xbf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Constant"() {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>, values = dense_resource<torch_tensor_256_torch.float32> : tensor<256xf32>} : () -> tensor<256xf32>
// CHECK:         %[[VAL_2:.*]] = "tx8be.None"() : () -> none
// CHECK:         %[[VAL_3:.*]] = "tx8be.None"() : () -> none
// CHECK:         %[[VAL_4:.*]] = "tx8be.None"() : () -> none
// CHECK:         %[[VAL_5:.*]] = "tx8be.Constant"() {layout_str = "Unknown", mem_scope = #tx8be<memscope_mode DDR>, values = dense<1.000000e+00> : tensor<1xf32>} : () -> tensor<1xf32>
// CHECK:         %[[WEIGHTS:.*]], %[[INDICES:.*]] = "tx8be.FusedTopK"(%[[VAL_0]], %[[VAL_2]], %[[VAL_3]], %[[VAL_4]], %[[VAL_5]]) {layout_str = "Unknown", topk = 8 : i64} : (tensor<1x1x256xbf16>, none, none, none, tensor<1xf32>) -> (tensor<1x1x8xbf16>, tensor<1x1x8xi32>)
// CHECK:         %[[VAL_6:.*]] = "tx8be.Tuple"(%[[WEIGHTS]], %[[INDICES]]) {input_nums = 2 : i64, layout_str = "Tuple"} : (tensor<1x1x8xbf16>, tensor<1x1x8xi32>) -> tuple<tensor<1x1x8xbf16>, tensor<1x1x8xi32>>
// CHECK:         %[[VAL_7:.*]] = "tx8be.Output"(%[[VAL_6]]) {layout_str = "Tuple", mem_scope = #tx8be<memscope_mode DDR>} : (tuple<tensor<1x1x8xbf16>, tensor<1x1x8xi32>>) -> tuple<tensor<1x1x8xbf16>, tensor<1x1x8xi32>>
// CHECK:         return %[[VAL_7]] : tuple<tensor<1x1x8xbf16>, tensor<1x1x8xi32>>
// CHECK: }

func.func @torch.rpu.fuesd_topk_op$basic(%arg0: !torch.vtensor<[1,1,256],bf16>) -> (!torch.vtensor<[1,1,8],bf16>, !torch.vtensor<[1,1,8],si32>) {
  %0 = torch.vtensor.literal(dense_resource<torch_tensor_256_torch.float32> : tensor<256xf32>) : !torch.vtensor<[256],f32>
  %int8 = torch.constant.int 8
  %none = torch.constant.none
  %float1 = torch.constant.float 1.0
  %result0, %result1 = torch.rpu.fused_topk_op %arg0, %int8, %none, %none, %none, %float1 : !torch.vtensor<[1,1,256],bf16>, !torch.int, !torch.none, !torch.none, !torch.none, !torch.float -> !torch.vtensor<[1,1,8],bf16>, !torch.vtensor<[1,1,8],si32>
  return %result0, %result1 : !torch.vtensor<[1,1,8],bf16>, !torch.vtensor<[1,1,8],si32>
}

// CHECK-LABEL:    func.func @torch.rpu.scatter_update_op$basic(
// CHECK-SAME:     %[[ARG_0:.*]]: tensor<1x16x128x128xf32>, %[[ARG_1:.*]]: tensor<1xi64>, %[[ARG_2:.*]]: tensor<1x16x128x128xf32>) -> tensor<1x16x128x128xf32> {
// CHECK:          %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0:.*]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x16x128x128xf32>) -> tensor<1x16x128x128xf32>
// CHECK:          %[[VAL_1:.*]] = "tx8be.Input"(%[[ARG_1:.*]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1xi64>) -> tensor<1xi64>
// CHECK:          %[[VAL_2:.*]] = "tx8be.Input"(%[[ARG_2:.*]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x16x128x128xf32>) -> tensor<1x16x128x128xf32>
// CHECK:          %[[VAL_3:.*]] = "tx8be.scatter"(%[[VAL_0:.*]], %[[VAL_1:.*]], %[[VAL_2:.*]]) {computute_type = 1 : i64, index_vector_dim = 1 : i64, indices_are_sorted = false, inserted_Window_dims = [0], layout_str = "NTensor", scatter_dims_to_operand_dims = [0], unique_indices = false, update_window_dims = [1, 2, 3]} : (tensor<1x16x128x128xf32>, tensor<1xi64>, tensor<1x16x128x128xf32>) -> tensor<1x16x128x128xf32>
// CHECK:          %[[VAL_4:.*]] = "tx8be.Output"(%[[VAL_3:.*]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x16x128x128xf32>) -> tensor<1x16x128x128xf32>
// CHECK:          return %[[VAL_4:.*]] : tensor<1x16x128x128xf32>
// CHECK:   }

func.func @torch.rpu.scatter_update_op$basic(%arg0: !torch.vtensor<[1,16,128,128],f32>, %arg1: !torch.vtensor<[1],si64>, %arg2: !torch.vtensor<[1,16,128,128],f32>) -> !torch.vtensor<[1,16,128,128],f32> {
    %int0 = torch.constant.int 0
    %0 = torch.rpu.scatter_update_op %arg0, %arg1, %arg2, %int0 : !torch.vtensor<[1,16,128,128],f32>, !torch.vtensor<[1],si64>, !torch.vtensor<[1,16,128,128],f32>, !torch.int -> !torch.vtensor<[1,16,128,128],f32>
    return %0 : !torch.vtensor<[1,16,128,128],f32>
}

// CHECK-LABEL:   func.func @torch.aten.clamp$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<2x4x6x8xi32>) -> tensor<2x4x6x8xi32> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x4x6x8xi32>) -> tensor<2x4x6x8xi32>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Constant"() {mem_scope = #tx8be<memscope_mode DDR>, values = dense<-2147483648> : tensor<2x4x6x8xi32>} : () -> tensor<2x4x6x8xi32>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Constant"() {mem_scope = #tx8be<memscope_mode DDR>, values = dense<2> : tensor<2x4x6x8xi32>} : () -> tensor<2x4x6x8xi32>
// CHECK:         %[[VAL_3:.*]] = "tx8be.Clamp"(%[[VAL_1]], %[[VAL_0]], %[[VAL_2]]) {layout_str = "NTensor"} : (tensor<2x4x6x8xi32>, tensor<2x4x6x8xi32>, tensor<2x4x6x8xi32>) -> tensor<2x4x6x8xi32>
// CHECK:         %[[VAL_4:.*]] = "tx8be.Output"(%[[VAL_3]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x4x6x8xi32>) -> tensor<2x4x6x8xi32>
// CHECK:         return %[[VAL_4:.*]] : tensor<2x4x6x8xi32>
// CHECK:  }
func.func @torch.aten.clamp$basic(%arg0: !torch.vtensor<[2,4,6,8],si32>) -> !torch.vtensor<[2,4,6,8],si32> {
  %none = torch.constant.none
  %int2 = torch.constant.int 2
  %0 = torch.aten.clamp %arg0, %none, %int2 : !torch.vtensor<[2,4,6,8],si32>, !torch.none, !torch.int -> !torch.vtensor<[2,4,6,8],si32>
  return %0 : !torch.vtensor<[2,4,6,8],si32>
}

// CHECK-LABEL:   func.func @torch.aten.cumsum$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<128x1024xf16>) -> tensor<128x1024xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<128x1024xf16>) -> tensor<128x1024xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.CumSum"(%[[VAL_0]]) {axis = 1 : i64, layout_str = "Tensor"} : (tensor<128x1024xf16>) -> tensor<128x1024xf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Output"(%[[VAL_1]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<128x1024xf16>) -> tensor<128x1024xf16>
// CHECK:         return %[[VAL_2:.*]] : tensor<128x1024xf16>
// CHECK:  }
func.func @torch.aten.cumsum$basic(%arg0: !torch.vtensor<[128,1024],f16>) -> !torch.vtensor<[128,1024],f16> {
  %int1 = torch.constant.int 1
  %none = torch.constant.none
  %0 = torch.aten.cumsum %arg0, %int1, %none : !torch.vtensor<[128,1024],f16>, !torch.int, !torch.none -> !torch.vtensor<[128,1024],f16>
    return %0 : !torch.vtensor<[128,1024],f16>
}


// CHECK-LABEL:   func.func @torch.aten.constant_pad_nd$basic(
// CHECK-SAME:                                        %[[ARG_0:.*]]: tensor<1x8x5x128xf16>) -> tensor<1x8x5x129xf16> {
// CHECK:           %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x8x5x128xf16>) -> tensor<1x8x5x128xf16>
// CHECK:           %[[VAL_1:.*]] = "tx8be.ConstantPad"(%[[VAL_0]]) {axis = 3 : i32, layout_str = "Unknown", length = 129 : i32} : (tensor<1x8x5x128xf16>) -> tensor<1x8x5x129xf16>
// CHECK:           %[[VAL_2:.*]] = "tx8be.Output"(%[[VAL_1]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x8x5x129xf16>) -> tensor<1x8x5x129xf16>
// CHECK:           return %[[VAL_2:.*]] : tensor<1x8x5x129xf16>
// CHECK:         }
func.func @torch.aten.constant_pad_nd$basic(%arg0: !torch.vtensor<[1,8,5,128],f16>) -> !torch.vtensor<[1,8,5,129],f16> {
  %float0.000000e00 = torch.constant.float 0.000000e+00
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %0 = torch.prim.ListConstruct %int0, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.aten.constant_pad_nd %arg0, %0, %float0.000000e00 : !torch.vtensor<[1,8,5,128],f16>, !torch.list<int>, !torch.float -> !torch.vtensor<[1,8,5,129],f16>
  return %1 : !torch.vtensor<[1,8,5,129],f16>
}

// CHECK-LABEL: func.func @torch.rpu.pagew_op$basic(
// CHECK-SAME:  %[[ARG_0:.*]]: tensor<16x32x128x128xf32>, %[[ARG_1:.*]]: tensor<16x1xi64>, %[[ARG_2:.*]]: tensor<16x32x128x128xf32>) -> tensor<16x32x128x128xf32> {
// CHECK:    %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<16x32x128x128xf32>) -> tensor<16x32x128x128xf32>
// CHECK:    %[[VAL_1:.*]] = "tx8be.Input"(%[[ARG_1]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<16x1xi64>) -> tensor<16x1xi64>
// CHECK:    %[[VAL_2:.*]] = "tx8be.Input"(%[[ARG_2]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<16x32x128x128xf32>) -> tensor<16x32x128x128xf32>
// CHECK:    %[[VAL_3:.*]] = "tx8be.None"() : () -> none
// CHECK:    %[[VAL_4:.*]] = "tx8be.PageW"(%[[VAL_0:.*]], %[[VAL_1:.*]], %[[VAL_2:.*]], %[[VAL_3:.*]]) {block_size = 128 : i64, indices_are_sorted = false, inserted_window_dims = [0], is_kv_cache_cx = false, layout_str = "Unknown", mode = 1 : i64, unique_indices = false} : (tensor<16x32x128x128xf32>, tensor<16x1xi64>, tensor<16x32x128x128xf32>, none) -> tensor<16x32x128x128xf32>
// CHECK:    %[[VAL_5:.*]] = "tx8be.Output"(%[[VAL_4:.*]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<16x32x128x128xf32>) -> tensor<16x32x128x128xf32>
// CHECK:    return %[[VAL_5:.*]] : tensor<16x32x128x128xf32>
// CHECK:  }

func.func @torch.rpu.pagew_op$basic(%arg0: !torch.vtensor<[16,32,128,128],f32>, %arg1: !torch.vtensor<[16,1],si64>, %arg2: !torch.vtensor<[16,32,128,128],f32>) -> !torch.vtensor<[16,32,128,128],f32> {
    %0 = torch.rpu.pagew_op %arg0, %arg1, %arg2 : !torch.vtensor<[16,32,128,128],f32>, !torch.vtensor<[16,1],si64>, !torch.vtensor<[16,32,128,128],f32> -> !torch.vtensor<[16,32,128,128],f32>
    return %0 : !torch.vtensor<[16,32,128,128],f32>
}

// CHECK-LABEL: @torch.aten.narrow$basic(
// CHECK-SAME:  %[[ARG_0:.*]]: tensor<1x32x128xf16>, %[[ARG_1:.*]]: tensor<1xi64>, %[[ARG_2:.*]]: tensor<1xi64>, %[[ARG_3:.*]]: tensor<1xi64>) -> tensor<1x32x128xf16> {
// CHECK:   %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x32x128xf16>) -> tensor<1x32x128xf16>
// CHECK:   %[[VAL_1:.*]] = "tx8be.Input"(%[[ARG_1]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1xi64>) -> tensor<1xi64>
// CHECK:   %[[VAL_2:.*]] = "tx8be.Input"(%[[ARG_2]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1xi64>) -> tensor<1xi64>
// CHECK:   %[[VAL_3:.*]] = "tx8be.Input"(%[[ARG_3]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1xi64>) -> tensor<1xi64>
// CHECK:   %[[VAL_4:.*]] = "tx8be.GatherSliceLen"(%[[VAL_0:.*]], %[[VAL_3:.*]], %[[VAL_1:.*]], %[[VAL_2:.*]]) {dimension_numbers = #tx8be.gather<offset_dims = [1], collapsed_slice_dims = [2], start_index_map = [0], index_vector_dim = 1>, gather_type = 1 : i32, layout_str = "Unknown", slice_sizes = dense<1> : tensor<1xi64>} : (tensor<1x32x128xf16>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<1x32x128xf16>
// CHECK:   %[[VAL_5:.*]] = "tx8be.Output"(%4) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x32x128xf16>) -> tensor<1x32x128xf16>
// CHECK:   return %[[VAL_5:.*]] : tensor<1x32x128xf16>
// CHECK: }


func.func @torch.aten.narrow$basic(%arg0: !torch.vtensor<[1,32,128],f16>, %arg1: !torch.vtensor<[1],si64>, %arg2: !torch.vtensor<[1],si64>, %arg3: !torch.vtensor<[1],si64>) -> !torch.vtensor<[1,32,128],f16> {
  %int2 = torch.constant.int 2
  %0 = torch.rpu.narrow_op %arg0, %int2, %arg1, %arg2, %arg3 : !torch.vtensor<[1,32,128],f16>, !torch.int, !torch.vtensor<[1],si64>, !torch.vtensor<[1],si64>, !torch.vtensor<[1],si64> -> !torch.vtensor<[1,32,128],f16>
  return %0 : !torch.vtensor<[1,32,128],f16>
}


// CHECK-LABEL: func.func @torch.rpu.paged_attn_score_topk_op$basic(
// CHECK-SAME:  %[[ARG0:.*]]: tensor<1x1x32x64xbf16>, %[[ARG1:.*]]: tensor<64x256x64xbf16>, %[[ARG2:.*]]: tensor<1x1x32xbf16>, %[[ARG3:.*]]: tensor<1x64xi64>, %[[ARG4:.*]]: tensor<1x1xi64>, %[[ARG5:.*]]: tensor<1x1xi64>, %[[ARG6:.*]]: tensor<1x64x1x64xf16>, %[[ARG7:.*]]: tensor<1x64x1x512xf16>, %[[ARG8:.*]]: tensor<17x256x64xf16>, %[[ARG9:.*]]: tensor<17x256x512xf16>) -> tensor<1x64x1x512xf16> {
// CHECK:   %[[V0:.*]] = "tx8be.Input"(%[[ARG0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x1x32x64xbf16>) -> tensor<1x1x32x64xbf16>
// CHECK:   %[[V1:.*]] = "tx8be.Input"(%[[ARG1]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<64x256x64xbf16>) -> tensor<64x256x64xbf16>
// CHECK:   %[[V2:.*]] = "tx8be.Input"(%[[ARG2]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x1x32xbf16>) -> tensor<1x1x32xbf16>
// CHECK:   %[[V3:.*]] = "tx8be.Input"(%[[ARG3]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x64xi64>) -> tensor<1x64xi64>
// CHECK:   %[[V4:.*]] = "tx8be.Input"(%[[ARG4]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x1xi64>) -> tensor<1x1xi64>
// CHECK:   %[[V5:.*]] = "tx8be.Input"(%[[ARG5]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x1xi64>) -> tensor<1x1xi64>
// CHECK:   %[[V6:.*]] = "tx8be.Input"(%[[ARG6]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x64x1x64xf16>) -> tensor<1x64x1x64xf16>
// CHECK:   %[[V7:.*]] = "tx8be.Input"(%[[ARG7]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x64x1x512xf16>) -> tensor<1x64x1x512xf16>
// CHECK:   %[[V8:.*]] = "tx8be.Input"(%[[ARG8]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<17x256x64xf16>) -> tensor<17x256x64xf16>
// CHECK:   %[[V9:.*]] = "tx8be.Input"(%[[ARG9]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<17x256x512xf16>) -> tensor<17x256x512xf16>
// CHECK:   %[[V10:.*]] = "tx8be.None"() : () -> none
// CHECK:   %[[V11:.*]] = "tx8be.None"() : () -> none
// CHECK:   %[[V12:.*]] = "tx8be.PageR"(%[[V1]], %[[V10]], %[[V11]], %[[V4]], %[[V3]]) {block_size = 256 : i64, is_kv_cache_cx = false, last_window_len = 0 : i64, mode = 2 : i64} : (tensor<64x256x64xbf16>, none, none, tensor<1x1xi64>, tensor<1x64xi64>) -> tensor<1x16384x64xbf16>
// CHECK:   %[[V13:.*]] = "tx8be.AttnIndexer"(%[[V0]], %[[V12]], %[[V2]], %[[V4]], %[[V5]]) {softmax_scale = 1.250000e-01 : f32} : (tensor<1x1x32x64xbf16>, tensor<1x16384x64xbf16>, tensor<1x1x32xbf16>, tensor<1x1xi64>, tensor<1x1xi64>) -> tensor<1x1x16384xbf16>
// CHECK:   %[[V14:.*]] = "tx8be.ScoreTopK"(%[[V13]], %[[V4]], %[[V5]]) {index_topk = 2048 : i64} : (tensor<1x1x16384xbf16>, tensor<1x1xi64>, tensor<1x1xi64>) -> tensor<1x2048xi64>
// CHECK:   %[[V15:.*]] = "tx8be.Reshape"(%[[V8]]) {layout_str = "Unknown", target_shape = [1, 4352, 64]} : (tensor<17x256x64xf16>) -> tensor<1x4352x64xf16>
// CHECK:   %[[V16:.*]] = "tx8be.PagerSparse"(%[[V15]], %[[V4]], %[[V14]], %[[V5]], %[[V3]]) {block_size = 256 : i64, layout_str = "Unknown"} : (tensor<1x4352x64xf16>, tensor<1x1xi64>, tensor<1x2048xi64>, tensor<1x1xi64>, tensor<1x64xi64>) -> tensor<1x4352x64xf16>
// CHECK:   %[[V17:.*]] = "tx8be.Reshape"(%[[V16]]) {layout_str = "Unknown", target_shape = [1, 1, 4352, 64]} : (tensor<1x4352x64xf16>) -> tensor<1x1x4352x64xf16>
// CHECK:   %[[V18:.*]] = "tx8be.Reshape"(%[[V9]]) {layout_str = "Unknown", target_shape = [1, 4352, 512]} : (tensor<17x256x512xf16>) -> tensor<1x4352x512xf16>
// CHECK:   %[[V19:.*]] = "tx8be.PagerSparse"(%[[V18]], %[[V4]], %[[V14]], %[[V5]], %[[V3]]) {block_size = 256 : i64, layout_str = "Unknown"} : (tensor<1x4352x512xf16>, tensor<1x1xi64>, tensor<1x2048xi64>, tensor<1x1xi64>, tensor<1x64xi64>) -> tensor<1x4352x512xf16>
// CHECK:   %[[V20:.*]] = "tx8be.Reshape"(%[[V19]]) {layout_str = "Unknown", target_shape = [1, 1, 4352, 512]} : (tensor<1x4352x512xf16>) -> tensor<1x1x4352x512xf16>
// CHECK:   %[[V21:.*]] = "tx8be.Constant"() {layout_str = "Unknown", mem_scope = #tx8be<memscope_mode DDR>, values = dense<0.0721687824> : tensor<1xf32>} : () -> tensor<1xf32>
// CHECK:   %[[V22:.*]] = "tx8be.Concatenate"(%[[V7]], %[[V6]]) {dimension = 3 : i64, layout_str = "Unknown"} : (tensor<1x64x1x512xf16>, tensor<1x64x1x64xf16>) -> tensor<1x64x1x576xf16>
// CHECK:   %[[V23:.*]] = "tx8be.Concatenate"(%[[V20]], %[[V17]]) {dimension = 3 : i64, layout_str = "Unknown"} : (tensor<1x1x4352x512xf16>, tensor<1x1x4352x64xf16>) -> tensor<1x1x4352x576xf16>
// CHECK:   %out_o, %out_l = "tx8be.AttnFwd"(%[[V22]], %[[V23]], %[[V23]], %[[V21]], %[[V4]], %[[V5]]) {inverted_scale = 1 : i8, layout_str = "Unknown", mode = 0 : i8, start_seq_mode = 1 : i32, v_head_dim = 512 : i32} : (tensor<1x64x1x576xf16>, tensor<1x1x4352x576xf16>, tensor<1x1x4352x576xf16>, tensor<1xf32>, tensor<1x1xi64>, tensor<1x1xi64>) -> (tensor<1x64x1x512xf16>, tensor<1x64x1xf32>)
// CHECK:   %[[V24:.*]] = "tx8be.TupleSelect"(%out_o, %out_l) {layout_str = "Unknown", select_idx = 0 : i64} : (tensor<1x64x1x512xf16>, tensor<1x64x1xf32>) -> tensor<1x64x1x512xf16>
// CHECK:   %[[V25:.*]] = "tx8be.Output"(%[[V24]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x64x1x512xf16>) -> tensor<1x64x1x512xf16>
// CHECK:   return %[[V25]] : tensor<1x64x1x512xf16>
// CHECK: }

func.func @torch.rpu.paged_attn_score_topk_op$basic(%arg0: !torch.vtensor<[1,1,32,64],bf16>, %arg1: !torch.vtensor<[64,256,64],bf16>, %arg2: !torch.vtensor<[1,1,32],bf16>, %arg3: !torch.vtensor<[1,64],si64>, %arg4: !torch.vtensor<[1,1],si64>, %arg5: !torch.vtensor<[1,1],si64>, %arg6: !torch.vtensor<[1,64,1,64],f16>, %arg7: !torch.vtensor<[1,64,1,512],f16>, %arg8: !torch.vtensor<[17,256,64],f16>, %arg9: !torch.vtensor<[17,256,512],f16>) -> !torch.vtensor<[1,64,1,512],f16> {
    %float7.216870e-02 = torch.constant.float 0.07216878364870323
    %int2048 = torch.constant.int 2048
    %float1.250000e-01 = torch.constant.float 1.250000e-01
    %int0 = torch.constant.int 0
    %0 = torch.rpu.paged_attn_score_topk_op %arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %int2048, %float1.250000e-01, %int0 : !torch.vtensor<[1,1,32,64],bf16>, !torch.vtensor<[64,256,64],bf16>, !torch.vtensor<[1,1,32],bf16>, !torch.vtensor<[1,64],si64>, !torch.vtensor<[1,1],si64>, !torch.vtensor<[1,1],si64>, !torch.int, !torch.float, !torch.int -> !torch.vtensor<[1,2048],si64>
    %1 = torch.rpu.paged_mla_sparse_attention_op %arg6, %arg7, %arg8, %arg9, %arg3, %arg4, %arg5, %float7.216870e-02, %0 : !torch.vtensor<[1,64,1,64],f16>, !torch.vtensor<[1,64,1,512],f16>, !torch.vtensor<[17,256,64],f16>, !torch.vtensor<[17,256,512],f16>, !torch.vtensor<[1,64],si64>, !torch.vtensor<[1,1],si64>, !torch.vtensor<[1,1],si64>, !torch.float, !torch.vtensor<[1,2048],si64> -> !torch.vtensor<[1,64,1,512],f16>
    return %1 : !torch.vtensor<[1,64,1,512],f16>
}

// CHECK-LABEL:  func.func @torch.rpu.expert_mlp_quant_op$basic(
// CHECK-SAME:   %[[ARG_0:.*]]: tensor<1x1x16xbf16>, %[[ARG_1:.*]]: tensor<1x1x1xi32>) -> tensor<1x1x16xbf16> {
// CHECK:        %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x1x16xbf16>) -> tensor<1x1x16xbf16>
// CHECK:        %[[VAL_1:.*]] = "tx8be.Input"(%[[ARG_1]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x1x1xi32>) -> tensor<1x1x1xi32>
// CHECK:        %[[VAL_2:.*]] = "tx8be.Constant"() {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>, values = dense<6.300000e+01> : tensor<1xbf16>} : () -> tensor<1xbf16>
// CHECK:        %[[VAL_3:.*]] = "tx8be.Constant"() {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>, values = dense_resource<torch_tensor_4_16_8_torch.int8> : tensor<4x16x8xsi8>} : () -> tensor<4x16x8xi8>
// CHECK:        %[[VAL_4:.*]] = "tx8be.Constant"() {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>, values = dense_resource<torch_tensor_4_8_torch.float32> : tensor<4x8xf32>} : () -> tensor<4x8xf32>
// CHECK:        %[[VAL_5:.*]] = "tx8be.Constant"() {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>, values = dense_resource<torch_tensor_4_16_8_torch.int8_1> : tensor<4x16x8xsi8>} : () -> tensor<4x16x8xi8>
// CHECK:        %[[VAL_6:.*]] = "tx8be.Constant"() {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>, values = dense_resource<torch_tensor_4_8_torch.float32_1> : tensor<4x8xf32>} : () -> tensor<4x8xf32>
// CHECK:        %[[VAL_7:.*]] = "tx8be.Constant"() {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>, values = dense_resource<torch_tensor_4_8_4_torch.int32> : tensor<4x8x4xsi32>} : () -> tensor<4x8x4xi32>
// CHECK:        %[[VAL_8:.*]] = "tx8be.Constant"() {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>, values = dense_resource<torch_tensor_4_4_4_torch.int32> : tensor<4x4x4xsi32>} : () -> tensor<4x4x4xi32>
// CHECK:        %[[VAL_9:.*]] = "tx8be.Constant"() {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>, values = dense_resource<torch_tensor_4_4_16_torch.bfloat16> : tensor<4x4x16xbf16>} : () -> tensor<4x4x16xbf16>
// CHECK:        %[[VAL_10:.*]] = "tx8be.None"() : () -> none
// CHECK:        %[[VAL_11:.*]] = "tx8be.None"() : () -> none
// CHECK:        %[[VAL_12:.*]] = "tx8be.None"() : () -> none
// CHECK:        %[[VAL_13:.*]] = "tx8be.None"() : () -> none
// CHECK:        %[[VAL_14:.*]] = "tx8be.mul"(%[[VAL_0]], %[[VAL_2]]) {layout_str = "Unknown"} : (tensor<1x1x16xbf16>, tensor<1xbf16>) -> tensor<1x1x16xbf16>
// CHECK:        %[[VAL_15:.*]] = "tx8be.Convert"(%[[VAL_14]]) {layout_str = "Unknown", rndMode = 0 : i64} : (tensor<1x1x16xbf16>) -> tensor<1x1x16xi8>
// CHECK:        %[[VAL_16:.*]] = "tx8be.None"() : () -> none
// CHECK:        %[[VAL_17:.*]] = "tx8be.None"() : () -> none
// CHECK:        %[[VAL_18:.*]] = "tx8be.QuantExpertKernel"(%[[VAL_15]], %[[VAL_1]], %[[VAL_17]], %[[VAL_16]], %[[VAL_3]], %[[VAL_5]], %[[VAL_7]], %[[VAL_12]], %[[VAL_13]], %[[VAL_4]], %[[VAL_6]], %[[VAL_8]], %[[VAL_9]]) {down_w_trans = false, expert_select_num = 1 : i64, expert_total_num = 4 : i64, layout_str = "NTensor", up_w_trans = true, ver_str = "Version2"} : (tensor<1x1x16xi8>, tensor<1x1x1xi32>, none, none, tensor<4x16x8xi8>, tensor<4x16x8xi8>, tensor<4x8x4xi32>, none, none, tensor<4x8xf32>, tensor<4x8xf32>, tensor<4x4x4xi32>, tensor<4x4x16xbf16>) -> tensor<1x1x16xbf16>
// CHECK:        %[[VAL_19:.*]] = "tx8be.Output"(%[[VAL_18]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x1x16xbf16>) -> tensor<1x1x16xbf16>
// CHECK:        return %[[VAL_19:.*]] : tensor<1x1x16xbf16>
// CHECK:        }

func.func @torch.rpu.expert_mlp_quant_op$basic(
  %arg0: !torch.vtensor<[1,1,16],bf16>, %arg1: !torch.vtensor<[1,1,1],si32>) -> !torch.vtensor<[1,1,16],bf16> {
  %none = torch.constant.none
  %0 = torch.vtensor.literal(dense<6.300000e+01> : tensor<1xbf16>) : !torch.vtensor<[1],bf16>
  %1 = torch.vtensor.literal(dense_resource<torch_tensor_4_16_8_torch.int8> : tensor<4x16x8xsi8>) : !torch.vtensor<[4,16,8],si8>
  %2 = torch.vtensor.literal(dense_resource<torch_tensor_4_8_torch.float32> : tensor<4x8xf32>) : !torch.vtensor<[4,8],f32>
  %3 = torch.vtensor.literal(dense_resource<torch_tensor_4_16_8_torch.int8_1> : tensor<4x16x8xsi8>) : !torch.vtensor<[4,16,8],si8>
  %4 = torch.vtensor.literal(dense_resource<torch_tensor_4_8_torch.float32_1> : tensor<4x8xf32>) : !torch.vtensor<[4,8],f32>
  %5 = torch.vtensor.literal(dense_resource<torch_tensor_4_8_4_torch.int32> : tensor<4x8x4xsi32>) : !torch.vtensor<[4,8,4],si32>
  %6 = torch.vtensor.literal(dense_resource<torch_tensor_4_4_4_torch.int32> : tensor<4x4x4xsi32>) : !torch.vtensor<[4,4,4],si32>
  %7 = torch.vtensor.literal(dense_resource<torch_tensor_4_4_16_torch.bfloat16> : tensor<4x4x16xbf16>) : !torch.vtensor<[4,4,16],bf16>
  %int4 = torch.constant.int 4
  %int1 = torch.constant.int 1
  %float0.000000e00 = torch.constant.float 0.000000e+00
  %8 = torch.rpu.expert_mlp_quant_op %arg0, %arg1, %none, %0, %1, %2, %3, %4, %5, %6, %7, %int4, %int1, %none, %none, %float0.000000e00 : !torch.vtensor<[1,1,16],bf16>, !torch.vtensor<[1,1,1],si32>, !torch.none, !torch.vtensor<[1],bf16>, !torch.vtensor<[4,16,8],si8>, !torch.vtensor<[4,8],f32>, !torch.vtensor<[4,16,8],si8>, !torch.vtensor<[4,8],f32>, !torch.vtensor<[4,8,4],si32>, !torch.vtensor<[4,4,4],si32>, !torch.vtensor<[4,4,16],bf16>, !torch.int, !torch.int, !torch.none, !torch.none, !torch.float -> !torch.vtensor<[1,1,16],bf16>
  return %8 : !torch.vtensor<[1,1,16],bf16>
}



// CHECK-LABEL:   func.func @torch.rpu.mrope_section$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<3x8192x64xbf16>) -> tensor<8192x64xbf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<3x8192x64xbf16>) -> tensor<3x8192x64xbf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.MropeSection"(%[[VAL_0]]) {layout_str = "Tensor", mrope_section = [8, 12, 12, 8, 12, 12]} : (tensor<3x8192x64xbf16>) -> tensor<8192x64xbf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Output"(%[[VAL_1]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<8192x64xbf16>) -> tensor<8192x64xbf16>
// CHECK:         return %[[VAL_2:.*]] : tensor<8192x64xbf16>
// CHECK:  }
func.func @torch.rpu.mrope_section$basic(%arg0: !torch.vtensor<[3,8192,64],bf16>) -> !torch.vtensor<[8192,64],bf16> {
  %int12 = torch.constant.int 12
  %int8 = torch.constant.int 8
  %26 = torch.prim.ListConstruct %int8, %int12, %int12, %int8, %int12, %int12 : (!torch.int, !torch.int, !torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %0 = torch.rpu.mrope_section_op %arg0, %26 : !torch.vtensor<[3,8192,64],bf16>, !torch.list<int> -> !torch.vtensor<[8192,64],bf16>
  return %0 : !torch.vtensor<[8192,64],bf16>
}

// CHECK-LABEL:   func.func @torch.rpu.gated_delta_rule$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<1x4x2x128xbf16>, %[[ARG_1:.*]]: tensor<1x4x2x128xbf16>, %[[ARG_2:.*]]: tensor<1x4x4x128xbf16>, %[[ARG_3:.*]]: tensor<1x4x4xbf16>, %[[ARG_4:.*]]: tensor<1x4x4xbf16>, %[[ARG_5:.*]]: tensor<16x8x128x128xbf16>, %[[ARG_6:.*]]: tensor<4x1xi64>, %[[ARG_7:.*]]: tensor<4x1xi64>, %[[ARG_8:.*]]: tensor<4x1xi64>, %[[ARG_9:.*]]: tensor<512x512xbf16>, %[[ARG_10:.*]]: tensor<512x512xbf16>, %[[ARG_11:.*]]: tensor<512x512xbf16>) -> tensor<1x4x4x128xbf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x4x2x128xbf16>) -> tensor<1x4x2x128xbf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Input"(%[[ARG_1]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x4x2x128xbf16>) -> tensor<1x4x2x128xbf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Input"(%[[ARG_2]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x4x4x128xbf16>) -> tensor<1x4x4x128xbf16>
// CHECK:         %[[VAL_3:.*]] = "tx8be.Input"(%[[ARG_3]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x4x4xbf16>) -> tensor<1x4x4xbf16>
// CHECK:         %[[VAL_4:.*]] = "tx8be.Input"(%[[ARG_4]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x4x4xbf16>) -> tensor<1x4x4xbf16>
// CHECK:         %[[VAL_5:.*]] = "tx8be.Input"(%[[ARG_5]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<16x8x128x128xbf16>) -> tensor<16x8x128x128xbf16>
// CHECK:         %[[VAL_6:.*]] = "tx8be.Input"(%[[ARG_6]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<4x1xi64>) -> tensor<4x1xi64>
// CHECK:         %[[VAL_7:.*]] = "tx8be.Input"(%[[ARG_7]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<4x1xi64>) -> tensor<4x1xi64>
// CHECK:         %[[VAL_8:.*]] = "tx8be.Input"(%[[ARG_8]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<4x1xi64>) -> tensor<4x1xi64>
// CHECK:         %[[VAL_9:.*]] = "tx8be.Input"(%[[ARG_9]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<512x512xbf16>) -> tensor<512x512xbf16>
// CHECK:         %[[VAL_10:.*]] = "tx8be.Input"(%[[ARG_10]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<512x512xbf16>) -> tensor<512x512xbf16>
// CHECK:         %[[VAL_11:.*]] = "tx8be.Input"(%[[ARG_11]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<512x512xbf16>) -> tensor<512x512xbf16>
// CHECK:         %[[VAL_12:.*]] = "tx8be.Constant"() {layout_str = "Unknown", mem_scope = #tx8be<memscope_mode DDR>, values = dense<0.0883883461> : tensor<1xf32>} : () -> tensor<1xf32>
// CHECK:         %[[OUTPUT:.*]] = "tx8be.LinearAttnInfer"(%[[VAL_0]], %[[VAL_1]], %[[VAL_2]], %[[VAL_3]], %[[VAL_4]], %[[VAL_5]], %[[VAL_12]], %[[VAL_6]], %[[VAL_7]], %[[VAL_8]], %[[VAL_9]], %[[VAL_10]], %[[VAL_11]]) {head_dim = 128 : i32, layout_str = "NTensor", linear_attn_dtype = 0 : i8} : (tensor<1x4x2x128xbf16>, tensor<1x4x2x128xbf16>, tensor<1x4x4x128xbf16>, tensor<1x4x4xbf16>, tensor<1x4x4xbf16>, tensor<16x8x128x128xbf16>, tensor<1xf32>, tensor<4x1xi64>, tensor<4x1xi64>, tensor<4x1xi64>, tensor<512x512xbf16>, tensor<512x512xbf16>, tensor<512x512xbf16>) -> tensor<1x4x4x128xbf16>
// CHECK:         %[[VAL_13:.*]] = "tx8be.Output"(%[[OUTPUT]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x4x4x128xbf16>) -> tensor<1x4x4x128xbf16>
// CHECK:         return %[[VAL_13:.*]] : tensor<1x4x4x128xbf16>
// CHECK:  }

func.func @torch.rpu.gated_delta_rule$basic(%arg0: !torch.vtensor<[1,4,2,128],bf16>, %arg1: !torch.vtensor<[1,4,2,128],bf16>, %arg2: !torch.vtensor<[1,4,4,128],bf16>, %arg3: !torch.vtensor<[1,4,4],bf16>, %arg4: !torch.vtensor<[1,4,4],bf16>, %arg5: !torch.vtensor<[16,8,128,128],bf16>, %arg6: !torch.vtensor<[4,1],si64>, %arg7: !torch.vtensor<[4,1],si64>, %arg8: !torch.vtensor<[4,1],si64>, %arg9: !torch.vtensor<[512,512],bf16>, %arg10: !torch.vtensor<[512,512],bf16>, %arg11: !torch.vtensor<[512,512],bf16>) -> !torch.vtensor<[1,4,4,128],bf16> {
  %float8.838830e-02 = torch.constant.float 0.088388347648318433
  %result0 = torch.rpu.gated_delta_rule %arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %float8.838830e-02, %arg6, %arg7, %arg8, %arg9, %arg10, %arg11 : !torch.vtensor<[1,4,2,128],bf16>, !torch.vtensor<[1,4,2,128],bf16>, !torch.vtensor<[1,4,4,128],bf16>, !torch.vtensor<[1,4,4],bf16>, !torch.vtensor<[1,4,4],bf16>, !torch.vtensor<[16,8,128,128],bf16>, !torch.float, !torch.vtensor<[4,1],si64>, !torch.vtensor<[4,1],si64>, !torch.vtensor<[4,1],si64>, !torch.vtensor<[512,512],bf16>, !torch.vtensor<[512,512],bf16>, !torch.vtensor<[512,512],bf16> -> !torch.vtensor<[1,4,4,128],bf16>
  return %result0 : !torch.vtensor<[1,4,4,128],bf16>
}

// CHECK-LABEL: @torch.rpu.hc_split_sinkhorn$basic(
// CHECK-SAME:  %[[ARG_0:.*]]: tensor<1x12x24xf32>, %[[ARG_1:.*]]: tensor<3xf32>, %[[ARG_2:.*]]: tensor<24xf32>) -> tuple<tensor<1x12x4xf32>, tensor<1x12x4xf32>, tensor<1x12x4x4xf32>> {
// CHECK:       %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x12x24xf32>) -> tensor<1x12x24xf32>
// CHECK:       %[[VAL_1:.*]] = "tx8be.Input"(%[[ARG_1]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<3xf32>) -> tensor<3xf32>
// CHECK:       %[[VAL_2:.*]] = "tx8be.Input"(%[[ARG_2]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<24xf32>) -> tensor<24xf32>
// CHECK:       %[[PRE:.*]], %[[POST:.*]], %[[COMB:.*]] = "tx8be.SinkHorn"(%[[VAL_0]], %[[VAL_1]], %[[VAL_2]]) {epsilon = 9.99999997E-7 : f32, hc_mult = 4 : i64, iters = 20 : i64, layout_str = "Unknown"} : (tensor<1x12x24xf32>, tensor<3xf32>, tensor<24xf32>) -> (tensor<1x12x4xf32>, tensor<1x12x4xf32>, tensor<1x12x4x4xf32>)
// CHECK:       %[[VAL_3:.*]] = "tx8be.Tuple"(%[[PRE]], %[[POST]], %[[COMB]]) {input_nums = 3 : i64, layout_str = "Tuple"} : (tensor<1x12x4xf32>, tensor<1x12x4xf32>, tensor<1x12x4x4xf32>) -> tuple<tensor<1x12x4xf32>, tensor<1x12x4xf32>, tensor<1x12x4x4xf32>>
// CHECK:       %[[VAL_4:.*]] = "tx8be.Output"(%[[VAL_3]]) {layout_str = "Tuple", mem_scope = #tx8be<memscope_mode DDR>} : (tuple<tensor<1x12x4xf32>, tensor<1x12x4xf32>, tensor<1x12x4x4xf32>>) -> tuple<tensor<1x12x4xf32>, tensor<1x12x4xf32>, tensor<1x12x4x4xf32>>
// CHECK:       return %[[VAL_4:.*]] : tuple<tensor<1x12x4xf32>, tensor<1x12x4xf32>, tensor<1x12x4x4xf32>>
// CHECK: }

func.func @torch.rpu.hc_split_sinkhorn$basic(%arg0: !torch.vtensor<[1,12,24],f32>, %arg1: !torch.vtensor<[3],f32>, %arg2: !torch.vtensor<[24],f32>) -> (!torch.vtensor<[1,12,4],f32>, !torch.vtensor<[1,12,4],f32>, !torch.vtensor<[1,12,4,4],f32>) {
  %int4 = torch.constant.int 4
  %int20 = torch.constant.int 20
  %float9.999990e-07 = torch.constant.float 9.9999999999999995E-7
  %result0, %result1, %result2 = torch.rpu.hc_split_sinkhorn %arg0, %arg1, %arg2, %int4, %int20, %float9.999990e-07 : !torch.vtensor<[1,12,24],f32>, !torch.vtensor<[3],f32>, !torch.vtensor<[24],f32>, !torch.int, !torch.int, !torch.float -> !torch.vtensor<[1,12,4],f32>, !torch.vtensor<[1,12,4],f32>, !torch.vtensor<[1,12,4,4],f32>
  return %result0, %result1, %result2 : !torch.vtensor<[1,12,4],f32>, !torch.vtensor<[1,12,4],f32>, !torch.vtensor<[1,12,4,4],f32>
}

// CHECK-LABEL:   func.func @torch.rpu.hc_pre_op$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<1x1x4x4096xf16>, %[[ARG_1:.*]]: tensor<24x16384xf16>, %[[ARG_2:.*]]: tensor<3xf32>, %[[ARG_3:.*]]: tensor<24xf32>) -> tuple<tensor<1x1x4096xf16>, tensor<1x1x4xf32>, tensor<1x1x4x4xf32>> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x1x4x4096xf16>) -> tensor<1x1x4x4096xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Input"(%[[ARG_1]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<24x16384xf16>) -> tensor<24x16384xf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Input"(%[[ARG_2]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<3xf32>) -> tensor<3xf32>
// CHECK:         %[[VAL_3:.*]] = "tx8be.Input"(%[[ARG_3]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<24xf32>) -> tensor<24xf32>
// CHECK:         %[[NONE:.*]] = "tx8be.None"() : () -> none
// CHECK:         %[[RMS_EPS:.*]] = "tx8be.Constant"() {layout_str = "Unknown", mem_scope = #tx8be<memscope_mode DDR>, values = dense<9.99999997E-7> : tensor<1xf32>} : () -> tensor<1xf32>
// CHECK:         %[[Y:.*]], %[[POST:.*]], %[[COMB:.*]] = "tx8be.HcPre"(%[[VAL_0]], %[[VAL_1]], %[[VAL_2]], %[[VAL_3]], %[[NONE]], %[[RMS_EPS]]) {epsilon = 9.99999997E-7 : f32, hc_mult = 4 : i64, iters = 20 : i64, layout_str = "Unknown", norm_eps = 9.99999997E-7 : f32} : (tensor<1x1x4x4096xf16>, tensor<24x16384xf16>, tensor<3xf32>, tensor<24xf32>, none, tensor<1xf32>) -> (tensor<1x1x4096xf16>, tensor<1x1x4xf32>, tensor<1x1x4x4xf32>)
// CHECK:         %[[TUP:.*]] = "tx8be.Tuple"(%[[Y]], %[[POST]], %[[COMB]]) {input_nums = 3 : i64, layout_str = "Tuple"} : (tensor<1x1x4096xf16>, tensor<1x1x4xf32>, tensor<1x1x4x4xf32>) -> tuple<tensor<1x1x4096xf16>, tensor<1x1x4xf32>, tensor<1x1x4x4xf32>>
// CHECK:         %[[OUT:.*]] = "tx8be.Output"(%[[TUP]]) {layout_str = "Tuple", mem_scope = #tx8be<memscope_mode DDR>} : (tuple<tensor<1x1x4096xf16>, tensor<1x1x4xf32>, tensor<1x1x4x4xf32>>) -> tuple<tensor<1x1x4096xf16>, tensor<1x1x4xf32>, tensor<1x1x4x4xf32>>
// CHECK:         return %[[OUT]] : tuple<tensor<1x1x4096xf16>, tensor<1x1x4xf32>, tensor<1x1x4x4xf32>>
// CHECK:       }

func.func @torch.rpu.hc_pre_op$basic(%arg0: !torch.vtensor<[1,1,4,4096],f16>, %arg1: !torch.vtensor<[24,16384],f16>, %arg2: !torch.vtensor<[3],f32>, %arg3: !torch.vtensor<[24],f32>) -> (!torch.vtensor<[1,1,4096],f16>, !torch.vtensor<[1,1,4],f32>, !torch.vtensor<[1,1,4,4],f32>) {
  %int4 = torch.constant.int 4
  %int20 = torch.constant.int 20
  %float1e6 = torch.constant.float 1.0000000000000001E-6
  %none = torch.constant.none
  %result0, %result1, %result2 = torch.rpu.hc_pre_op %arg0, %arg1, %arg2, %arg3, %none, %float1e6, %int4, %int20, %float1e6 : !torch.vtensor<[1,1,4,4096],f16>, !torch.vtensor<[24,16384],f16>, !torch.vtensor<[3],f32>, !torch.vtensor<[24],f32>, !torch.none, !torch.float, !torch.int, !torch.int, !torch.float -> !torch.vtensor<[1,1,4096],f16>, !torch.vtensor<[1,1,4],f32>, !torch.vtensor<[1,1,4,4],f32>
  return %result0, %result1, %result2 : !torch.vtensor<[1,1,4096],f16>, !torch.vtensor<[1,1,4],f32>, !torch.vtensor<[1,1,4,4],f32>
}

// CHECK-LABEL:   func.func @torch.rpu.vision_attn_fwd$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<1x16x16384x80xbf16>, %[[ARG_1:.*]]: tensor<1x16x16384x80xbf16>, %[[ARG_2:.*]]: tensor<1x16x16384x80xbf16>, %[[ARG_3:.*]]: tensor<32xi32>, %[[ARG_4:.*]]: tensor<1xi32>) -> tensor<1x16x16384x80xbf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x16x16384x80xbf16>) -> tensor<1x16x16384x80xbf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Input"(%[[ARG_1]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x16x16384x80xbf16>) -> tensor<1x16x16384x80xbf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Input"(%[[ARG_2]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x16x16384x80xbf16>) -> tensor<1x16x16384x80xbf16>
// CHECK:         %[[VAL_3:.*]] = "tx8be.Input"(%[[ARG_3]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<32xi32>) -> tensor<32xi32>
// CHECK:         %[[VAL_4:.*]] = "tx8be.Input"(%[[ARG_4]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1xi32>) -> tensor<1xi32>
// CHECK:         %[[VAL_5:.*]] = "tx8be.Constant"() {layout_str = "Unknown", mem_scope = #tx8be<memscope_mode DDR>, values = dense<0.111803398> : tensor<1xf32>} : () -> tensor<1xf32>
// CHECK:         %[[VAL_6:.*]] = "tx8be.VisionAttnFwd"(%[[VAL_0]], %[[VAL_1]], %[[VAL_2]], %[[VAL_5]], %[[VAL_3]], %[[VAL_4]]) {inverted_scale = 1 : i8, layout_str = "Unknown"} : (tensor<1x16x16384x80xbf16>, tensor<1x16x16384x80xbf16>, tensor<1x16x16384x80xbf16>, tensor<1xf32>, tensor<32xi32>, tensor<1xi32>) -> tensor<1x16x16384x80xbf16>
// CHECK:         %[[VAL_7:.*]] = "tx8be.Output"(%[[VAL_6]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x16x16384x80xbf16>) -> tensor<1x16x16384x80xbf16>
// CHECK:         return %[[VAL_8:.*]] : tensor<1x16x16384x80xbf16>
// CHECK:  }
func.func @torch.rpu.vision_attn_fwd$basic(%arg0: !torch.vtensor<[1,16,16384,80],bf16>, %arg1: !torch.vtensor<[1,16,16384,80],bf16>, %arg2: !torch.vtensor<[1,16,16384,80],bf16>, %arg3: !torch.vtensor<[32],si32>, %arg4: !torch.vtensor<[1],si32>) -> !torch.vtensor<[1,16,16384,80],bf16> {
  %float1.118030e-01 = torch.constant.float 0.11180339887498948
  %0 = torch.rpu.vision_attn_fwd_op %arg0, %arg1, %arg2, %arg3, %arg4, %float1.118030e-01 : !torch.vtensor<[1,16,16384,80],bf16>, !torch.vtensor<[1,16,16384,80],bf16>, !torch.vtensor<[1,16,16384,80],bf16>, !torch.vtensor<[32],si32>, !torch.vtensor<[1],si32>, !torch.float -> !torch.vtensor<[1,16,16384,80],bf16>
  return %0 : !torch.vtensor<[1,16,16384,80],bf16>
}

// CHECK-LABEL:   func.func @torch.rpu.tp_shared_slice_op$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<1x32x512xf16>) -> tensor<1x32x256xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x32x512xf16>) -> tensor<1x32x512xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.slice"(%[[VAL_0]]) {limit_indices = [1, 32, 256], start_indices = [0, 0, 0], strides = [1, 1, 1]} : (tensor<1x32x512xf16>) -> tensor<1x32x256xf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Output"(%[[VAL_1]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x32x256xf16>) -> tensor<1x32x256xf16>
// CHECK:         return %[[VAL_2:.*]] : tensor<1x32x256xf16>
// CHECK:  }
func.func @torch.rpu.tp_shared_slice_op$basic(%arg0: !torch.vtensor<[1,32,512],f16>) -> !torch.vtensor<[1,32,256],f16> {
  %int2 = torch.constant.int 2
  %int256 = torch.constant.int 256
  %int32 = torch.constant.int 32
  %int1 = torch.constant.int 1
  %int0 = torch.constant.int 0
  %0 = torch.prim.ListConstruct %int0, %int0, %int0 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %1 = torch.prim.ListConstruct %int1, %int32, %int256 : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %2 = torch.rpu.tp_shared_slice_op %arg0, %0, %1, %int1, %int2 : !torch.vtensor<[1,32,512],f16>, !torch.list<int>, !torch.list<int>, !torch.int, !torch.int -> !torch.vtensor<[1,32,256],f16>
  return %2 : !torch.vtensor<[1,32,256],f16>
}

// CHECK-LABEL:  func.func @torch.rpu.paged_sparse_attention$basic(
// CHECK-SAME:   %arg0: tensor<1x64x64x512xbf16>, %arg1: tensor<33x64x512xbf16>, %arg2: tensor<1x33xi64>, %arg3: tensor<1x1xi64>, %arg4: tensor<1x1xi64>, %arg5: tensor<64xf32>) -> tensor<1x64x64x512xbf16> {
// CHECK:    %0 = "tx8be.Input"(%arg0) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x64x64x512xbf16>) -> tensor<1x64x64x512xbf16>
// CHECK:    %1 = "tx8be.Input"(%arg1) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<33x64x512xbf16>) -> tensor<33x64x512xbf16>
// CHECK:    %2 = "tx8be.Input"(%arg2) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x33xi64>) -> tensor<1x33xi64>
// CHECK:    %3 = "tx8be.Input"(%arg3) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x1xi64>) -> tensor<1x1xi64>
// CHECK:    %4 = "tx8be.Input"(%arg4) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x1xi64>) -> tensor<1x1xi64>
// CHECK:    %5 = "tx8be.Input"(%arg5) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<64xf32>) -> tensor<64xf32>
// CHECK:    %6 = "tx8be.None"() : () -> none
// CHECK:    %7 = "tx8be.None"() : () -> none
// CHECK:    %8 = "tx8be.None"() : () -> none
// CHECK:    %9 = "tx8be.None"() : () -> none
// CHECK:    %10 = "tx8be.None"() : () -> none
// CHECK:    %11 = "tx8be.None"() : () -> none
// CHECK:    %12 = "tx8be.None"() : () -> none
// CHECK:    %13 = "tx8be.Constant"() {layout_str = "Unknown", mem_scope = #tx8be<memscope_mode DDR>, values = dense<0.0441941731> : tensor<1xf32>} : () -> tensor<1xf32>
// CHECK:    %out_o, %out_l = "tx8be.FuseSparseAttnFwd"(%0, %13, %5, %3, %4, %1, %6, %7, %3, %10, %8, %9, %12, %2, %11) {compress_ratio = 0 : i32, inverted_scale = 1 : i8, k_block_size = 64 : i64, layout_str = "Unknown", mode = 2 : i8, page_r_mode = 2 : i64, sparse_k_block_size = 0 : i64, start_seq_mode = 1 : i32, v_head_dim = 512 : i32, window_size = 128 : i32} : (tensor<1x64x64x512xbf16>, tensor<1xf32>, tensor<64xf32>, tensor<1x1xi64>, tensor<1x1xi64>, tensor<33x64x512xbf16>, none, none, tensor<1x1xi64>, none, none, none, none, tensor<1x33xi64>, none) -> (tensor<1x64x64x512xbf16>, tensor<1x64x64xf32>)
// CHECK:    %14 = "tx8be.TupleSelect"(%out_o, %out_l) {layout_str = "Unknown", select_idx = 0 : i64} : (tensor<1x64x64x512xbf16>, tensor<1x64x64xf32>) -> tensor<1x64x64x512xbf16>
// CHECK:    %15 = "tx8be.Output"(%14) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x64x64x512xbf16>) -> tensor<1x64x64x512xbf16>
// CHECK:    return %15 : tensor<1x64x64x512xbf16>
// CHECK:    }

func.func @torch.rpu.paged_sparse_attention$basic(%arg0: !torch.vtensor<[1,64,64,512],bf16>, %arg1: !torch.vtensor<[33,64,512],bf16>, %arg2: !torch.vtensor<[1,33],si64>, %arg3: !torch.vtensor<[1,1],si64>, %arg4: !torch.vtensor<[1,1],si64>, %arg5: !torch.vtensor<[64],f32>) -> !torch.vtensor<[1,64,64,512],bf16> {
    %float4.419420e-02 = torch.constant.float 0.044194173824159223
    %int128 = torch.constant.int 128
    %none = torch.constant.none
    %none_0 = torch.constant.none
    %none_1 = torch.constant.none
    %none_2 = torch.constant.none
    %none_3 = torch.constant.none
    %none_4 = torch.constant.none
    %0 = torch.rpu.paged_sparse_attention_op %arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %float4.419420e-02, %int128, %none, %none_0, %none_1, %none_2, %none_3, %none_4 : !torch.vtensor<[1,64,64,512],bf16>, !torch.vtensor<[33,64,512],bf16>, !torch.vtensor<[1,33],si64>, !torch.vtensor<[1,1],si64>, !torch.vtensor<[1,1],si64>, !torch.vtensor<[64],f32>, !torch.float, !torch.int, !torch.none, !torch.none, !torch.none, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[1,64,64,512],bf16>
    return %0 : !torch.vtensor<[1,64,64,512],bf16>
  }

// CHECK-LABEL:  func.func @torch.rpu.dsv4_interleaved_rope_op$basic(
// CHECK-SAME:   %[[ARG_0:.*]]: tensor<1x8x4x512xf32>, %[[ARG_1:.*]]: tensor<4x32xf32>, %[[ARG_2:.*]]: tensor<4x32xf32>) -> tensor<1x8x4x512xf32> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x8x4x512xf32>) -> tensor<1x8x4x512xf32>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Input"(%[[ARG_1]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<4x32xf32>) -> tensor<4x32xf32>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Input"(%[[ARG_2]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<4x32xf32>) -> tensor<4x32xf32>
// CHECK:         %[[VAL_3:.*]] = "tx8be.Dsv4InterleavedRope"(%[[VAL_0]], %[[VAL_1]], %[[VAL_2]]) {layout_str = "NTensor", none_interleaved_en = false, rope_head_dim = 64 : i64} : (tensor<1x8x4x512xf32>, tensor<4x32xf32>, tensor<4x32xf32>) -> tensor<1x8x4x512xf32>
// CHECK:         %[[VAL_4:.*]] = "tx8be.Output"(%[[VAL_3]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x8x4x512xf32>) -> tensor<1x8x4x512xf32>
// CHECK:         return %[[VAL_4]] : tensor<1x8x4x512xf32>
// CHECK:        }

func.func @torch.rpu.dsv4_interleaved_rope_op$basic(%arg0: !torch.vtensor<[1,8,4,512],f32>, %arg1: !torch.vtensor<[4,32],f32>, %arg2: !torch.vtensor<[4,32],f32>) -> !torch.vtensor<[1,8,4,512],f32> {
  %int64 = torch.constant.int 64
  %false = torch.constant.bool false
  %0 = torch.rpu.dsv4_interleaved_rope_op %arg0, %arg1, %arg2, %int64, %false : !torch.vtensor<[1,8,4,512],f32>, !torch.vtensor<[4,32],f32>, !torch.vtensor<[4,32],f32>, !torch.int, !torch.bool -> !torch.vtensor<[1,8,4,512],f32>
  return %0 : !torch.vtensor<[1,8,4,512],f32>
}

// -----

// CHECK-LABEL:  func.func @torch.rpu.causal_conv1d_update$basic(
// CHECK-SAME:   %[[ARG_0:.*]]: tensor<1x5x128xbf16>, %[[ARG_1:.*]]: tensor<4x8x64x16xbf16>, %[[ARG_2:.*]]: tensor<128x1x4x1xbf16>, %[[ARG_3:.*]]: tensor<1x1xi64>, %[[ARG_4:.*]]: tensor<1x1xi64>, %[[ARG_5:.*]]: tensor<1x1xi64>) -> tensor<1x5x128xbf16> {
// CHECK:    %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x5x128xbf16>) -> tensor<1x5x128xbf16>
// CHECK:    %[[VAL_1:.*]] = "tx8be.Input"(%[[ARG_1]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<4x8x64x16xbf16>) -> tensor<4x8x64x16xbf16>
// CHECK:    %[[VAL_2:.*]] = "tx8be.Input"(%[[ARG_2]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<128x1x4x1xbf16>) -> tensor<128x1x4x1xbf16>
// CHECK:    %[[VAL_3:.*]] = "tx8be.Input"(%[[ARG_3]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x1xi64>) -> tensor<1x1xi64>
// CHECK:    %[[VAL_4:.*]] = "tx8be.Input"(%[[ARG_4]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x1xi64>) -> tensor<1x1xi64>
// CHECK:    %[[VAL_5:.*]] = "tx8be.Input"(%[[ARG_5]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x1xi64>) -> tensor<1x1xi64>
// CHECK:    %[[VAL_6:.*]] = "tx8be.None"() : () -> none
// CHECK:    %[[OUTPUT:.*]] = "tx8be.CasualConv1dUpdate"(%[[VAL_0]], %[[VAL_1]], %[[VAL_2]], %[[VAL_3]], %[[VAL_4]], %[[VAL_5]], %[[VAL_6]]) {conv_dim = 128 : i64, conv_kernel_size = 4 : i64, layout_str = "Unknown"} : (tensor<1x5x128xbf16>, tensor<4x8x64x16xbf16>, tensor<128x1x4x1xbf16>, tensor<1x1xi64>, tensor<1x1xi64>, tensor<1x1xi64>, none) -> tensor<1x5x128xbf16>
// CHECK:    %[[VAL_7:.*]] = "tx8be.Output"(%[[OUTPUT]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x5x128xbf16>) -> tensor<1x5x128xbf16>
// CHECK:    return %[[VAL_7]] : tensor<1x5x128xbf16>
// CHECK:  }

func.func @torch.rpu.causal_conv1d_update$basic(%arg0: !torch.vtensor<[1,5,128],bf16>, %arg1: !torch.vtensor<[4,8,64,16],bf16>, %arg2: !torch.vtensor<[128,1,4,1],bf16>, %arg3: !torch.vtensor<[1,1],si64>, %arg4: !torch.vtensor<[1,1],si64>, %arg5: !torch.vtensor<[1,1],si64>) -> !torch.vtensor<[1,5,128],bf16> {
  %none = torch.constant.none
  %result0 = torch.rpu.causal_conv1d_update %arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %none : !torch.vtensor<[1,5,128],bf16>, !torch.vtensor<[4,8,64,16],bf16>, !torch.vtensor<[128,1,4,1],bf16>, !torch.vtensor<[1,1],si64>, !torch.vtensor<[1,1],si64>, !torch.vtensor<[1,1],si64>, !torch.none -> !torch.vtensor<[1,5,128],bf16>
  return %result0 : !torch.vtensor<[1,5,128],bf16>
}

// CHECK-LABEL:   func.func @torch.rpu.hc_post$basic(
// CHECK-SAME:    %[[ARG_0:.*]]: tensor<1x1x4096xf16>, %[[ARG_1:.*]]: tensor<1x1x4096xf16>, %[[ARG_2:.*]]: tensor<1x1x4xf16>, %[[ARG_3:.*]]: tensor<1x1x4x4xf16>) -> tensor<1x1x4096xf16> {
// CHECK:         %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x1x4096xf16>) -> tensor<1x1x4096xf16>
// CHECK:         %[[VAL_1:.*]] = "tx8be.Input"(%[[ARG_1]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x1x4096xf16>) -> tensor<1x1x4096xf16>
// CHECK:         %[[VAL_2:.*]] = "tx8be.Input"(%[[ARG_2]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x1x4xf16>) -> tensor<1x1x4xf16>
// CHECK:         %[[VAL_3:.*]] = "tx8be.Input"(%[[ARG_3]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x1x4x4xf16>) -> tensor<1x1x4x4xf16>
// CHECK:         %[[VAL_4:.*]] = "tx8be.HcPost"(%[[VAL_0]], %[[VAL_1]], %[[VAL_2]], %[[VAL_3]]) : (tensor<1x1x4096xf16>, tensor<1x1x4096xf16>, tensor<1x1x4xf16>, tensor<1x1x4x4xf16>) -> tensor<1x1x4096xf16>
// CHECK:         %[[VAL_5:.*]] = "tx8be.Output"(%[[VAL_4]]) {layout_str = "NTensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<1x1x4096xf16>) -> tensor<1x1x4096xf16>
// CHECK:         return %[[VAL_5]] : tensor<1x1x4096xf16>
// CHECK:       }

func.func @torch.rpu.hc_post$basic(%arg0: !torch.vtensor<[1,1,4096],f16>, %arg1: !torch.vtensor<[1,1,4096],f16>, %arg2: !torch.vtensor<[1,1,4],f16>, %arg3: !torch.vtensor<[1,1,4,4],f16>) -> !torch.vtensor<[1,1,4096],f16> {
  %0 = torch.rpu.hc_post_op %arg0, %arg1, %arg2, %arg3 : !torch.vtensor<[1,1,4096],f16>, !torch.vtensor<[1,1,4096],f16>, !torch.vtensor<[1,1,4],f16>, !torch.vtensor<[1,1,4,4],f16> -> !torch.vtensor<[1,1,4096],f16>
  return %0 : !torch.vtensor<[1,1,4096],f16>
}

// -----
