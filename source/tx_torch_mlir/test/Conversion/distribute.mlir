// RUN: torch-mlir-opt -pass-pipeline='builtin.module(torch-to-tx8be-backend-pipeline{tensor-parallel-size=2 mesh-chip-x=1 mesh-chip-y=2})' -split-input-file -verify-diagnostics %s | FileCheck %s


// CHECK-LABEL:  func.func @torch.vtensor.literal$distribute(
// CHECK-SAME:                                       )  -> tensor<8x32xf32> {
// CHECK:          %[[VAL_0:.*]] = "tx8be.Constant"() {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>, values = dense_resource<torch_tensor_16_32_torch.float32> : tensor<16x32xf32>} : () -> tensor<8x32xf32>
// CHECK:          %[[VAL_1:.*]] = "tx8be.Output"(%[[VAL_0]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<8x32xf32>) -> tensor<8x32xf32>
// CHECK:          return %[[VAL_1]] : tensor<8x32xf32>
// CHECK:        }
func.func @torch.vtensor.literal$distribute() -> !torch.vtensor<[8,32],f32> {
  %int2 = torch.constant.int 2
  %0 = torch.vtensor.literal(dense_resource<torch_tensor_16_32_torch.float32> : tensor<16x32xf32>) : !torch.vtensor<[16, 32],f32>
  %1 = torch.rpu.distributed_slice_op %0, %int2 : !torch.vtensor<[16,32],f32>, !torch.int -> !torch.vtensor<[8,32],f32>
  return %1 : !torch.vtensor<[8,32],f32>
}


// CHECK-LABEL:  @torch.rpu.reduce_sum_op$distribute(
// CHECK-SAME:                                       %[[ARG_0:.*]]: tensor<2x8xf16>) -> tensor<2x8xf16> {
// CHECK:          %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x8xf16>) -> tensor<2x8xf16>
// CHECK:          %[[VAL_1:.*]] = "tx8be.AllReduce"(%[[VAL_0]]) {allgather_batch = false, comm_rank = #tx8be<rankscope_mode CHIP>, comm_region_id = dense<{{\[\[}}0, 1]]> : tensor<1x2xi64>, comm_region_num = 1 : i32, comm_region_x = 1 : i32, comm_region_y = 2 : i32, dp_allreduce = 0 : i32, layout_str = "Unknown", op_mode = #tx8be<TxcclMode Dual>, sync_spm_idx = 0 : i32, tilenum_mode = #tx8be<C2CTileNumMode Tile1Mode>} : (tensor<2x8xf16>) -> tensor<2x8xf16>
// CHECK:          %[[VAL_2:.*]] = "tx8be.Output"(%[[VAL_1]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x8xf16>) -> tensor<2x8xf16>
// CHECK:          return %[[VAL_2]] : tensor<2x8xf16>
// CHECK:        }
func.func @torch.rpu.reduce_sum_op$distribute(%arg0: !torch.vtensor<[2,8],f16>) -> !torch.vtensor<[2,8],f16> {
  %int2 = torch.constant.int 2
  %0 = torch.prim.ListConstruct %arg0 : (!torch.vtensor<[2,8],f16>) -> !torch.list<vtensor>
  %1 = torch.rpu.reduce_sum_op %0, %int2 : !torch.list<vtensor>, !torch.int -> !torch.vtensor<[2,8],f16>
  return %1 : !torch.vtensor<[2,8],f16>
}


// CHECK-LABEL:  @torch.rpu.allgather_op$distribute(
// CHECK-SAME:                                       %[[ARG_0:.*]]: tensor<2x8xf16>) -> tensor<2x16xf16> {
// CHECK:          %[[VAL_0:.*]] = "tx8be.Input"(%[[ARG_0]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x8xf16>) -> tensor<2x8xf16>
// CHECK:          %[[VAL_1:.*]] = "tx8be.AllGather"(%[[VAL_0]]) {all_gather_dim = 1 : i32, allgather_batch = false, comm_rank = #tx8be<rankscope_mode CHIP>, comm_region_id = dense<{{\[\[}}0, 1]]> : tensor<1x2xi64>, comm_region_num = 1 : i32, comm_region_x = 1 : i32, comm_region_y = 2 : i32, dp_allgather = 0 : i32, layout_str = "Unknown", mem_scope = #tx8be<memscope_mode SPM>, op_mode = #tx8be<TxcclMode DualDTE>, sync_spm_idx = 0 : i32, tilenum_mode = #tx8be<C2CTileNumMode Tile1Mode>} : (tensor<2x8xf16>) -> tensor<2x16xf16>
// CHECK:          %[[VAL_2:.*]] = "tx8be.Output"(%[[VAL_1]]) {layout_str = "Tensor", mem_scope = #tx8be<memscope_mode DDR>} : (tensor<2x16xf16>) -> tensor<2x16xf16>
// CHECK:          return %[[VAL_2]] : tensor<2x16xf16>
// CHECK:        }
func.func @torch.rpu.allgather_op$distribute(%arg0: !torch.vtensor<[2,8],f16>) -> !torch.vtensor<[2,16],f16> {
  %int1 = torch.constant.int 1
  %0 = torch.prim.ListConstruct %arg0 : (!torch.vtensor<[2,8],f16>) -> !torch.list<vtensor>
  %1 = torch.rpu.all_gather_op %0, %int1 : !torch.list<vtensor>, !torch.int -> !torch.vtensor<[2,16],f16>
  return %1 : !torch.vtensor<[2,16],f16>
}
