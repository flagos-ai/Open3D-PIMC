//===----------------------------------------------------------------------===//
//
// Copyright (C) 2024 Tsingmicro Technologies Inc.  All rights reserved.
//
//===----------------------------------------------------------------------===//

// =============================================================================
//
// Defines Tx8be Dialect operations.
//
//===----------------------------------------------------------------------===//

#ifndef TX8BE_OPS
#define TX8BE_OPS

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "torch-mlir/Interfaces/ShapeInferenceOpInterface.td"

// =============================================================================
//
// Defines Tx8be Dialect.
//
//===----------------------------------------------------------------------===//

def Tx8be_Dialect : Dialect {
  let name = "tx8be";
  let summary = "A low-level dialect for tx8 backend specification";
  let cppNamespace = "::tx8be_mlir::tx8be";
  let useDefaultAttributePrinterParser = 1;
  let usePropertiesForAttributes = 0;
}

//===----------------------------------------------------------------------===//
// Tx8be Attributes.
//===----------------------------------------------------------------------===//

class Tx8be_Attr<string attrName, string attrMnemonic, list<Trait> traits = []>
    : AttrDef<Tx8be_Dialect, attrName, traits> {
  let mnemonic = attrMnemonic;
}

def Tx8be_LayoutMode : I32EnumAttr<"LayoutMode",
    "Specify the layout mode of data in memory",
    [
      I32EnumAttrCase<"Tensor", 0>,  // Flatten tensor for any shape, include vector
      I32EnumAttrCase<"NHWC", 1>,
      I32EnumAttrCase<"NCHW", 2>,    // Only InputOp can set, then must add TransposeOp to NHWC
      I32EnumAttrCase<"NCxHWc", 3>,
      I32EnumAttrCase<"NMK", 4>,
      I32EnumAttrCase<"NKxMk", 5>,
      I32EnumAttrCase<"NDHWC", 6>,   // For 3D Conv/Pool/Deconv
      I32EnumAttrCase<"NCDHW", 7>,   // Only InputOp can set, then must add TransposeOp to NDHWC
      I32EnumAttrCase<"NDCxHWc", 8>, // For 3D Conv/Pool/Deconv
      I32EnumAttrCase<"HWOI", 9>,//KyKxFC
      I32EnumAttrCase<"CxHWOI", 10>,//CxKyKxFc
      I32EnumAttrCase<"MK", 11>,
      I32EnumAttrCase<"KxMk", 12>,
      I32EnumAttrCase<"Tuple", 13>,
      I32EnumAttrCase<"HWIO", 14>,//KyKxCF
      I32EnumAttrCase<"OIHW", 15>,//FCKyKx
      I32EnumAttrCase<"IOHW", 16>,//CFKyKx
      I32EnumAttrCase<"KM", 17>,
      I32EnumAttrCase<"NKM", 18>,
      I32EnumAttrCase<"CNHW", 19>,
      I32EnumAttrCase<"HWCN", 20>,
      I32EnumAttrCase<"HWNC", 21>,
      I32EnumAttrCase<"Unknown", 22>,
      I32EnumAttrCase<"DHWOI", 23>,//KyKxFC
      I32EnumAttrCase<"CxDHWOI", 24>,//CxKyKxFc
      I32EnumAttrCase<"DHWIO", 25>,//KyKxCF
      I32EnumAttrCase<"OIDHW", 26>,//FCKyKx
      I32EnumAttrCase<"IODHW", 27>,//CFKyKx
      I32EnumAttrCase<"NTensor", 34>,
      I32EnumAttrCase<"Cx",  33>,
      I32EnumAttrCase<"NCx", 35>,
      I32EnumAttrCase<"DEBUG", 100>,
    ]>{
  let genSpecializedAttr = 0;
  let cppNamespace = "::tx8be_mlir::tx8be";
}
def Tx8be_LayoutModeAttr : EnumAttr<Tx8be_Dialect, Tx8be_LayoutMode, "Layout_mode">;

def Tx8be_MemScopeMode : I32EnumAttr<"MemScopeMode",
    "Specify the memory scope",
    [
      I32EnumAttrCase<"DDR", 0>,
      I32EnumAttrCase<"SPM", 1>,
    ]> {
  let genSpecializedAttr = 0;
  let cppNamespace = "::tx8be_mlir::tx8be";
}
def Tx8be_MemScopeModeAttr : EnumAttr<Tx8be_Dialect, Tx8be_MemScopeMode, "memscope_mode">;

def Tx8be_ParallelMode : I32EnumAttr<"ParallelMode",
    "Specify the parallel mode",
    [
      I32EnumAttrCase<"DP", 0>, // Data Parallel
      I32EnumAttrCase<"TP", 1>, // Tensor Parallel
      I32EnumAttrCase<"MIX", 2>, // DP and TP mix
      I32EnumAttrCase<"UNNECESSARY", 3>,
    ]> {
  let genSpecializedAttr = 0;
  let cppNamespace = "::tx8be_mlir::tx8be";
}
def Tx8be_ParallelModeAttr : EnumAttr<Tx8be_Dialect, Tx8be_ParallelMode, "parallel_mode">;

def Tx8be_StreamMode : I32EnumAttr<"StreamMode",
    "Specify the stream mode",
    [
      I32EnumAttrCase<"UNICAST", 0>,
      I32EnumAttrCase<"BROADCAST", 1>,
      I32EnumAttrCase<"GATHER", 2>,
      I32EnumAttrCase<"SCATTER", 3>,
      I32EnumAttrCase<"SHUFFLE", 4>,
    ]> {
  let genSpecializedAttr = 0;
  let cppNamespace = "::tx8be_mlir::tx8be";
}
def Tx8be_StreamModeAttr : EnumAttr<Tx8be_Dialect, Tx8be_StreamMode, "stream_mode">;

def Tx8be_ReduceType : I32EnumAttr<"ReduceType",
    "Specify the reduce type",
    [
      I32EnumAttrCase<"SUM", 0>,
      I32EnumAttrCase<"AVG", 1>,
      I32EnumAttrCase<"MAX", 2>,
      I32EnumAttrCase<"MIN", 3>,
      I32EnumAttrCase<"AND", 4>,
      I32EnumAttrCase<"OR", 5>,
      I32EnumAttrCase<"MUL", 6>,
    ]> {
  let genSpecializedAttr = 0;
  let cppNamespace = "::tx8be_mlir::tx8be";
}
def Tx8be_ReduceTypeAttr : EnumAttr<Tx8be_Dialect, Tx8be_ReduceType, "reduce_type">;

def Tx8be_RankScopeMode : I32EnumAttr<"RankScopeMode",
    "Specify the rank scope",
    [
      I32EnumAttrCase<"CHIP", 0>,
      I32EnumAttrCase<"TILE", 1>,
      I32EnumAttrCase<"Unknown", 2>,
    ]> {
  let genSpecializedAttr = 0;
  let cppNamespace = "::tx8be_mlir::tx8be";
}
def Tx8be_RankScopeModeAttr : EnumAttr<Tx8be_Dialect, Tx8be_RankScopeMode, "rankscope_mode">;

def Tx8be_ResizeType : I32EnumAttr<"ResizeType",
    "Specify the resize type",
    [
      I32EnumAttrCase<"NEAREST", 0>,
      I32EnumAttrCase<"BILINEAR", 1>,
    ]> {
  let genSpecializedAttr = 0;
  let cppNamespace = "::tx8be_mlir::tx8be";
}
def Tx8be_ResizeTypeAttr : EnumAttr<Tx8be_Dialect, Tx8be_ResizeType, "resize_type">;

def Tx8be_CompareType : I32EnumAttr<"CompareType",
    "Specify the compare type",
    [
      I32EnumAttrCase<"EQ", 0>,//equal
      I32EnumAttrCase<"NE", 1>,//not equal
      I32EnumAttrCase<"GE", 2>,//greater than
      I32EnumAttrCase<"GT", 3>,//greater less
      I32EnumAttrCase<"LE", 4>,//less equal
      I32EnumAttrCase<"LT", 5>,//less than
    ]> {
  let genSpecializedAttr = 0;
  let cppNamespace = "::tx8be_mlir::tx8be";
}

def Tx8be_CompareTypeAttr : EnumAttr<Tx8be_Dialect, Tx8be_CompareType, "compare_type">;

def Tx8be_RoPEMode : I32EnumAttr<"RoPEMode",
    "Specify the layout mode of data in memory",
    [
      I32EnumAttrCase<"Vector", 0>,  // rotate base vector wise
      I32EnumAttrCase<"Point", 1>, // rotate base point
    ]>{
  let genSpecializedAttr = 0;
  let cppNamespace = "::tx8be_mlir::tx8be";
}
def Tx8be_RoPEModeAttr : EnumAttr<Tx8be_Dialect, Tx8be_RoPEMode, "RoPE_Mode">;

def Tx8be_GemmMode : I32EnumAttr<"GemmMode",
    "Specify the gemm mode",
    [
      I32EnumAttrCase<"Normal", 0>,  // 普通的gemm
      I32EnumAttrCase<"Psum", 1>,    // pusm输出的gemm，也可以不用，输出的dtype就可以表示
      I32EnumAttrCase<"Dim4", 2>,    // 4维的gemm
      I32EnumAttrCase<"GTrans", 3>,  // gemm+reshape+transpose的特定模式
      I32EnumAttrCase<"TransG", 4>,  // transpose+reshape+gemm的特定模式
      I32EnumAttrCase<"KVGemm", 5>,  // reshape+gemm+reshape的特定模式
      I32EnumAttrCase<"QKGemm", 6>,  // reshape+(transpose+)reshape+gemm的特定模式
    ]>{
  let genSpecializedAttr = 0;
  let cppNamespace = "::tx8be_mlir::tx8be";
}
def Tx8be_GemmModeAttr : EnumAttr<Tx8be_Dialect, Tx8be_GemmMode, "GemmMode">;

def Tx8be_TxcclMode : I32EnumAttr<"TxcclMode",
    "Specify the ccl op mode",
    [
      I32EnumAttrCase<"Dual", 0>,      // 双环 stream
      I32EnumAttrCase<"Single", 1>,    // 单环 stream
      I32EnumAttrCase<"Parallel", 2>,  // 并行 stream
      I32EnumAttrCase<"DualSeparateSingle", 3>,  // 分开的单环组成的双环，只在卡级别时才能使用，一半tile正向，一半tile反向
      I32EnumAttrCase<"DualDTE", 4>,      // 双环 DTE
      I32EnumAttrCase<"SingleDTE", 5>,    // 单环 DTE
      I32EnumAttrCase<"ParallelDTE", 6>,  // 并行 DTE
      I32EnumAttrCase<"ParallelPipelineDTE", 7>,  // 并行流水 DTE
      I32EnumAttrCase<"DualSeparateSingleDTE", 8>,  // DualSeparateSingle对应的 DTE模式
      I32EnumAttrCase<"RecursiveDoubleDTE", 9>,     // 递归倍增 DTE模式
      I32EnumAttrCase<"RecursiveDoubleDTEFlat", 10>,     // 递归倍增 DTE模式
      I32EnumAttrCase<"DualSeparateSingleDTEFlagPerf", 11>,  // DualSeparateSingle对应的 DTE模式, 针对flagperf优化
    ]>{
  let genSpecializedAttr = 0;
  let cppNamespace = "::tx8be_mlir::tx8be";
}
def Tx8be_TxcclModeAttr : EnumAttr<Tx8be_Dialect, Tx8be_TxcclMode, "TxcclMode">;

def Tx8be_C2CTileNumMode : I32EnumAttr<"C2CTileNumMode",
    "Specific number of tiles used for Chip to Chip Communication",
    [
      I32EnumAttrCase<"Tile1Mode", 1>,    // 使用tile id: 0
      I32EnumAttrCase<"Tile2Mode", 2>,    // 使用tile id: 0, 1
      I32EnumAttrCase<"Tile4Mode", 4>,    // 使用tile id: 5, 6，9, 10; 中间2x2
      I32EnumAttrCase<"Tile9Mode", 9>,    // 使用tile id: 0, 1, 2, 4, 5, 6, 8, 9, 10; 左上角3x3
    ]>{
  let genSpecializedAttr = 0;
  let cppNamespace = "::tx8be_mlir::tx8be";
}
def Tx8be_C2CTileNumModeAttr : EnumAttr<Tx8be_Dialect, Tx8be_C2CTileNumMode, "C2CTileNumMode">;

def Tx8be_GridSampleMode : I32EnumAttr<"GridSampleMode",
    "Specify the GridSample mode type",
    [
      I32EnumAttrCase<"BILINEAR", 0>,
      I32EnumAttrCase<"NEAREST", 1>,
      I32EnumAttrCase<"CUBIC", 2>,
    ]> {
  let genSpecializedAttr = 0;
  let cppNamespace = "::tx8be_mlir::tx8be";
}
def Tx8be_GridSampleModeAttr : EnumAttr<Tx8be_Dialect, Tx8be_GridSampleMode, "GridSampleMode">;

def Tx8be_GridSamplePadMode : I32EnumAttr<"GridSamplePadMode",
    "Specify the GridSample Padding mode type",
    [
      I32EnumAttrCase<"ZEROS", 0>,
      I32EnumAttrCase<"BORDER", 1>,
      I32EnumAttrCase<"REFLECTION", 2>,
    ]> {
  let genSpecializedAttr = 0;
  let cppNamespace = "::tx8be_mlir::tx8be";
}
def Tx8be_GridSamplePadModeAttr : EnumAttr<Tx8be_Dialect, Tx8be_GridSamplePadMode, "GridSamplePadMode">;

def Tx8be_ParallelAttr : Tx8be_Attr<"Parallel", "parallel_attr"> {
  let summary = "Structure of parallel information.";

  let parameters = (ins
    "ParallelModeAttr": $parallel,
    "bool": $is_dp_inner,    // dp dimesion is in the inner, otherwise tp
    // 目前只考虑tile按一维排列，只有x有用，y、z都默认为1
    // dp相乘与sharding相乘一致，目前是dp_dim_x与sharding相乘一致，暂时没用
    // tp_dim_x表示重复的次数
    // 默认内层重复外层切分，比如0000111122223333，gemm的左输入
    // is_dp_inner为true时，内层切分外层重复，比如0123012301230123，gemm的右输入
    "int32_t": $dp_dim_x,    // data parallel dimesion at x axis
    "int32_t": $dp_dim_y,    // data parallel dimesion at y axis
    "int32_t": $dp_dim_z,    // data parallel dimesion at z axis
    "int32_t": $tp_dim_x,    // tensor parallel dimesion at x axis
    "int32_t": $tp_dim_y,    // tensor parallel dimesion at y axis
    "int32_t": $tp_dim_z,    // tensor parallel dimesion at z axis
    "bool": $sharding_is_given,                   // true: is given, false: is not
    "::mlir::DenseI32ArrayAttr": $shape_spatial_sharding  // Shape split info
  );
  let cppNamespace = "::tx8be_mlir::tx8be";
  let assemblyFormat = "`<` struct(params) `>`";
}

def Tx8be_TuplegaddrsAttr : Tx8be_Attr<"Tuplegaddrs", "Tuplegaddrs_attr"> {
  let summary = "GAddrs of tuple elements.";

  let parameters = (ins
    "::mlir::DenseI32ArrayAttr": $g_ddr_idxs  // global ddr idx of elements of tuple
  );
  let cppNamespace = "::tx8be_mlir::tx8be";
  let assemblyFormat = "`<` struct(params) `>`";
}

def Tx8be_DevAttr : Tx8be_Attr<"Dev", "dev_attr"> {
  let summary = "Structure of op parameters on device.";

  let parameters = (ins
    "uint64_t": $imm_size,                // Output memory addr offset
    "LayoutModeAttr": $mem_layout,          // Layout
    "bool": $multi_buf_en,                  // for double buffering
    "int32_t": $multi_buf_num,              // for double buffering
    "::mlir::DenseI64ArrayAttr": $out_shape_buf_idx,   // index for dynamic shape buffer on runtime
    "::mlir::DenseI64ArrayAttr": $temporal_mem_slice,  // for compute local buffer size
    "int32_t": $source_type,                   // Software pipeline stage
    "int64_t": $imm_addr,
    "::mlir::DenseI64ArrayAttr": $mem_addr  // use array for multibuffer
  );
  let cppNamespace = "::tx8be_mlir::tx8be";
  let assemblyFormat = "`<` struct(params) `>`";
}

def Tx8be_GroupInAttr : Tx8be_Attr<"GroupIn", "group_in_attr"> {
  let summary = "Structure of group input attribute.";

  let parameters = (ins
    "::mlir::DenseI32ArrayAttr": $window_size, // kH, KW, KT
    "::mlir::DenseI32ArrayAttr": $pad_size, // up_pad_h, dn_pad_h, lf_pad_w, rt_pad_w, up_pad_t, dn_pad_t
    "::mlir::DenseI32ArrayAttr": $stride    // stride_h, stride_w, stride_t
  );
  let cppNamespace = "::tx8be_mlir::tx8be";
  let assemblyFormat = "`<` struct(params) `>`";
}

def Tx8beDim : ArrayRefParameter<"int64_t", "Dimension"> {
  let parser = "tx8be_mlir::tx8be::parseIntArray($_parser)";
  let printer = "tx8be_mlir::tx8be::printIntArray($_printer, $_self)";
}

def ScatterDimensionNumbers : AttrDef<Tx8be_Dialect, "ScatterDimensionNumbers"> {
  let mnemonic = "scatter";
  let summary = "Attribute that models the dimension information for scatter";
  let parameters = (ins
      Tx8beDim:$updateWindowDims,
      Tx8beDim:$insertedWindowDims,
      Tx8beDim:$scatterDimsToOperandDims,
      "int64_t":$indexVectorDim
  );
  let hasCustomAssemblyFormat = 1;
}

def GatherDimensionNumbers : AttrDef<Tx8be_Dialect, "GatherDimensionNumbers"> {
  let mnemonic = "gather";
  let summary = "Attribute that models the dimension information for gather";
  let parameters = (ins
      Tx8beDim:$offsetDims,
      Tx8beDim:$collapsedSliceDims,
      Tx8beDim:$startIndexMap,
      "int64_t":$indexVectorDim
  );
  let hasCustomAssemblyFormat = 1;
}

//===----------------------------------------------------------------------===//
// Tx8be Types.
//===----------------------------------------------------------------------===//
def AnyTensorOrNone: AnyTypeOf<[AnyRankedTensor, NoneType]>;
def Tx8be_Tuple : NestedTupleOf<[AnyRankedTensor]>;
def AnyTensorOrTuple : AnyTypeOf<[AnyTensor,  Tx8be_Tuple]>;
def Tx8be_Pred : TypeAlias<I1, "pred (AKA boolean or 1-bit integer)">;
def Tx8be_PredTensor : TensorOf<[Tx8be_Pred]>;
def Tx8be_Token : Type<CPred<"mlir::isa<TokenType>($_self)">, "token">;
def Tx8be_TensorOrTokenOrTuple  : AnyTypeOf<[AnyTensor, Tx8be_Token, Tx8be_Tuple]>;
def Tx8be_SInt : SignlessIntOfWidths<[4, 8, 16, 32, 64]>;
def Tx8be_UInt : UnsignedIntOfWidths<[4, 8, 16, 32, 64]>;
def Tx8be_Int : AnyTypeOf<[Tx8be_SInt, Tx8be_UInt]>;
//===----------------------------------------------------------------------===//
// Tx8be Op Definition.
//===----------------------------------------------------------------------===//

class Tx8be_Op<string mnemonic, list<Trait> traits = []> :
    Op<Tx8be_Dialect, mnemonic, traits> ;

def Tx8be_NoneOp : Tx8be_Op<"None"> {
  let summary = "None Operator";
  let description = [{
    This operation can be used to represent the absence of a value. It is typically
    used as an argument to operators that have optional parameters.

    Example:
    ```MLIR
      %cst = "Tx8be.None"() {value} : () -> none
    ```
  }];

  let results = (outs NoneType:$none_val);

  let builders = [
    OpBuilder<(ins),[{
      build($_builder, $_state, $_builder.getNoneType());
    }]>];
}

def Tx8be_InputOp : Tx8be_Op<"Input",
    []> {
  let summary = "Input Operator";

  let description = [{
  }];
  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    DefaultValuedAttr<Tx8be_MemScopeModeAttr, "tx8be::MemScopeMode::DDR">:$mem_scope,
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<I64ArrayAttr>:$i_shape_idx, // Global shape buffer index
    OptionalAttr<I32Attr>:$g_ddr_idx  // Input DDR Address index
  );

  let results = (outs AnyTensor:$output);
}

def Tx8be_ConstantOp : Tx8be_Op<"Constant",
    [IsolatedFromAbove]> {
  let summary = "Constant Operator";

  let description = [{
  }];

  let arguments = (ins
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    OptionalAttr<ElementsAttr>:$values,
    DefaultValuedAttr<Tx8be_MemScopeModeAttr, "tx8be::MemScopeMode::DDR">:$mem_scope,
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel
  );

  let results = (outs AnyTensor:$output);

}

def Tx8be_OutputOp : Tx8be_Op<"Output",
    []> {
  let summary = "Output Operator";

  let description = [{
  }];

  let arguments = (ins
    AnyTensorOrTuple:$input,//AnyTensor
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    DefaultValuedAttr<Tx8be_MemScopeModeAttr, "tx8be::MemScopeMode::DDR">:$mem_scope,
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<I64ArrayAttr>:$o_shape_idx,  // Global shape buffer index
    OptionalAttr<I32Attr>:$g_ddr_idx     // Output DDR Address index
  );

  let results = (outs AnyTensorOrTuple:$output);//AnyTensor
}

def Tx8be_DeconvInsertOp : Tx8be_Op<"DeconvInsert",
  []> {
  let summary = "DeconvInsert operator";

  let description = [{
    DeconvInsert consumes an input feature to extended feature by insert_dilation.
  }];

  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedAttr<I64ArrayAttr, "{1, 1}">:$insert_dilation,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input, "::mlir::ArrayAttr":$insert_dilation), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, resultType, input, insert_dilation, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];

  let results = (outs AnyTensor:$output);
}

def Tx8be_Conv3dWeightGradOp : Tx8be_Op<"Conv3dWeightGrad",
    []> {
  let summary = "Conv3d Backward Operator";

  let description = [{
    The convolution operator consumes an input tensor and a filter, and
    computes the output.
  }];

  let arguments = (ins
    AnyTensor:$input,          // layout: NDHWC
    AnyTensor:$filter,         // layout: DHWOI
    AnyTensorOrNone:$bias,
    AnyTensorOrNone:$scale,
    I64ArrayAttr:$dilation,    // lhs layout: Dt,Dh,Dw
    I64ArrayAttr:$kernel_shape,// layout: Kt,Kh,Kw
    I64ArrayAttr:$strides,     // stride_t, stride_h, stride_w
    I64ArrayAttr:$pads,        // padt[2],padh[2],padw[2],
    DefaultValuedAttr<I64ArrayAttr, "{0, 0}">:$insert,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    DefaultValuedAttr<I64Attr, "1">:$group,
    DefaultValuedAttr<BoolAttr, "false">:$relu_en,
    DefaultValuedAttr<BoolAttr, "false">:$sparse_en,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input, "::mlir::Value":$filter, "::mlir::Value":$bias, "::mlir::Value":$scale, "::mlir::ArrayAttr":$dilation, "::mlir::ArrayAttr":$kernel_shape, "::mlir::ArrayAttr":$strides, "::mlir::ArrayAttr":$pads), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, resultType, input, filter, bias, scale, dilation, kernel_shape, strides, pads, ArrayAttr(), layout_str, IntegerAttr(), BoolAttr(), BoolAttr(), ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];

  let results = (outs AnyTensor:$output);

  // Enable registering canonicalization patterns with this operation.
}

def Tx8be_Conv3dForwardOp : Tx8be_Op<"Conv3dForward",
    []> {
  let summary = "Conv3d Forward Operator";

  let description = [{
    The convolution operator consumes an input tensor and a filter, and
    computes the output.
  }];

  let arguments = (ins
    AnyTensor:$input,          // layout: NDHWC
    AnyTensor:$filter,         // layout: DHWOI
    AnyTensorOrNone:$bias,
    AnyTensorOrNone:$scale,
    I64ArrayAttr:$dilation,    // lhs layout: Dt,Dh,Dw
    I64ArrayAttr:$kernel_shape,// layout: Kt,Kh,Kw
    I64ArrayAttr:$strides,     // stride_t, stride_h, stride_w
    I64ArrayAttr:$pads,        // padt[2],padh[2],padw[2],
    DefaultValuedAttr<I64ArrayAttr, "{0, 0}">:$insert,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    DefaultValuedAttr<I64Attr, "1">:$group,
    DefaultValuedAttr<BoolAttr, "false">:$relu_en,
    DefaultValuedAttr<BoolAttr, "false">:$sparse_en,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input, "::mlir::Value":$filter, "::mlir::Value":$bias, "::mlir::Value":$scale, "::mlir::ArrayAttr":$dilation, "::mlir::ArrayAttr":$kernel_shape, "::mlir::ArrayAttr":$strides, "::mlir::ArrayAttr":$pads), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, resultType, input, filter, bias, scale, dilation, kernel_shape, strides, pads, ArrayAttr(), layout_str, IntegerAttr(), BoolAttr(), BoolAttr(), ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];

  let results = (outs AnyTensor:$output);

  // Enable registering canonicalization patterns with this operation.
}

def Tx8be_Conv2dForwardOp : Tx8be_Op<"Conv2dForward",
    []> {
  let summary = "Conv2d Forward Operator";

  let description = [{
    The convolution operator consumes an input tensor and a filter, and
    computes the output.
  }];

  let arguments = (ins
    AnyTensor:$input,          // layout: NHWC
    AnyTensor:$filter,         // layout: HWOI
    AnyTensorOrNone:$bias,
    AnyTensorOrNone:$scale,
    Optional<AnyTensorOrNone>:$sparse,
    I64ArrayAttr:$dilation,    // lhs layout: Dh,Dw
    I64ArrayAttr:$kernel_shape,// layout: Kh,Kw
    I64ArrayAttr:$strides,     // stride_h, stride_w
    I64ArrayAttr:$pads,        // up,down,left,right
    DefaultValuedAttr<I64ArrayAttr, "{0, 0}">:$insert,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    DefaultValuedAttr<I64Attr, "1">:$group,
    DefaultValuedAttr<BoolAttr, "false">:$relu_en,
    DefaultValuedAttr<BoolAttr, "false">:$sparse_en,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input, "::mlir::Value":$filter, "::mlir::Value":$bias, "::mlir::Value":$scale, "::mlir::Value":$sparse, "::mlir::ArrayAttr":$dilation, "::mlir::ArrayAttr":$kernel_shape, "::mlir::ArrayAttr":$strides, "::mlir::ArrayAttr":$pads), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, resultType, input, filter, bias, scale, sparse, dilation, kernel_shape, strides, pads, ArrayAttr(), layout_str, IntegerAttr(), BoolAttr(), BoolAttr(), ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];

  let results = (outs AnyTensor:$output);

  // Enable registering canonicalization patterns with this operation.
}

def Tx8be_DpConv2dForwardOp : Tx8be_Op<"DpConv2dForward",
    []> {
  let summary = "Conv2d Forward Operator";

  let description = [{
    The convolution operator consumes an input tensor and a filter, and
    computes the output.
  }];

  let arguments = (ins
    AnyTensor:$input,          // layout: NHWC
    AnyTensor:$filter,         // layout: HWOI
    AnyTensorOrNone:$bias,
    AnyTensorOrNone:$scale,
    I64ArrayAttr:$dilation,    // lhs layout: Dh,Dw
    I64ArrayAttr:$kernel_shape,// layout: Kh,Kw
    I64ArrayAttr:$strides,     // stride_h, stride_w
    I64ArrayAttr:$pads,        // up,down,left,right
    DefaultValuedAttr<I64ArrayAttr, "{0, 0}">:$insert,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    DefaultValuedAttr<I64Attr, "1">:$group,
    DefaultValuedAttr<BoolAttr, "false">:$relu_en,
    DefaultValuedAttr<BoolAttr, "false">:$sparse_en,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input, "::mlir::Value":$filter, "::mlir::Value":$bias, "::mlir::Value":$scale, "::mlir::ArrayAttr":$dilation, "::mlir::ArrayAttr":$kernel_shape, "::mlir::ArrayAttr":$strides, "::mlir::ArrayAttr":$pads), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, resultType, input, filter, bias, scale, dilation, kernel_shape, strides, pads, ArrayAttr(), layout_str, IntegerAttr(), BoolAttr(), BoolAttr(), ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];

  let results = (outs AnyTensor:$output);

  // Enable registering canonicalization patterns with this operation.
}

def Tx8be_QuantConv2dOp : Tx8be_Op<"QuantConv2d",
    []> {
  let summary = "Quantized Conv2d Forward Operator";

  let description = [{
    The quantized conv2d operation.
       O_int32 = Sum_{I_int8*W_int8}
       O_int16 = Clip_int16(O_int32>>q1)
       O_int17 = O_int16+B(c)_int16
       O_int9 = Clip_int9(RoundQ (O_int17*S(c)_int16, q2))
       O_int8 = Clip_int8(O_int9 + zp_cur_int8)
  }];

  let arguments = (ins
    AnyTensor:$input,          // layout: NHWC
    AnyTensor:$filter,         // layout: HWOI
    //qconv2d
    AnyTensorOrNone:$bias_conv_int16,
    AnyTensorOrNone:$scale_p_conv_int16,
    AnyTensorOrNone:$scale_n_conv_int16,
    OptionalAttr<SI8Attr>:$act_zp,
    OptionalAttr<UI8Attr>:$q1,
    OptionalAttr<UI8Attr>:$q2,
    OptionalAttr<SI8Attr>:$output_zp,
    I64ArrayAttr:$dilation,   // layout: Dh,Dw
    I64ArrayAttr:$kernel_shape,// layout: Kh,Kw
    I64ArrayAttr:$strides,     // stride_h, stride_w
    I64ArrayAttr:$pads,        // up,down,left,right
    DefaultValuedAttr<I64ArrayAttr, "{0, 0}">:$insert,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    DefaultValuedAttr<I64Attr, "1">:$group,
    DefaultValuedAttr<I8Attr, "0">:$relu_type, // 0: no relu, 1: relu, 2: leakyRelu
    DefaultValuedAttr<BoolAttr, "false">:$sparse_en,
    DefaultValuedAttr<BoolAttr, "false">:$asym_quant,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input, "::mlir::Value":$filter, "::mlir::Value":$bias_conv_int16, "::mlir::Value":$scale_p_conv_int16,
    "::mlir::Value":$scale_n_conv_int16, "::mlir::IntegerAttr":$act_zp, "::mlir::IntegerAttr":$q1, "::mlir::IntegerAttr":$q2, "::mlir::IntegerAttr":$output_zp, "::mlir::ArrayAttr":$dilation, "::mlir::ArrayAttr":$kernel_shape, "::mlir::ArrayAttr":$strides, "::mlir::ArrayAttr":$pads), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, resultType, input, filter, bias_conv_int16, scale_p_conv_int16, scale_n_conv_int16, act_zp, q1, q2, output_zp, dilation, kernel_shape, strides, pads, ArrayAttr(), layout_str, IntegerAttr(), IntegerAttr(), BoolAttr(), BoolAttr(), ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];

  let results = (outs AnyTensor:$output);

  // Enable registering canonicalization patterns with this operation.
}

def Tx8be_GemmOp : Tx8be_Op<"Gemm",
    []> {
  let summary = "Gemm Operator";

  let description = [{
    The Gemm operator.
  }];

  let arguments = (ins
    AnyTensor:$L,
    AnyTensor:$R,
    AnyTensorOrNone:$Psum,
    AnyTensorOrNone:$Bias,
    Variadic<AnyTensorOrNone>:$scales,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    DefaultValuedAttr<BoolAttr, "false">:$transL,
    DefaultValuedAttr<BoolAttr, "false">:$transR,
    DefaultValuedAttr<BoolAttr, "false">:$sparse_en,
    DefaultValuedAttr<Tx8be_GemmModeAttr, "tx8be::GemmMode::Normal">:$op_mode,
    DefaultValuedAttr<I64Attr, "0">:$scale_group_size,
    //DefaultValuedAttr<I8Attr, "0">:$op_mode,  // 0: normal
                                              // 1: psum
                                              // 2: 4维度的gemm
                                              // 3: gemm+reshape+transpose特别模式
                                              // 4: transpose+reshape+gemm特别模式
    OptionalAttr<SI8Attr>:$row_dim,  // Indicate which dimension is row when rank is more than 3
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$L, "::mlir::Value":$R, "::mlir::Value":$Psum, "::mlir::Value":$Bias, "::mlir::BoolAttr":$transL, "::mlir::BoolAttr":$transR, "::mlir::BoolAttr":$sparse_en, "GemmModeAttr":$op_mode), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(L.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(L.getContext());
      build($_builder, $_state, resultType, L, R, Psum, Bias,
            /*scales=*/::mlir::ValueRange{},
            layout_str, transL, transR, sparse_en,
            op_mode,
            /*scale_group_size=*/$_builder.getI64IntegerAttr(0),
            IntegerAttr(), ParallelAttr(), ParallelAttr(), DevAttr());
    }]>,
    // Backward-compatible builder matching the pre-`scales` signature so that
    // existing Gemm call sites need not pass an empty `scales` / scale_group_size.
    OpBuilder<(ins "::mlir::Type":$O, "::mlir::Value":$L, "::mlir::Value":$R,
               "::mlir::Value":$Psum, "::mlir::Value":$Bias,
               "::llvm::StringRef":$layout_str, "bool":$transL, "bool":$transR,
               "bool":$sparse_en,
               "::tx8be_mlir::tx8be::GemmMode":$op_mode,
               "::mlir::IntegerAttr":$row_dim,
               "::tx8be_mlir::tx8be::ParallelAttr":$chip_parallel,
               "::tx8be_mlir::tx8be::ParallelAttr":$tile_parallel,
               "::tx8be_mlir::tx8be::DevAttr":$dev_info), [{
      build($_builder, $_state, O, L, R, Psum, Bias,
            /*scales=*/::mlir::ValueRange{},
            layout_str, transL, transR, sparse_en,
            op_mode,
            /*scale_group_size=*/0,
            row_dim, chip_parallel, tile_parallel, dev_info);
    }]>
  ];
  // Enable registering canonicalization patterns with this operation.
let results = (outs AnyTensor:$O);
}

def Tx8be_QuantGemmOp : Tx8be_Op<"QuantGemm",
    []> {
  let summary = "Gemm Quantization Operator";
  let description = [{
    The Gemm Quantization operator.
       O_int32 = Sum_{I_int8*W_int8}
       O_int16 = Clip_int16(O_int32>>q1)
       O_int17 = O_int16+B(c)_int16
       O_int9 = Clip_int9(RoundQ (O_int17 *S(c)_int16, q2))
       O_int8 = Clip_int8(O_int9 + ZP2_int8)
  }];

  let arguments = (ins
    AnyTensor:$L,
    AnyTensor:$R,
    AnyTensorOrNone:$Psum,
    AnyTensorOrNone:$bias_gemm_int16,
    AnyTensorOrNone:$scale_gemm_int16,
    //Qgemm
    OptionalAttr<SI8Attr>:$act_zp,
    OptionalAttr<UI8Attr>:$q1,
    OptionalAttr<UI8Attr>:$q2,
    OptionalAttr<SI8Attr>:$output_zp,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    DefaultValuedAttr<BoolAttr, "false">:$transL,
    DefaultValuedAttr<BoolAttr, "false">:$transR,
    DefaultValuedAttr<BoolAttr, "false">:$sparse_en,
    DefaultValuedAttr<BoolAttr, "false">:$asym_quant,
    DefaultValuedAttr<I8Attr, "0">:$relu_type, // 0: no relu, 1: relu, 2: leakyRelu
    OptionalAttr<SI8Attr>:$row_dim,  // Indicate which dimension is row when rank is more than 3
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$L, "::mlir::Value":$R, "::mlir::Value":$Psum, "::mlir::Value":$bias_gemm_int16, "::mlir::Value":$scale_gemm_int16, "::mlir::IntegerAttr":$act_zp, "::mlir::IntegerAttr":$q1, "::mlir::IntegerAttr":$q2, "::mlir::IntegerAttr":$output_zp, "::mlir::BoolAttr":$transL, "::mlir::BoolAttr":$transR, "::mlir::BoolAttr":$sparse_en), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(L.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(L.getContext());
      build($_builder, $_state, resultType, L, R, Psum, bias_gemm_int16, scale_gemm_int16, act_zp, q1, q2, output_zp, layout_str, transL, transR, sparse_en, BoolAttr(), IntegerAttr(), IntegerAttr(), ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];
let results = (outs AnyTensor:$O);
}

def Tx8be_QuantOp : Tx8be_Op<"Quant", []> {
  let summary = "Quantization Operator";

  let description = [{
    The Quantization operator.
  }];

  let arguments = (ins
    AnyTensor:$input,
    OptionalAttr<F32Attr>:$output_zp,
    OptionalAttr<F32Attr>:$scale,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str
  );
let results = (outs AnyTensor:$output);
}

def Tx8be_Quant2Op : Tx8be_Op<"Quant2", []> {
  let summary = "Quantization Operator";

  let description = [{
    The Quantization operator.
  }];

  let arguments = (ins
    AnyTensor:$input,
    AnyTensorOrNone:$scale,
    AnyTensorOrNone:$output_zp,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    DefaultValuedOptionalAttr<BoolAttr, "false">:$has_group
  );
  let results = (outs AnyTensor:$output);
}

def Tx8be_Quant3Op : Tx8be_Op<"Quant3"> {
  let summary = "Quantization3 Operator";

  let description = [{
    The Quantization operator.
    `quant_mode` selects per-tensor (0), per-channel (1), per-token (2), block-wise (3).
    `axis` — axis for per-channel / block-wise.
    `scale_group_size` — block size for block-wise (hardware requires 32 elements/scale,
      scale_group_size/32 is the MXFP8 repeat factor, derived automatically).
    `scale` — pre-computed per-tensor scale value (static fallback).
    `scale_in` — pre-computed scale tensor operand (static mode). NoneType = dynamic mode.
  }];

  let arguments = (ins
    TensorOrMemRef<[AnyType]>:$input,
    AnyTypeOf<[TensorOrMemRef<[AnyType]>, NoneType]>:$scale_in,
    OptionalAttr<F32Attr>:$output_zp,
    DefaultValuedAttr<I64Attr, "0">:$quant_mode,
    DefaultValuedAttr<I64Attr, "-1">:$axis,
    DefaultValuedAttr<I64Attr, "0">:$scale_group_size
  );
  let results = (outs
    TensorOrMemRef<[AnyType]>:$output,
    TensorOrMemRef<[AnyType]>:$output_scale
  );
  let builders = [
    OpBuilder<(ins "::mlir::Value":$input), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto outputScaleType = UnrankedTensorType::get($_builder.getF32Type());
      build($_builder, $_state, resultType, outputScaleType, input, Value{},
            mlir::FloatAttr{}, 0, -1, 0);
    }]>];
  let assemblyFormat = [{
    operands attr-dict `:` functional-type(operands, results)
  }];
}

def Tx8be_DequantOp : Tx8be_Op<"Dequant",
    []> {
  let summary = "Quantization Operator";

  let description = [{
    The Dequant operator.
  }];

  let arguments = (ins
    AnyTensor:$input,
    AnyTensorOrNone:$output_zps,
    AnyTensorOrNone:$output_scales,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    OptionalAttr<F32Attr>:$output_zp,
    OptionalAttr<F32Attr>:$output_scale,
    DefaultValuedOptionalAttr<BoolAttr, "false">:$has_group
  );
  let results = (outs AnyTensor:$output);

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input, "::mlir::Value":$output_zps, "::mlir::Value":$output_scales), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, resultType, input, output_zps, output_scales, layout_str,
            $_builder.getF32FloatAttr(0.0), $_builder.getF32FloatAttr(1.0));
    }]>];

}

def Tx8be_Dequant2Op : Tx8be_Op<"Dequant2",
    []> {
  let summary = "Dequantization2 Operator";

  let description = [{
    The Dequant operator.
  }];

  let arguments = (ins
    AnyTensor:$input,
    AnyTensor:$output_zps,
    AnyTensor:$output_scales,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str
  );
  let results = (outs AnyTensor:$output);

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input, "::mlir::Value":$output_zps, "::mlir::Value":$output_scales), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, resultType, input, output_zps, output_scales, layout_str);
    }]>];

}

def Tx8be_Dequant3Op : Tx8be_Op<"Dequant3"> {
  let summary = "Dequantization3 Operator";

  let description = [{
    The Dequant operator.
  }];

  let arguments = (ins
    TensorOrMemRef<[AnyType]>:$input,
    AnyTypeOf<[TensorOrMemRef<[AnyType]>, NoneType]>:$output_zps,
    AnyTypeOf<[TensorOrMemRef<[AnyType]>, NoneType]>:$output_scales,
    DefaultValuedAttr<I64Attr, "0">:$quant_mode,
    DefaultValuedAttr<I64Attr, "-1">:$axis,
    DefaultValuedAttr<I64Attr, "0">:$scale_group_size
  );
  let results = (outs TensorOrMemRef<[AnyType]>:$output);
  let builders = [
    OpBuilder<(ins "::mlir::Value":$input), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      build($_builder, $_state, resultType, input, Value{}, Value{},
            0, -1, 0);
    }]>];
  let assemblyFormat = [{
    operands attr-dict `:` functional-type(operands, results)
  }];
}

def Tx8be_ClampOp : Tx8be_Op<"Clamp",
    []> {
  let summary = "Clamp operation";
  let description = [{
    Clamps every element of the operand tensor between a minimum and maximum value and produces a result tensor.
  }];
  let arguments = (ins
    AnyTensor:$min,
    AnyTensor:$operand,
    AnyTensor:$max,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters

    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let builders = [
    OpBuilder<(ins "::mlir::Value":$min, "::mlir::Value":$operand, "::mlir::Value":$max), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(operand.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(operand.getContext());
      build($_builder, $_state, resultType, min, operand, max, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];
  let results = (outs AnyTensor:$output);

  let hasCanonicalizer = 0;
}

def Tx8be_AddOp : Tx8be_Op<"add",
    [Pure,
    ]> {
  let summary = "Elementwise addition operator";

  let description = [{
    Elementwise addition of input1 and input2. Axis of size 1 will be broadcast,
    as necessary.
  }];

  let arguments = (ins
    AnyTensor:$input1,
    AnyTensor:$input2,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input1, "::mlir::Value":$input2), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input1.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input1.getContext());
      build($_builder, $_state, resultType, input1, input2, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];

  let results = (outs AnyTensor:$output);
}

def Tx8be_AndOp : Tx8be_Op<"and",
    []> {
  let summary = "Elementwise and operator";

  let description = [{
    Elementwise and operation of input1 and input2. Axis of size 1 will be broadcast,
    as necessary.
  }];

  let arguments = (ins
    AnyTensor:$input1,
    AnyTensor:$input2,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input1, "::mlir::Value":$input2), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input1.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input1.getContext());
      build($_builder, $_state, resultType, input1, input2, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];

  let results = (outs AnyTensor:$output);
}

def Tx8be_AddLinearOp : Tx8be_Op<"AddLinear",
    []> {
  let summary = "Elementwise addition operator";

  let description = [{
    alpha * input1 + beta * input2.
  }];

  let arguments = (ins
    AnyTensor:$input1,
    AnyTensor:$input2,
    AnyTensor:$alpha,
    AnyTensor:$beta,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input1, "::mlir::Value":$input2, "::mlir::Value":$alpha, "::mlir::Value":$beta), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input1.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input1.getContext());
      build($_builder, $_state, resultType, input1, input2, alpha, beta, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];

  let results = (outs AnyTensor:$output);
}

def Tx8be_OrOp : Tx8be_Op<"or",
    []> {
  let summary = "Elementwise or operator";

  let description = [{
    Elementwise or operation of input1 and input2. Axis of size 1 will be broadcast,
    as necessary.
  }];

  let arguments = (ins
    AnyTensor:$input1,
    AnyTensor:$input2,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input1, "::mlir::Value":$input2), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input1.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input1.getContext());
      build($_builder, $_state, resultType, input1, input2, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];

  let results = (outs AnyTensor:$output);
}

def Tx8be_SubOp : Tx8be_Op<"sub",
    [Pure,
    ]> {
  let summary = "Elementwise sub operator";

  let description = [{
    Elementwise sub of input1 and input2. Axis of size 1 will be broadcast,
    as necessary.
  }];

  let arguments = (ins
    AnyTensor:$input1,
    AnyTensor:$input2,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input1, "::mlir::Value":$input2), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input1.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input1.getContext());
      build($_builder, $_state, resultType, input1, input2, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];

  let results = (outs AnyTensor:$output);
}

def Tx8be_MulOp : Tx8be_Op<"mul",
    [Pure,
    ]> {
  let hasCanonicalizer = 1;
  let summary = "Elementwise mul operator";

  let description = [{
    Elementwise mul of input1 and input2. Axis of size 1 will be broadcast,
    as necessary.
  }];

  let arguments = (ins
    AnyTensor:$input1,
    AnyTensor:$input2,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input1, "::mlir::Value":$input2), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input1.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input1.getContext());
      build($_builder, $_state, resultType, input1, input2, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];

  let results = (outs AnyTensor:$output);
}
def Tx8be_DivOp : Tx8be_Op<"div",
    [Pure,
    ]> {
  let summary = "Elementwise div operator";

  let description = [{
    Elementwise div of input1 and input2. Axis of size 1 will be broadcast,
    as necessary.
  }];

  let arguments = (ins
    AnyTensor:$input1,
    AnyTensor:$input2,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input1, "::mlir::Value":$input2), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input1.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input1.getContext());
      build($_builder, $_state, resultType, input1, input2, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];

  let results = (outs AnyTensor:$output);
}

def Tx8be_TransposeOp : Tx8be_Op<"transpose",
    []> {
  let summary = "Transpose operator";
  let description = [{
    Transpose the input tensor similar to numpy. For example, when perm=(1,0,2),given an input tensor
    of shape (1,2,3), the output shape will be (2,1,3).
  }];
  let arguments = (ins
    AnyTensor:$input,
    I64ElementsAttr:$permutation,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let results = (outs AnyTensor:$output);
}

def Tx8be_ChannelnormOp : Tx8be_Op<"channelnorm",
    []> {
  let summary = "channelnorm operator";
  let description = [{
    Channelnorm handle the input tensor layout to the dev layout. for example
    when direction = true: Tensor -> Cx or NTensor -> NCx.
         direction = false: NCx ->NTensor  or Cx -> Tensor.
  }];
  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedAttr<BoolAttr, "true">:$direction,
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let builders = [
    OpBuilder<(ins "::mlir::Value":$input, "::mlir::BoolAttr":$direction), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      build($_builder, $_state, resultType, input, direction, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];
  let results = (outs AnyTensor:$output);
}

def Tx8be_LoadVarOp : Tx8be_Op<"LoadVar",
    []> {
  let summary = "Load Variable tensor.";

  let description = [{
  }];

  let arguments = (ins
    AnyTensor:$input,
    // The following are backend parameters
    DefaultValuedAttr<Tx8be_MemScopeModeAttr, "tx8be::MemScopeMode::DDR">:$src_mem,
    DefaultValuedAttr<Tx8be_MemScopeModeAttr, "tx8be::MemScopeMode::SPM">:$dst_mem,
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<I64ArrayAttr>:$src_offset, // Number == Chip Num
    OptionalAttr<Tx8be_GroupInAttr>:$group_in,
    OptionalAttr<Tx8be_DevAttr>:$dev_info,  // Out dev info
    OptionalAttr<I64ArrayAttr>:$i_shape_idx
  );

  let results = (outs AnyTensor:$output);
}

def Tx8be_LoadConstOp : Tx8be_Op<"LoadConst",
    [IsolatedFromAbove]> {
  let summary = "Load Constant tensor.";

  let description = [{
  }];

  let arguments = (ins
    // The following are backend parameters
    UI32Attr:$const_map_id,
    DefaultValuedAttr<Tx8be_MemScopeModeAttr, "tx8be::MemScopeMode::DDR">:$src_mem,
    DefaultValuedAttr<Tx8be_MemScopeModeAttr, "tx8be::MemScopeMode::SPM">:$dst_mem,
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<I64ArrayAttr>:$src_offset, // Number == Chip Num
    OptionalAttr<Tx8be_DevAttr>:$dev_info,  // Out dev info
    OptionalAttr<I64ArrayAttr>:$i_shape_idx
  );

  let results = (outs AnyTensor:$output);
}

def Tx8be_StoreVarOp : Tx8be_Op<"StoreVar",
    []> {
  let summary = "Load Constant tensor.";

  let description = [{
  }];

  let arguments = (ins
    AnyTensor:$input,
    // The following are backend parameters
    DefaultValuedAttr<Tx8be_MemScopeModeAttr, "tx8be::MemScopeMode::SPM">:$src_mem,
    DefaultValuedAttr<Tx8be_MemScopeModeAttr, "tx8be::MemScopeMode::DDR">:$dst_mem,
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<I64ArrayAttr>:$dst_offset, // Number == Chip Num
    OptionalAttr<Tx8be_DevAttr>:$dev_info,  // In dev info
    OptionalAttr<I64ArrayAttr>:$o_shape_idx
  );

  let results = (outs AnyTensor:$output);
}

def Tx8be_StreamLdOp : Tx8be_Op<"StreamLd",
    []> {
  let summary = "Streaming load data.";

  let description = [{
  }];

  let arguments = (ins
    AnyTensor:$input,
    // The following are backend parameters
    Tx8be_StreamModeAttr:$stream_mode,
    DefaultValuedAttr<Tx8be_MemScopeModeAttr, "tx8be::MemScopeMode::SPM">:$ringbuffer_scope,
    DefaultValuedAttr<BoolAttr, "false">:$first_stream,
    OptionalAttr<Tx8be_StreamModeAttr>:$ap_stream_mode,
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info,  // Out dev info, mem_offset is spm ringbuffer offset
    OptionalAttr<Tx8be_GroupInAttr>:$group_in,
    OptionalAttr<I32Attr>:$i_shape_idx
  );

  let results = (outs AnyTensor:$output);
}

def Tx8be_StreamStOp : Tx8be_Op<"StreamSt",
    []> {
  let summary = "Streaming store data.";

  let description = [{
  }];

  let arguments = (ins
    AnyTensor:$input,
    // The following are backend parameters
    Tx8be_StreamModeAttr:$stream_mode,
    DefaultValuedAttr<Tx8be_MemScopeModeAttr, "tx8be::MemScopeMode::SPM">:$ringbuffer_scope,
    DefaultValuedAttr<BoolAttr, "false">: $last_stream,
    OptionalAttr<Tx8be_StreamModeAttr>:$ap_stream_mode,
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info,   // In dev info, mem_offset is spm ringbuffer offset
    OptionalAttr<I32Attr>:$o_shape_idx
  );

  let results = (outs AnyTensor:$output);
}

def Tx8be_ReduceScatterOp : Tx8be_Op<"ReduceScatter",
  []> {
  let summary = "Reduce Scatter operator.";

  let description = [{
  }];

  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // rank stands for physical device kind, can be chip or tile
    DefaultValuedAttr<Tx8be_RankScopeModeAttr, "tx8be::RankScopeMode::Unknown">:$comm_rank,
    DefaultValuedAttr<I32Attr, "0">:$comm_region_x,   // num of chips or tiles in x axis
    DefaultValuedAttr<I32Attr, "0">:$comm_region_y,   // num of chips or tiles in y axis
    DefaultValuedAttr<I32Attr, "0">:$comm_region_num, // num of CommRegion
    DefaultValuedAttr<I64ElementsAttr, "{0, 1}">:$comm_region_id,  // chip or tile ids, divide by region num
    DefaultValuedAttr<I32Attr, "0">:$sync_spm_idx,    // sync spm index
    DefaultValuedAttr<I32Attr, "0">:$scatter_dim,            // which dim to scatter
    DefaultValuedAttr<Tx8be_TxcclModeAttr, "tx8be::TxcclMode::SingleDTE">:$op_mode,
    DefaultValuedAttr<Tx8be_C2CTileNumModeAttr, "tx8be::C2CTileNumMode::Tile1Mode">:$tilenum_mode,
    // The following are backend parameters
    OptionalAttr<I64ArrayAttr>:$region_dim_list,  // reduce dimension
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let results = (outs AnyTensor:$output);
}

def Tx8be_AllGatherOp : Tx8be_Op<"AllGather",
  [DeclareOpInterfaceMethods<ShapeInferenceOpInterface>]>  {
  let summary = "All Gather operator.";

  let description = [{
  }];

  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // rank stands for physical device kind, can be chip or tile
    DefaultValuedAttr<Tx8be_RankScopeModeAttr, "tx8be::RankScopeMode::Unknown">:$comm_rank,
    DefaultValuedAttr<I32Attr, "0">:$comm_region_x,   // num of chips or tiles in x axis
    DefaultValuedAttr<I32Attr, "0">:$comm_region_y,   // num of chips or tiles in y axis
    DefaultValuedAttr<I32Attr, "0">:$comm_region_num, // num of CommRegion
    // DefaultValuedAttr<I64ArrayAttr, "{0, 1}">:$comm_region_id,  // chip or tile ids, divide by region num
    // DefaultValuedAttr<I64ArrayAttr, "{0, 1}">:$packet_order_id, // chip or tile ids, divide by region num
    I64ElementsAttr:$comm_region_id, // chip or tile ids, divide by region num
    DefaultValuedAttr<I32Attr, "0">:$sync_spm_idx,    // sync spm index
    DefaultValuedAttr<I32Attr, "0">:$all_gather_dim,            // which dim to concat
    DefaultValuedAttr<Tx8be_TxcclModeAttr, "tx8be::TxcclMode::DualDTE">:$op_mode,
    DefaultValuedAttr<Tx8be_C2CTileNumModeAttr, "tx8be::C2CTileNumMode::Tile1Mode">:$tilenum_mode,
    // The following are backend parameters
    DefaultValuedAttr<Tx8be_MemScopeModeAttr, "tx8be::MemScopeMode::SPM">:$mem_scope,
    DefaultValuedAttr<I32Attr, "0">:$dp_allgather,    // 0: 普通allgather, 1: dp allgather(支持不同batch), 2: dp allgather (框架补齐batch为一致)
    DefaultValuedAttr<BoolAttr, "false">:$allgather_batch, // 是否需要allgather batch info，只有图上第一个dp ccl算子需要设置为true
    OptionalAttr<I64ArrayAttr>:$region_dim_list,  // reduce dimension
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let results = (outs AnyTensor:$output);
}

def Tx8be_AllGatherTileOp : Tx8be_Op<"AllGatherTile",
  []>  {

  let summary = "";

  let description = [{
  }];

  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,

    // 临时属性，方便配置，codegen不要使用
    OptionalAttr<Tx8be_ParallelAttr>:$config_in_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$config_out_parallel,

    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let results = (outs AnyTensor:$output);
}

def Tx8be_AllReduceOp : Tx8be_Op<"AllReduce",
  []> {
  let summary = "All Reduce operator.";

  let description = [{
  }];

  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // rank stands for physical device kind, can be chip or tile
    DefaultValuedAttr<Tx8be_RankScopeModeAttr, "tx8be::RankScopeMode::Unknown">:$comm_rank,
    DefaultValuedAttr<I32Attr, "0">:$comm_region_x,   // num of chips or tiles in x axis
    DefaultValuedAttr<I32Attr, "0">:$comm_region_y,   // num of chips or tiles in y axis
    DefaultValuedAttr<I32Attr, "0">:$comm_region_num, // num of CommRegion
    DefaultValuedAttr<I64ElementsAttr, "{0, 1}">: $comm_region_id,  // chip or tile ids, divide by region num
    DefaultValuedAttr<I32Attr, "0">:$sync_spm_idx,    // sync spm index
    DefaultValuedAttr<Tx8be_TxcclModeAttr, "tx8be::TxcclMode::Dual">:$op_mode,
    DefaultValuedAttr<Tx8be_C2CTileNumModeAttr, "tx8be::C2CTileNumMode::Tile1Mode">:$tilenum_mode,
    DefaultValuedAttr<I32Attr, "0">:$dp_allreduce,    // 0: 普通allreduce, 1: dp allreduce(支持不同batch), 2: dp allreduce (框架补齐batch为一致)
    DefaultValuedAttr<BoolAttr, "false">:$allgather_batch, // 是否需要allgather batch info，只有图上第一个dp ccl算子需要设置为true
    // The following are backend parameters
    OptionalAttr<I64ArrayAttr>:$region_dim_list,  // reduce dimension
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  // let builders = [
  //   OpBuilder<(ins "::mlir::Value":$input), [{
  //     auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
  //     auto layout_str = mlir::StringAttr::get(input.getContext());
  //     build($_builder, $_state, resultType, input, layout_str, RankScopeMode(), IntegerAttr(),
  //       IntegerAttr(), IntegerAttr(), I32ArrayAttr(), MemScopeMode(), I32ArrayAttr(), ParallelAttr(), ParallelAttr(), DevAttr());
  //   }]>
  // ];

  let results = (outs AnyTensor:$output);
}

def Tx8be_AllToAllDispatchOp : Tx8be_Op<"AllToAllDispatch",
  []>  {
  let summary = "AllToAllDispatch operator.";

  let description = [{
  }];

  let arguments = (ins
    AnyTensor:$in_feature,   // input feature
    AnyTensor:$in_topk_w,    // input topk_weight
    AnyTensor:$in_topk_idx,   // input topk_idx

    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // rank stands for physical device kind, can be chip or tile
    DefaultValuedAttr<Tx8be_RankScopeModeAttr, "tx8be::RankScopeMode::Unknown">:$comm_rank,
    DefaultValuedAttr<I32Attr, "0">:$comm_region_x,   // num of chips or tiles in x axis
    DefaultValuedAttr<I32Attr, "0">:$comm_region_y,   // num of chips or tiles in y axis
    DefaultValuedAttr<I32Attr, "0">:$comm_region_num, // num of CommRegion
    // DefaultValuedAttr<I64ElementsAttr, "{0, 1}">: $comm_region_id,  // chip or tile ids, divide by region num
    I64ElementsAttr:$comm_region_id,
    DefaultValuedAttr<I32Attr, "1">:$ep_nums,
    DefaultValuedAttr<I32Attr, "0">:$sync_spm_idx,    // sync spm index
    DefaultValuedAttr<I32Attr, "0">:$token_dim,
    DefaultValuedAttr<Tx8be_TxcclModeAttr, "tx8be::TxcclMode::DualDTE">:$op_mode,
    DefaultValuedAttr<Tx8be_C2CTileNumModeAttr, "tx8be::C2CTileNumMode::Tile4Mode">:$tilenum_mode,
    // The following are backend parameters
    DefaultValuedAttr<Tx8be_MemScopeModeAttr, "tx8be::MemScopeMode::SPM">:$mem_scope,
    OptionalAttr<I64ArrayAttr>:$region_dim_list,  // reduce dimension
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let results = (outs
      AnyTensor:$out_feature,
      AnyTensor:$out_topk_w,
      AnyTensor:$out_topk_idx,
      AnyTensor:$out_index_ep,
      AnyTensor:$out_index_dp
  );
}

def Tx8be_AllToAllCombineOp : Tx8be_Op<"AllToAllCombine",
  []>  {
  let summary = "AllToAllCombine operator.";

  let description = [{
  }];

  let arguments = (ins
    AnyTensor:$in_feature,
    AnyTensor:$index_ep,
    AnyTensor:$index_dp,

    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // rank stands for physical device kind, can be chip or tile
    DefaultValuedAttr<Tx8be_RankScopeModeAttr, "tx8be::RankScopeMode::Unknown">:$comm_rank,
    DefaultValuedAttr<I32Attr, "0">:$comm_region_x,   // num of chips or tiles in x axis
    DefaultValuedAttr<I32Attr, "0">:$comm_region_y,   // num of chips or tiles in y axis
    DefaultValuedAttr<I32Attr, "0">:$comm_region_num, // num of CommRegion
    // DefaultValuedAttr<I64ElementsAttr, "{0, 1}">: $comm_region_id,  // chip or tile ids, divide by region num
    I64ElementsAttr:$comm_region_id,
    DefaultValuedAttr<I32Attr, "1">:$ep_nums,
    DefaultValuedAttr<I32Attr, "0">:$sync_spm_idx,    // sync spm index
    DefaultValuedAttr<I32Attr, "0">:$token_dim,
    DefaultValuedAttr<Tx8be_TxcclModeAttr, "tx8be::TxcclMode::DualDTE">:$op_mode,
    DefaultValuedAttr<Tx8be_C2CTileNumModeAttr, "tx8be::C2CTileNumMode::Tile4Mode">:$tilenum_mode,
    // The following are backend parameters
    DefaultValuedAttr<Tx8be_MemScopeModeAttr, "tx8be::MemScopeMode::SPM">:$mem_scope,
    OptionalAttr<I64ArrayAttr>:$region_dim_list,  // reduce dimension
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let results = (outs
    AnyTensor:$out_feature
  );
}

def Tx8be_AveragePoolOp : Tx8be_Op<"AveragePool",
  []> {
  let summary = "AveragePool operator";

  let description = [{
    AveragePool consumes an input tensor X and applies average pooling across
    the tensor according to kernel sizes, stride sizes, and pad lengths.
  }];

  let arguments = (ins
    AnyTensor:$input,
    I64ArrayAttr:$kernel_shape,
    I64ArrayAttr:$strides,
    I64ArrayAttr:$pads, // up,down,left,right
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input, "::mlir::ArrayAttr":$kernel_shape, "::mlir::ArrayAttr":$strides, "::mlir::ArrayAttr":$pads), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, resultType, input, kernel_shape, strides, pads, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];

  let results = (outs AnyTensor:$output);
}

def Tx8be_GlobalAveragePoolOp : Tx8be_Op<"GlobalAveragePool",
  []> {
  let summary = "GlobalAveragePool operator";

  let description = [{
    GlobalAveragePool consumes an input tensor X and applies average pooling across
    the values in the same channel.
  }];

  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, resultType, input, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];

  let results = (outs AnyTensor:$output);
}

def Tx8be_MaxPoolOp : Tx8be_Op<"MaxPool",
  []> {
  let summary = "MaxPool operator";

  let description = [{
    MaxPool consumes an input tensor X and applies max pooling across
    the tensor according to kernel sizes, stride sizes, and pad lengths.
  }];

  let arguments = (ins
    AnyTensor:$input,
    I64ArrayAttr:$kernel_shape,
    I64ArrayAttr:$strides,
    I64ArrayAttr:$pads, // up,down,left,right
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input, "::mlir::ArrayAttr":$kernel_shape, "::mlir::ArrayAttr":$strides, "::mlir::ArrayAttr":$pads), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, resultType, input, kernel_shape, strides, pads, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];
let results = (outs AnyTensor:$output);
}

def Tx8be_GlobalMaxPoolOp : Tx8be_Op<"GlobalMaxPool",
  []> {
  let summary = "GlobalMaxPool operator";

  let description = [{
    GlobalMaxPool consumes an input tensor X and applies max pooling across
    the values in the same channel.
  }];

  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, resultType, input, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];

  let results = (outs AnyTensor:$output);
}

def Tx8be_MinPoolOp : Tx8be_Op<"MinPool",
  []> {
  let summary = "MinPool operator";

  let description = [{
    MinPool consumes an input tensor X and applies min pooling across
    the tensor according to kernel sizes, stride sizes, and pad lengths.
  }];

  let arguments = (ins
    AnyTensor:$input,
    I64ArrayAttr:$kernel_shape,
    I64ArrayAttr:$strides,
    I64ArrayAttr:$pads, // up,down,left,right
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input, "::mlir::ArrayAttr":$kernel_shape, "::mlir::ArrayAttr":$strides, "::mlir::ArrayAttr":$pads), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, resultType, input, kernel_shape, strides, pads, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];

  let results = (outs AnyTensor:$output);
}

def Tx8be_GlobalMinPoolOp : Tx8be_Op<"GlobalMinPool",
  []> {
  let summary = "GlobalMinPool operator";

  let description = [{
    GlobalMinPool consumes an input tensor X and applies min pooling across
    the values in the same channel.
  }];

  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, resultType, input, layout_str,ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];

  let results = (outs AnyTensor:$output);
}

def Tx8be_Pool3dOp : Tx8be_Op<"Pool3d",
  []> {
  let summary = "maxPool3d/avgPool3d/sumPool3d/minPool3d operator";

  let description = [{
    Pool3d consumes an input tensor X and applies max/avg/sum/min pooling across
    the tensor according to kernel sizes, stride sizes, and pad lengths.
  }];

  let arguments = (ins
    AnyTensor:$input,
    I64ArrayAttr:$kernel_shape,
    I64ArrayAttr:$strides,
    I64ArrayAttr:$pads, // up,down,left,right
    I64Attr:$op_code,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input, "::mlir::ArrayAttr":$kernel_shape, "::mlir::ArrayAttr":$strides, "::mlir::ArrayAttr":$pads, "uint64_t":$op_code), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, resultType, input, kernel_shape, strides, pads, op_code, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];
let results = (outs AnyTensor:$output);
}

//add operation for resnet50 inference
def Tx8be_BroadcastInDimOp : Tx8be_Op<"BroadcastInDim",
    []> {
  let summary = "BroadcastInDim operator";

  let description = [{
    expands the dimensions and/or rank of an input tensor by duplicating the
    data in the `operand` tensorf and produces a `result` tensor
    Example:
    ```mlir
    %result = Tx8be.BroadcastInDim %operand, dims = [3] : (tensor<128xf32>) -> tensor<1x32x64x128xf32>
    //%result = Tx8be.BroadcastInDim %operand, dims = [] : (tensor<f32>) -> tensor<1x4x64x128xf32>
    ```
  }];

  let arguments = (ins
    AnyTensor:$operand,
    I64ElementsAttr:$broadcast_dimensions,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let results = (outs AnyTensor:$output);
}
//add this for broadcast same dims for example 2x64x1x1 to 2x64x64x64
def Tx8be_BroadcastInShapeOp : Tx8be_Op<"BroadcastInShape",
    []> {
  let summary = "BroadcastInShape operator";

  let description = [{
    expands the dimensions and/or rank of an input tensor by duplicating the
    data in the `operand` tensorf and produces a `result` tensor
    Example:
    ```mlir
    %result = Tx8be.BroadcastInShape %operand, ascend_dimensions = [3] : (tensor<2x64x64x1xf32>) -> tensor<2x64x64x64xf32>
    ```
  }];

  let arguments = (ins
    AnyTensor:$operand,
    I64ArrayAttr:$ascend_dimensions,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let results = (outs AnyTensor:$output);
}

def Tx8be_DynamicBroadcastInDimOp : Tx8be_Op<"DynamicBroadcastInDim",
    []> {
  let summary = "DynamicBroadcastInDim operator";

  let description = [{
    This operation is functionally identical to broadcast_in_dim op, but the result shape
    is specified by dynamically via `output_dimensions`.
    Example:
    ```mlir
    %operand = Tx8be.ConstantOp, values = [1, 2, 3] : tensor<1x3xf32>
    %shape = Tx8be.ConstantOp, values = [2, 3, 2] : tensor<3xi64>
    %result = Tx8be.DynamicBroadcastInDim (%operand, %shape),
                broadcast_dimensions = [2, 1],
                known_expanding_dimensions = [0],
                known_noexpanding_dimensions = [1]
              : (tensor<1x3xf32>, tensor<3xi64>) -> tensor<2x3x2xf32>
    ```
  }];

  let arguments = (ins
    AnyTensor:$operand,
    AnyTensor:$shape,
    I64ArrayAttr:$broadcast_dimensions,
    I64ArrayAttr:$known_expanding_dimensions,
    I64ArrayAttr:$known_noexpanding_dimensions,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let results = (outs AnyTensor:$output);
}

def Tx8be_ConvertOp : Tx8be_Op<"Convert",
    [Pure,
     ]> {
  let hasCanonicalizer = 1;
  let summary = "Convert operator";

  let description = [{
    Performs an element-wise conversion from one element type to another on
    `operand` tensor and produces a `result` tensor.
    Example:
    ```mlir
    %result = Tx8be.Convert %operand  : (tensor<3xf16>) -> tensor<3xf32>
    ```
  }];
  let arguments = (ins
    AnyTensor:$operand,
    DefaultValuedAttr<I64Attr, "0">:$rndMode, // 0-舍入到最接近，距离相同时向偶舍入；1-向0舍入；2-向正无穷舍入；3-向负无穷舍入
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$operand), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(operand.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(operand.getContext());
      build($_builder, $_state, resultType, operand, IntegerAttr(), layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];
 // Enable registering canonicalization patterns with this operation.
let results = (outs AnyTensor:$output);
}

def Tx8be_NotOp : Tx8be_Op<"Not",
    []> {
  let summary = "Not operation";
  let description = [{
   Elementwise not operations.
  }];

  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, resultType, input, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];
  let results = (outs AnyTensor:$output);
}

def Tx8be_LogOp : Tx8be_Op<"Log",
    []> {
  let summary = "Log operation";
  let description = [{
   Elementwise Log operations.
  }];

  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    DefaultValuedOptionalStrAttr<StrAttr, "e">:$base_num,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      auto base_num = mlir::StringAttr::get(input.getContext(),"e");
      build($_builder, $_state, resultType, input, layout_str, base_num, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];
  let results = (outs AnyTensor:$output);
}

def Tx8be_SoftmaxOp : Tx8be_Op<"Softmax",
    []> {
  let summary = "softmax operation";
  let description = [{
    Integrates some operations related to softmax.
  }];
  let arguments = (ins
    AnyTensor:$input,
    I64Attr:$axis,
    DefaultValuedAttr<BoolAttr, "false">:$use_fp32,
    // DefaultValuedAttr<BoolAttr, "false">:$log,
    // DefaultValuedAttr<F64Attr, "1.0">:$bera
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let results = (outs AnyTensor:$output);
}

def Tx8be_LogSoftmaxOp : Tx8be_Op<"LogSoftmax",
    []> {
  let summary = "log softmax operation";
  let description = [{
    Integrates some operations related to log softmax.
  }];
  let arguments = (ins
    AnyTensor:$input,
    I64Attr:$axis,
    DefaultValuedAttr<BoolAttr, "false">:$use_fp32,
    // DefaultValuedAttr<BoolAttr, "false">:$log,
    // DefaultValuedAttr<F64Attr, "1.0">:$bera
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let results = (outs AnyTensor:$output);
}

def Tx8be_SoftmaxBackwardOp : Tx8be_Op<"SoftmaxBackward",
    []> {
  let summary = "backward op of softmax operation";
  let description = [{
    backward process of softmax.
  }];
  let arguments = (ins
    AnyTensor:$rst,//result of forward softmax op
    AnyTensor:$grad_out,
    I64Attr:$axis,
    DefaultValuedAttr<BoolAttr, "false">:$use_fp32,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let results = (outs AnyTensor:$grad_in);

}

def Tx8be_ExpOp : Tx8be_Op<"Exp",
    []> {
  let summary = "Exp operation";
  let description = [{
   Elementwise exp operations.
  }];

  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

   let builders = [
    OpBuilder<(ins "::mlir::Value":$input), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, resultType, input, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];
let results = (outs AnyTensor:$output);
}

def Tx8be_NegateOp : Tx8be_Op<"Negate",
    []> {
  let summary = "Negate operation";
  let description = [{
   Elementwise Negate operations.
  }];

  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, resultType, input, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];

  let results = (outs AnyTensor:$output);
}


def Tx8be_MaxOp : Tx8be_Op<"Max",
    []> {
  let summary = "Max operation";
  let description = [{
   Elementwise Max operations.
  }];

  let arguments = (ins
    AnyTensor:$input1,
    AnyTensor:$input2,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
    let builders = [
    OpBuilder<(ins "::mlir::Value":$input1, "::mlir::Value":$input2), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input1.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input1.getContext());
      build($_builder, $_state, resultType, input1, input2, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];
let results = (outs AnyTensor:$output);
}

def Tx8be_MinOp : Tx8be_Op<"Min",
    []> {
  let summary = "Min operation";
  let description = [{
   Elementwise Min operations.
  }];

  let arguments = (ins
    AnyTensor:$input1,
    AnyTensor:$input2,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
    let builders = [
    OpBuilder<(ins "::mlir::Value":$input1, "::mlir::Value":$input2), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input1.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input1.getContext());
      build($_builder, $_state, resultType, input1, input2, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];
let results = (outs AnyTensor:$output);
}

def Tx8be_ReduceOp : Tx8be_Op<"Reduce",
    [DeclareOpInterfaceMethods<ShapeInferenceOpInterface>]> {
  let summary = "Reduce operation";
  let description = [{
   Apply specific(by type) reduce operation in specific dimensions.
  }];

  let arguments = (ins
    AnyTensor:$input,
    Tx8be_ReduceTypeAttr:$reduce_type,
    I64ArrayAttr:$dimensions,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
     // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
let results = (outs AnyTensor:$output);
}

def Tx8be_ReduceOrOp : Tx8be_Op<"ReduceOr",
    [DeclareOpInterfaceMethods<ShapeInferenceOpInterface>]> {
  let summary = "ReduceOr operation";
  let description = [{
   Apply specific(by type) reduce operation in specific dimensions.
  }];

  let arguments = (ins
    AnyTensor:$input,
    I64ArrayAttr:$dimensions,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
     // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
let results = (outs AnyTensor:$output);
}

def Tx8be_TupleOp : Tx8be_Op<"Tuple", []> {
  let summary = "Tx8be's tuple op";

  let description = [{
     Groups a set of tensor or tuple inputs into a single tuple object.
   }];

  let arguments = (ins Variadic<AnyTensor>:$inputs,
    I64Attr:$input_nums,//change to input_nums
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
      // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info,
    OptionalAttr<Tx8be_TuplegaddrsAttr>:$g_ddr_idxs
  );

  let builders = [
    OpBuilder<(ins "::mlir::ValueRange":$inputs,"uint64_t":$input_nums), [{
      auto resultType = inputs.getTypes();
      auto layout_str = mlir::StringAttr::get(inputs[0].getContext());
      build($_builder, $_state, resultType, inputs, input_nums, layout_str, ParallelAttr(), ParallelAttr(), DevAttr(),
        TuplegaddrsAttr());
    }]>
  ];
let results = (outs Tx8be_Tuple:$output);

}

def Tx8be_ConcatenateOp : Tx8be_Op<"Concatenate", []> {
  let summary = "Tx8be's Concatenate op";
  let description = [{
     Concatenates a set of tensors along the specified dimension(specified by attribute dimension).
   }];
  let arguments = (ins Variadic<AnyTensor>:$inputs,
    I64Attr:$dimension,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
      // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
   let builders = [
    OpBuilder<(ins "::mlir::ValueRange":$inputs,"uint64_t":$dimension), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(inputs[0].getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(inputs[0].getContext());
      build($_builder, $_state, resultType, inputs, dimension, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];
let results = (outs AnyTensor:$output);
}

def Tx8be_SqrtOp : Tx8be_Op<"Sqrt", []> {
  let summary = "Tx8be's sqrt op";
  let description = [{
    Performs element-wise square root operation on input tensor and produces a result tensor.
   }];
  let arguments = (ins AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
      // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
    let builders = [
    OpBuilder<(ins "::mlir::Value":$input), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, resultType, input, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];
let results = (outs AnyTensor:$output);
}

def Tx8be_RsqrtOp : Tx8be_Op<"Rsqrt", []> {
  let summary = "Tx8be's rsqrt op";
  let description = [{
     Performs element-wise reciprocal square root operation on input tensor and produces a result tensor,
     implementing the rSqrt opeeration from the IEEE-754 specification.
   }];
  let arguments = (ins AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
      // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let builders = [
  OpBuilder<(ins "::mlir::Value":$input), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, resultType, input, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];
let results = (outs AnyTensor:$output);
}

def Tx8be_SquareOp : Tx8be_Op<"Square", []> {
  let summary = "Tx8be's Square op";
  let description = [{
     Performs element-wise reciprocal square root operation on input tensor and produces a result tensor,
     implementing the Square opeeration from the IEEE-754 specification.
   }];
  let arguments = (ins AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
      // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let builders = [
  OpBuilder<(ins "::mlir::Value":$input), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, resultType, input, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];
let results = (outs AnyTensor:$output);
}

def Tx8be_RecipOp : Tx8be_Op<"Recip", []> {
  let summary = "Tx8be's Recip op";
  let description = [{
     Performs element-wise reciprocal Recip root operation on input tensor and produces a result tensor,
     implementing the Recip opeeration from the IEEE-754 specification.
   }];
  let arguments = (ins AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
      // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let builders = [
  OpBuilder<(ins "::mlir::Value":$input), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, resultType, input, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];
let results = (outs AnyTensor:$output);
}

def Tx8be_PowOp : Tx8be_Op<"Pow", []> {
  let summary = "tx8be power op";
  let description = [{
     Performs element-wise exponentiation of input1 tensor by input2 tensor and produces a result tensor.
     Axis of size 1 will be broadcast, as necessary.
   }];
  let arguments = (ins AnyTensor:$input1,
    AnyTensor:$input2,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
      // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let builders = [
    OpBuilder<(ins "::mlir::Value":$input1, "::mlir::Value":$input2), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input1.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input1.getContext());
      build($_builder, $_state, resultType, input1, input2, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];
let results = (outs AnyTensor:$output);
}

def Tx8be_CompareOp : Tx8be_Op<"Compare",
     []> {
  let summary = "Tx8be's compare op";
  let description = [{
     Performs element-wise compare of input1 tensor and input2 tensor and produces a result tensor.
     Axis of size 1 will be broadcast, as necessary.
   }];
  let arguments = (ins
    AnyTensor:$input1,
    AnyTensor:$input2,
    Variadic<AnyTensor>:$var_in,
    Tx8be_CompareTypeAttr:$compare_type,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
      // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

 // Enable registering canonicalization patterns with this operation.
let results = (outs AnyTensor:$output);
}

def Tx8be_ReverseOp : Tx8be_Op<"Reverse",
    []> {
  let summary = "reverse operation";
  let description = [{
   Performs reverse of input tenor to output tensor.
  }];

  let arguments = (ins
    AnyTensor:$input,
    I64ArrayAttr:$dimensions,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
     // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let results = (outs AnyTensor:$output);
  let builders = [
    OpBuilder<(ins "::mlir::Value":$input,"::mlir::ArrayAttr":$dimensions), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, resultType, input,dimensions, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];
}


def Tx8be_ReshapeOp : Tx8be_Op<"Reshape",
    [Pure,
    ]> {
  let summary = "reshape operation";
  let description = [{
   Performs reshape of input tenor to output tensor.
  }];

  let arguments = (ins
    AnyTensor:$input,
    I64ArrayAttr:$target_shape,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    DefaultValuedOptionalAttr<I64Attr, "6">:$dyn_axis,
     // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info,
    OptionalAttr<I64ArrayAttr>:$i_shape_idx,
    OptionalAttr<I64ArrayAttr>:$o_shape_idx
  );
  let results = (outs AnyTensor:$output);
  let builders = [
    OpBuilder<(ins "::mlir::Value":$input,"::mlir::ArrayAttr":$target_shape), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, resultType, input, target_shape, layout_str, IntegerAttr(), ParallelAttr(), ParallelAttr(), DevAttr(), ArrayAttr(), ArrayAttr());
    }]>
  ];
  // Enable registering canonicalization patterns with this operation.
}

def Tx8be_DynamicReshapeOp : Tx8be_Op<"DynamicReshape",
    []> {
  let summary = "Dynamic shape mapping operation";
  let description = [{
    this dynamic shape mapping operation takes two inputs:
    a: data tensor and
    b: shape tensor
    this operation applies dynamic shape information form b(shape tensor)
    and directly use data from a(data tensor)
    Example:
    ```mlir
    %result = DynamicReshape(%data, %shape) : (tensor<?x?xf32>, tensor<1x2xf32>) -> tensor<1x2xf32>
    ```
  }];

  let arguments = (ins
    AnyTensor:$input,
    AnyTensor:$shape,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
     // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info,
    OptionalAttr<I64ArrayAttr>:$i_shape_idx,
    OptionalAttr<I64ArrayAttr>:$o_shape_idx
  );
  let results = (outs AnyTensor:$output);
  let builders = [
    OpBuilder<(ins "::mlir::Value":$input, "::mlir::Value":$shape), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, resultType, input, shape, layout_str, ParallelAttr(), ParallelAttr(), DevAttr(), ArrayAttr(), ArrayAttr());
    }]>
  ];
  // Enable registering canonicalization patterns with this operation.
}

def Tx8be_MishOp : Tx8be_Op<"Mish",
    []> {
  let summary = "Mish operation";
  let description = [{
    Mish with a scalar maximum value. if limit is zero, do not use upper limit.
  }];

  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, resultType, input, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];
  let results = (outs AnyTensor:$output);
}

def Tx8be_ReluOp : Tx8be_Op<"Relu",
    []> {
  let summary = "Relu operation";
  let description = [{
    Relu with a scalar maximum value. if limit is zero, do not use upper limit.
  }];
  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    DefaultValuedAttr<F64Attr, "0.0">:$relu_limit
  );
  let builders = [
    OpBuilder<(ins "::mlir::Value":$input), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, resultType, input, layout_str, $_builder.getF64FloatAttr(0.0));
    }]>
  ];
  let results = (outs AnyTensor:$output);
}

def Tx8be_LeakyReluOp : Tx8be_Op<"LeakyRelu",
    []> {
  let summary = "LeakyRelu operation";
  let description = [{
    LeakyRelu with a scalar maximum value. if limit is zero, do not use upper limit.
  }];
  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    DefaultValuedAttr<F64Attr, "0.0">:$leaky_relu_limit,
    DefaultValuedAttr<F64Attr, "0.0">:$alpha
  );
  let builders = [
    OpBuilder<(ins "::mlir::Value":$input), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, resultType, input, layout_str, $_builder.getF64FloatAttr(0.0), $_builder.getF64FloatAttr(0.01));
    }]>
  ];
  let results = (outs AnyTensor:$output);
}

def Tx8be_TanhOp : Tx8be_Op<"Tanh",
    []> {
  let summary = "Tanh operation";
  let description = [{
    Tanh performs elememt-wise hyperbolic tangent operation on tensor and produces a tensor.
  }];
  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let results = (outs AnyTensor:$output);
}

def Tx8be_AtanOp : Tx8be_Op<"Atan",
    []> {
  let summary = "Atan operation";
  let description = [{
    Atan performs elememt-wise hyperbolic tangent operation on tensor and produces a tensor. That is copy-test.
  }];
  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let results = (outs AnyTensor:$output);
}

def Tx8be_GeluOp : Tx8be_Op<"Gelu",
    []> {
  let summary = "Gelu operation";
  let description = [{
    Gelu performs elememt-wise hyperbolic tangent operation on tensor and produces a tensor. That is copy-test.
  }];
  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let results = (outs AnyTensor:$output);
}

def Tx8be_SigmoidOp : Tx8be_Op<"Sigmoid",
    []> {
  let summary = "Sigmoid operation";
  let description = [{
    Sigmoid performs elememt-wise hyperbolic tangent operation on tensor and produces a tensor.
  }];
  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let results = (outs AnyTensor:$output);
}

def Tx8be_ClipOp : Tx8be_Op<"Clip",
    []> {
  let summary = "Clip operation";
  let description = [{
    Clip operator limits the given input within an interval. The interval is specified by the inputs 'min' and 'max'. They default to numeric_limits::lowest() and numeric_limits::max(), respectively. When 'min' is greater than 'max', the clip operator sets all the 'input' values to the value of 'max'. Thus, this is equivalent to 'Min(max, Max(input, min))'.
  }];
  let arguments = (ins
    AnyTensor:$input,
    AnyTensorOrNone:$min,
    AnyTensorOrNone:$max,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let results = (outs AnyTensor:$output);
}

def Tx8be_PadOp : Tx8be_Op<"Pad",
  []> {
  let summary = "Pad operation";
  let description = [{
    This operation pads a tensor according to the paddings you specify paddings is an
    integer tensor with shape[2, n], where n is the rank of tensor.
    For each dimension D of input, paddings[0, D] indicates how many values to add before
    the contents of tensor in that dimension, and padding[1, D] indicates how many values
    to add after the contents of tensor in that dimension.
  }];
  let arguments = (ins
    AnyTensor:$input,
    AnyTensorOrNone:$padding_value,
    // low means up,left
    I64ElementsAttr:$edge_padding_low,
    // high means down,right
    I64ElementsAttr:$edge_padding_high,
    I64ElementsAttr:$interior_padding,
    DefaultValuedAttr<I64Attr, "0">:$mode,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str
  );
let results = (outs AnyTensor:$output);
}

def Tx8be_SelectOp: Tx8be_Op<"select",
  []> {
  let summary = "Select operator";
  let description = [{
    Constructs an output tensor from the elements of `on_true` and `on_false`
    based on the values of `pred`. All three operands must be of the same shape
    with the exception of `pred`, which may also be a scalar in which case it is
    broadcasted.
  }];
  let arguments = (ins
    AnyTensor:$input0,
    AnyTensor:$input1,
    AnyTensor:$mask,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let builders = [
    OpBuilder<(ins "::mlir::Value":$input0, "::mlir::Value":$input1, "::mlir::Value":$mask), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input0.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input0.getContext());
      build($_builder, $_state, resultType, input0, input1, mask, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];
  // Enable registering canonicalization patterns with this operation.
let results = (outs AnyTensor:$output);
}

def Tx8be_SelectAndScatterOp: Tx8be_Op<"select_and_scatter",
    []> {
  let summary = "SelectAndScatter operator it can be used to backpropagate the gradient values for a pooling layer in a neural network";
  let description = [{
    Runs a windowed selection `select` function over `operand` with shape
    `window_dimensions` and stride `window_strides`. This will produce an amount
    of selected locations whose shape matches `source`. These are then scattered
    to the output which is initialized with `init_value`.
    Multiple scattered elements which land in the same output location are
    combined using the `scatter` function.
  }];
  let arguments = (ins
    AnyTensor:$operand,
    AnyTensor:$source,
    I64ArrayAttr:$window_dimensions,
    I64ArrayAttr:$window_strides,
    I64ArrayAttr:$padding,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let builders = [
    OpBuilder<(ins "::mlir::Value":$operand, "::mlir::Value":$source, "::mlir::ArrayAttr":$window_dimensions,
      "::mlir::ArrayAttr":$window_strides, "::mlir::ArrayAttr":$padding), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(operand.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(operand.getContext());
      build($_builder, $_state, resultType, operand, source, window_dimensions, window_strides,
           padding, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];
  // Enable registering canonicalization patterns with this operation.
let results = (outs AnyTensor:$output);
}

def Tx8be_Conv2dWeightGradOp : Tx8be_Op<"Conv2dWeightGrad",
    []> {
  let summary = "Con2d Weight Gradient Operator";

  let description = [{
    compute weight gradient for conv2d back propagation.
  }];

  let arguments = (ins
    AnyTensor:$activation_input,    // layout: NHWC
    AnyTensor:$gradient_input,         // layout: NHWC
    AnyTensorOrNone:$psum,     //useless
    AnyTensorOrNone:$bias,    //useless
    I64ArrayAttr:$dilation,    // layout: Dh,Dw for grad_input
    I64ArrayAttr:$kernel_shape,// layout: Kh,Kw
    I64ArrayAttr:$strides,     // stride_h, stride_w
    I64ArrayAttr:$pads,        // up,down,left,right
    DefaultValuedAttr<I64ArrayAttr, "{0, 0}">:$insert,//for activation_input
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    DefaultValuedAttr<I64Attr, "1">:$group,
    DefaultValuedAttr<BoolAttr, "false">:$relu_en,
    DefaultValuedAttr<BoolAttr, "false">:$sparse_en,
    DefaultValuedAttr<I64ArrayAttr, "{0, 0, 0, 0}">:$unpads,//for output kernel grad side cutting
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$activation_input, "::mlir::Value":$gradient_input, "::mlir::Value":$bias, "::mlir::Value":$scale, "::mlir::ArrayAttr":$dilation, "::mlir::ArrayAttr":$kernel_shape, "::mlir::ArrayAttr":$strides, "::mlir::ArrayAttr":$pads), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(activation_input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(activation_input.getContext());
      build($_builder, $_state, resultType, activation_input, gradient_input, bias, scale, dilation, kernel_shape, strides, pads, ArrayAttr(), layout_str, IntegerAttr(), BoolAttr(), BoolAttr(), ArrayAttr(), ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];

  let results = (outs AnyTensor:$output);

  // Enable registering canonicalization patterns with this operation.
}

def Tx8be_ReturnOp : Tx8be_Op<"Return", [Pure, Terminator]>{
  let summary = "return operation for tx8be dialect";
  let description = [{return operation for tx8be dialect}];
  let arguments = (ins Variadic<Tx8be_TensorOrTokenOrTuple >:$operands);

  let builders = [OpBuilder<(ins), [{
    build($_builder, $_state, std::nullopt);
  }]>];

  let assemblyFormat = "attr-dict ($operands^ `:` type($operands))?";
}

def Tx8be_CosineOp: Tx8be_Op<"cosine",
  []> {
  let summary = "Cos operator";
  let description = [{
    Returns `Cos(operand)` element-wise.
  }];

  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, resultType, input, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];
let results = (outs AnyTensor:$output);
}

def Tx8be_SineOp: Tx8be_Op<"sine",
  []> {
  let summary = "Sin operator";
  let description = [{
    Returns `Sin(operand)` element-wise.
  }];
  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
    );
  let builders = [
    OpBuilder<(ins "::mlir::Value":$input), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, resultType, input, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];
let results = (outs AnyTensor:$output);
}


def Tx8be_ArcSinOp: Tx8be_Op<"arcsin",
  []> {
  let summary = "arcsin operator";
  let description = [{
    Returns `arcsin(operand)` element-wise.
  }];
  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
    );
  let builders = [
    OpBuilder<(ins "::mlir::Value":$input), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, resultType, input, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];
let results = (outs AnyTensor:$output);
}

def Tx8be_UnPackOp: Tx8be_Op<"unpack",
  []> {
  let summary = "unpack operator";
  let description = [{
    compute gemm weight int32 to f16.
  }];
  let arguments = (ins
    AnyTensor:$qweight,
    AnyTensor:$qzeros,
    AnyTensor:$scales,
    I32Attr:$group_size,
    I32Attr:$compress_ratio,
    I32Attr:$in_feature,
    I32Attr:$out_feature,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
    );
  let builders = [
    OpBuilder<(ins "::mlir::Value":$qweight, "::mlir::Value":$qzeros, "::mlir::Value":$scales, "::mlir::IntegerAttr":$group_size, "::mlir::IntegerAttr":$compress_ratio), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(scales.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(scales.getContext());
      build($_builder, $_state, resultType, qweight, qzeros, scales, group_size, compress_ratio, IntegerAttr(), IntegerAttr(), layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];
let results = (outs AnyTensor:$output);
}

def Tx8be_SliceOp: Tx8be_Op<"slice",
  []> {
  let summary = "Extract a slice from the operand using statically-computed starting indices and produces a result tensor.";
  let description = [{
    Extracts a slice from the operand using statically-computed starting indices and produces a result tensor. start_indices contain the starting indices of the slice for each dimension, limit_indices contain the ending indices (exclusive) for the slice for each dimension, and strides contain the strides for each dimension.
  }];
  let arguments = (ins
    AnyTensor:$operand,
    I64ArrayAttr:$start_indices,
    I64ArrayAttr:$limit_indices,
    I64ArrayAttr:$strides,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$operand, "::mlir::ArrayAttr":$start_indices, "::mlir::ArrayAttr":$limit_indices, "::mlir::ArrayAttr":$strides), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(operand.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(operand.getContext());
      build($_builder, $_state, resultType, operand, start_indices, limit_indices, strides, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];

let results = (outs AnyTensor:$output);
}

def Tx8be_WindowCopyOp: Tx8be_Op<"WindowCopy",
  []> {
  let summary = "";
  let description = [{}];

  let arguments = (ins
    AnyTensor:$input,
    I64ElementsAttr:$start_indices,
    I64ElementsAttr:$end_indices,
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let results = (outs AnyTensor:$output);
}

def Tx8be_DynamicSliceOp: Tx8be_Op<"DynamicSlice",
  []> {
  let summary = "Extract a slice from the operand using dynamically-computed starting indices and produces a result tensor.";
  let description = [{
    Extracts a slice from the operand using dynamically-computed starting indices and produces a result tensor. start_indices contain the starting indices of the slice for each dimension, slice_sizes contain the size for each dimension.
  }];
  let arguments = (ins
    AnyTensor:$operand,
    Variadic<AnyTensor>:$start_indices,
    I64ArrayAttr:$slice_sizes,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    OptionalAttr<I64ArrayAttr>:$i_shape_idx,
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

let results = (outs AnyTensor:$output);
}

def Tx8be_DynamicUpdateSliceOp: Tx8be_Op<"DynamicUpdateSlice",
  []> {
  let summary = "Dynamic Update Slice operator";
  let description = [{
    Produces a result tensor which is equal to the operand tensor except that the slice starting at start_indices is updated with the values in update.
  }];
  let arguments = (ins
    AnyTensor:$operand,
    AnyTensor:$update,
    Variadic<AnyTensor>:$start_indices,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    OptionalAttr<I64ArrayAttr>:$i_shape_idx,
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

let results = (outs AnyTensor:$output);
}

def Tx8be_ScatterOp: Tx8be_Op<"scatter",
  []> {
  let summary = "Scatter operator";
  let description = [{
    Generates a result which is the value of the input array `operand`,
    with several slices (at indices specified by `scatter_indices`)
    updated with the values in `updates` using `update_computation`.
  }];

  let arguments = (ins
    AnyTensor:$input,
    AnyTensor:$scatter_indices,
    AnyTensor:$updates,
    I64ArrayAttr:$update_window_dims,
    I64ArrayAttr:$inserted_Window_dims,
    I64ArrayAttr:$scatter_dims_to_operand_dims,  // 插入到目标的维度，如果是多维的话，有可能不是顺序的。rank=index_vector_dim
    I64Attr:$index_vector_dim,                   // 代表每次的索引向量的维度 为2就是2维的
    DefaultValuedOptionalAttr<BoolAttr, "false">:$indices_are_sorted,
    DefaultValuedOptionalAttr<BoolAttr, "false">:$unique_indices,
    DefaultValuedAttr<I64Attr, "0">:$computute_type, //0 :add, 1:other
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  //let regions = (region SizedRegion<1>:$update_computation);

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input, "::mlir::Value":$scatter_indices, "::mlir::Value":$updates, "::mlir::ArrayAttr":$update_window_dims, "::mlir::ArrayAttr":$inserted_Window_dims, "::mlir::ArrayAttr":$scatter_dims_to_operand_dims, "::mlir::IntegerAttr":$index_vector_dim), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, resultType, input, scatter_indices, updates, update_window_dims, inserted_Window_dims,
           scatter_dims_to_operand_dims, index_vector_dim, BoolAttr(), BoolAttr(), IntegerAttr(), layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];
let results = (outs AnyTensor:$output);
}

def Tx8be_GatherOp: Tx8be_Op<"gather",
  []> {
  let summary = "Gather operator";
  let description = [{
    Stitches together several slices of `operand` from offsets specified in
    `start_indices` (each slice at a potentially different runtime offset).
  }];

  let arguments = (ins
    AnyTensor:$operand,
    AnyTensorOrNone:$stride,
    AnyTensor:$start_indices,
    // gather_type 0: no sue; 1: length; 2: end_indices;
    AnyTensorOrNone:$end_indices,
    GatherDimensionNumbers:$dimension_numbers,
    I64ElementsAttr:$slice_sizes,
    DefaultValuedAttr<I32Attr, "0">:$gather_type,
    DefaultValuedOptionalAttr<BoolAttr, "false">:$indices_are_sorted,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
 // Enable registering canonicalization patterns with this operation.
let results = (outs AnyTensor:$output);
}

def Tx8be_GatherSliceLenOp: Tx8be_Op<"GatherSliceLen",
  []> {
  let summary = "Gather operator";
  let description = [{ ... }];

  let arguments = (ins
    AnyTensor:$operand,
    AnyTensorOrNone:$stride,
    AnyTensor:$start_indices,
    AnyTensorOrNone:$end_indices,
    GatherDimensionNumbers:$dimension_numbers,
    I64ElementsAttr:$slice_sizes,
    DefaultValuedAttr<I32Attr, "1">:$gather_type,
    DefaultValuedOptionalAttr<BoolAttr, "false">:$indices_are_sorted,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
 // Enable registering canonicalization patterns with this operation.
  let hasCanonicalizer = 0;
  let results = (outs AnyTensor:$output);
}

def Tx8be_GatherSliceShapeOp: Tx8be_Op<"GatherSliceShape",
  []> {
  let summary = "Gather operator";
  let description = [{ ... }];

  let arguments = (ins
    AnyTensor:$operand,
    AnyTensorOrNone:$stride,
    AnyTensor:$start_indices,
    AnyTensorOrNone:$end_indices,
    GatherDimensionNumbers:$dimension_numbers,
    I64ElementsAttr:$slice_sizes,
    DefaultValuedAttr<I32Attr, "2">:$gather_type,
    DefaultValuedOptionalAttr<BoolAttr, "false">:$indices_are_sorted,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
 // Enable registering canonicalization patterns with this operation.
  let hasCanonicalizer = 0;
  let results = (outs AnyTensor:$output);
}

def Tx8be_GatherElementOp : Tx8be_Op<"GatherElement", []> {
  let summary = "Tx8be's GatherElement op";
  let description = [{
    Stitches together several element of `operand` from index specified in `indices`
   }];
  let arguments = (ins
    AnyTensor:$input1,
    AnyTensor:$input2,
    I64Attr:$axis,
    DefaultValuedOptionalStrAttr<BoolAttr,  "false">:$axis_index,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
      // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let results = (outs AnyTensor:$output);
  let hasCanonicalizer = 0;
}

def Tx8be_PageROp: Tx8be_Op<"PageR",
  []> {
  let summary = "pager operator";
  let description = [{
    Stitches together several slices of `operand` from offsets specified in
    `start_indices` (each slice at a potentially different runtime offset).
  }];

  let arguments = (ins
    AnyTensor:$operand,
    AnyTensorOrNone:$stride,
    AnyTensorOrNone:$start_indices,
    AnyTensorOrNone:$end_indices,
    AnyTensorOrNone:$page_info,
    DefaultValuedAttr<I64Attr, "16">:$block_size,
    // mode 0: support before gather_global, mode 1: support pageInfo;
    DefaultValuedAttr<I64Attr, "1">:$mode,
    DefaultValuedAttr<BoolAttr, "false">:$is_kv_cache_cx,
    // 0 = read full context; N>0 = read only the most recent N tokens (mode==2 path).
    DefaultValuedAttr<I64Attr, "0">:$last_window_len,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
 // Enable registering canonicalization patterns with this operation.
  let hasCanonicalizer = 0;
  let results = (outs AnyTensor:$output);
}

def Tx8be_PagerSparseOp: Tx8be_Op<"PagerSparse",
  []> {
  let summary = "pagersparse operator";
  let description = [{
    Stitches together several slices of `operand` from offsets specified in
    `start_indices` (each slice at a potentially different runtime offset).
  }];

  let arguments = (ins
    AnyTensor:$operand,            // [batch, head_num, context, head_dim]
    AnyTensorOrNone:$end_indices,  // [batch, 1] dim = 4, axis=2; dim =3, axis = 1;
    AnyTensorOrNone:$topk_indices, // [sum(q_len), topk]
    AnyTensorOrNone:$q_len,        // [batch , 1]
    AnyTensorOrNone:$page_info,
    DefaultValuedAttr<I64Attr, "512">:$block_size,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
 // Enable registering canonicalization patterns with this operation.
  let hasCanonicalizer = 0;
  let results = (outs AnyTensor:$output);
}

def Tx8be_ResizeOp : Tx8be_Op<"Resize",
   []> {
  let summary = "Resize operator";

  let description = [{
  }];

  let arguments = (ins
    AnyTensor:$input,
    I64ArrayAttr:$scale,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    DefaultValuedAttr<Tx8be_MemScopeModeAttr, "tx8be::MemScopeMode::SPM">:$mem_scope,
    OptionalAttr<Tx8be_ResizeTypeAttr>:$resize_type,
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let results = (outs AnyTensor:$output);
}

def Tx8be_RMSNormOp : Tx8be_Op<"RMSNorm",
    []> {
  let summary = "RMSNorm operation";
  let description = [{
     Root mean square layer normalization.
  }];

  let arguments = (ins
    AnyTensor:$input,//hidden_states
    AnyTensorOrNone:$weight,//learnable parameters, optional: NULL means no weight multiplication
    AnyTensor:$epsilon,//epsilon default value is 1e-6
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
     // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
let results = (outs AnyTensor:$output);
}

def Tx8be_RMSNormBackwardOp : Tx8be_Op<"RMSNormBackward",
    []> {
  let summary = "The backward of RMSNorm operation";
  let description = [{
     The backward process of Root mean square layer normalization.
  }];

  let arguments = (ins
    AnyTensor:$grad_out,//the grad of output of rmsnorm op in forward process.
    AnyTensor:$input,//hidden_states
    AnyTensor: $weight,//learnable parameters
    AnyTensor: $epsilon,//epsilon default value is 1e-6
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$grad_weight_layout_str,
     // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
let results = (outs AnyTensor:$grad_in);
}

def Tx8be_RMSNormBackward2Op : Tx8be_Op<"RMSNormBackward2",
    []> {
  let summary = "The backward of RMSNorm operation, which has two outputs";
  let description = [{
     The backward process of Root mean square layer normalization, which has two outputs.
  }];

  let arguments = (ins
    AnyTensor:$grad_out,//the grad of output of rmsnorm op in forward process.
    AnyTensor:$input,//hidden_states
    AnyTensor: $weight,//learnable parameters
    AnyTensor: $epsilon,//epsilon default value is 1e-6
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$grad_weight_layout_str,
     // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
let results = (outs AnyTensor:$grad_in, AnyTensorOrNone:$grad_w);
}

def Tx8be_DropOutOp : Tx8be_Op<"DropOut",
    []> {
  let summary = "DropOut operation";
  let description = [{
     DropOut.
  }];
  let arguments = (ins
    AnyTensor:$input,
    AnyTensor:$ratio,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    DefaultValuedAttr<BoolAttr, "true">:$is_train,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let builders = [
    OpBuilder<(ins "::mlir::Value":$input, "::mlir::Value":$ratio), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, resultType, input, ratio, layout_str, BoolAttr(), ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];
  let results = (outs AnyTensor:$output);
}


def Tx8be_DropOutBackwardOp : Tx8be_Op<"DropOutBackward",
    []> {
      let summary = "DropOutBackward operator";
  let description = [{
    Returns the loss of 'input' tensorr
  }];
  let arguments = (ins
    AnyTensor:$input,
    AnyTensor:$mask,
    AnyTensor:$scale,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
let results = (outs AnyTensor:$output);
}

def Tx8be_BatchNorm_InferenceOp : Tx8be_Op<"BatchNorm_Inference",
    []> {
  let summary = "BatchNorm inference";
  let description = [{
     Normalizes the operand tensor across all dimensions except for the c dimension
     and produce a result tensor.
  }];

  let arguments = (ins
    AnyTensor:$input,
    AnyTensor:$scale,
    AnyTensor:$offset,
    AnyTensor:$mean,
    AnyTensor:$varience,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
     // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
let results = (outs AnyTensor:$output);
}

def Tx8be_MaskedScatterBwdOp : Tx8be_Op<"MaskedScatterBwd",
    []> {
  let summary = "MaskedScatterBwd operation";
  let description = [{
     masked_scatter backward.
  }];
  let arguments = (ins
    AnyTensor:$input0,
    AnyTensor:$input1,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let results = (outs
      AnyTensor:$grad_input,
      AnyTensor:$grad_source
  );
}

def Tx8be_BatchNorm_GradOp : Tx8be_Op<"BatchNorm_Grad",
    []> {
  let summary = "BatchNorm Gradients";
  let description = [{
     Computes gradients of several inputs of `BatchNormTrainingOp`
     backpropagating from `grad_output`, and produces `grad_operand`,
     `grad_scale` and `grad_offset` tensors.
  }];

  let arguments = (ins
    AnyTensor:$operand,
    AnyTensor:$scale,
    AnyTensor:$mean,
    AnyTensor:$variance,
    AnyTensor:$grad_output,
    F32Attr  :$epsilon,
    SI64Attr :$feature_index,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
     // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let results = (outs
      AnyTensor:$grad_operand,
      AnyTensor:$grad_scale,
      AnyTensor:$grad_offset
  );
}

def Tx8be_SiLUOp : Tx8be_Op<"SiLU",
    []> {
  let summary = "SiLU operation";
  let description = [{
     Sigmoid gated linear unit.
  }];
  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
     // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
let results = (outs AnyTensor:$output);
}

def Tx8be_SiLUBackwardOp : Tx8be_Op<"SiLUBackward",
    []> {
  let summary = "backward op of SiLU operation";
  let description = [{
    Backward process of sigmoid gated linear unit.
  }];
  let arguments = (ins
    AnyTensor:$x,//the input of forward op
    AnyTensor:$grad_out,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
let results = (outs AnyTensor:$grad_x);
}

def Tx8be_EmbeddingOp : Tx8be_Op<"Embedding",
    []> {
  let summary = "Embedding operation";
  let description = [{
     Embedding gated linear unit.
  }];

  let arguments = (ins
    AnyTensor:$weight,
    AnyTensorOrNone: $padding_idx,
    AnyTensorOrNone: $scale_grad_by_freq,
    AnyTensorOrNone: $scale2,
    AnyTensor:$indices,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    OptionalAttr<I64ArrayAttr>:$i_shape_idx,
     // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
let results = (outs AnyTensor:$output);
}

def Tx8be_EmbeddingBackwardOp : Tx8be_Op<"EmbeddingBackward",
    []> {
  let summary = "embeddingbackward operator";
  let description = [{
    Backpropagating through the embedding lookup layer.
  }];
  let arguments = (ins
    AnyTensor:$grad_output,
    AnyTensor:$indices,
    AnyTensor:$num_weights,
    AnyTensorOrNone:$padding_idx,
    AnyTensorOrNone:$scale_grad_by_freq,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
     // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info,
    OptionalAttr<I64ArrayAttr>:$o_shape
  );

  let results = (outs AnyTensor:$output);
}

//it's a causal attention mask
def Tx8be_AddCausalMaskOp : Tx8be_Op<"AddCausalMask",[]> {
  let summary = "add causal mask operation";
  let description = [{
     causal attention mask for llm.
  }];

  let arguments = (ins
    AnyTensor:$input,
    AnyTensorOrNone:$useless0,
    AnyTensorOrNone:$useless1,
    AnyTensorOrNone:$useless2,
    AnyTensor:$start_pos,
    AnyTensor:$seq_len,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
     // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
let results = (outs AnyTensor:$output);
}

def Tx8be_RoPEOp : Tx8be_Op<"RoPE",
    []> {
  let summary = "rope operator";
  let description = [{
    RoPE handle the input tensor layout to the dev layout. for example
  }];
  let arguments = (ins
    AnyTensor:$input,
    AnyTensor:$cos,
    AnyTensor:$sin,
    // rotate mode, vector wise or point wise
    DefaultValuedAttr<Tx8be_RoPEModeAttr, "tx8be::RoPEMode::Vector">:$rope_mode,
    DefaultValuedAttr<I64Attr, "1">:$has_gather,
    // partial rotary: only rotate the first rope_head_dim elements of the last dim
    // (the remaining pass through unchanged). -1 means rotate the whole last dim (legacy behavior).
    DefaultValuedAttr<I64Attr, "-1">:$rope_head_dim,
    DefaultValuedAttr<I64Attr, "0">:$head_dim_offset,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

let results = (outs AnyTensor:$output);

}

def Tx8be_RoPEBackwardOp : Tx8be_Op<"RoPEBackward",
    []> {
  let summary = "rope backward operator";
  let description = [{
    RoPEBackward handle the input tensor layout to the dev layout. for example
  }];
  let arguments = (ins
    AnyTensor:$grad_output,
    AnyTensorOrNone:$forward_input,
    AnyTensor:$cos,
    AnyTensor:$sin,
    // rotate mode, vector wise or point wise
    DefaultValuedAttr<Tx8be_RoPEModeAttr, "tx8be::RoPEMode::Vector">:$rope_mode,
    DefaultValuedAttr<I64Attr, "1">:$has_gather,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let hasCanonicalizer = 0;
  let results = (outs AnyTensor:$output);
}

def Tx8be_RoPEGOp : Tx8be_Op<"RoPEG",
    []> {
  let summary = "rope and gather operator";
  let description = [{
    RoPE and Gather handle the input tensor layout to the dev layout. for example
  }];
  let arguments = (ins
    AnyTensor:$input,
    AnyTensor:$cos,
    AnyTensor:$sin,
    AnyTensor:$seq_pos,
    AnyTensor:$seq_len,
    // rotate mode, vector wise or point wise
    DefaultValuedAttr<Tx8be_RoPEModeAttr, "tx8be::RoPEMode::Vector">:$rope_mode,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

let results = (outs AnyTensor:$output);

}

def Tx8be_RoPEGBwdOp : Tx8be_Op<"RoPEGBwd",
    []> {
  let summary = "rope and gather backward operator";
  let description = [{
    RoPEBackward and gather handle the input tensor layout to the dev layout. for example
  }];
  let arguments = (ins
    AnyTensor:$grad_output,
    AnyTensorOrNone:$forward_input,
    AnyTensor:$cos,
    AnyTensor:$sin,
    AnyTensor:$seq_pos,
    AnyTensor:$seq_len,
    // rotate mode, vector wise or point wise
    DefaultValuedAttr<Tx8be_RoPEModeAttr, "tx8be::RoPEMode::Vector">:$rope_mode,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

let results = (outs AnyTensor:$output);
}

def Tx8be_MRopeOp : Tx8be_Op<"MRope",
    []> {
  let summary = "mrope operator";
  let description = [{
    Operation fusion of "output = input * cos + rotate_half(input) * sin"
  }];
  let arguments = (ins
    AnyTensor:$input,
    AnyTensor:$cos,
    AnyTensor:$sin,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let hasCanonicalizer = 0;
  let results = (outs AnyTensor:$output);
}

def Tx8be_MRopeBackwardOp : Tx8be_Op<"MRopeBackward",
    []> {
  let summary = "mrope backward operator";
  let description = [{
    Backward Operation fusion of "output = grad_output * cos - rotate_half(grad_output * sin)"
  }];
  let arguments = (ins
    AnyTensor:$grad_output,
    AnyTensor:$cos,
    AnyTensor:$sin,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let hasCanonicalizer = 0;
  let results = (outs AnyTensor:$output);
}

def Tx8be_MropeSectionOp : Tx8be_Op<"MropeSection",
    []> {
  let summary = "Mrope section opration";
  let description = [{
    Merge the original 3-D tensor into one dimention following the predefined mrope_section scheme.
  }];
  let arguments = (ins
    AnyTensor:$input,
    I64ArrayAttr:$mrope_section,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let results = (outs AnyTensor:$output);
  let hasCanonicalizer = 0;
}

def Tx8be_AllOp : Tx8be_Op<"All",
    [DeclareOpInterfaceMethods<ShapeInferenceOpInterface>]> {
  let summary = "All operation";
  let description = [{
   Apply specific(by type) All operation in specific dimensions.
  }];

  let arguments = (ins
    AnyTensor:$input,
    I64ArrayAttr:$dimensions,
    DefaultValuedAttr<BoolAttr, "false">:$keep_dim,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
     // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
let results = (outs AnyTensor:$output);
}

def Tx8be_ArgMaxOp : Tx8be_Op<"ArgMax",
    [DeclareOpInterfaceMethods<ShapeInferenceOpInterface>]> {
  let summary = "ArgMax operator";
  let description = [{
    Returns the indices of the maximum value of all elements
    in the 'input' tensor.
  }];
  let arguments = (ins
    AnyTensor:$input,
    I64Attr:$dim,
    BoolAttr:$keep_dim,
    // I32Attr:$dim,
    // I32Attr:$keepdim,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

let results = (outs AnyTensor:$output);

}

def Tx8be_NLLLossMode : I32EnumAttr<"NLLLossMode",
    "Specify the layout mode of data in memory",
    [
      I32EnumAttrCase<"Sum", 0>,  // recuction sum
      I32EnumAttrCase<"Mean", 1>, // recuction mean
    ]>{
  let genSpecializedAttr = 0;
  let cppNamespace = "::tx8be_mlir::tx8be";
}
def Tx8be_NLLLossModeAttr : EnumAttr<Tx8be_Dialect, Tx8be_NLLLossMode, "NLLLoss_Mode">;


def Tx8be_NLLLossMeanNumOp : Tx8be_Op<"NLLLossMeanNum",
    []> {
  let summary = "NLLLossMeanNum operator";
  let description = [{
    Negative Log Likelihood loss target mean number.
  }];
  let arguments = (ins
    AnyTensor:$target,
    DefaultValuedAttr<SI64Attr, "-100">:$ignore_index,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let hasCanonicalizer = 0;
  let results = (outs AnyTensor:$output);
}

def Tx8be_NLLLossWeightMeanNumOp : Tx8be_Op<"NLLLossWeightMeanNum",
    []> {
  let summary = "NLLLossMeanNum operator";
  let description = [{
    Negative Log Likelihood loss target mean number.
  }];
  let arguments = (ins
    AnyTensor:$target,
    AnyTensor:$weight,
    DefaultValuedAttr<SI64Attr, "-100">:$ignore_index,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let hasCanonicalizer = 0;
  let results = (outs AnyTensor:$output);
}

def Tx8be_NLLLossWeightSmoothingOp : Tx8be_Op<"NLLLossWeightSmoothing",
    []> {
  let summary = "NLLLoss WeightSmoothing operator";
  let description = [{
    Negative Log Likelihood loss target mean number.
  }];
  let arguments = (ins
    AnyTensor:$target,
    AnyTensor:$weight,
    DefaultValuedAttr<F32Attr, "0.0">:$label_smoothing,
    DefaultValuedAttr<SI64Attr, "-100">:$ignore_index,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let hasCanonicalizer = 0;
  let results = (outs AnyTensor:$output);
}

// 这是一个临时过渡算子
def Tx8be_NLLLossBackward4InputOp : Tx8be_Op<"NLLLossBackward4Input",
    []> {
  let summary = "NLLLossBackward4Input operator";
  let description = [{
    Negative Log Likelihood loss backward.
  }];
  let arguments = (ins
    AnyTensor:$input,
    AnyTensor:$target,
    AnyTensor:$weight,
    AnyTensor:$mean_num,
    DefaultValuedAttr<Tx8be_NLLLossModeAttr, "tx8be::NLLLossMode::Mean">:$reduce_mode,
    DefaultValuedAttr<SI64Attr, "-100">:$ignore_index,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

let results = (outs AnyTensor:$output);
}

def Tx8be_NLLLossBackwardOp : Tx8be_Op<"NLLLossBackward",
    []> {
  let summary = "NLLLossBackward operator";
  let description = [{
    Negative Log Likelihood loss backward.
  }];
  let arguments = (ins
    AnyTensor:$input,
    AnyTensor:$target,
    AnyTensor:$weight,
    DefaultValuedAttr<Tx8be_NLLLossModeAttr, "tx8be::NLLLossMode::Mean">:$reduce_mode,
    DefaultValuedAttr<SI64Attr, "-100">:$ignore_index,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

let results = (outs AnyTensor:$output);
}

def Tx8be_NLLLossOp : Tx8be_Op<"NLLLoss",
    []> {
      let summary = "NLLLoss operator";
  let description = [{
    Returns the loss of 'input' tensorr
  }];
  let arguments = (ins
    AnyTensor:$input,
    AnyTensor:$label,
    AnyTensor:$weight,
    DefaultValuedAttr<Tx8be_NLLLossModeAttr, "tx8be::NLLLossMode::Mean">:$reduce_mode,
    DefaultValuedAttr<SI64Attr, "-100">:$ignore_index,
    DefaultValuedAttr<SI32Attr, "1">:$label_is_indices,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
let results = (outs AnyTensor:$output);
}

def Tx8be_CrossEntropyLossMode : I32EnumAttr<"CrossEntropyLossMode",
    "Specify the layout mode of data in memory",
    [
      I32EnumAttrCase<"Sum", 0>,  // recuction sum
      I32EnumAttrCase<"Mean", 1>, // recuction mean
      I32EnumAttrCase<"None", 2>, // recuction none
    ]>{
  let genSpecializedAttr = 0;
  let cppNamespace = "::tx8be_mlir::tx8be";
}

def Tx8be_CrossEntropyLossModeAttr : EnumAttr<Tx8be_Dialect, Tx8be_CrossEntropyLossMode, "CrossEntropyLoss_Mode">;

def Tx8be_NLLLossLabelSmoothingOp : Tx8be_Op<"NLLLossLabelSmoothing",
    []> {
      let summary = "NLLLossLabelSmoothing operator";
  let description = [{
    Returns the loss of 'input' tensorr
  }];
  let arguments = (ins
    AnyTensor:$input,
    AnyTensor:$label,
    AnyTensor:$weight,
    DefaultValuedAttr<F32Attr, "0.0">:$label_smoothing,
    DefaultValuedAttr<Tx8be_CrossEntropyLossModeAttr, "tx8be::CrossEntropyLossMode::Mean">:$reduce_mode,
    DefaultValuedAttr<SI64Attr, "-100">:$ignore_index,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
let results = (outs AnyTensor:$output);
}

def Tx8be_CrossEntropyLossOp : Tx8be_Op<"CrossEntropyLoss",
    []> {
      let summary = "CrossEntropyLoss operator";
  let description = [{
    Returns the loss of 'input' tensorr
  }];
  let arguments = (ins
    AnyTensor:$input,
    AnyTensor:$label,
    AnyTensor:$weight,
    //AnyTensor:$label_smoothing,
    DefaultValuedAttr<F32Attr, "0.0">:$label_smoothing,
    DefaultValuedAttr<Tx8be_CrossEntropyLossModeAttr, "tx8be::CrossEntropyLossMode::Mean">:$reduce_mode,
    DefaultValuedAttr<SI64Attr, "-100">:$ignore_index,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
let results = (outs AnyTensor:$output);
}

def Tx8be_CrossEntropyLossBackwardOp : Tx8be_Op<"CrossEntropyLossBackward",
    []> {
      let summary = "CrossEntropyLossBackward operator";
  let description = [{
    Returns the loss of 'input' tensorr
  }];
  let arguments = (ins
    AnyTensor:$input,
    AnyTensor:$label,
    AnyTensor:$weight,
    DefaultValuedAttr<F32Attr, "0.0">:$label_smoothing,
    DefaultValuedAttr<Tx8be_CrossEntropyLossModeAttr, "tx8be::CrossEntropyLossMode::Mean">:$reduce_mode,
    DefaultValuedAttr<SI64Attr, "-100">:$ignore_index,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
let results = (outs AnyTensor:$output);
}


def Tx8be_NLLLossLabelSmoothingBackwardOp : Tx8be_Op<"NLLLossLabelSmoothingBackward",
    []> {
      let summary = "NLLLossLabelSmoothingBackward operator";
  let description = [{
    Returns the loss of 'input' tensorr
  }];
  let arguments = (ins
    AnyTensor:$input,
    AnyTensor:$weight,
    AnyTensor:$weight_smoothing,
    AnyTensor:$grad_output,
    AnyTensor:$target,
    AnyTensor:$mean_num,
    DefaultValuedAttr<F32Attr, "0.0">:$label_smoothing,
    DefaultValuedAttr<Tx8be_CrossEntropyLossModeAttr, "tx8be::CrossEntropyLossMode::Mean">:$reduce_mode,
    DefaultValuedAttr<SI64Attr, "-100">:$ignore_index,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  //let hasCanonicalizer = 0;
  let results = (outs AnyTensor:$output);
}


def Tx8be_ReduceWindowOp : Tx8be_Op<"reduce_window",
    []> {
  let summary = "ReduceWindow operator it can be used to backpropagate the gradient values for a pooling layer in a neural network";
  let description = [{
    ReduceWindow consumes an input tensor X and reduce the window across
    the tensor according to kernel sizes, stride sizes, and pad lengths.
  }];
  let arguments = (ins
    AnyTensor:$input,
    AnyTensor:$init_value,
    I64ArrayAttr:$base_dilation,
    I64ArrayAttr:$window_dilation,
    I64ArrayAttr:$window_shape,
    I64ArrayAttr:$strides,
    I64ArrayAttr:$pads,
    Tx8be_ReduceTypeAttr:$reduce_type,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let builders = [
    OpBuilder<(ins "::mlir::Value":$input, "::mlir::Value":$init_value, "::mlir::ArrayAttr":$base_dilation,"::mlir::ArrayAttr":$window_dilation,
      "::mlir::ArrayAttr":$window_shape, "::mlir::ArrayAttr":$strides, "::mlir::ArrayAttr":$pads, "ReduceTypeAttr":$reduce_type), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, resultType, input, init_value, base_dilation, window_dilation,
           window_shape, strides, pads, reduce_type, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];
  // Enable registering canonicalization patterns with this operation.
let results = (outs AnyTensor:$output);
}
def Tx8be_HeadTransposeOp : Tx8be_Op<"HeadTranspose",
    []> {
      let summary = "transpose cx with head dim";
  let description = [{
    this is a fusion operator of the following pattern;
    1. reshape(0, 0 , -4, n, 128) + transpose(0, 2, 1, 3)
    2. transpose(0, 2, 1, 3) + reshape(0, 0 , -3, n, 128)
  }];
  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
let results = (outs AnyTensor:$output);
}


def Tx8be_CopyOp : Tx8be_Op<"Copy",
    []> {
  let summary = "Copy operation";
  let description = [{
   Performs Copy of input tenor to output tensor.
  }];

  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    //backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info,
    DefaultValuedOptionalAttr<SI64Attr, "1">:$number_copy
  );
  let hasCanonicalizer = 0;
  let results = (outs AnyTensor:$output);
}

def Tx8be_AttnFwdOp : Tx8be_Op<"AttnFwd",
    []> {

  let summary = "Single flash attention op.";
  let description = [{
    The whole loop computation of flash attention v2.
  }];

  let arguments = (ins
    AnyTensor:$in_q,
    AnyTensor:$in_k,
    AnyTensor:$in_v,
    AnyTensor:$sm_scale,
    AnyTensorOrNone:$start_pos,
    AnyTensorOrNone:$seq_len,
    // AnyTensor:$in_mask,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
     // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info,
    DefaultValuedAttr<I8Attr, "0">:$mode, // 0: causal mask, 1: alibi mask
    DefaultValuedAttr<I8Attr, "0">:$inverted_scale,  // 0: pass-in sqrt(d), 1: pass-in 1/sqrt(d)
    DefaultValuedAttr<I32Attr, "0">:$v_head_dim,
    DefaultValuedAttr<I32Attr, "0">:$start_seq_mode  // 0: default, 1: start_pos = start_pos - q_len
  );

  let results = (outs
      AnyTensor:$out_o,
      AnyTensor:$out_l
  );

}

def Tx8be_SparseAttnFwdOp : Tx8be_Op<"SparseAttnFwd",
    []> {

  let summary = "Single flash slide window attention op.";
  let description = [{
    The whole loop computation of flash attention v2.
  }];

  let arguments = (ins
    AnyTensor:$in_q,
    AnyTensor:$in_k,
    AnyTensor:$in_v,
    AnyTensor:$sm_scale,
    AnyTensor:$attn_sink,
    AnyTensorOrNone:$in_k_sparse,
    AnyTensorOrNone:$in_v_sparse,
    AnyTensorOrNone:$start_pos,
    AnyTensorOrNone:$seq_len,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info,
    DefaultValuedAttr<I8Attr, "2">:$mode, // 0: causal mask, 1: alibi mask, 2: slide window mask
    DefaultValuedAttr<I32Attr, "128">:$compress_ratio, // 
    DefaultValuedAttr<I8Attr, "0">:$inverted_scale,  // 0: pass-in sqrt(d), 1: pass-in 1/sqrt(d)
    DefaultValuedAttr<I32Attr, "0">:$v_head_dim,
    DefaultValuedAttr<I32Attr, "0">:$start_seq_mode,  // 0: default, 1: start_pos = start_pos - q_len
    DefaultValuedAttr<I32Attr, "128">:$window_size
  );

  let results = (outs
      AnyTensor:$out_o,
      AnyTensor:$out_l
  );

  let hasCanonicalizer = 0;
}

def Tx8be_VisionAttnFwdOp : Tx8be_Op<"VisionAttnFwd",
    []> {

  let summary = "vision attention forward op.";
  let description = [{
    this is a fusion operator of the following pattern:
    torch.split(tensor, lengths.tolist(), dim=1) for tensor in (query_states, key_states, value_states)
    attn_outputs = [atten_inference(q,k,v,self.scaling) for q, k, v in zip(*splits)]
      atten_inference = {
        attn_weights = torch.matmul(q, k.transpose(1, 2)) * scaleing
        attn_weights = softmax(attn_weights, dim=-1, dtype)
        attn_output = torch.matmul(attn_weights, v)
      }
    attn_output = torch.cat(attn_outputs, dim=1)
  }];

  let arguments = (ins
    AnyTensor:$in_q,
    AnyTensor:$in_k,
    AnyTensor:$in_v,
    AnyTensor:$sm_scale,
    AnyTensorOrNone:$seq_len,
    AnyTensor:$seq_len_num,

    DefaultValuedAttr<I8Attr, "0">:$inverted_scale,  // 0: pass-in sqrt(d), 1: pass-in 1/sqrt(d)
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
     // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let results = (outs AnyTensor:$output);
  let hasCanonicalizer = 0;
}

def Tx8be_FuseAttnInferOp : Tx8be_Op<"FuseAttnInfer",
    []> {

  let summary = "Fused Flash MHA/MLA inference Op.";
  let description = [{
    Fused Flash MHA/MLA inference Op.
  }];

  let arguments = (ins
    AnyTensor:$q_or_q_nope,
    AnyTensor:$k_or_q_rope,
    AnyTensor:$v_or_kv_nope,
    AnyTensorOrNone:$k_rope,
    // pageR inputs
    AnyTensorOrNone:$k_stride,
    AnyTensor:$k_start_indices,
    AnyTensorOrNone:$k_end_indices,
    AnyTensorOrNone:$v_stride,
    AnyTensor:$v_start_indices,
    AnyTensorOrNone:$v_end_indices,
    AnyTensorOrNone:$page_info,
    // hyper params
    AnyTensor:$sm_scale,
    AnyTensor:$start_pos,
    AnyTensor:$seq_len,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
     // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info,
    // attn attrs
    DefaultValuedAttr<I8Attr, "0">:$inverted_scale,  // 0: pass-in sqrt(d), 1: pass-in 1/sqrt(d)
    DefaultValuedAttr<I64Attr, "16">:$block_size,
    // mode 0: support before gather_global, mode 1: support pageInfo;
    DefaultValuedAttr<I64Attr, "1">:$page_r_mode
  );

  let results = (outs AnyTensor:$out_o);
}

def Tx8be_QuantFuseAttnInferOp : Tx8be_Op<"QuantFuseAttnInfer",
    []> {

  let summary = "Quant Fused Flash MHA/MLA inference Op.";
  let description = [{
    Quant Fused Flash MHA/MLA inference Op.
  }];

  let arguments = (ins
    AnyTensor:$q_or_q_nope,
    AnyTensor:$k_or_q_rope,
    AnyTensor:$v_or_kv_nope,
    AnyTensorOrNone:$k_rope,
    // pageR inputs
    AnyTensorOrNone:$k_stride,
    AnyTensor:$k_start_indices,
    AnyTensorOrNone:$k_end_indices,
    AnyTensorOrNone:$v_stride,
    AnyTensor:$v_start_indices,
    AnyTensorOrNone:$v_end_indices,
    AnyTensorOrNone:$page_info,
    // hyper params
    AnyTensor:$sm_scale,
    AnyTensor:$start_pos,
    AnyTensor:$seq_len,
    // quant scale params
    AnyTensorOrNone:$q_quant_scale,
    AnyTensorOrNone:$kv_dequant_scale,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
     // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info,
    // attn attrs
    DefaultValuedAttr<I8Attr, "0">:$inverted_scale,  // 0: pass-in sqrt(d), 1: pass-in 1/sqrt(d)
    DefaultValuedAttr<I64Attr, "16">:$block_size,
    // mode 0: support before gather_global, mode 1: support pageInfo;
    DefaultValuedAttr<I64Attr, "1">:$page_r_mode
  );

  let results = (outs AnyTensor:$out_o);
  let hasCanonicalizer = 0;
}

def Tx8be_FuseSparseAttnFwdOp : Tx8be_Op<"FuseSparseAttnFwd",
    []> {

  let summary = "Fused Sparse Flash Attention with PageR Op.";
  let description = [{
    Fused sparse flash attention that integrates PageR KV cache loading
    with sparse attention computation (HCA/Slide Window).
  }];

  let arguments = (ins
    // SparseAttnFwd inputs
    AnyTensor:$in_q,
    AnyTensor:$sm_scale,
    AnyTensor:$attn_sink,
    AnyTensor:$start_pos,
    AnyTensor:$seq_len,
    // dense KV cache PageR operands
    AnyTensor:$kv_cache,
    AnyTensorOrNone:$kv_stride,
    AnyTensorOrNone:$kv_start_indices,
    AnyTensor:$kv_end_indices,
    // sparse KV cache PageR operands
    AnyTensorOrNone:$sparse_kv_cache,
    AnyTensorOrNone:$sparse_kv_stride,
    AnyTensorOrNone:$sparse_kv_start_indices,
    AnyTensorOrNone:$sparse_kv_end_indices,
    // page info
    AnyTensorOrNone:$kv_page_info,
    AnyTensorOrNone:$sparse_kv_page_info,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info,
    // SparseAttnFwd attrs
    DefaultValuedAttr<I8Attr, "2">:$mode,
    DefaultValuedAttr<I32Attr, "128">:$compress_ratio,
    DefaultValuedAttr<I8Attr, "0">:$inverted_scale,
    DefaultValuedAttr<I32Attr, "0">:$v_head_dim,
    DefaultValuedAttr<I32Attr, "0">:$start_seq_mode,
    DefaultValuedAttr<I32Attr, "128">:$window_size,
    // PageR attrs
    DefaultValuedAttr<I64Attr, "64">:$k_block_size,
    DefaultValuedAttr<I64Attr, "2">:$sparse_k_block_size,
    DefaultValuedAttr<I64Attr, "2">:$page_r_mode
  );

  let results = (outs
    AnyTensor:$out_o,
    AnyTensor:$out_l
  );

}

def Tx8be_AttnInferOp : Tx8be_Op<"AttnInfer",
    []> {

  let summary = "Single flash attention op.";
  let description = [{
    The whole loop computation of flash attention v2.
  }];

  let arguments = (ins
    AnyTensor:$in_q,
    AnyTensor:$in_k,
    AnyTensor:$in_v,
    AnyTensor:$sm_scale,
    AnyTensor:$start_pos,
    AnyTensor:$seq_len,
    // AnyTensor:$in_mask,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
     // The following are backend parameters
    DefaultValuedAttr<I8Attr, "0">:$mask_mode,       // 0: causal mask, 1: alibi mask
    DefaultValuedAttr<I8Attr, "0">:$inverted_scale,  // 0: pass-in sqrt(d), 1: pass-in 1/sqrt(d)
    DefaultValuedAttr<I8Attr, "0">:$attn_dtype,      // 0: same as input, 1: fp32
    DefaultValuedAttr<I32Attr, "0">:$v_head_dim,
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let results = (outs AnyTensor:$output);

}

def Tx8be_SparseAttnInferOp : Tx8be_Op<"SparseAttnInfer",
    []> {

  let summary = "Single sparse attention op for decode.";
  let description = [{
    The whole loop computation of flash attention v2.
  }];

  let arguments = (ins
    AnyTensor:$in_q,       // bf16
    AnyTensor:$in_k,       // bf16
    AnyTensor:$in_v,
    AnyTensor:$sm_scale,   // bf16
    AnyTensor:$start_pos,  // i32
    AnyTensor:$seq_len,    // i32
    AnyTensor:$attn_sink,  // bf16
    AnyTensorOrNone:$in_k_sparse,
    AnyTensorOrNone:$in_v_sparse,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
     // The following are backend parameters
    DefaultValuedAttr<I8Attr, "2">:$mask_mode,         // 0: causal mask, 1: alibi mask, 2: slide window mask
    DefaultValuedAttr<I8Attr, "0">:$inverted_scale,    // 0: pass-in sqrt(d), 1: pass-in 1/sqrt(d)
    DefaultValuedAttr<I8Attr, "0">:$attn_dtype,        // 0: same as input, 1: fp32
    DefaultValuedAttr<I32Attr, "0">:$v_head_dim,
    DefaultValuedAttr<I32Attr, "128">:$compress_ratio, // 
    DefaultValuedAttr<I32Attr, "0">:$start_seq_mode,   // 0: default, 1: start_pos = start_pos - q_len
    DefaultValuedAttr<I32Attr, "128">:$window_size,
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let results = (outs AnyTensor:$output);

}

def Tx8be_LinearAttnInferOp : Tx8be_Op<"LinearAttnInfer",
    []> {

  let summary = "Single linear attention op.";
  let description = [{
    the linear attention op for qwen3.5.
  }];

  let arguments = (ins
    AnyTensor:$in_q,                 // [1, q_len, key_heads, head_k_dim]
    AnyTensor:$in_k,                 // [1, q_len, key_heads, head_k_dim]
    AnyTensor:$in_v,                 // [1, q_len, value_heads, head_v_dim]
    AnyTensor:$g,                    // [1, q_len, value_heads]
    AnyTensor:$beta,                 // [1, q_len, value_heads]
    //AnyTensor:$recurrent_states,   // [page_num, value_heads, head_k_dim, head_v_dim] [1, 2, 128, 128]
    AnyTensor:$recurrent_states,     // [page_num, head_num, block_size, head_dim]  [1, 1, 512, 128]  取 [256, 128 ], reshape [1,2,128,128]
    AnyTensor:$sm_scale,             // [1], float32
    AnyTensor:$q_len,                // [batch_num, 1] type: int64_t
    AnyTensor:$pre_indices,          // [batch_num, 1] type: int32_t/int64  read
    AnyTensor:$current_indices,      // [batch_num, 1] type: int32_t/int64  write
    AnyTensor:$mask_g,               // [chunk_size, chunk_size]
    AnyTensor:$mask_chunk,           // [chunk_size, chunk_size]
    AnyTensor:$eye,                  // [chunk_size, chunk_size]

    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
     // The following are backend parameters
    DefaultValuedAttr<I8Attr, "0">:$linear_attn_dtype,    // 0: same as input, 1: fp32
    DefaultValuedAttr<I32Attr, "0">:$head_dim,
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let results = (outs
      AnyTensor:$output
  );

  let hasCanonicalizer = 0;
}

def Tx8be_PageAttentionOp : Tx8be_Op<"PageAttention",
    []> {

  let summary = "Single Page attention op.";
  let description = [{
    The whole loop computation of page attention.
  }];

  let arguments = (ins
    AnyTensor:$Q,
    AnyTensor:$k_cache,
    AnyTensor:$v_cache,
    // AnyTensor:$block_table,
    // AnyTensor:$context_lens,
    // AnyTensor:$alibi_slopes,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
     // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let results = (outs AnyTensor:$output);

  let hasCanonicalizer = 0;
}

def Tx8be_AbsOp : Tx8be_Op<"Abs",
    []> {
  let summary = "Abs operation";
  let description = [{
    return a tensor having absolute value of input.
  }];
  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters

    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let results = (outs AnyTensor:$output);

  let hasCanonicalizer = 0;
}

def Tx8be_AttnBwdOp : Tx8be_Op<"AttnBwd",
    []> {

  let summary = "Single flash attention backward op.";
  let description = [{
    The whole loop computation of flash attention v2.
  }];

  let arguments = (ins
    AnyTensor:$Q,
    AnyTensor:$K,
    AnyTensor:$V,
    AnyTensor:$O,
    AnyTensor:$dO,
    AnyTensor:$L,
    AnyTensor:$sm_scale,
    AnyTensor:$start_pos,
    AnyTensor:$seq_len,
    // AnyTensorOrNone:$mask,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
     // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info,
    DefaultValuedAttr<I8Attr, "0">:$mode // 0: causal mask, 1: alibi mask
  );

  let results = (outs
      AnyTensor:$dQ,
      AnyTensor:$dK,
      AnyTensor:$dV
  );

  let hasCanonicalizer = 0;
}

def Tx8be_OptBarrierOp : Tx8be_Op<"OptBarrier",
    []> {
  let summary = "tx8be opt barrier operation";
  let description = [{
   This operation is an identity to prevent graph optimizations across thr barrier.
  }];
  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    //backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let hasCanonicalizer = 0;
  let results = (outs AnyTensor:$output);
}

def Tx8be_LayerNormOp : Tx8be_Op<"LayerNorm",
    []> {
  let summary = "LayerNorm operation";
  let description = [{
     Root mean square layer normalization.
  }];

  let arguments = (ins
    AnyTensor:$input,//hidden_states
    AnyTensorOrNone: $alpha,//learnable parameters
    AnyTensor: $epsilon,//epsilon default value is 1e-6
    AnyTensorOrNone: $betas,//learnable parameters
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
     // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info,
    DefaultValuedAttr<I64Attr, "-1">:$norm_size
  );
let results = (outs AnyTensor:$output);
}

def Tx8be_LayerNormBackwardOp : Tx8be_Op<"LayerNormBackward",
    []> {
  let summary = "The backward of LayerNorm operation, which has three outputs";
  let description = [{
    The backward process of Root mean square layer normalization, which has three outputs.
  }];

  let arguments = (ins
    AnyTensor:$grad_out,
    AnyTensor:$input,
    AnyTensor:$weight,
    AnyTensor:$epsilon,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
     // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
let results = (outs AnyTensor:$grad_in, AnyTensor:$grad_w, AnyTensor:$grad_b);
}

def Tx8be_RoundNearestEvenOp : Tx8be_Op<"RoundNearestEven",
    []> {
  let summary = "RoundNearestEven operation";
  let description = [{
    return a tensor that has been rounded to the nearest .
  }];
  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters

    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let results = (outs AnyTensor:$output);
  let hasCanonicalizer = 0;
}
def Tx8be_FloorOp : Tx8be_Op<"Floor",
    []> {
  let summary = "Floor operation";
  let description = [{
    return a tensor having floored value of input.
  }];
  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters

    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let results = (outs AnyTensor:$output);

  let hasCanonicalizer = 0;
}

def Tx8be_ShiftRightLogicalOp : Tx8be_Op<"shiftrightlogical",
    []> {
  let summary = "Elementwise shiftrightlogical operator";

  let description = [{
    Elementwise shiftrightlogical of input1 and input2. Axis of size 1 will be broadcast,
    as necessary.
  }];

  let arguments = (ins
    AnyTensor:$input1,
    AnyTensor:$input2,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input1, "::mlir::Value":$input2), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input1.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input1.getContext());
      build($_builder, $_state, resultType, input1, input2, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];

  let results = (outs AnyTensor:$output);
  let hasCanonicalizer = 0;
}

def Tx8be_RngAlgorithm : I32EnumAttr<"RngAlgorithm",
    "PRNG algorithm to be used.",
    [
      I32EnumAttrCase<"DEFAULT", 0>, // Default algorithm
      I32EnumAttrCase<"THREE_FRY", 1>,
      I32EnumAttrCase<"PHILOX", 2>
    ]> {
  let genSpecializedAttr = 0;
  let cppNamespace = "::tx8be_mlir::tx8be";
}
def Tx8be_RngAlgorithmAttr : EnumAttr<Tx8be_Dialect, Tx8be_RngAlgorithm, "rng_algorithm"> {
  let assemblyFormat = "`<` $value `>`";
}

def Tx8be_RngBitGeneratorOp : Tx8be_Op<"RngBitGenerator",
    []> {

  let summary = "RngBitGenerator operation";
  let description = [{
    Return an `output` filled with uniform random data and an updated output
    state `output_state` given an initial state `initial_state` using the
    pseudorandom number generator algorithm `rng_algorithm`.
  }];

  let arguments = (ins
    Tx8be_RngAlgorithmAttr:$rng_algorithm,
    AnyTensor:$initial_state,
    I64ArrayAttr:$target_shape,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
     // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let results = (outs
      AnyTensor:$output_state,
      AnyTensor:$output
  );

  let hasCanonicalizer = 0;
}

def Tx8be_SortType : I32EnumAttr<"SortType",
  "",
  [
    I32EnumAttrCase<"GT", 0>,
    I32EnumAttrCase<"LT", 1>,
  ]>{
    let genSpecializedAttr = 0;
    let cppNamespace = "::tx8be_mlir::tx8be";
  }

def Tx8be_SortTypeAttr:EnumAttr<Tx8be_Dialect, Tx8be_SortType, "sort_type">;
def Tx8be_SortOp : Tx8be_Op<"Sort",
    []> {
  let summary = "Sort operation";
  let description = [{
    Sort tensor.
  }];
  let arguments = (ins
    Variadic<AnyTensor>:$input,
    DefaultValuedOptionalAttr<Tx8be_SortTypeAttr, "tx8be_mlir::tx8be::SortType::GT">:$sort_type,
    DefaultValuedOptionalAttr<I64Attr, "-1">:$dim,
    DefaultValuedOptionalAttr<BoolAttr, "false">:$is_stable,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
     let results = (outs Variadic<AnyTensor>:$output);
  // let results = (outs AnyTensor:$output0, AnyTensor:$output1);
}

def Tx8be_Expm1Op : Tx8be_Op<"Expm1",
    []> {
  let summary = "Expm1 operation";
  let description = [{
   Elementwise expm1 operations.
  }];

  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

   let builders = [
    OpBuilder<(ins "::mlir::Value":$input), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, resultType, input, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];
  let hasCanonicalizer = 0;
  let results = (outs AnyTensor:$output);
}

def Tx8be_GemvOp : Tx8be_Op<"Gemv",
    []> {
  let summary = "Gemv operation";
  let description = [{
    Gemv.
  }];
  let arguments = (ins
    AnyTensor:$input0,
    AnyTensor:$input1,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
     let results = (outs AnyTensor:$output);
}

def Tx8be_SqueezeOp : Tx8be_Op<"Squeeze",
    []> {
      let summary = "Squeeze operator";
  let description = [{
    Returns the dim=1 dimension in shape
  }];
  let arguments = (ins
    AnyTensor:$input,
    I64ArrayAttr:$axes,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // DefaultValuedAttr<Tx8be_MemScopeModeAttr, "tx8be::MemScopeMode::SPM">:$mem_scope,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
let results = (outs AnyTensor:$output);
}

def Tx8be_WhereOp : Tx8be_Op<"where",
    []> {
  let summary = "Where addition operator";

  let description = [{
    where addition of condition and x and y. if x or y or condition of shape are different, they will be broadcast.
  }];

  let arguments = (ins
    AnyTensor:$condition,
    AnyTensor:$x,
    AnyTensor:$y,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$condition, "::mlir::Value":$x, "::mlir::Value":$y), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(x.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(x.getContext());
      build($_builder, $_state, resultType, condition, x, y, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];

  let results = (outs AnyTensor:$output);
  let hasCanonicalizer = 0;
}

def Tx8be_NonZeroOp : Tx8be_Op<"NonZero",
    []> {
  let summary = "nonzero addition operator";

  let description = [{
    nonzero addition of input, return non zero elem index.
  }];

  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedAttr<I64Attr, "0">:$mode, // 0: normal no refuse slice, 1: refuse slice.
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let results = (outs AnyTensor:$output);
}

def Tx8be_SetDimensionSizeOp : Tx8be_Op<"SetDimensionSize",
    []> {
  let summary = "SetDimensionSize operator";

  let description = [{
    SetDimensionSize operation.
  }];

  let arguments = (ins
    AnyTensor:$input0,
    AnyTensor:$input1,
    I64Attr:$dimension,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let results = (outs AnyTensor:$output);
  let hasCanonicalizer = 0;
}

def Tx8be_TopKOp : Tx8be_Op<"TopK",
    []> {
  let summary = "TopK operator";

  let description = [{
    Returns top k values and indices, along the last dimension of the operand if largest=true or the bottom k value if
    largest=false.
  }];

  let arguments = (ins
    AnyTensor:$input0,
    I64Attr:$k,
    DefaultValuedAttr<BoolAttr, "true">:$largest,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let results = (outs AnyTensor:$values, AnyTensor:$indices);
// 如果不是对最后一维topk，需要再前后插入transpose算子
}

def Tx8be_TopPOp : Tx8be_Op<"TopP",
    []> {
  let summary = "TopP operator";

  let description = [{
    Returns top p values and indices, along the last dimension of the operand.
  }];

  let arguments = (ins
    AnyTensor:$input0,
    AnyTensor:$input1,
    // The following are backend parameters
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let results = (outs AnyTensor:$values);
  let hasCanonicalizer = 0;
}
def Tx8be_SampleOp : Tx8be_Op<"Sample",
    []> {
  let summary = "Sample operator";

  let description = [{
    Sapmple
  }];

  let arguments = (ins
    AnyTensor:$input0,
    AnyTensor:$input1,
    AnyTensor:$input2,
    AnyTensor:$input3,
    AnyTensor:$input4,
    // The following are backend parameters
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let results = (outs AnyTensor:$values);
  let hasCanonicalizer = 0;
}


def Tx8be_TupleSelectOp : Tx8be_Op<"TupleSelect",
    []> {
  let summary = "Tuple element select operator";

  let description = [{
    Tuple element select one as output.
  }];

  let arguments = (ins
    Variadic<AnyTensor>:$inputs,
    DefaultValuedAttr<I64Attr, "0">:$select_idx,    // 选择哪一个输入作为输出
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let results = (outs AnyTensor:$output);
  let hasCanonicalizer = 0;
}

def Tx8be_PageWOp: Tx8be_Op<"PageW",
  []> {
  let summary = "PageW operator";
  let description = [{
    Generates a result which is the value of the input array `operand`,
    with several slices (at indices specified by `scatter_indices`, select page info from `page_info`)
    updated with the values in `updates` using `update_computation`.
  }];

  let arguments = (ins
    AnyTensor:$input, // 形状 内存排布[num_blocks, kv_head_num, block_size, head_dim]
    AnyTensor:$scatter_indices, // [1，batch_sum_seq_len]
    AnyTensor:$updates,  // [1， kv_head_num,  batch_sum_seq_len, head_dim]
    AnyTensorOrNone:$page_info,     // device上维护的页表信息，[batch, max_seq_len/block_size] 新版改为Noneop
    Variadic<AnyTensor>:$var_in,    // seq_len等等，chunkprefill需要使用
    I64ArrayAttr:$inserted_window_dims,
    DefaultValuedAttr<I64Attr, "16">:$block_size,
    DefaultValuedAttr<I64Attr, "1">:$mode,    // 0-support before scatter_global 1-support pageInfo
    DefaultValuedAttr<BoolAttr, "false">:$is_kv_cache_cx,
    DefaultValuedOptionalAttr<BoolAttr, "false">:$indices_are_sorted,
    DefaultValuedOptionalAttr<BoolAttr, "false">:$unique_indices,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let hasCanonicalizer = 0;
  let results = (outs AnyTensor:$output);
}

def Tx8be_ErfOp : Tx8be_Op<"Erf",
    []> {
  let summary = "Erf operation";
  let description = [{
    error function
  }];
  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters

    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let results = (outs AnyTensor:$output);

  let hasCanonicalizer = 0;
}

def Tx8be_RangeOp : Tx8be_Op<"Range",
    []> {
  let summary = "Range operation";
  let description = [{
    Range function
  }];
  let arguments = (ins
    AnyTensor:$start,
    AnyTensor:$limit,
    AnyTensor:$delta,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters

    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let results = (outs AnyTensor:$output);

  let hasCanonicalizer = 0;
}

def Tx8be_TileOp : Tx8be_Op<"Tile",
  []> {
  let summary = "Tile operator.";

  let description = [{
  }];

  let arguments = (ins
    AnyTensor:$input,
    I64ElementsAttr:$repeats,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,

    // The following are backend parameters
    // DefaultValuedAttr<Tx8be_MemScopeModeAttr, "tx8be::MemScopeMode::SPM">:$mem_scope,
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let results = (outs AnyTensor:$output);
}

def Tx8be_ExpertMaskOp : Tx8be_Op<"ExpertMask",
    []> {
  let summary = "ExpertMask operator";

  let description = [{
    Example:
    ```mlir
    %result = Tx8be.ExpertMask %input  : (tensor<Seqx8xf16>) -> tensor<Seqx256xf32>
    ```
  }];
  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedAttr<I64Attr, "256">:$expert_num,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, resultType, input, IntegerAttr(), layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];

  let hasCanonicalizer = 0;
  let results = (outs AnyTensor:$output);
}

def Tx8be_ModOp : Tx8be_Op<"mod",
    []> {
  let summary = "Elementwise mod operator";

  let description = [{
    Elementwise mod of input1 and input2
  }];

  let arguments = (ins
    AnyTensor:$input1,
    AnyTensor:$input2,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let results = (outs AnyTensor:$output);
  let hasCanonicalizer = 0;
}

def Tx8be_GateTopKOp : Tx8be_Op<"GateTopK",
    []> {
  let summary = "GateTopK operator";

  let description = [{
    Deepseek Gate net except gemm op, Returns expert_indices and expert_weights.
  }];

  let arguments = (ins
    AnyTensor:$scores,
    AnyTensor:$bias,
    DefaultValuedAttr<I64Attr, "8">:$n_groups,
    DefaultValuedAttr<I64Attr, "4">:$topk_groups,
    DefaultValuedAttr<I64Attr, "8">:$topk,
    DefaultValuedAttr<F32Attr, "2.5">:$route_scale,
    //score_func: default:0, scores need normalize.
    DefaultValuedAttr<I64Attr, "0">:$score_func,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let results = (outs AnyTensor:$weights, AnyTensor:$indices);
  let hasCanonicalizer = 0;
}

def Tx8be_FusedTopKOp : Tx8be_Op<"FusedTopK",
    []> {
  let summary = "FusedTopK operator";

  let description = [{
    Qwen3.5 Gate net, Returns expert_indices and expert_weights.
  }];

  let arguments = (ins
    AnyTensor:$scores,
    AnyTensorOrNone:$bias,
    AnyTensorOrNone:$tid2eid,
    AnyTensorOrNone:$input_ids,
    AnyTensorOrNone:$mul_weights,
    DefaultValuedAttr<I64Attr, "8">:$topk,
    //score_func: default:0, scores need normalize.
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let results = (outs AnyTensor:$weights, AnyTensor:$indices);
  let hasCanonicalizer = 0;
}

def Tx8be_WindowAttentionIndexAndMask2DOp : Tx8be_Op<"WindowAttentionIndexAndMask2D",
    []> {
  let summary = "WindowAttentionIndexAndMask2D operator";

  let description = [{
    Fused operator used to replace get_window_index and associated attention mask in Qwen.
  }];

  let arguments = (ins
    AnyTensor:$grid_thw,
    I64Attr:$vit_merger_window_size, // self.window_size / self.spatial_merge_size / self.patch_size
    I64Attr:$spatial_merge_size, // self.spatial_merge_size
    I64Attr:$spatial_merge_unit, // self.spatial_merge_unit
    I64Attr:$seq_len, // hidden_states.shape[0]
    I64Attr:$window_index_size, // sum(grid_t * llm_grid_h * llm_grid_w)
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let results = (outs
      AnyTensor:$window_index,
      AnyTensor:$attention_mask,
      AnyTensor:$full_window_mask
  );

  let hasCanonicalizer = 0;
}

def Tx8be_ExpertKernelOp : Tx8be_Op<"ExpertKernel", []> {
  let summary = "MOE Expert kernel operator";
  let description = [{
     Deepseek expert kernel, fused all route experts.
   }];
  let arguments = (ins
    AnyTensor:$input,
    AnyTensor:$expert_id,
    Variadic<AnyTensor>:$gemm_weights,
    I64Attr:$expert_total_num,
    I64Attr:$expert_select_num,
    DefaultValuedAttr<F32Attr, "0.0">:$swiglu_limit,
    DefaultValuedAttr<BoolAttr, "false">:$up_w_trans,   // up gemm weight trnaspose
    DefaultValuedAttr<BoolAttr, "false">:$down_w_trans, // down gemm weight trnaspose
    DefaultValuedAttr<I32Attr,  "0">:$high_precision,
    DefaultValuedOptionalStrAttr<StrAttr, "Version0">:$ver_str,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    DefaultValuedAttr<I32Attr, "0">:$group_size,
      // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input, "::mlir::Value":$expert_id,
                 "::mlir::ValueRange":$gemm_weights,
                 "int64_t":$expert_total_num, "int64_t":$expert_select_num), [{
      auto resultType = UnrankedTensorType::get(
          mlir::cast<ShapedType>(input.getType()).getElementType());
      auto swigluLimitAttr = $_builder.getFloatAttr($_builder.getF32Type(), 0.0);
      auto upWTransAttr    = $_builder.getBoolAttr(false);
      auto downWTransAttr  = $_builder.getBoolAttr(false);
      auto highPrecisionAttr = $_builder.getIntegerAttr($_builder.getI32Type(), 0);
      auto groupSizeAttr   = $_builder.getIntegerAttr($_builder.getI32Type(), 0);
      auto defaultLayout   = $_builder.getStringAttr("Unknown");
      auto defaultVer      = $_builder.getStringAttr("Version0");
      auto expertTotalAttr = $_builder.getI64IntegerAttr(expert_total_num);
      auto expertSelAttr   = $_builder.getI64IntegerAttr(expert_select_num);
      build($_builder, $_state, resultType,
            input, expert_id, gemm_weights,
            expertTotalAttr, expertSelAttr,
            swigluLimitAttr, upWTransAttr, downWTransAttr,
            highPrecisionAttr, defaultVer, defaultLayout, groupSizeAttr,
            ParallelAttr(), ParallelAttr(), DevAttr());
    }]>,
    // TorchToTx8be.cpp call pattern: all attrs explicit, group_size unused (defaults to 0).
    OpBuilder<(ins "::mlir::Type":$resultType,
               "::mlir::Value":$input,
               "::mlir::Value":$expert_id,
               "::mlir::ValueRange":$gemm_weights,
               "::mlir::IntegerAttr":$expert_total_num,
               "::mlir::IntegerAttr":$expert_select_num,
               "::mlir::FloatAttr":$swiglu_limit,
               "::mlir::BoolAttr":$up_w_trans,
               "::mlir::BoolAttr":$down_w_trans,
               "::mlir::IntegerAttr":$high_precision,
               "::mlir::StringAttr":$ver_str,
               "::mlir::StringAttr":$layout_str,
               "::tx8be_mlir::tx8be::ParallelAttr":$chip_parallel,
               "::tx8be_mlir::tx8be::ParallelAttr":$tile_parallel,
               "::tx8be_mlir::tx8be::DevAttr":$dev_info), [{
      auto groupSizeAttr = $_builder.getIntegerAttr($_builder.getI32Type(), 0);
      build($_builder, $_state, resultType,
            input, expert_id, gemm_weights,
            expert_total_num, expert_select_num,
            swiglu_limit, up_w_trans, down_w_trans,
            high_precision, ver_str, layout_str, groupSizeAttr,
            chip_parallel, tile_parallel, dev_info);
    }]>
  ];

let results = (outs AnyTensor:$output);
}

def Tx8be_CombineReduceOp : Tx8be_Op<"CombineReduce", []> {
  let summary = "compine reduce operation after expert kernel op";
  let description = [{
     Combine reduce after ExpertKernelOp.
   }];
  let arguments = (ins
    AnyTensor:$input,
    AnyTensor:$expert_weight,
    I64Attr:$expert_select_num,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
let results = (outs AnyTensor:$output);
}

def Tx8be_ConcatStoreVarOp : Tx8be_Op<"ConcatStoreVar",
    []> {
  let summary = "store tensor for concat.";

  let description = [{
  }];

  let arguments = (ins
    AnyTensor:$input,
    // The following are backend parameters
    DefaultValuedAttr<Tx8be_MemScopeModeAttr, "tx8be::MemScopeMode::SPM">:$src_mem,
    DefaultValuedAttr<Tx8be_MemScopeModeAttr, "tx8be::MemScopeMode::DDR">:$dst_mem,
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<I64ArrayAttr>:$dst_offset,
    OptionalAttr<I64ArrayAttr>:$dst_stride,
    OptionalAttr<Tx8be_DevAttr>:$dev_info,  // In dev info
    OptionalAttr<I64ArrayAttr>:$o_shape_idx
  );

  let results = (outs AnyTensor:$output);
}

def Tx8be_SliceLoadVarOp : Tx8be_Op<"SliceLoadVar",
    []> {
  let summary = "Load Variable tensor.";

  let description = [{
  }];

  let arguments = (ins
    AnyTensor:$input,
    // The following are backend parameters
    DefaultValuedAttr<Tx8be_MemScopeModeAttr, "tx8be::MemScopeMode::DDR">:$src_mem,
    DefaultValuedAttr<Tx8be_MemScopeModeAttr, "tx8be::MemScopeMode::SPM">:$dst_mem,
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<I64ArrayAttr>:$src_offset,
    OptionalAttr<I64ArrayAttr>:$src_stride,
    OptionalAttr<Tx8be_GroupInAttr>:$group_in,
    OptionalAttr<Tx8be_DevAttr>:$dev_info,  // Out dev info
    OptionalAttr<I64ArrayAttr>:$i_shape_idx
  );

  let results = (outs AnyTensor:$output);
}

def Tx8be_QuantExpertKernelOp : Tx8be_Op<"QuantExpertKernel", []> {
  let summary = "Quant MOE Expert kernel operator";
  let description = [{
     Deepseek quant expert kernel, fused all route experts.
   }];
  let arguments = (ins
    AnyTensor:$input,
    AnyTensor:$expert_id,
    AnyTensorOrNone:$in_zeros,
    AnyTensorOrNone:$in_scales,
    Variadic<AnyTensorOrNone>:$gemm_weights,
    I64Attr:$expert_total_num,
    I64Attr:$expert_select_num,
    DefaultValuedAttr<BoolAttr, "false">:$up_w_trans,   // up gemm weight trnaspose
    DefaultValuedAttr<BoolAttr, "false">:$down_w_trans, // down gemm weight trnaspose
    DefaultValuedOptionalStrAttr<StrAttr, "Version0">:$ver_str,   // ver0:up,gate量化，down没有量化  ver1:up,gate,down都量化
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
      // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let results = (outs AnyTensor:$output);
}

def Tx8be_KVQuantOp : Tx8be_Op<"KVQuant", []> {
  let summary = "KVcache Quantization Operator";
  let description = [{
    The KVcache Quantization operator in Deepseek.
    }];
  let arguments = (ins
    AnyTensor:$input,
    AnyTensor:$scale_by_channel,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    I64Attr:$group_size,
    I64Attr:$qbits,
    DefaultValuedAttr<BoolAttr, "true">:$sym,
    DefaultValuedAttr<BoolAttr, "true">:$has_scale
  );
  let hasCanonicalizer = 0;
  let results = (outs AnyTensor:$output, AnyTensor:$scale);
}

def Tx8be_CeilOp : Tx8be_Op<"Ceil",
    []> {
  let summary = "Ceil operation";
  let description = [{
      Ceiling the input;
  }];
  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
     // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let hasCanonicalizer = 0;
  let results = (outs AnyTensor:$output);

}

def Tx8be_QGemm2Op : Tx8be_Op<"QGemm2",
    []> {
  let summary = "the v2 quant matmul operation";
  let description = [{
      The v2 quant matmul operation;
  }];

  let arguments = (ins
    AnyTensor:$L,
    AnyTensor:$R,
    AnyTensor:$L_scale,
    AnyTensor:$R_scale,
    AnyTensor:$O_scale,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    DefaultValuedAttr<BoolAttr, "false">:$transL,
    DefaultValuedAttr<BoolAttr, "false">:$transR,
    DefaultValuedAttr<BoolAttr, "false">:$sparse_en,
    DefaultValuedAttr<Tx8be_GemmModeAttr, "tx8be::GemmMode::Normal">:$op_mode,
    OptionalAttr<SI8Attr>:$row_dim,  // Indicate which dimension is row when rank is more than 3
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$L, "::mlir::Value":$R, "::mlir::Value":$L_scale, "::mlir::Value":$R_scale, "::mlir::Value":$O_scale,"::mlir::BoolAttr":$transL, "::mlir::BoolAttr":$transR, "::mlir::BoolAttr":$sparse_en, "GemmModeAttr":$op_mode), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(L.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(L.getContext());
      build($_builder, $_state, resultType, L, R, L_scale, R_scale, O_scale, layout_str, transL, transR, sparse_en, op_mode, IntegerAttr(), ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];
  let hasCanonicalizer = 0;
  let results = (outs AnyTensor:$O);
}

def Tx8be_RemainderOp : Tx8be_Op<"remainder",
    []> {
  let summary = "Tensor to Tensor remainder";
  let description = [{
     input1 is element-wise remainder of input2.
   }];
  let arguments = (ins
    AnyTensor:$input1,
    AnyTensor:$input2,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let builders = [
    OpBuilder<(ins "::mlir::Value":$input1, "::mlir::Value":$input2), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input1.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input1.getContext());
      build($_builder, $_state, resultType, input1, input2, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];
  let results = (outs AnyTensor:$output);
}

def Tx8be_BitcastConvertOp : Tx8be_Op<"BitcastConvert",
    []> {
  let summary = "BitcastConvert operation";
  let description = [{
      Bit level reinterpretation operation;
  }];
  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
     // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let hasCanonicalizer = 0;
  let results = (outs AnyTensor:$output);
}

def Tx8be_LogPlusOneOp : Tx8be_Op<"LogPlusOne",
    []> {
  let summary = "LogPlusOne";
  let description = [{
     add one and then take the log of sums.
   }];
  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let builders = [
    OpBuilder<(ins "::mlir::Value":$input), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, resultType, input, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];
  let results = (outs AnyTensor:$output);
  let hasCanonicalizer = 0;
}

def Tx8be_SignOp : Tx8be_Op<"Sign",
    []> {
  let summary = "Sign operation";
  let description = [{
      Calculate the sign of each element in the input tensor.
  }];
  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
     // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let results = (outs AnyTensor:$output);
  let hasCanonicalizer = 0;
}

def Tx8be_Atan2Op : Tx8be_Op<"Atan2",
    []> {
  let summary = "Atan2 operation";
  let description = [{
      atan2 computes the element-wise arctangent of the quotient of two tensors,
      considering their signs to determine the correct quadrant.
  }];
  let arguments = (ins
    AnyTensor:$input1,
    AnyTensor:$input2,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
     // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let results = (outs AnyTensor:$output);
  let hasCanonicalizer = 0;
}

def Tx8be_AnyOp : Tx8be_Op<"Any",
    [DeclareOpInterfaceMethods<ShapeInferenceOpInterface>]> {
  let summary = "Any operation";
  let description = [{

  }];

  let arguments = (ins
    AnyTensor:$input,
    I64ArrayAttr:$dimensions,
    DefaultValuedAttr<BoolAttr, "false">:$keep_dim,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
     // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
let results = (outs AnyTensor:$output);
}

def Tx8be_InstanceNormOp : Tx8be_Op<"InstanceNormOp", []> {
  let summary = "InstanceNorm operator";
  let description = [{}];

  let arguments = (ins
    AnyTensor: $input,
    AnyTensor: $scale,
    AnyTensor: $B,
    DefaultValuedAttr<F32Attr, "1e-05">:$epsilon,
    DefaultValuedOptionalStrAttr<StrAttr, "Unkonwn">: $layout_str,
    OptionalAttr<Tx8be_ParallelAttr>: $chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>: $tile_parallel,
    OptionalAttr<Tx8be_DevAttr>: $dev_info
  );

  let hasCanonicalizer = 0;

  let results = (outs AnyTensor:$output);
}


def Tx8be_IsCloseOp : Tx8be_Op<"IsClose",
    []> {
  let summary = "IsClose operation";
  let description = [{
    Determine two inputs are numerically approximately equal
  }];

  let arguments = (ins
    AnyTensor:$input1,
    AnyTensor:$input2,
    F32Attr  :$atol, // 绝对误差容忍度
    F32Attr  :$rtol, // 相对误差容忍度
    DefaultValuedAttr<BoolAttr, "false">:$equal_nan,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
     // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let hasCanonicalizer = 0;
  let results = (outs AnyTensor:$output);
}

def Tx8be_ChunkNormOp : Tx8be_Op<"chunknorm",
    []> {
  let summary = "chunknorm operator 1x4x128->4x1x128 or 4x1x128->1x4x128";
  let description = [{
    chunknorm handle the input tensor multi batch info from sequence dim to batch dim. for example
    when direction = true: example:(1x52x128, 4x1xint32(16,15,1,20))->4x20x128
         direction = false:        4x20x128->(1x52x128, 4x1xint32(16,15,1,20))
  }];
  let arguments = (ins
    AnyTensor:$input,
    AnyTensor:$seq_len,
    DefaultValuedAttr<BoolAttr, "true">:$direction,
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let results = (outs AnyTensor:$output);
}

def Tx8be_MaxPool2Op : Tx8be_Op<"MaxPool2",
  []> {
  let summary = "MaxPool operator return output and indices";

  let description = [{
    MaxPool2 consumes an input tensor X and applies max pooling across
    the tensor according to kernel sizes, stride sizes, and pad lengths.
    return output and indices;
    compared with maxpool, the outputs have tensor indices;
  }];

  let arguments = (ins
    AnyTensor:$input,
    I64ArrayAttr:$kernel_shape,
    I64ArrayAttr:$strides,
    I64ArrayAttr:$pads, // up,down,left,right
    DefaultValuedAttr<BoolAttr, "true">:$return_indices,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input, "::mlir::ArrayAttr":$kernel_shape, "::mlir::ArrayAttr":$strides, "::mlir::ArrayAttr":$pads), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto indicesType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      auto defaultAttr = $_builder.getBoolAttr(false);
      build($_builder, $_state, {resultType, indicesType}, input, kernel_shape, strides, pads, defaultAttr, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>,

    OpBuilder<(ins "::mlir::Value":$input, "::mlir::ArrayAttr":$kernel_shape, "::mlir::ArrayAttr":$strides, "::mlir::ArrayAttr":$pads, "::mlir::BoolAttr":$return_indices), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      uint64_t bitwidth = mlir::dyn_cast<mlir::FloatType>(resultType).getWidth();
      auto indicesType = mlir::IntegerType::get(input.getContext(), bitwidth);
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, {resultType, indicesType}, input, kernel_shape, strides, pads, return_indices, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];
let results = (outs AnyTensor:$output, AnyTensor:$indices);
}

def Tx8be_UniqueOp : Tx8be_Op<"Unique",
    []> {
  let summary = "Unique operation";
  let description = [{
      returns the unique elements of the input tensor;
  }];
  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedAttr<BoolAttr, "true">:$sorted,
    DefaultValuedAttr<BoolAttr, "false">:$return_inverse,
    DefaultValuedAttr<BoolAttr, "false">:$return_counts,
    DefaultValuedAttr<I32Attr, "-1">:$dim, // -1:None, 0:N, 1:H, 2:W, 3:C
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
     // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let results = (outs AnyTensor:$output);
  let hasCanonicalizer = 0;
}

def Tx8be_QSiluOp : Tx8be_Op<"QSilu",
    []> {
  let summary = "Quantization Silu Operator";

  let description = [{
    The Quantization Silu Operator.
  }];

  let arguments = (ins
    AnyTensor:$input0,
    AnyTensor:$input1,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str
  );
  let results = (outs AnyTensor:$output);

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input0, "::mlir::Value":$input1), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input0.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input0.getContext());
      build($_builder, $_state, resultType, input0, input1, layout_str);
    }]>];

}

def Tx8be_HardSigmoidOp : Tx8be_Op<"HardSigmoid",
    []> {
  let summary = "HardSigmoid takes one input data(Tensor) and produces one output data(Tensor)";

  let description = [{
      HardSigmoid takes one input data(Tensor) and produces one output data(Tensor)
  where the HardSigmoid function, y = max(0, min(1, alpha * x + beta)), is applied ti the tensor elementwise.
  }];

  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedAttr<F32Attr, "0.2">:$alpha,
    DefaultValuedAttr<F32Attr, "0.5">:$beta,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let results = (outs AnyTensor:$output);

  //let builders = [
  //  OpBuilder<(ins "::mlir::Value":$input, "::mlir::F32Attr":$alpha, "::mlir::F32Attr":$beta), [{
  //    auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
  //    auto layout_str = mlir::StringAttr::get(input.getContext());
  //    build($_builder, $_state, resultType, input, alpha, beta, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
  //  }]>];

  let hasCanonicalizer = 0;
}

def Tx8be_HardSwishOp : Tx8be_Op<"HardSwish",
    []> {
  let summary = "HardSwish takes one input data(Tensor) and produces one output data(Tensor) ";

  let description = [{
      HardSwish takes one input data(Tensor) and produces one output data(Tensor)
  where the HardSwish function, y = x * max(0, min(1, alpha * x + beta)) = x * HardSigmoid, where alpha = 1/6 and beta = 0.5,
  is applied ti the tensor elementwise.
  }];

  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let results = (outs AnyTensor:$output);

  //let builders = [
  //  OpBuilder<(ins "::mlir::Value":$input), [{
  //    auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
  //    auto layout_str = mlir::StringAttr::get(input.getContext());
  //    build($_builder, $_state, resultType, input, layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
  //  }]>];

  let hasCanonicalizer = 0;
}

def Tx8be_IsNaNOp : Tx8be_Op<"IsNaN",
    []> {
  let summary = "IsNaN operation";
  let description = [{
    result = isNaN(input).
  }];
  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters

    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let results = (outs AnyTensor:$output);

  let hasCanonicalizer = 0;
}

def Tx8be_CumSumOp : Tx8be_Op<"CumSum",
    []> {
  let summary = "CumSum operation";
  let description = [{
    result = CumSum(input, axis).
  }];
  let arguments = (ins
    AnyTensor:$input,
    I64Attr:$axis,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters

    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let results = (outs AnyTensor:$output);

  let hasCanonicalizer = 0;
}

def Tx8be_MatrixInvOp : Tx8be_Op<"MatrixInv",
    []> {
  let summary = "Tanh operation";
  let description = [{
     MatrixInv aim to get Matrix inv.
  }];
  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let results = (outs AnyTensor:$output);
}

def Tx8be_SoftplusOp : Tx8be_Op<"Softplus",
    []> {
  let summary = "Softplus operation";
  let description = [{
    Softplus performs elememt-wise hyperbolic tangent operation on tensor and produces a tensor.
  }];
  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedAttr<I64Attr, "1">:$beta,
    DefaultValuedAttr<I64Attr, "20">:$threshold,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let results = (outs AnyTensor:$output);
}

def Tx8be_InterLeavedRopeOp : Tx8be_Op<"InterLeavedRope",
    []> {
  let summary = "Tanh operation";
  let description = [{
     InterLeavedRope aim to interLeaved rope sin cos.
  }];
  let arguments = (ins
    AnyTensor:$input,
    I64ArrayAttr:$sections,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let results = (outs AnyTensor:$output);
}

def Tx8be_LSTMOp : Tx8be_Op<"LSTM",
    []> {
  let summary = "Computes an one-layers LSTM. This operator is usually suppported via some custom implementation such as CuDNN";
  let description = [{
  Computes an one-layer LSTM. This operator is usually supported via some
  custom implementation such as CuDNN.

  Notations:

  * `X` - input tensor
  * `i` - input gate
  * `o` - output gate
  * `f` - forget gate
  * `c` - cell gate
  * `t` - time step (t-1 means previous time step)
  * `W[iofc]` - W parameter weight matrix for input, output, forget, and cell gates
  * `R[iofc]` - R recurrence weight matrix for input, output, forget, and cell gates
  * `Wb[iofc]` - W bias vectors for input, output, forget, and cell gates
  * `Rb[iofc]` - R bias vectors for input, output, forget, and cell gates
  * `P[iof]`  - P peephole weight vector for input, output, and forget gates
  * `WB[iofc]` - W parameter weight matrix for backward input, output, forget, and cell gates
  * `RB[iofc]` - R recurrence weight matrix for backward input, output, forget, and cell gates
  * `WBb[iofc]` - W bias vectors for backward input, output, forget, and cell gates
  * `RBb[iofc]` - R bias vectors for backward input, output, forget, and cell gates
  * `PB[iof]`  - P peephole weight vector for backward input, output, and forget gates
  * `H` - Hidden state
  * `num_directions` - 2 if direction == bidirectional else 1

  Activation functions:

  * Relu(x)                - max(0, x)
  * Tanh(x)                - (1 - e^{-2x})/(1 + e^{-2x})
  * Sigmoid(x)             - 1/(1 + e^{-x})

  NOTE: Below are optional

  * Affine(x)              - alpha*x + beta
  * LeakyRelu(x)           - x if x >= 0 else alpha * x
  * ThresholdedRelu(x)     - x if x >= alpha else 0
  * ScaledTanh(x)          - alpha*Tanh(beta*x)
  * HardSigmoid(x)         - min(max(alpha*x + beta, 0), 1)
  * Elu(x)                 - x if x >= 0 else alpha*(e^x - 1)
  * Softsign(x)            - x/(1 + |x|)
  * Softplus(x)            - log(1 + e^x)

  Equations (Default: f=Sigmoid, g=Tanh, h=Tanh):

  * it = f(Xt*(Wi^T) + Ht-1*(Ri^T) + Pi (.) Ct-1 + Wbi + Rbi)
  * ft = f(Xt*(Wf^T) + Ht-1*(Rf^T) + Pf (.) Ct-1 + Wbf + Rbf)
  * ct = g(Xt*(Wc^T) + Ht-1*(Rc^T) + Wbc + Rbc)
  * Ct = ft (.) Ct-1 + it (.) ct
  * ot = f(Xt*(Wo^T) + Ht-1*(Ro^T) + Po (.) Ct + Wbo + Rbo)
  * Ht = ot (.) h(Ct)
  //This operator has **optional** inputs/outputs. See [the doc](IR.md) for more details about the representation of optional arguments. An empty string may be used in the place of an actual argument's name to indicate a missing argument. Trailing optional arguments (those not followed by an argument that is present) may also be simply omitted.
  }];

  let arguments = (ins
    AnyTensor:$X,
    AnyTensor:$W,
    AnyTensor:$R,
    AnyTensorOrNone:$B,
    AnyTensorOrNone:$sequence_lens, //TensorOf<[I32]>, NoneType
    AnyTensorOrNone:$initial_h,
    AnyTensorOrNone:$initial_c,
    AnyTensorOrNone:$P,
    OptionalAttr<F32ArrayAttr>:$activation_alpha,
    OptionalAttr<F32ArrayAttr>:$activation_beta,
    OptionalAttr<StrArrayAttr>:$activations,
    OptionalAttr<F32Attr>:$clip,
    DefaultValuedStrAttr<StrAttr, "forward">:$direction, //valid values: "forward", "reverse", "bidirectional"
    SI64Attr:$hidden_size,  //OptionalAttr<SI64Attr>:$hidden_size,
    DefaultValuedAttr<SI64Attr, "0">:$input_forget,
    DefaultValuedAttr<SI64Attr, "0">:$layout,

    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  //let results = (outs
  //  AnyTensorOrNone:$Y,
  //  AnyTensorOrNone:$Y_h,
  //  AnyTensorOrNone:$Y_c
  //);
  let results = (outs
    AnyTensor:$Y
  );
  let hasCanonicalizer = 0;

}

def Tx8be_ConstantPadOp : Tx8be_Op<"ConstantPad",
    []> {
  let summary = "constant pad operation";
  let description = [{
     ConstantPad aim to get fix shape.
  }];
  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedAttr<I32Attr, "2">:$axis,
    DefaultValuedAttr<I32Attr, "512">:$length,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let results = (outs AnyTensor:$output);
}

def Tx8be_AttnIndexerOp : Tx8be_Op<"AttnIndexer",
    []> {
  let summary = "AttnIndexer operation";
  let description = [{
     Indexed aggregation of attention scores across multiple heads.
  }];
  let arguments = (ins
    AnyTensor:$q,
    AnyTensor:$k,
    AnyTensor:$weights,
    AnyTensor:$context_len,
    AnyTensor:$seq_len,
    DefaultValuedAttr<F32Attr, "2">:$softmax_scale,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let results = (outs AnyTensor:$output);
  let hasCanonicalizer = 0;
}
def Tx8be_ScoreTopKOp : Tx8be_Op<"ScoreTopK",
    []> {
  let summary = "ScoreTopK operator";

  let description = [{
    Returns top k indices, along the last dimension of the operand if largest=true or the bottom k value if
    largest=false.
  }];

  let arguments = (ins
    AnyTensor:$input,
    AnyTensor:$q_len,
    AnyTensor:$context_len,
    DefaultValuedAttr<I64Attr, "2048">:$index_topk,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let results = (outs AnyTensor:$output);
  let hasCanonicalizer = 0;
}

def Tx8be_MaskedScatterOp : Tx8be_Op<"maskedScatter",
    []> {
  let summary = "maskedscatter addition operator";

  let description = [{
    where condition of input: [1, 4096, 4096]; mask :[1,4096, 4096], updates: [1107, 4096].
  }];

  let arguments = (ins
    AnyTensor:$input,
    AnyTensor:$mask,
    AnyTensor:$updates,
    DefaultValuedAttr<I64Attr, "1">:$axis,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let builders = [
    OpBuilder<(ins "::mlir::Value":$input, "::mlir::Value":$mask, "::mlir::Value":$updates), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input.getContext());
      build($_builder, $_state, resultType, input, mask, updates, IntegerAttr(), layout_str, ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];
  let results = (outs AnyTensor:$output);
  let hasCanonicalizer = 0;
}

def Tx8be_CasualConv1dUpdateOp : Tx8be_Op<"CasualConv1dUpdate",
    []> {
  let summary = "CasualConv1dUpdate operator";

  let description = [{
    Qwen3.5 Gate net, support casualconv1dUpdate
  }];

  let arguments = (ins
    AnyTensor:$hidden_states,
    AnyTensor:$conv_states,
    AnyTensor:$weights,
    AnyTensor:$q_lens,
    AnyTensor:$current_indices,
    AnyTensor:$pre_indices,
    //AnyTensor:$state_indices,
    //AnyTensorOrNone:$state_mask,
    AnyTensorOrNone:$bias,
    DefaultValuedAttr<I64Attr, "4">:$conv_kernel_size,
    DefaultValuedAttr<I64Attr, "1024">:$conv_dim,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let results = (outs
      AnyTensor:$output
      // AnyTensor:$initial_state
  );
  let hasCanonicalizer = 0;
}

def Tx8be_SinkHornOp : Tx8be_Op<"SinkHorn",
    []> {
  let summary = "SinkHorn operator";

  let description = [{
    sinkhorn op for deepseek V4
  }];

  let arguments = (ins
    AnyTensor:$input,
    AnyTensor:$hc_scale,
    AnyTensor:$hc_base,
    DefaultValuedAttr<I64Attr, "4">:$hc_mult,
    DefaultValuedAttr<I64Attr, "20">:$iters,
    DefaultValuedAttr<F32Attr, "1e-06">:$epsilon,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let results = (outs
      AnyTensor:$pre,
      AnyTensor:$post,
      AnyTensor:$comb
  );
  let hasCanonicalizer = 0;
}

def Tx8be_HcPreOp : Tx8be_Op<"HcPre",
    []> {
  let summary = "HcPre operator";

  let description = [{
    HcPre op for deepseek V4
  }];

  let arguments = (ins
    AnyTensor:$input,
    AnyTensor:$hc_fn,
    AnyTensor:$hc_scale,
    AnyTensor:$hc_base,
    AnyTensorOrNone:$weight,
    AnyTensor:$rms_eps,
    DefaultValuedAttr<F32Attr, "1e-06">:$norm_eps,
    DefaultValuedAttr<I64Attr, "4">:$hc_mult,
    DefaultValuedAttr<I64Attr, "20">:$iters,
    DefaultValuedAttr<F32Attr, "1e-06">:$epsilon,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let results = (outs
      AnyTensor:$pre,
      AnyTensor:$post,
      AnyTensor:$comb
  );
  let hasCanonicalizer = 0;
}

def Tx8be_FusedKvCompressOp : Tx8be_Op<"FusedKvCompress",
    []> {
  let summary = "FusedKvCompress operator";

  let description = [{
    fused kv compress op for deepseek V4
  }];

  let arguments = (ins
    AnyTensor:$state_block_tables,
    AnyTensor:$ape,
    AnyTensor:$q_lens,
    AnyTensor:$positions,
    AnyTensor:$rms_norm_weight,
    AnyTensor:$kv_state_cache,
    AnyTensorOrNone:$score_state_cache,
    AnyTensor:$sparse_cache_loc,
    AnyTensor:$cos_cache,
    AnyTensor:$sin_cache,
    AnyTensor:$kv_initial_sparse_cache,
    DefaultValuedAttr<I64Attr, "64">:$rope_head_dim,
    DefaultValuedAttr<I64Attr, "128">:$compress_ratio,
    DefaultValuedAttr<I64Attr, "0">:$overlap,
    DefaultValuedAttr<F32Attr, "1e-06">:$rms_norm_epsilon,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let results = (outs
      AnyTensor:$kv_sparse_cache
  );
  let hasCanonicalizer = 0;
}

def Tx8be_ScatterNDOp:Tx8be_Op<"ScatterND",
  []> {
  let summary = "RCS ScatterND operation";
  let description = [{
  ScatterND takes three inputs `data` tensor of rank r >= 1, `indices` tensor of rank q >= 1,
  and `updates` tensor of rank q + r - indices.shape[-1] - 1. The output of the operation
  is produced by creating a copy of the input `data`, and then updating its value to values
  specified by `updates` at specific index positions specified by `indices`. Its output shape
  is the same as the shape of `data`.
  
  `indices` is an integer tensor. Let k denote indices.shape[-1], the last dimension in the shape of `indices`.
  `indices` is treated as a (q-1)-dimensional tensor of k-tuples, where each k-tuple is a partial-index into `data`.
  Hence, k can be a value at most the rank of `data`. When k equals rank(data), each update entry specifies an
  update to a single element of the tensor. When k is less than rank(data) each update entry specifies an
  update to a slice of the tensor. Index values are allowed to be negative, as per the usual
  convention for counting backwards from the end, but are expected in the valid range.
  
  `updates` is treated as a (q-1)-dimensional tensor of replacement-slice-values. Thus, the
  first (q-1) dimensions of updates.shape must match the first (q-1) dimensions of indices.shape.
  The remaining dimensions of `updates` correspond to the dimensions of the
  replacement-slice-values. Each replacement-slice-value is a (r-k) dimensional tensor,
  corresponding to the trailing (r-k) dimensions of `data`.  Thus, the shape of `updates`
  must equal indices.shape[0:q-1] ++ data.shape[k:r-1], where ++ denotes the concatenation
  of shapes.
  
  The `output` is calculated via the following equation:
  
  ```
  output = np.copy(data)
  update_indices = indices.shape[:-1]
  for idx in np.ndindex(update_indices):
      output[indices[idx]] = updates[idx]
  ```
  
  The order of iteration in the above loop is not specified.
  In particular, indices should not have duplicate entries: that is, if idx1 != idx2, then indices[idx1] != indices[idx2].
  This ensures that the output value does not depend on the iteration order.
  
  `reduction` allows specification of an optional reduction operation, which is applied to all values in `updates`
  tensor into `output` at the specified `indices`.
  In cases where `reduction` is set to \"none\", indices should not have duplicate entries: that is, if idx1 != idx2,
  then indices[idx1] != indices[idx2]. This ensures that the output value does not depend on the iteration order.
  When `reduction` is set to some reduction function `f`, `output` is calculated as follows:
  
  ```
  output = np.copy(data)
  update_indices = indices.shape[:-1]
  for idx in np.ndindex(update_indices):
      output[indices[idx]] = f(output[indices[idx]], updates[idx])
  ```
  
  where the `f` is `+`, `*`, `max` or `min` as specified.
  
  This operator is the inverse of GatherND.
  
  (Opset 18 change): Adds max/min to the set of allowed reduction ops.
  
  Example 1:
  ```
  data    = [1, 2, 3, 4, 5, 6, 7, 8]
  indices = [[4], [3], [1], [7]]
  updates = [9, 10, 11, 12]
  output  = [1, 11, 3, 10, 9, 6, 7, 12]
  ```
  
  Example 2:
  ```
  data    = [[[1, 2, 3, 4], [5, 6, 7, 8], [8, 7, 6, 5], [4, 3, 2, 1]],
              [[1, 2, 3, 4], [5, 6, 7, 8], [8, 7, 6, 5], [4, 3, 2, 1]],
              [[8, 7, 6, 5], [4, 3, 2, 1], [1, 2, 3, 4], [5, 6, 7, 8]],
              [[8, 7, 6, 5], [4, 3, 2, 1], [1, 2, 3, 4], [5, 6, 7, 8]]]
  indices = [[0], [2]]
  updates = [[[5, 5, 5, 5], [6, 6, 6, 6], [7, 7, 7, 7], [8, 8, 8, 8]],
              [[1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3], [4, 4, 4, 4]]]
  output  = [[[5, 5, 5, 5], [6, 6, 6, 6], [7, 7, 7, 7], [8, 8, 8, 8]],
              [[1, 2, 3, 4], [5, 6, 7, 8], [8, 7, 6, 5], [4, 3, 2, 1]],
              [[1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3], [4, 4, 4, 4]],
              [[8, 7, 6, 5], [4, 3, 2, 1], [1, 2, 3, 4], [5, 6, 7, 8]]]
  ```
  }];
  let arguments = (ins 
    AnyTensor:$data,
    AnyTensor:$indices,
    AnyTensor:$updates,
    DefaultValuedStrAttr<StrAttr, "none">:$reduction,

    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  
  let results = (outs AnyTensor:$output);
  
  let hasCanonicalizer = 0;
}

def Tx8be_GridSampleOp : Tx8be_Op<"GridSample",
    []> {
  let summary = "Elementwise gridsample operator";

  let description = [{
    Given an input X and a flow-field grid, computes the output Y using X values and pixel locations from grid.Currently, only spatial (4-D) inputs are supported. 
    For input X with shape (N, C, H, W) and grid with shape (N, H_out, W_out, 2), the output Y will have shape (N, C, H_out, W_out).
  }];

  let arguments = (ins
    AnyTensor:$input1,
    AnyTensor:$input2,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    DefaultValuedAttr<Tx8be_GridSampleModeAttr, "tx8be::GridSampleMode::BILINEAR">:$mode,
    DefaultValuedAttr<Tx8be_GridSamplePadModeAttr, "tx8be::GridSamplePadMode::ZEROS">:$padding_mode,
    DefaultValuedAttr<I64Attr, "0">:$align_corners,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input1, "::mlir::Value":$input2, "GridSampleModeAttr":$mode, "GridSamplePadModeAttr":$padding_mode), [{
      auto resultType = UnrankedTensorType::get(mlir::cast<ShapedType>(input1.getType()).getElementType());
      auto layout_str = mlir::StringAttr::get(input1.getContext());
      build($_builder, $_state, resultType, input1, input2, layout_str,mode,padding_mode,IntegerAttr(), ParallelAttr(), ParallelAttr(), DevAttr());
    }]>
  ];

  let results = (outs AnyTensor:$output);
  let hasCanonicalizer = 0;
}

def Tx8be_ViewDtypeOp : Tx8be_Op<"ViewDtype",
    []> {
  let summary = "ViewDtype operator";

  let description = [{
    view dtype op for deepseek V4
    input shape [16, 32], dtype bf16/fp16 --view_dtype--> input shape[16, 16], dtype fp32
    input shape[16, 16], dtype fp32 --view_dtype--> input shape [16, 32], dtype bf16
  }];
  
  let arguments = (ins
    AnyTensor:$input,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );

  let results = (outs
      AnyTensor:$output
  );
  let hasCanonicalizer = 0;
}

def Tx8be_Dsv4InterleavedRopeOp : Tx8be_Op<"Dsv4InterleavedRope",
    []> {
  let summary = "dsv4 interleaved_rope operator";
  let description = [{
    interleaved_rope op for deepseek V4
  }];
  let arguments = (ins
    AnyTensor:$input,
    AnyTensor:$cos,
    AnyTensor:$sin,
    DefaultValuedAttr<BoolAttr, "false">:$none_interleaved_en,
    DefaultValuedAttr<I64Attr, "64">:$rope_head_dim,
    DefaultValuedOptionalStrAttr<StrAttr, "Unknown">:$layout_str,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let results = (outs
      AnyTensor:$output
  );
  let hasCanonicalizer = 0;
}

def Tx8be_HcPostOp : Tx8be_Op<"HcPost",
    []> {
  let summary = "dsv4 hc_post operator";
  let description = [{
    hc_post op for deepseek V4
  }];
  let arguments = (ins
    AnyTensor:$input,
    AnyTensor:$residual,
    AnyTensor:$post,
    AnyTensor:$comb,
    // The following are backend parameters
    OptionalAttr<Tx8be_ParallelAttr>:$chip_parallel,
    OptionalAttr<Tx8be_ParallelAttr>:$tile_parallel,
    OptionalAttr<Tx8be_DevAttr>:$dev_info
  );
  let results = (outs
      AnyTensor:$output
  );
  let hasCanonicalizer = 0;
}

//===----------------------------------------------------------------------===//
// Include additional operations
//===----------------------------------------------------------------------===//
#endif // TX8BE_OPS