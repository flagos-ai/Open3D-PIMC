//===----------------------------------------------------------------------===//
//
// Copyright (C) 2024 Tsingmicro Technologies Inc.  All rights reserved.
//
//===----------------------------------------------------------------------===//

// =============================================================================
//
// Defines Tx8be Function operations.
//
//===----------------------------------------------------------------------===//

include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/CallInterfaces.td"
include "mlir/Interfaces/FunctionInterfaces.td"
include "mlir/IR/OpAsmInterface.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def Tx8be_RegionType : I32EnumAttr<"RegionType",
    "Specify the region type.",
    [
      I32EnumAttrCase<"CHIP", 0>, // Indicate the chip region
      I32EnumAttrCase<"TILE", 1>, // Indicate the tile region
    ]> {
  let genSpecializedAttr = 0;
  let cppNamespace = "::tx8be_mlir::tx8be";
}
def Tx8be_RegionTypeAttr : EnumAttr<Tx8be_Dialect, Tx8be_RegionType, "region_type">;

def Tx8be_RegionAttr : Tx8be_Attr<"Region", "region_attr"> {
  let summary = "Structure of region informaton.";

  let parameters = (ins
    "RegionTypeAttr": $region_type,
    "int32_t": $axis_x,
    "int32_t": $x_len,
    "int32_t": $axis_y,
    "int32_t": $y_len,
    "int32_t": $axis_z,
    "int32_t": $z_len
  );

  let cppNamespace = "::tx8be_mlir::tx8be";
  let assemblyFormat = "`<` struct(params) `>`";
}

def Tx8be_CallOp : Tx8be_Op<"call", [CallOpInterface]> {
  let summary = "tx8be call operation";
  let description = [{
    Generic calls represent calls to a user defined function that needs to
    be specialized for the shape of its arguments. The callee name is attached
    as a symbol reference via an attribute. The arguments list must match the
    arguments expected by the callee. For example:

    Example:

    ```mlir
     %4 = tx8be.call @my_func(%1, %3)
           : (tensor<2x3xf64>, tensor<2x3xf64>) -> tensor<*xf64>
    ```
  }];

  let arguments = (ins FlatSymbolRefAttr:$callee, Variadic<AnyTensor>:$operands,
    OptionalAttr<DictArrayAttr>:$arg_attrs,
    OptionalAttr<DictArrayAttr>:$res_attrs);
  let results = (outs Variadic<AnyTensorOrTuple>);

  let builders = [
    OpBuilder<(ins "llvm::StringRef":$callee, "mlir::TypeRange":$results,
      CArg<"mlir::ValueRange", "{}">:$operands), [{
      build($_builder, $_state, StringAttr::get($_builder.getContext(), callee),
            results, operands);
    }]>];

  // Add custom build methods for the call operation.
  let builders = [
    OpBuilder<(ins "llvm::StringRef":$callee, "llvm::ArrayRef<mlir::Type>":$results, "llvm::ArrayRef<mlir::Value>":$arguments)>
  ];

  let extraClassDeclaration = [{
    /// Get the argument operands to the called function.
    operand_range getArgOperands() {
      return {arg_operand_begin(), arg_operand_end()};
    }

    operand_iterator arg_operand_begin() { return operand_begin(); }
    operand_iterator arg_operand_end() { return operand_end(); }

    /// Return the callee of this operation.
    mlir::CallInterfaceCallable getCallableForCallee() {
      return (*this)->getAttrOfType<mlir::SymbolRefAttr>("callee");
    }
    void setCalleeFromCallable(mlir::CallInterfaceCallable callee) {
      (*this)->setAttr("callee", callee.get<mlir::SymbolRefAttr>());
    }
    mlir::MutableOperandRange getArgOperandsMutable() {
      return mlir::MutableOperandRange(*this);
    }

    /// Set the callee for this operation.
    void setCalleeFromCallable(::mlir::CallInterfaceCallable callee) {
      (*this)->setAttr(getCalleeAttrName(),
                       mlir::cast<mlir::SymbolRefAttr>(callee));
    }

    mlir::MutableOperandRange getArgOperandsMutable() {
      getOperandsMutable();
    }
  }];

  let assemblyFormat = [{
    $callee `(` $operands `)` attr-dict `:` functional-type($operands, results)
  }];
}

def Tx8be_SubgraphOp : Tx8be_Op<"subgraph", [
  AffineScope, AutomaticAllocationScope, IsolatedFromAbove,
  CallableOpInterface, FunctionOpInterface, OpAsmOpInterface
]> {
  let summary = "Subgraph Op";
  let description = [{
    If set $paralel_defined and $pipeline_parallel to true.
    Please set shape slice of args and res.
    The format of $arg_attrs and $res_attrs is:
        "arg0_slice" : {x, x, x, x},
        "arg1_slice" : {x, x, x, x},
        "res0_slice" : {x, x, x, x},
        "res1_slice" : {x, x, x, x},
        ...
  }];

  let arguments = (ins SymbolNameAttr:$sym_name,
                       TypeAttrOf<FunctionType>:$function_type,
                       DefaultValuedAttr<BoolAttr, "false">:$parallel_defined,
                       DefaultValuedAttr<BoolAttr, "false">:$pipeline_parallel, // Multiple Subgraphs or OpGroups use pipeline parallel or not
                       OptionalAttr<Tx8be_RegionAttr>: $dev_region,
                       OptionalAttr<ArrayAttr>:$arg_attrs, //Define arg slice here
                       OptionalAttr<ArrayAttr>:$res_attrs  //Define res slice here
                       );
  let regions = (region AnyRegion:$body);

  let builders = [
    OpBuilder<(ins
        "::llvm::StringRef":$name, "::mlir::FunctionType":$type,
        CArg<"::llvm::ArrayRef<mlir::NamedAttribute>", "{}">:$attrs,
        CArg<"::llvm::ArrayRef<mlir::DictionaryAttr>", "{}">:$argAttrs)>
  ];
  let extraClassDeclaration = [{
    //===------------------------------------------------------------------===//
    // CallableOpInterface
    //===------------------------------------------------------------------===//

    /// Returns the region on the current operation that is callable. This may
    /// return null in the case of an external callable object, e.g. an external
    /// function.
    ::mlir::Region *getCallableRegion() { return isExternal() ? nullptr : &getBody(); }

    /// Returns the results types that the callable region produces when
    /// executed.
    ::llvm::ArrayRef<mlir::Type> getCallableResults() { return getFunctionType().getResults(); }

    //===------------------------------------------------------------------===//
    // FunctionOpInterface Methods
    //===------------------------------------------------------------------===//

    /// Returns the argument types of this function.
    ::llvm::ArrayRef<mlir::Type> getArgumentTypes() { return getFunctionType().getInputs(); }

    /// Returns the result types of this function.
    ::llvm::ArrayRef<mlir::Type> getResultTypes() { return getFunctionType().getResults(); }

    //===------------------------------------------------------------------===//
    // OpAsmOpInterface
    //===------------------------------------------------------------------===//

    // This will filter the `tx8be.` prefix in front of operations inside the
    // func body.
    static llvm::StringRef getDefaultDialect() { return "tx8be";}

    //===------------------------------------------------------------------===//
    // SymbolOpInterface Methods
    //===------------------------------------------------------------------===//

    bool isDeclaration() { return isExternal(); }
  }];
  let hasCustomAssemblyFormat = 1;
}

def Tx8be_SubgraphReturnOp : Tx8be_Op<"subgraph.return", [Pure,
                                       HasParent<"SubgraphOp">,
                                       ReturnLike, Terminator]> {
  let summary = "Return operation for subgraph";
  let description = [{
    The `tx8be.subgraph.return` operation represents a return operation within a subgraph.
    The operation takes variable number of operands and produces no results.
    The operand number and types must match the signature of the subgraph
    that contains the operation.

    Example:

    ```mlir
    tx8be.subgraph @foo() : (i32, f8) {
      ...
      tx8be.subgraph.return %0, %1 : i32, f8
    }
    ```
  }];

  let arguments = (ins Variadic<AnyType>:$operands);

  let builders = [OpBuilder<(ins), [{
    build($_builder, $_state, std::nullopt);
  }]>];

  let assemblyFormat = "attr-dict ($operands^ `:` type($operands))?";

  //TODO: Tighten verification.
  //let hasVerifier = 1;
}

/*
def Tx8be_LoopOp : Tx8be_Op<"loop", []> {
  let summary = "loop operator";
  let description = [{
    tx8be.loop
    loop test.
  }];

  let regions = (region AnyRegion:$body);
  //let regions = (region SizedRegion<1>:$body);

  let arguments = (ins
    DefaultValuedAttr<I32Attr, "1">:$loops
  );
}*/

def Tx8be_GroupOp : Tx8be_Op<"group", [IsolatedFromAbove]> {
  let summary = "Group operator";
  let description = [{
    An operator for OpGroup optimization.

    A group op is consists of a group of ops (represented as a region
    attached to it) which operands and results are in the SPM except
    the ins and outs of the OpGroup.
  }];

  let regions = (region SizedRegion<1>:$body);

  let arguments = (ins
    Variadic<AnyTensorOrNone>:$operands,
    DefaultValuedAttr<BoolAttr, "false">:$pipeline_parallel,
    DefaultValuedAttr<I32Attr, "1">:$sp_stage_num,
    OptionalAttr<Tx8be_RegionAttr>: $dev_region,
    OptionalAttr<UI32Attr>:$spm_alloc_size,  // Byte
    OptionalAttr<I32Attr>:$group_tag,         // 0: normal, 1: split nht, 2: do no split(reshape)
    OptionalAttr<DenseI32ArrayAttr>:$stream_online_check,
    OptionalAttr<DenseI32ArrayAttr>:$stream_offline,
    DefaultValuedAttr<BoolAttr, "true">:$need_barrier,
    DefaultValuedAttr<SI32Attr, "-1">:$group_id,        // group id序号
    DefaultValuedAttr<SI32Attr, "-1">:$template_id      // 复用其他group的id，小于0为不复用
  );
  let results = (outs Variadic<AnyTensorOrNone>:$results);
}

def Tx8be_GroupReturnOp : Tx8be_Op<"group.return",[
                                   HasParent<"GroupOp">,
                                   Pure, Terminator]> {
  let summary = "Return operation for Op Group";

  let arguments = (ins Variadic<AnyTensor>:$operands);

  let builders = [OpBuilder<(ins), [{
    build($_builder, $_state, std::nullopt);
  }]>];

  let assemblyFormat = "attr-dict ($operands^ `:` type($operands))?";
}

def Tx8be_MasterGroupOp : Tx8be_Op<"MasterGroup", [IsolatedFromAbove]> {
  let regions = (region SizedRegion<1>:$body);

  let arguments = (ins
    Variadic<AnyTensorOrNone>:$operands
  );
  let results = (outs Variadic<AnyTensorOrNone>:$results);
}

def Tx8be_MasterGroupReturnOp : Tx8be_Op<"MasterGroup.return", [Pure,
                                       HasParent<"MasterGroupOp">,
                                       ReturnLike, Terminator]> {
  let summary = "Return operation for MasterGroup";
  let description = [{
    // TODO
  }];

  let arguments = (ins Variadic<AnyType>:$operands);

  let builders = [OpBuilder<(ins), [{
    build($_builder, $_state, std::nullopt);
  }]>];

  let assemblyFormat = "attr-dict ($operands^ `:` type($operands))?";
}

def Tx8be_TimestepOp : Tx8be_Op<"timestep", []> {
  let summary = "Timestep operator";
  let description = [{
    An operator for time step.

    A timestep op is consists of a group of ops. Ops on different
    engine is executed in parallel.
  }];

  let regions = (region SizedRegion<1>:$body);

  let arguments = (ins
    Variadic<AnyTensor>:$operands
  );
  let results = (outs Variadic<AnyTensor>:$results);
}

def Tx8be_TimestepReturnOp : Tx8be_Op<"timestep.return",[
                                   HasParent<"TimestepOp">,
                                   Pure, Terminator]> {
  let summary = "Return operation for Timestep";

  let arguments = (ins Variadic<AnyTensor>:$operands);

  let builders = [OpBuilder<(ins), [{
    build($_builder, $_state, std::nullopt);
  }]>];

  let assemblyFormat = "attr-dict ($operands^ `:` type($operands))?";
}


