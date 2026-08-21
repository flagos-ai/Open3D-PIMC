#ifndef TORCHMLIR_CONVERSION_PASSES
#define TORCHMLIR_CONVERSION_PASSES

include "mlir/Pass/PassBase.td"

//===----------------------------------------------------------------------===//
// Torch conversions
//===----------------------------------------------------------------------===//

def ConvertTorchToTx8be : Pass<"convert-torch-to-tx8be", "func::FuncOp"> {
  let summary = "Convert Torch ops to tx8be ops";
  let description = [{
    Convert Torch ops to tx8be ops.
  }];
  let constructor = [{mlir::torch::createConvertTorchToTx8bePass(
    /*tpSize=*/3, /*chipX=*/1, /*chipY=*/1)}];

  // Specify any options.
  let options = [
    Option<"tpSize", "tp-size", "int", /*default=*/"1",
           "Size of parallel function">,
    Option<"chipX", "mesh-chip-x", "int", /*default=*/"1",
           "Size of mesh x">,
    Option<"chipY", "mesh-chip-y", "int", /*default=*/"1",
           "Size of mesh y">,
  ];
}

def InsertTx8bePlaceholder : Pass<"insert-tx8be-placeholder", "func::FuncOp"> {
  let summary = "Insert input or output ops at the front or end of each function";
  let description = [{
    This pass traverses all func::FuncOp in the module, and insert input/output ops 
    at the front or end of each function. The input/output ops are from the tx8be dialect.
  }];
  let constructor = "mlir::torch::createInsertTx8bePlaceholderPass()";

  // Specify any options.
  let options = [];
}

def RedirectPageWInput : Pass<"redirect-pagew-input", "func::FuncOp"> {
  let summary = "Redirect chained PageW inputs back to the graph input";
  let description = [{
    This pass walks ops of a fixed set of types (currently only
    `tx8be.PageW`). For each such op, if its `input` operand is not a graph
    input, it recursively follows the parent op that defines the operand. As
    long as the parent is an op of the same fixed type, it keeps climbing,
    until it reaches a value that is a graph input, and rewrites the op's
    `input` operand to that graph input. If a parent is not one of the fixed
    types before a graph input is reached, the search for that operand is
    abandoned and the operand is left unchanged.

    A graph input is a function block argument, or the result of a
    `tx8be.Input` placeholder op wrapping a block argument.
  }];
  let constructor = "mlir::torch::createRedirectPageWInputPass()";

  // Specify any options.
  let options = [];
}

def ExposePageWOutput : Pass<"expose-pagew-output", "func::FuncOp"> {
  let summary = "Expose PageW outputs as graph outputs";
  let description = [{
    This pass makes the results of a fixed set of op types (currently only
    `tx8be.PageW`) appear as graph outputs. The graph output is expected to
    flow through `func.return %o`, where `%o = tx8be.Output(%t)` and
    `%t = tx8be.Tuple(...)` (the structure produced by the placeholder pass for
    multi-output functions). Any handled-op result not already part of the
    output tuple is appended to it, and the `tx8be.Tuple`, `tx8be.Output` ops
    and the function result type are updated accordingly. The pass keeps the
    invariant that the graph output is fed by a `tx8be.Tuple`.
  }];
  let constructor = "mlir::torch::createExposePageWOutputPass()";

  // Specify any options.
  let options = [];
}

def EliminateReshapeBeforeReduce : Pass<"eliminate-reshape-before-reduce", "func::FuncOp"> {
  let summary = "Eliminate a squeeze/unsqueeze reshape feeding a reduce-class graph output";
  let description = [{
    Handles the `tx8be.Reshape -> <reduce> -> tx8be.Tuple -> tx8be.Output`
    chain, where the reshape only inserts or removes size-1 dimensions (i.e. it
    changes rank but not the order of the non-unit dimensions). `<reduce>` is
    one of the reduce-class ops `tx8be.ArgMax`, `tx8be.Reduce`,
    `tx8be.ReduceOr`, `tx8be.All` and `tx8be.Any`.

    For every tuple operand produced by `<reduce>(tx8be.Reshape(%x))` whose
    reduce op is single-use, the pass rebuilds the reduce op directly on `%x`:
    the reduced dimension(s) are remapped from the reshape output coordinates to
    the reshape input coordinates, and the reduce output shape is recomputed by
    the op's own `ShapeInferenceOpInterface`. Because the reshape's inserted /
    removed unit dimensions are dropped, the graph output shape changes, so the
    `tx8be.Tuple`, `tx8be.Output` and function result types are updated in
    place. The reshape is deleted when it has no other uses; if its result is
    also consumed elsewhere (e.g. exported as its own graph output), the reduce
    just bypasses it.

    Additionally, when a reshape result is itself a graph output (a `tx8be.Tuple`
    operand) and the reshape's input comes from another op (i.e. the reshape is
    not the graph's first operator), that output slot is rewritten to return the
    reshape's input directly and the reshape is dropped; the slot's shape becomes
    the pre-reshape shape. A reshape fed directly by a graph input is left in
    place.

    The pass is a no-op when the shapes are not a clean squeeze/unsqueeze
    (dynamic dims, a real dimension split/merge, or a reduction over a unit
    dimension that has no counterpart in the reshape input).
  }];
  let constructor = "mlir::torch::createEliminateReshapeBeforeReducePass()";

  // Specify any options.
  let options = [];
}

def FuncBackendTypeConversion : Pass<"torch-func-backend-type-conversion", "ModuleOp"> {
  let summary = "Convert functions to operate on builtin tensors";
  let constructor = "mlir::torch::TorchConversion::createFuncBackendTypeConversionPass()";
  let description = [{
    Partial type conversion pass analogous in scope to the upstream
    `func-bufferize` pass. See details there.
  }];
}

def FinalizingBackendTypeConversion
    : InterfacePass<"torch-finalizing-backend-type-conversion", "mlir::FunctionOpInterface"> {
  let summary = "Finalizes a partial conversion to builtin tensors";
  let constructor =
    "mlir::torch::TorchConversion::createFinalizingBackendTypeConversionPass()";
  let description = [{
    Analogous in scope to the upstream `finalizing-bufferize` pass.
    See details there.
  }];
}

#endif // TORCHMLIR_CONVERSION_PASSES
