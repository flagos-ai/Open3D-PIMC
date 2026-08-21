set(LLVM_TARGET_DEFINITIONS Tx8beOps.td)

mlir_tablegen(Tx8beDialect.h.inc -gen-dialect-decls -dialect=tx8be)
mlir_tablegen(Tx8beDialect.cpp.inc -gen-dialect-defs -dialect=tx8be)

mlir_tablegen(Tx8beEunms.h.inc -gen-enum-decls)
mlir_tablegen(Tx8beEunms.cpp.inc -gen-enum-defs)

mlir_tablegen(Tx8beAttrs.h.inc -gen-attrdef-decls -attrdefs-dialect=tx8be)
mlir_tablegen(Tx8beAttrs.cpp.inc -gen-attrdef-defs -attrdefs-dialect=tx8be)

mlir_tablegen(Tx8beOps.h.inc -gen-op-decls)
mlir_tablegen(Tx8beOps.cpp.inc -gen-op-defs)

add_public_tablegen_target(MLIRTx8beOpsIncGen)
add_public_tablegen_target(MLIRTx8beAttrGen)

