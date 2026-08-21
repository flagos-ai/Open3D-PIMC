#pragma once

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OpDefinition.h"
 
typedef enum {
    Normal = 0,
    Dynamic = 1,
} ShapeInferenceMode;

namespace tx8be_mlir {
    struct DynamicShapeParam {
        std::vector<std::vector<int64_t>> inputShapes;
        std::vector<std::vector<int64_t>> outputShapes;

        // 前面进行shape推导时，检查会比较宽松，一些非法处理可能在后面pass执行
        // 后面进行shape推导时，检查会比较严格，因为一些pass已经执行完毕了
        ShapeInferenceMode mode = ShapeInferenceMode::Normal;
    };

} // namesapce tx8be_mlir

// Include the auto-generated declarations.
#include "torch-mlir/Interfaces/ShapeInferenceOpInterface.h.inc"
