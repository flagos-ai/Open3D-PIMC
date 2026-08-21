//===----------------------------------------------------------------------===//
// _tx8beCompile — Python 侧的 tx8be 后端进程内编译入口
//===----------------------------------------------------------------------===//

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <string>
#include <vector>

#include "Tx8beInProcCompile.h"
#include "mlir/Bindings/Python/PybindAdaptors.h"
#include "mlir/CAPI/IR.h" // unwrap()

namespace py = pybind11;

PYBIND11_MODULE(_tx8beCompile, m) {
  m.doc() = "tx8be 后端进程内编译入口";

  m.def(
      "compile_in_memory",
      [](MlirModule capi_module, const std::string &options, int fast_codegen,
         const std::vector<std::string> &input_bins, const std::vector<std::string> &output_bins) {
        mlir::ModuleOp moduleOp = unwrap(capi_module);
        return tx_torch_mlir::compileTx8beModuleInProc(moduleOp, options, fast_codegen, input_bins, output_bins);
      },
      py::arg("module"), py::arg("options") = std::string(), py::arg("fast_codegen") = 1,
      py::arg("input_bins") = std::vector<std::string>(), py::arg("output_bins") = std::vector<std::string>(),
      R"pydoc(对已 lowering 到 tx8be dialect 的 MLIR module 执行进程内编译。

Args:
  module: 已经过 torch-to-tx8be-backend-pipeline 的 MLIR module。
    直接在原 context 中编译，不做序列化，权重始终一份。
  options: TX8_COMPILER_CONFIG 格式的配置字符串，例如
    " chip_num=8 codegen_path=./codegen "。
  fast_codegen: 0 = 含 golden compute 的完整流程;
    1 = 跳过 golden compute (默认);
    2 = 仅 golden compute, 不做 codegen。
  input_bins / output_bins: golden compute 用的输入/输出 bin 文件列表。

Returns:
  0 成功, 非 0 失败。编译产物 (codegen JSON / kcore bytecode 等)
  写入 options 或 module config 中指定的路径。
)pydoc");
}
