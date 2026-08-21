from typing import (
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
    TYPE_CHECKING,
    Union,
    Iterable,
)
import operator
import re
import sympy
import math
from types import NoneType
from dataclasses import dataclass
from types import BuiltinMethodType, BuiltinFunctionType

import torch
from torch import nn
from torch.nn.parameter import Parameter
# from torch.fx import (
#     Graph,
#     GraphModule,
#     Node,
# )
import torch.fx as torch_fx
from torch.fx import GraphModule, symbolic_trace
from torch.fx.passes.shape_prop import TensorMetadata
from torch.export.graph_signature import InputSpec as TypingInputSpec
from torch import (
    dtype as TorchDtype,
    FunctionSchema,
)

from torch.fx.node import (
    Argument as NodeArgument,
)

import numpy as np
import os
from torch_mlir import fx


from torch_mlir import ir 
from torch_mlir.dialects import torch as torch_d
from torch_mlir.extras.fx_importer import FxImporter

from torch_mlir.compiler_utils import (
    OutputType,
    run_pipeline_with_repro_report,
    lower_mlir_module,
)
import multiprocessing

def export_in_subprocess(model_trace, queue):
    try:
        module = fx.export_and_import(
            model_trace,
            output_type=OutputType.TX8BE,
            enable_ir_printing=True,
            verbose=True,
        )
        export_bc_file(module, "test_embedding/test_embedding.mlir")
        queue.put("success")
    except Exception as e:
        queue.put(("error", str(e)))


def export_bc_file(module, filename):

    binary_data = module.operation.get_asm(binary=True)

    with open(filename, "wb") as f:
        f.write(binary_data)

def default_embedding(layer: torch.nn.Module,
                      input_ids: torch.Tensor):
    return torch.nn.functional.embedding(input_ids, layer.weight)

class TestEmbedding(nn.Module):

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int):
        super().__init__()
        self.create_weights(self, num_embeddings, embedding_dim, torch.float16)

    def create_weights(self,
                       layer: torch.nn.Module,
                       num_embeddings: int,
                       embedding_dim: int,
                       params_dtype: torch.dtype):

        self.weight = nn.Parameter(torch.randn(num_embeddings, embedding_dim, dtype=params_dtype),
                                   requires_grad=False)
        layer.register_parameter("weight", self.weight)

    def forward(self, input_ids) -> torch.Tensor:

        output = default_embedding(self, input_ids)

        return output

if __name__ == "__main__":

    input_tensor = torch.randint(0, 10, (1, 5), dtype=torch.long)  # 模拟输入的id序列
    embedding = TestEmbedding(10, 32).eval()  # 假设词表大小为10，嵌入维度为32
    output_tensor = embedding.forward(input_tensor)

    print(input_tensor)
    print(output_tensor)

    os.makedirs('test_embedding', exist_ok=True)
    os.makedirs('test_embedding/ref_data', exist_ok=True)

    np.array(input_tensor).tofile("test_embedding/ref_data/in0.bin")
    np.array(output_tensor).tofile("test_embedding/ref_data/out0_ref.bin")

    traced = symbolic_trace(embedding)

    prog = torch.export.export(
        traced,
        (torch.randint(0, 100, (1, 5), dtype=torch.long), ),
        strict=False
    )

    print("=" * 20 + "exported_program" + "=" * 20)
    queue = multiprocessing.Queue()
    p = multiprocessing.Process(
        target=export_in_subprocess,
        args=(prog, queue)
    )

    p.start()
    p.join()
    status = queue.get()
    del p, queue

    if status == "success":
        print("=" * 20 + "exported_success" + "=" * 20)

    # cmodel vaild example
    #run_codegen_layer TestGraphCompute ~/test_embedding/test_embedding.mlir --input_bin=/login_home/tianyang/test_embedding/ref_data/in0.bin --option="--codegen_path=embd_mlir_test--debug_mode=1"
"""
    1. 第一个入参：%0（类型：!torch.vtensor<[10,32],f16>）
        这是 ‌嵌入权重矩阵‌，是 Embedding 层的核心参数。

        ‌形状‌：[10, 32] 表示：
        10 是 num_embeddings（嵌入表大小，即词表/索引空间的大小，对应 nn.Embedding 中的 num_embeddings 参数）；
        32 是 embedding_dim（嵌入维度，即每个索引对应的向量长度，对应 nn.Embedding 中的 embedding_dim 参数）。
        ‌语义‌：每个索引（如 0, 1, 2, ..., 9）对应权重矩阵中的一行向量。当输入索引为 i 时，输出即为权重矩阵的第 i 行。
    2. 第二个入参：%arg0（类型：!torch.vtensor<[1,5],si64>）
        这是 ‌输入索引张量‌，用于指定要查询的嵌入向量。

        ‌形状‌：[1, 5] 表示：
        1 是 batch 维度（单个样本）；
        5 是序列长度（如文本序列的词数、时间步数等）。
        ‌语义‌：每个元素是 0～9 之间的整数（需满足 0≤index<num_embeddings=10），代表要从权重矩阵中“取行”的索引。例如，若输入为 [0, 2, 4, 1, 3]，则输出为权重矩阵的第 0、2、4、1、3 行拼接成的张量。
    3. 第三个入参：%int-1（类型：!torch.int）
        这是 ‌padding_idx 参数‌，用于指定“填充索引”。

        ‌语义‌：当输入索引为 padding_idx 时，输出会被强制置为 ‌全零向量‌（形状与嵌入维度一致，即 [32]）。
        若 padding_idx=-1（如本例），则输入中索引为 -1 的位置会被填充为全零向量；
        若 padding_idx=0，则索引为 0 的位置会被填充为全零向量。
    4. 第四个入参：%false（类型：!torch.bool）
        这是 ‌max_norm 参数的开关‌，用于控制是否对嵌入向量做范数裁剪。

        ‌语义‌：false 表示 ‌不启用范数裁剪‌，即输出向量的范数不受限制。
        若为 true，则需额外指定 max_norm 值，输出向量的范数会被裁剪到不超过该值。
    5. 第五个入参：%false（类型：!torch.bool）
        这是 ‌norm_type 参数的开关‌，用于指定裁剪时的范数类型。

        ‌语义‌：false 表示 ‌不启用范数类型指定‌，即默认使用 L2 范数（与 max_norm 配合时生效）。
        若为 true，则需额外指定 norm_type 值（如 1 表示 L1 范数），裁剪时会按指定范数类型计算。
    输出语义
        %1 是 torch.aten.embedding 的返回值，类型为 !torch.vtensor<[1,5,32],f16>，形状为 [1, 5, 32]。

        ‌维度解释‌：
        1 是 batch 维度（与输入 arg0 的 batch 维度一致）；
        5 是输入索引的序列长度（与 arg0 的序列长度一致）；
        32 是嵌入维度（与权重矩阵的 embedding_dim 一致）。
        ‌语义‌：输出是输入索引对应的嵌入向量拼接而成的张量。例如，若输入索引为 [0, 2, 4, 1, 3]
        则输出为：
        [
        [
            权重矩阵第0行（对应索引0的向量）,
            权重矩阵第2行（对应索引2的向量）,
            权重矩阵第4行（对应索引4的向量）,
            权重矩阵第1行（对应索引1的向量）,
            权重矩阵第3行（对应索引3的向量）
        ]
        ]

"""

