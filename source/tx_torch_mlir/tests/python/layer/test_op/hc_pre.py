import os
import shutil
import threading
import torch
import torch_mlir.layer.tx_ops  # 注册 rpu 命名空间自定义算子
from typing import List, Tuple
from dataclasses import dataclass
from utils import BaseTestOp, BaseOpConfig, _resolve_dtype

ENABLE_EXTENSIVE_TEST = os.environ.get("ENABLE_EXTENSIVE_TEST", "") == "true"
# 测试用例输出目录（与 test_frame.py 中 TestFramework.base_dir 保持一致）
DEFAULT_TEST_OPS_DIR = "./build/test_ops"


@dataclass
class HcPreConfig(BaseOpConfig):
    x_shape: List[int]
    hc_fn_shape: List[int]
    hc_scale_shape: List[int]
    hc_base_shape: List[int]

    hc_mult: int = 4
    sinkhorn_iters: int = 20
    norm_eps: float = 1e-6
    epsilon: float = 1e-6

    # data type（hc_fn 权重矩阵的 dtype）
    dtype: str = "float16"
    # x 的 dtype（后端只支持 float16 / float32 等 float 类型）
    x_dtype: str = "float32"
    seed: int = 0

    @property
    def num_inputs(self) -> int:
        return 4

    def get_input_shapes(self) -> List[List[int]]:
        return [
            self.x_shape,
            self.hc_fn_shape,
            self.hc_scale_shape,
            self.hc_base_shape,
            [1],  # rms_eps
        ]


class TestHcPre(BaseTestOp):
    CONFIG_CLS = HcPreConfig

    # 类级别锁，串行化 torch.ops.rpu.hc_pre_op 的并发调用。
    # 该 op 是自定义复合 op，多线程并发 dispatch 时可能产生竞争条件。
    _forward_lock = threading.Lock()

    def get_input_dtypes(self) -> List[torch.dtype]:
        dtype = _resolve_dtype(self.config.dtype) or torch.float16
        x_dtype = _resolve_dtype(self.config.x_dtype) or torch.float32
        return [
            x_dtype,
            dtype,  # hc_fn
            torch.float32,  # hc_scale
            torch.float32,  # hc_base
        ]

    def forward(
        self, *inputs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with self._forward_lock:
            x = inputs[0]
            hc_fn = inputs[1]
            hc_scale = inputs[2]
            hc_base = inputs[3]

            y, post, comb = torch.ops.rpu.hc_pre_op(
                x,
                hc_fn,
                hc_scale,
                hc_base,
                None,  # weight
                self.config.norm_eps,
                self.config.hc_mult,
                self.config.sinkhorn_iters,
                self.config.epsilon,
            )

            return y, post, comb

    def gen_input_data(self) -> List[torch.Tensor]:
        config = self.config
        dtypes = self.get_input_dtypes()

        x = torch.randn(config.x_shape, dtype=dtypes[0])
        hc_fn = torch.randn(config.hc_fn_shape, dtype=dtypes[1])
        hc_scale = torch.randn(config.hc_scale_shape, dtype=dtypes[2])
        hc_base = torch.randn(config.hc_base_shape, dtype=dtypes[3])

        return [x, hc_fn, hc_scale, hc_base]

    @classmethod
    def create_test_cases(cls) -> List[HcPreConfig]:
        if not ENABLE_EXTENSIVE_TEST:
            return [
                HcPreConfig(
                    x_shape=[1, 1, 4, 4096],
                    hc_fn_shape=[24, 16384],
                    hc_scale_shape=[3],
                    hc_base_shape=[24],
                    hc_mult=4,
                    sinkhorn_iters=20,
                    epsilon=1e-6,
                    dtype="bf16",
                    x_dtype="float32",
                ),
            ]

        # 扩展测试模式：x_shape 第 0 维循环 [1, 4, 16]，第 1 维循环 [1, 4096]
        test_cases = []
        for batch in (1, 4, 16):
            for seqlen in (1, 1):  #  2, 3, 16
                test_cases.append(
                    HcPreConfig(
                        x_shape=[batch, seqlen, 4, 4096],
                        hc_fn_shape=[24, 16384],
                        hc_scale_shape=[3],
                        hc_base_shape=[24],
                        hc_mult=4,
                        sinkhorn_iters=20,
                        epsilon=1e-6,
                        dtype="bf16",
                        x_dtype="float32",
                    ),
                )
        return test_cases

    """ @staticmethod
    def cleanup_passed_tests(base_dir: str = None) -> int:
        
        清理已通过的测试用例目录，仅保留失败的测试用例。

        读取每个 hc_pre_* 目录下的 result.txt，删除状态为"通过"的目录，
        保留状态为"失败"的目录。

        Args:
            base_dir: 测试用例输出目录，默认使用 DEFAULT_TEST_OPS_DIR

        Returns:
            保留的失败测试用例目录数量

        if base_dir is None:
            base_dir = DEFAULT_TEST_OPS_DIR

        if not os.path.isdir(base_dir):
            print(f"[cleanup] 目录不存在: {base_dir}")
            return 0

        prefix = "hcpre_"
        kept = 0
        removed = 0

        for name in sorted(os.listdir(base_dir)):
            if not name.startswith(prefix):
                continue
            test_dir = os.path.join(base_dir, name)
            if not os.path.isdir(test_dir):
                continue

            result_file = os.path.join(test_dir, "result.txt")
            if not os.path.isfile(result_file):
                # 没有 result.txt，可能是未完成的测试，保留
                kept += 1
                continue

            passed = False
            with open(result_file, "r") as f:
                for line in f:
                    if line.startswith("状态:"):
                        passed = "通过" in line
                        break

            if passed:
                shutil.rmtree(test_dir)
                removed += 1
            else:
                kept += 1

        print(
            f"[cleanup] hc_pre: 删除 {removed} 个通过目录, 保留 {kept} 个失败目录"
        )
        return kept """
