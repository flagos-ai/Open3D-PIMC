import os
import sys
import re
import torch
import numpy as np
import argparse
import time
import subprocess
import shutil
from typing import Optional, Dict, Any, List, Tuple, Callable, Type, Union
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from torch_mlir import fx
from torch_mlir import ir
from torch_mlir.compiler_utils import (
    OutputType,
)
from utils import BaseTestOp, BaseOpConfig
from test_op import OP_REGISTRY, auto_register_ops, _registry_lock

# 脚本所在目录，用于解析兄弟仓库的默认相对路径
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TX8BE_ROOT = os.path.join(
    _SCRIPT_DIR, "../../../../../compiler/mlir_hlo/tx8be-mlir"
)

_print_lock = threading.Lock()


def tprint(*args, **kwargs):
    """线程安全打印，多线程环境下输出不会交错"""
    with _print_lock:
        print(*args, **kwargs)


# torch.export.export 与 fx.export_and_import 在底层依赖线程局部的
# ProxyTorchDispatchMode，并发调用会触发 AssertionError。
# 并行模式下必须用此锁串行化 IR 生成这一步；数据生成与子进程可继续并行。
_export_lock = threading.Lock()


def source_shell_script(script_path):
    # 执行脚本并捕获输出
    result = subprocess.run(
        f"source {script_path} && env",  # 使用source加载环境变量
        shell=True,
        executable="/bin/bash",  # 确保使用bash
        capture_output=True,
        text=True,
    )
    # 解析输出的环境变量
    env_vars = {}
    for line in result.stdout.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            env_vars[key] = value
    return env_vars


def run_with_cosine_check(
    cmd: List[str], threshold: float = 99.99, timeout: int = 1800, **kwargs
) -> int:
    """
    运行命令并检查余弦相似度的包装函数

    Args:
        cmd: 命令列表
        threshold: 余弦相似度阈值
        timeout: 子进程超时时间（秒），默认 1800s（30分钟）
        **kwargs: 传递给subprocess.Popen的其他参数

    Returns:
        调整后的返回码（0表示成功，非0表示失败）
    """
    pattern = re.compile(r"余弦相似度:\s*([\d.]+)%")
    found_similarity = False
    similarity_value = 0.0
    meets_threshold = False
    tprint(f"🔍 启动余弦相似度检查 (阈值: {threshold}%, 超时: {timeout}s)")
    tprint(f"📝 命令: {' '.join(cmd)}")
    tprint("-" * 60)
    # 设置默认参数
    kwargs = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "universal_newlines": True,
        "bufsize": 1,
        **kwargs,
    }

    # 用守护线程读取子进程 stdout，避免主线程在 readline() 上无限阻塞。
    # 当子进程挂起不产生输出时，主线程通过 process.wait(timeout) 检测超时
    # 并终止子进程，不会卡死。
    output_lines: List[str] = []

    def _reader(pipe):
        try:
            for line in iter(pipe.readline, ""):
                output_lines.append(line.rstrip("\n"))
                tprint(line.rstrip("\n"))
        except ValueError:
            pass  # pipe closed

    process = None
    try:
        process = subprocess.Popen(cmd, **kwargs)
        reader = threading.Thread(target=_reader, args=(process.stdout,))
        reader.daemon = True
        reader.start()

        try:
            return_code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            tprint(f"\n⏰ 子进程超时 ({timeout}s)，正在终止...")
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                tprint("💀 子进程未响应 SIGTERM，强制 kill...")
                process.kill()
                process.wait()
            tprint("💀 子进程已被终止")
            return -1

        # 等待 reader 线程读完残留输出（最多 5 秒）
        reader.join(timeout=5)

        # 从收集的输出行中检索余弦相似度
        for line in output_lines:
            match = pattern.search(line)
            if match:
                found_similarity = True
                similarity_value = float(match.group(1))
                meets_threshold = similarity_value >= threshold

                tprint(f"\n{'='*60}")
                tprint(f"📊 余弦相似度: {similarity_value:.6f}%")
                tprint(f"📏 阈值要求: {threshold:.6f}%")
                tprint(f"📋 结果: {'通过 ✅' if meets_threshold else '失败 ❌'}")
                tprint("=" * 60)

        tprint("\n" + "=" * 60)
        tprint(f"📋 测试执行完成")
        # 判断最终结果
        if return_code != 0:
            tprint(f"❌ 测试失败: 程序返回码 {return_code}")
            return return_code
        if not found_similarity:
            tprint(f"❌ 测试失败: 未找到余弦相似度信息")
            return 1
        if not meets_threshold:
            tprint(
                f"❌ 测试失败: 余弦相似度 {similarity_value:.6f}% < {threshold:.6f}%"
            )
            return 2
        tprint(f"✅ 测试通过: 余弦相似度满足要求")
        return 0
    except Exception as e:
        tprint(f"💥 执行异常: {e}")
        return -1
    finally:
        # 确保子进程 stdout 管道被关闭，避免资源泄漏
        if process is not None and process.stdout is not None:
            try:
                process.stdout.close()
            except Exception:
                pass


def run_with_data_compare_check(
    cmd: List[str],
    expected_passes: int,
    timeout: int = 1800,
    **kwargs,
) -> int:
    """
    运行命令并以 "data compare pass!!!" 出现次数为判断标准。
    用于 TX82 芯片：忽略其他错误/失败，只检查 data compare 是否全部通过。

    Args:
        cmd: 命令列表
        expected_passes: 期望的 "data compare pass!!!" 出现次数（等于输出张量数）
        timeout: 子进程超时时间（秒），默认 1800s（30分钟）
        **kwargs: 传递给subprocess.Popen的其他参数

    Returns:
        0 表示成功（data compare pass 次数达标），1 表示失败，-1 表示异常
    """
    pattern = re.compile(r"data compare pass!!!")
    tprint(
        f"🔍 启动 data compare 检查 (期望 {expected_passes} 次 pass, 超时: {timeout}s)"
    )
    tprint(f"📝 命令: {' '.join(cmd)}")
    tprint("-" * 60)
    kwargs = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "universal_newlines": True,
        "bufsize": 1,
        **kwargs,
    }

    output_lines: List[str] = []

    def _reader(pipe):
        try:
            for line in iter(pipe.readline, ""):
                output_lines.append(line.rstrip("\n"))
                tprint(line.rstrip("\n"))
        except ValueError:
            pass

    process = None
    try:
        process = subprocess.Popen(cmd, **kwargs)
        reader = threading.Thread(target=_reader, args=(process.stdout,))
        reader.daemon = True
        reader.start()

        try:
            return_code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            tprint(f"\n⏰ 子进程超时 ({timeout}s)，正在终止...")
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                tprint("💀 子进程未响应 SIGTERM，强制 kill...")
                process.kill()
                process.wait()
            tprint("💀 子进程已被终止")
            return -1

        reader.join(timeout=5)

        # 统计 "data compare pass!!!" 出现次数
        pass_count = sum(1 for line in output_lines if pattern.search(line))

        tprint(f"\n{'='*60}")
        tprint(f"📊 data compare pass 次数: {pass_count}/{expected_passes}")
        tprint(f"📋 结果: {'通过 ✅' if pass_count >= expected_passes else '失败 ❌'}")
        tprint("=" * 60)
        tprint(f"📋 测试执行完成")

        return 0 if pass_count >= expected_passes else 1
    except Exception as e:
        tprint(f"💥 执行异常: {e}")
        return -1
    finally:
        if process is not None and process.stdout is not None:
            try:
                process.stdout.close()
            except Exception:
                pass


def _file_is_all_zero(path: str) -> bool:
    """使用 Linux cmp 命令检查二进制文件是否全部字节为零。

    cmp file /dev/zero 的工作方式：
      - cmp 逐字节比较文件与 /dev/zero（无限零字节流）
      - 遇到第一个非零字节立即退出返回 code 1
      - 读到文件末尾全零则返回 code 0
    全程在 C 级完成，无需将文件数据读到 Python 内存空间。
    """
    result = subprocess.run(
        ["cmp", "-s", path, "/dev/zero"],
    )
    # cmp 退出码: 0=相同(全零), 1=不同(非零), 2=错误
    return result.returncode == 0


def check_zero_mismatch(
    tx8be_root: str, test_case_name: str, test_dir: str, target_chip: str = "tx81"
) -> bool:
    """
    检查 ref 和 cmodel 输出是否存在全零不匹配。

    余弦相似度在零向量情况下会退化为 0/0，无法区分以下两种情形：
      - 两侧全零（正确，余弦相似度应为 100%）
      - 一侧全零另一侧非零（错误，但余弦相似度也显示为 NaN/100%）
    本函数通过直接读取二进制文件来准确检测后一种错误。

    性能优化：使用 Linux `cmp file /dev/zero` 检查全零，C 级早期退出。
    对于非零文件（常见情况）cmp 读到第一个非零字节即返回，无需读完整文件。

    Args:
        tx8be_root: TX8BE 项目根目录
        test_case_name: 测试用例名（格式: {op_name}_{test_id}）
        test_dir: 测试数据所在目录（含 ref_data/ 子目录）

    Returns:
        True 表示检测到全零不匹配
    """
    ref_dir = os.path.join(test_dir, "ref_data")
    _oplib = "tx8be-oplib" if target_chip == "tx81" else "tx82-oplib"
    cmodel_dir = os.path.join(
        tx8be_root,
        f"../../{_oplib}/tests/test_codegen",
        test_case_name,
        "node_0_0/chip0/agent/data/",
    )
    if not os.path.isdir(ref_dir) or not os.path.isdir(cmodel_dir):
        tprint(f"  [check_zero_mismatch] target_chip={target_chip}, oplik={_oplib}")
        tprint(f"    cmodel_dir={cmodel_dir}")
        tprint(f"    cmodel_exists={os.path.isdir(cmodel_dir)}")
        return False

    ref_files = [f for f in os.listdir(ref_dir) if re.match(r"out(\d+)_ref\.bin$", f)]
    if not ref_files:
        return False

    found = False
    for ref_file in sorted(ref_files):
        m = re.match(r"out(\d+)_ref\.bin$", ref_file)
        num = m.group(1)
        cmodel_file = f"out{num}_cmodel.bin"
        ref_path = os.path.join(ref_dir, ref_file)
        cmodel_path = os.path.join(cmodel_dir, cmodel_file)
        if not os.path.isfile(cmodel_path):
            continue

        # 分块检查，只读必需的最小字节数
        ref_all_zero = _file_is_all_zero(ref_path)
        cmodel_all_zero = _file_is_all_zero(cmodel_path)

        if ref_all_zero and not cmodel_all_zero:
            tprint(
                f"❌ 错误: {ref_file} 全零，但 {cmodel_file} 非全零！"
                f"  PyTorch 参考输出全零，cmodel 却输出非零值。"
            )
            found = True
        elif not ref_all_zero and cmodel_all_zero:
            tprint(
                f"❌ 错误: {cmodel_file} 全零，但 {ref_file} 非全零！"
                f"  cmodel 输出全零（可能算子编译失败或未正确执行）。"
            )
            found = True

    return found


class TestFramework:
    def __init__(
        self,
        tx8be_root: str = DEFAULT_TX8BE_ROOT,
        random: int = 0,
        test_timeout: int = 1800,
        target_chip: str = "tx81",
    ):
        self.tx8be_root = os.environ.get("BEMLIR_PROJECT_ROOT") or tx8be_root
        self.rand = random
        self.test_timeout = test_timeout  # 单个测试用例超时时间（秒），默认 30 分钟
        self.target_chip = target_chip
        if not os.environ.get("BEMLIR_PROJECT_ROOT"):
            script_path = os.path.join(self.tx8be_root, "scripts/regression.sh")
            if os.path.isfile(script_path):
                new_env = source_shell_script(script_path)
                os.environ.update(new_env)
            else:
                print(f"⚠️ 未找到 regression.sh: {script_path}")
                print(f"   可通过 --tx8be_root 指定或设置 BEMLIR_PROJECT_ROOT 环境变量")
        self.base_dir = "./build/test_ops"
        os.makedirs(self.base_dir, exist_ok=True)

    @staticmethod
    def bfloat16_to_bytes(tensor):
        import ctypes

        tensor = tensor.contiguous()
        return ctypes.string_at(
            tensor.data_ptr(), tensor.numel() * tensor.element_size()
        )

    def get_op_class(self, op_type: str) -> Type[BaseTestOp]:
        with _registry_lock:
            op_class = OP_REGISTRY.get(op_type)
            if not op_class:
                # 如果没有找到，尝试重新注册所有算子（加锁保证只执行一次）
                auto_register_ops()
                op_class = OP_REGISTRY.get(op_type)
            if not op_class:
                raise ValueError(
                    f"不支持的操作类型: {op_type}，已注册的算子: {list(OP_REGISTRY.keys())}"
                )
            return op_class

    def get_all_op_classes(self) -> Dict[str, Type[BaseTestOp]]:
        with _registry_lock:
            # 确保已注册所有算子
            if not OP_REGISTRY:
                auto_register_ops()
            return OP_REGISTRY.copy()

    def gen_data(self, op_module: BaseTestOp, op_name: str, test_id: str):
        test_dir = os.path.join(self.base_dir, f"{op_name}_{test_id}")
        data_dir = os.path.join(test_dir, "ref_data")
        # 为每个测试用例设置独立的随机种子，避免多线程下 PyTorch
        # 全局 RNG 竞争导致数据不可复现。种子由全局 seed + test_id 哈希生成。
        thread_seed = (self.rand + hash(test_id)) & 0x7FFFFFFF
        torch.manual_seed(thread_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(thread_seed)
        # 使用算子自定义的方法生成输入数据
        input_tensors = op_module.gen_input_data()
        # 计算之前保存输入，避免计算过程中修改了input
        # output_tensor = op_module.forward(*input_tensors)
        # print(input_tensor)
        # print(output_tensor)
        # 创建目录
        os.makedirs(data_dir, exist_ok=True)
        input_shapes = []
        input_dtypes = []
        # 保存输入数据
        for i, input_tensor in enumerate(input_tensors):
            if (
                isinstance(input_tensor, torch.Tensor)
                and input_tensor.dtype == torch.bfloat16
            ):
                with open(f"{test_dir}/ref_data/in{i}.bin", "wb") as f:
                    f.write(self.bfloat16_to_bytes(input_tensor))
                    input_shapes.append(list(input_tensor.shape))
                    input_dtypes.append(input_tensor.dtype)
            else:
                np.array(input_tensor).tofile(
                    test_dir + "/ref_data/in" + str(i) + ".bin"
                )
                input_shapes.append(list(input_tensor.shape))
                input_dtypes.append(input_tensor.dtype)
        output_tensor = op_module.forward(*input_tensors)
        output_list = (
            output_tensor
            if isinstance(output_tensor, (list, tuple))
            else [output_tensor]
        )
        for idx, out_tensor in enumerate(output_list):
            if (
                isinstance(out_tensor, torch.Tensor)
                and out_tensor.dtype is torch.bfloat16
            ):
                with open(f"{test_dir}/ref_data/out{idx}_ref.bin", "wb") as f:
                    f.write(self.bfloat16_to_bytes(out_tensor))
            else:
                np.array(out_tensor).tofile(test_dir + f"/ref_data/out{idx}_ref.bin")
        # 保存配置
        config_path = os.path.join(test_dir, "config.json")
        with open(config_path, "w") as f:
            config_dict = op_module.config.to_dict()
            try:
                tp_val = config_dict["tp"]
                chip_mesh_val = (
                    config_dict["chip_num"][0],
                    config_dict["chip_num"][1],
                )
            except:
                tp_val = 1
                chip_mesh_val = (1, 1)
            # 添加输入形状信息
            config_dict["input_shapes"] = input_shapes
            config_dict["input_dtypes"] = [str(dtype) for dtype in input_dtypes]
            json.dump(config_dict, f, indent=2)
        output_shapes = [
            list(out.shape)
            for out in (
                output_tensor
                if isinstance(output_tensor, (list, tuple))
                else [output_tensor]
            )
        ]
        tprint(f"生成测试数据: {test_dir}")
        tprint(f"  输入形状: {input_shapes}")
        tprint(f"  输出形状: {output_shapes}")
        tprint(f"  输入数据类型: {input_dtypes}")
        tprint(
            f"  输出数据类型: {[out.dtype for out in (output_tensor if isinstance(output_tensor, (list, tuple)) else [output_tensor])]}"
        )
        return (
            test_dir,
            input_shapes,
            output_shapes,
            input_dtypes,
            input_tensors,
            tp_val,
            chip_mesh_val,
        )

    def gen_tx8_ir(
        self,
        op_module: BaseTestOp,
        test_dir: str,
        example_inputs: List[torch.Tensor],
        tp: int = 1,
        chip_mesh: Tuple[int, int] = (1, 1),
    ):
        # print(f"IR生成使用输入: 形状={example_input.shape}, 类型={example_input.dtype}")
        # 导出模型
        try:
            # traced = symbolic_trace(op_module)
            # torch.export.export 与 fx.export_and_import 在多线程下不安全
            # （ProxyTorchDispatchMode 是线程局部），必须串行化。
            with _export_lock:
                prog = torch.export.export(
                    op_module, tuple(example_inputs), strict=False
                )
                # 转换为TX8 IR
                module = fx.export_and_import(
                    prog,
                    output_type=OutputType.TX8BE,
                    # output_type=OutputType.TORCH,
                    enable_ir_printing=False,
                    verbose=False,
                    tensor_parallel=tp,
                    chip_mesh=chip_mesh,
                )
            # 保存IR文件
            ir_name = test_dir.split("/")[-1] + ".mlir"
            ir_path = os.path.join(test_dir, ir_name)

            # print("ir_path ",ir_path)
            # print("ir_name ",ir_name)
            def export_bc_file(module, filename):
                binary_data = module.operation.get_asm(binary=True)
                with open(filename, "wb") as f:
                    f.write(binary_data)

            export_bc_file(module, ir_path)
            tprint(f"生成IR文件: {ir_path}")
            # 获取 lowering 后函数的实际输入个数（ELIMINATE_DEAD_ARGS 可能移除了未使用的参数）
            lowered_input_num = (
                len(module.body.operations[0].body.blocks[0].arguments)
                if module.body.operations
                else len(example_inputs)
            )
            return ir_path, lowered_input_num
        except Exception as e:
            tprint(f"生成IR文件失败: {e}")
            import traceback

            traceback.print_exc()
            return None

    def create_sh(self, file_name, data):
        if len(data) == 0:
            return 10
        with open(file_name, "w") as file:
            file.write(data)
        os.chmod(file_name, 0o777)
        if os.stat(file_name).st_size == 0:
            return 11
        return 0

    def tx8_codegen(self, tx8be_root, path, op_name, test_id, tp=1, chip_mesh=(1, 1)):
        # file_name  = ir_file.split(".")[0]
        file_name = f"{op_name}_{test_id}"
        option = ' --option="--codegen_path=' + file_name
        if self.target_chip == "tx82":
            option += "--target_chip=tx82"
        # option    += "--debug_mode=4\""
        try:
            if tp > 1:
                option += f'--debug_mode=4--chip_num={chip_mesh[0]},{chip_mesh[1]}"'
            else:
                option += '--debug_mode=4--chip_num=1,1"'
        except:
            option += '--debug_mode=4"'
        # option    += "--set_page_block_size=256"
        # 每个测试用例使用独立的子目录，避免多线程并行时
        # cp 和 run_model_test 在同一 inference_{rand} 目录下冲突
        inference_dir = os.path.join(
            tx8be_root,
            f"external/tx8-model-zoo/tx8be-model/torch/inference_{self.rand}",
        )
        test_env_subdir = os.path.join(inference_dir, file_name)
        os.makedirs(test_env_subdir, exist_ok=True)
        sh_data = "#!/bin/bash \n"
        sh_data += "source " + tx8be_root + "/scripts/regression.sh\n\n"
        sh_data += "function test_cmodel()\n"
        sh_data += "{\n"
        sh_data += "  cp -r " + path + "/* " + test_env_subdir + "/\n"
        sh_data += (
            "  run_model_test torch inference_"
            + str(self.rand)
            + " "
            + file_name
            + option
            + "\n"
        )
        sh_data += "}\n\n"
        sh_data += "\n$1\n"
        cmd_file = path + "/" + file_name + ".sh"
        result = self.create_sh(cmd_file, sh_data)

        if self.target_chip == "tx82":
            # TX82: 只以 "data compare pass!!!" 为判断标准，
            # 每个 case 只打印 1 次，忽略其他 error/failed 输出
            return_code = run_with_data_compare_check(
                [cmd_file, "test_cmodel"],
                expected_passes=1,
                timeout=self.test_timeout,
            )
        else:
            return_code = run_with_cosine_check(
                [cmd_file, "test_cmodel"], threshold=99.99, timeout=self.test_timeout
            )
            if check_zero_mismatch(tx8be_root, file_name, path, self.target_chip):
                return_code = -1
        return return_code

    @property
    def _test_env_dir(self) -> str:
        return os.path.join(
            str(self.tx8be_root),
            f"external/tx8-model-zoo/tx8be-model/torch/inference_{self.rand}",
        )

    def prepare_test_env(self):
        target_dir = self._test_env_dir
        if os.path.exists(target_dir):
            shutil.rmtree(target_dir)
        os.makedirs(target_dir, exist_ok=True)
        print(f"Prepared test environment at: {target_dir}")

    def rm_test_dir(self):
        target_dir = self._test_env_dir
        if os.path.exists(target_dir):
            shutil.rmtree(target_dir)
        print(f"Removed test dir: {target_dir}")

    def test_single(
        self,
        op_class: Type[BaseTestOp],
        config: BaseOpConfig,
        test_id: str = "0",
        show: bool = True,
    ) -> bool:
        # 获取算子名称
        op_name = op_class.__name__.lower().replace("test", "")
        if show:
            tprint(f"\n{'='*60}")
            tprint(f"测试 {op_class.__name__} (ID: {test_id})")
            tprint(f"{'='*60}")
        try:
            # 创建算子实例
            op_module = op_class(config, show=show)
            op = op_module.eval()
            # 生成测试数据（同时获取 tp/chip_mesh，移除实例副作用）
            (
                test_dir,
                input_shapes,
                output_shape,
                input_dtypes,
                input_tensors,
                tp,
                chip_mesh,
            ) = self.gen_data(op, op_name, test_id)
            # 生成IR（复用 gen_data 已生成的输入，避免重复随机生成）
            ir_path, lowered_input_num = self.gen_tx8_ir(
                op_module, test_dir, input_tensors, tp, chip_mesh
            )
            if ir_path is None:
                tprint("IR生成失败，跳过此测试用例")
                return False
            # ELIMINATE_DEAD_ARGS 可能移除了未使用的函数参数，导致 lowered
            # 后的 input 数量少于 gen_input_data 生成的文件数。后端
            # run_model_test 根据函数签名解析输入文件数量，不匹配时会断言
            # 失败，因此在这里移除多余的 in*.bin 文件。
            ref_data_dir = os.path.join(test_dir, "ref_data")
            orig_input_num = len(input_tensors)
            if lowered_input_num < orig_input_num:
                for i in range(lowered_input_num, orig_input_num):
                    fpath = os.path.join(ref_data_dir, f"in{i}.bin")
                    if os.path.exists(fpath):
                        os.remove(fpath)
                tprint(
                    f"ELIMINATE_DEAD_ARGS 移除了 {orig_input_num - lowered_input_num} "
                    f"个未使用参数，已清理多余的输入文件"
                )
            # 创建测试脚本并运行
            tx8be_root = os.environ.get("BEMLIR_PROJECT_ROOT")
            if tx8be_root is None:
                tprint("source bemlir/scripts/regression.sh first")
                return False
            ret_code = self.tx8_codegen(
                tx8be_root, test_dir, op_name, test_id, tp, chip_mesh
            )
            # 记录结果
            result_file = os.path.join(test_dir, "result.txt")
            with open(result_file, "w") as f:
                f.write(f"测试ID: {test_id}\n")
                f.write(f"算子: {op_class.__name__}\n")
                f.write(f"输入数量: {len(input_shapes)}\n")
                for i, shape in enumerate(input_shapes):
                    f.write(f"输入{i}形状: {shape}\n")
                for i, shape in enumerate(output_shape):
                    f.write(f"输出{i}形状: {shape}\n")
                f.write(f"返回码: {ret_code}\n")
                f.write(f"状态: {'通过' if ret_code == 0 else '失败'}\n")
            return ret_code == 0
        except Exception as e:
            tprint(f"测试 {test_id} 出错: {e}")
            import traceback

            traceback.print_exc()
            return False

    def _run_test_suite_parallel(
        self,
        op_type: str,
        configs: List[BaseOpConfig],
        max_workers: int = 4,
        verbose: bool = True,
    ) -> Dict[str, bool]:
        """使用线程池并行执行测试用例"""
        op_class = self.get_op_class(op_type)
        results = {}
        results_lock = threading.Lock()

        if verbose:
            print(f"\n开始并行测试算子: {op_type}")
            print(f"测试用例数: {len(configs)}, 并行线程数: {max_workers}")

        def run_one(args):
            i, config = args
            test_id = f"{i:03d}"
            try:
                passed = self.test_single(op_class, config, test_id, show=False)
                return test_id, passed
            except Exception as e:
                tprint(f"测试 {test_id} 异常: {e}")
                return test_id, False

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(run_one, (i, config)): i
                for i, config in enumerate(configs)
            }
            for future in as_completed(futures):
                i = futures[future]
                test_id = f"{i:03d}"
                try:
                    # run_one 返回 (test_id, passed) 元组，需解包取 passed
                    _, passed = future.result(timeout=self.test_timeout)
                except TimeoutError:
                    tprint(f"  {test_id}: ⏰ 超时（>{self.test_timeout}s），已跳过")
                    with results_lock:
                        results[test_id] = False
                    continue
                except Exception as e:
                    tprint(f"  {test_id}: 💥 异常: {e}")
                    with results_lock:
                        results[test_id] = False
                    continue
                with results_lock:
                    results[test_id] = passed
                status = "✅ 通过" if passed else "❌ 失败"
                tprint(f"  {test_id}: {status}")

        if verbose:
            self._print_summary(results, op_type)
        return results

    def run_test_suite(
        self,
        op_type: str,
        configs: List[BaseOpConfig] = None,
        num_tests: int = None,
        verbose: bool = True,
        max_workers: int = 1,
    ) -> Dict[str, bool]:
        op_class = self.get_op_class(op_type)

        if configs is None:
            configs = op_class.create_test_cases()

        if num_tests and num_tests < len(configs):
            configs = configs[:num_tests]

        # max_workers > 1 时使用并行执行
        if max_workers > 1:
            return self._run_test_suite_parallel(op_type, configs, max_workers, verbose)

        results = {}

        if verbose:
            print(f"\n开始测试算子: {op_type}")
            print(f"测试用例数: {len(configs)}")

        for i, config in enumerate(configs):
            test_id = f"{i:03d}"
            if verbose:
                print(f"\n测试用例 {test_id}:")
                print(f"  配置: {config}")
                print(f"  输入数量: {config.num_inputs}")

            passed = self.test_single(op_class, config, test_id)
            results[test_id] = passed

            if not passed and verbose:
                print(f"测试 {test_id} 失败!")

        if verbose:
            self._print_summary(results, op_type)

        return results

    def _run_all_test_suites_parallel(
        self, num_tests: int = None, max_workers: int = 1
    ) -> Dict[str, Dict[str, bool]]:
        """跨算子扁平化并行：所有算子的所有 test case 提交到同一个线程池"""
        all_op_classes = self.get_all_op_classes()
        all_results: Dict[str, Dict[str, bool]] = {}
        results_lock = threading.Lock()
        error_ops: Dict[str, str] = {}

        print(f"\n{'='*80}")
        print(
            f"开始跨算子并行测试 (共 {len(all_op_classes)} 个算子, {max_workers} 线程)"
        )
        print(f"{'='*80}")

        # 扁平化所有算子的 test case → (op_type, op_class, config, test_id)
        tasks = []
        for op_type, op_class in all_op_classes.items():
            try:
                configs = op_class.create_test_cases()
                if num_tests and num_tests < len(configs):
                    configs = configs[:num_tests]
                for i, config in enumerate(configs):
                    test_id = f"{i:03d}"
                    tasks.append((op_type, op_class, config, test_id))
            except Exception as e:
                error_ops[op_type] = str(e)
                print(f"  算子 {op_type} 创建测试用例失败: {e}")

        print(f"共 {len(tasks)} 个测试用例, 调度至 {max_workers} 线程\n")

        def run_one(args):
            op_type, op_class, config, test_id = args
            try:
                passed = self.test_single(op_class, config, test_id, show=False)
                return op_type, test_id, passed, None
            except Exception as e:
                return op_type, test_id, False, str(e)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(run_one, t): t for t in tasks}
            for future in as_completed(futures):
                op_type, _, _, test_id = futures[future]
                try:
                    op_type_r, test_id_r, passed, err = future.result(
                        timeout=self.test_timeout
                    )
                except TimeoutError:
                    tprint(
                        f"  [{op_type:<20s}] {test_id}: ⏰ 超时（>{self.test_timeout}s），已跳过"
                    )
                    with results_lock:
                        if op_type not in all_results:
                            all_results[op_type] = {}
                        all_results[op_type][test_id] = False
                    continue
                except Exception as e:
                    tprint(f"  [{op_type:<20s}] {test_id}: 💥 异常: {e}")
                    with results_lock:
                        if op_type not in all_results:
                            all_results[op_type] = {}
                        all_results[op_type][test_id] = False
                    continue
                with results_lock:
                    if op_type_r not in all_results:
                        all_results[op_type_r] = {}
                    all_results[op_type_r][test_id_r] = passed
                status = "✅" if passed else "❌"
                detail = f" {err}" if err else ""
                tprint(f"  [{op_type_r:<20s}] {test_id_r}: {status}{detail}")

        # 合并算子级别的错误
        for op_type, err_msg in error_ops.items():
            all_results[op_type] = {"error": err_msg}

        # 打印各算子汇总
        for op_type in all_op_classes:
            if op_type in all_results and "error" not in all_results.get(op_type, {}):
                self._print_summary(all_results[op_type], op_type)
        for op_type, err_msg in error_ops.items():
            print(f"  {op_type:<20s} 出错: {err_msg}")

        # 打印总体汇总
        self._print_all_summary(all_results)
        return all_results

    def run_all_test_suites(
        self, num_tests: int = None, max_workers: int = 1
    ) -> Dict[str, Dict[str, bool]]:
        all_op_classes = self.get_all_op_classes()

        print(f"\n{'='*80}")
        print(f"开始测试所有算子 (共 {len(all_op_classes)} 个)")
        print(f"{'='*80}")

        # max_workers > 1 时使用跨算子扁平化并行
        if max_workers > 1:
            return self._run_all_test_suites_parallel(
                num_tests=num_tests,
                max_workers=max_workers,
            )

        all_results = {}
        for op_type, op_class in all_op_classes.items():
            print(f"\n{'#'*80}")
            print(f"测试算子: {op_type} ({op_class.__name__})")
            print(f"{'#'*80}")

            try:
                results = self.run_test_suite(
                    op_type,
                    num_tests=num_tests,
                    verbose=False,
                    max_workers=max_workers,
                )
                all_results[op_type] = results
                self._print_summary(results, op_type)
            except Exception as e:
                print(f"测试算子 {op_type} 时出错: {e}")
                all_results[op_type] = {"error": str(e)}

        self._print_all_summary(all_results)
        return all_results

    def _print_summary(self, results: Dict[str, bool], op_name: str):
        total = len(results)
        passed = sum(results.values())
        failed = total - passed

        print(f"\n{'='*60}")
        print(f"测试汇总: {op_name}")
        print(f"{'='*60}")
        print(f"总测试数: {total}")
        print(f"通过: {passed}")
        print(f"失败: {failed}")

        if total > 0:
            pass_rate = passed / total * 100
            print(f"通过率: {pass_rate:.1f}%")

        if failed > 0:
            failed_tests = [k for k, v in results.items() if not v]
            print(f"失败的测试ID: {failed_tests}")

        print(f"{'='*60}")

    def _print_all_summary(self, all_results: Dict[str, Dict[str, bool]]):
        print(f"\n{'='*80}")
        print(f"所有算子测试总体汇总")
        print(f"{'='*80}")

        total_tests = 0
        total_passed = 0
        ops_passed = 0
        ops_failed = 0
        ops_with_error = 0

        for op_type, results in all_results.items():
            if "error" in results:
                # 算子测试过程中出错
                ops_with_error += 1
                print(f"{op_type:20s} 出错: {results['error']}")
                continue

            total_tests += len(results)
            passed = sum(results.values())
            total_passed += passed
            failed = len(results) - passed

            if failed == 0:
                ops_passed += 1
            else:
                ops_failed += 1

            pass_rate = passed / len(results) * 100 if len(results) > 0 else 0
            print(
                f"{op_type:20s} 测试数: {len(results):3d}  通过: {passed:3d}  失败: {failed:3d}  通过率: {pass_rate:6.1f}%"
            )

        # 总体统计
        total_ops = ops_passed + ops_failed + ops_with_error

        print(f"\n{'='*80}")
        print(f"总体统计:")
        print(f"{'='*80}")
        print(f"算子总数: {total_ops}")
        print(f"算子通过: {ops_passed}")
        print(f"算子失败: {ops_failed}")
        print(f"算子出错: {ops_with_error}")

        if total_ops > 0:
            ops_pass_rate = ops_passed / total_ops * 100
            print(f"算子通过率: {ops_pass_rate:.1f}%")

        print(f"\n测试用例总数: {total_tests}")
        print(f"测试用例通过: {total_passed}")
        print(f"测试用例失败: {total_tests - total_passed}")

        if total_tests > 0:
            test_pass_rate = total_passed / total_tests * 100
            print(f"测试用例通过率: {test_pass_rate:.1f}%")

        print(f"{'='*80}")

        # 失败的算子列表
        failed_ops = []
        for op_type, results in all_results.items():
            if "error" not in results and sum(results.values()) < len(results):
                failed_ops.append(op_type)

        if failed_ops:
            print(f"\n失败的算子: {failed_ops}")

        # 出错的算子列表
        error_ops = []
        for op_type, results in all_results.items():
            if "error" in results:
                error_ops.append(f"{op_type}: {results['error']}")

        if error_ops:
            print(f"\n出错的算子:")
            for error_op in error_ops:
                print(f"  {error_op}")

        print(f"{'='*80}")


def main():
    parser = argparse.ArgumentParser(description="通用算子测试框架")
    parser.add_argument(
        "--op", type=str, default="linear", help="要测试的算子类型,（all表示所有算子）"
    )
    parser.add_argument("--list_ops", action="store_true", help="列出所有支持的算子")
    parser.add_argument(
        "--seed", type=int, default=0, help="随机种子 (0表示使用时间戳)"
    )
    parser.add_argument(
        "--num_tests", type=int, default=None, help="每个算子运行的测试数量"
    )
    parser.add_argument(
        "--single_test", type=int, default=None, help="运行单个测试用例 (指定索引)"
    )
    parser.add_argument(
        "--tx8be_root", type=str, default=DEFAULT_TX8BE_ROOT, help="TX8BE项目根目录"
    )
    parser.add_argument("--output_dir", type=str, default=None, help="自定义输出目录")
    parser.add_argument(
        "--skip_ops", type=str, default="", help="要跳过的算子列表，用逗号分隔"
    )
    parser.add_argument(
        "--target_chip",
        type=str,
        default="tx81",
        choices=["tx81", "tx82"],
        help="目标芯片类型 (tx81 或 tx82, 默认 tx81)",
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=4,
        help="并行测试线程数 (默认4，1表示串行，大于1时启用多线程并行执行测试用例)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=1800,
        help="单个测试用例超时时间（秒），默认 1800s（30分钟），用于防止子进程卡死",
    )
    args = parser.parse_args()
    # # # 设置随机种子
    if args.seed <= 0:
        args.seed = int(100 * time.time())
    # print(f"\n随机种子: {args.seed}")
    # 确保算子已注册
    auto_register_ops()
    print(f"已注册的算子: {list(OP_REGISTRY.keys())}")
    # 列出支持的算子
    if args.list_ops:
        print("\n支持的算子:")
        for op_name, op_class in OP_REGISTRY.items():
            test_cases = op_class.create_test_cases()
            num_inputs = test_cases[0].num_inputs if test_cases else "N/A"
            print(
                f"  {op_name:20s}: {op_class.__name__:30s} 输入数量: {str(num_inputs):2s}  测试用例数: {len(test_cases):3d}"
            )
        return 0
    # 创建测试框架
    if args.output_dir:
        framework = TestFramework(
            args.tx8be_root,
            args.seed,
            target_chip=args.target_chip,
            test_timeout=args.timeout,
        )
        framework.base_dir = args.output_dir
        os.makedirs(framework.base_dir, exist_ok=True)
        print(f"使用自定义输出目录: {framework.base_dir}")
    else:
        framework = TestFramework(
            args.tx8be_root,
            args.seed,
            target_chip=args.target_chip,
            test_timeout=args.timeout,
        )
    framework.prepare_test_env()

    skip_ops = args.skip_ops.split(",") if args.skip_ops else []
    skip_ops = [op.strip() for op in skip_ops if op.strip()]

    # 测试所有算子
    if args.op.lower() == "all":
        # 如果需要跳过某些算子，从注册表中移除
        all_op_classes = framework.get_all_op_classes()
        if skip_ops:
            with _registry_lock:
                for op in skip_ops:
                    if op in OP_REGISTRY:
                        print(f"跳过算子: {op}")
                        del OP_REGISTRY[op]

        # 运行所有算子的测试套件
        all_results = framework.run_all_test_suites(
            num_tests=args.num_tests,
            max_workers=args.parallel,
        )

        # 检查是否有失败或出错
        has_failure = False
        has_error = False

        for op_type, results in all_results.items():
            if "error" in results:
                has_error = True
            elif any(not passed for passed in results.values()):
                has_failure = True

        if has_error:
            print("部分算子测试出错!")
            return 2
        elif has_failure:
            print("部分测试失败!")
            return 1
        else:
            print("所有测试通过!")
            framework.rm_test_dir()
            return 0

    # 检查算子是否存在
    if args.op not in OP_REGISTRY:
        print(f"错误: 算子 '{args.op}' 未注册")
        print("可用的算子:", list(OP_REGISTRY.keys()))
        return 1

    # 检查是否在跳过列表中
    if args.op in skip_ops:
        print(f"跳过算子: {args.op}")
        return 0

    # 获取算子类
    op_class = framework.get_op_class(args.op)
    # 获取测试用例
    configs = op_class.create_test_cases()
    # 运行测试
    if args.single_test is not None:
        # 运行单个测试
        if args.single_test >= len(configs):
            print(f"错误: 测试索引 {args.single_test} 超出范围 (0-{len(configs)-1})")
            return 1
        config = configs[args.single_test]
        test_id = f"s{args.single_test:03d}"
        passed = framework.test_single(op_class, config, test_id)
        if passed:
            print("测试通过!")
            return 0
        else:
            print("测试失败!")
            return 1
    else:
        # 运行测试套件
        if args.num_tests and args.num_tests < len(configs):
            configs = configs[: args.num_tests]

        results = framework.run_test_suite(
            args.op,
            configs,
            max_workers=args.parallel,
        )

        # 检查是否有失败
        if all(results.values()):
            print("所有测试通过!")
            framework.rm_test_dir()
            return 0
        else:
            print("部分测试失败!")
            return 1


if __name__ == "__main__":
    sys.exit(main())
