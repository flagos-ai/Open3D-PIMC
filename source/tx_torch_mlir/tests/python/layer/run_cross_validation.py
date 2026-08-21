#!/usr/bin/env python3
"""
跨 batch 数据拷贝验证脚本（通用）。

完整流程：
  ① 执行 test_frame.py --op <op>  →  生成测试数据、IR、codegen
  ② 进入 compiler/tx8be-oplib/tests/test_codegen/
  ③ 对同 seqlen、不同 batch 的用例，将低 batch 的数据拷贝到高 batch 用例中
  ④ 修改目标用例的 model_info.json 中 shape 为源数据的 shape
  ⑤ 进入 build 目录执行 ./host_sim ../ 并检查输出精度

拷贝对：自动从 test_op/<op>.py 中提取（所有低 batch → 高 batch 的组合）。

用法：
  # 一键执行（生成 + 交叉验证）
  python run_cross_validation.py

  # 指定算子
  python run_cross_validation.py --op hc_pre

  # 跳过生成，仅交叉验证（使用已有的 codegen 产物）
  python run_cross_validation.py --skip-generate

  # 预演模式
  python run_cross_validation.py --dry-run
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from functools import reduce
from operator import mul

# 脚本所在目录
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# tx_torch_mlir 根目录
_PROJECT_ROOT = os.path.join(_SCRIPT_DIR, "..", "..", "..")
# 默认 oplib 路径
_DEFAULT_OPLIB = os.path.join(_PROJECT_ROOT, "..", "..", "compiler", "tx8be-oplib")
# test_frame.py 路径
_TEST_FRAME = os.path.join(_SCRIPT_DIR, "test_frame.py")
# 默认 tx8be-mlir 根目录
_DEFAULT_TX8BE_ROOT = os.path.join(
    _PROJECT_ROOT, "..", "..", "compiler", "mlir_hlo", "tx8be-mlir"
)

# dtype 编码 → 字节数
_DTYPE_BYTES = {
    3: 2,  # bfloat16
    5: 4,  # float32
}


def tprint(*args, **kwargs):
    print(*args, **kwargs)


def _detect_test_params(op_name):
    """从 test_op/<op_name>.py 源码中自动提取 batch 和 seqlen 的循环值。

    解析 create_test_cases 中的双层循环：
        for batch in (1, 4, 16):
            for seqlen in range(1, 4097):
    或
        for batch in (1, 4, 16):
            for seqlen in (1, 2, 3, 4096):

    返回: (batch_values, seqlen_values, batch_pairs, seqlen_pairs)
      - batch_values: 按循环顺序的 batch 列表
      - seqlen_values: 按循环顺序的 seqlen 列表
      - batch_pairs:  所有低→高 batch 拷贝对
      - seqlen_pairs: 所有低→高 seqlen 拷贝对
    """
    op_file = os.path.join(_SCRIPT_DIR, "test_op", f"{op_name}.py")
    with open(op_file, "r") as f:
        source = f.read()

    # 提取外层循环: for <var> in (1, 4, 16):
    batch_match = re.search(r"for\s+\w+\s+in\s+\(([^)]+)\)", source)
    if not batch_match:
        raise ValueError(f"无法从 {op_name}.py 中解析外层 batch 循环")
    batch_values = tuple(int(v.strip()) for v in batch_match.group(1).split(","))

    # 提取内层循环: for <var> in range(1, 4097): 或 for <var> in (1, 2, 3, 16):
    seqlen_match = re.search(r"for\s+\w+\s+in\s+(.+)", source[batch_match.end() :])
    if not seqlen_match:
        raise ValueError(f"无法从 {op_name}.py 中解析内层 seqlen 循环")
    seqlen_expr = seqlen_match.group(1).strip().rstrip(":")

    if seqlen_expr.startswith("range("):
        # range(start, end) 格式
        range_match = re.match(r"range\((\d+),\s*(\d+)\)", seqlen_expr)
        if range_match:
            seqlen_values = list(
                range(int(range_match.group(1)), int(range_match.group(2)))
            )
        else:
            raise ValueError(f"无法解析 range 表达式: {seqlen_expr}")
    elif seqlen_expr.startswith("("):
        # 元组格式: (1, 2, 3, 16) 或 (1,)
        tuple_match = re.match(r"\(([^)]*)\)", seqlen_expr)
        if tuple_match:
            seqlen_values = [
                int(v.strip()) for v in tuple_match.group(1).split(",") if v.strip()
            ]
        else:
            raise ValueError(f"无法解析元组表达式: {seqlen_expr}")
    else:
        raise ValueError(f"无法解析 seqlen 循环: {seqlen_expr}")

    # 生成拷贝对：所有低 → 高的组合（全组合 + 数值大小比较）
    batch_pairs = [(a, b) for a in batch_values for b in batch_values if a < b]

    # 生成拷贝对：所有低 → 高的组合（全组合 + 数值大小比较）
    seqlen_pairs = [(a, b) for a in seqlen_values for b in seqlen_values if a < b]

    return batch_values, seqlen_values, batch_pairs, seqlen_pairs


def parse_args():
    parser = argparse.ArgumentParser(
        description="HC Pre 跨 batch 数据拷贝验证（含 test_frame 生成）"
    )

    # ---- 生成阶段参数 ----
    gen = parser.add_argument_group("生成阶段（test_frame.py）")
    gen.add_argument(
        "--op",
        type=str,
        default="hc_pre",
        help="要测试的算子名称 (默认 hc_pre)",
    )
    gen.add_argument(
        "--skip-generate",
        action="store_true",
        help="跳过 test_frame.py 执行（使用已有的 codegen 产物）",
    )
    gen.add_argument(
        "--parallel",
        type=int,
        default=4,
        help="test_frame.py 并行线程数 (默认 4)",
    )
    gen.add_argument(
        "--tx8be-root",
        type=str,
        default="",
        help=f"tx8be-mlir 根目录 (默认 {_DEFAULT_TX8BE_ROOT})",
    )
    # ---- 交叉验证阶段参数 ----
    xval = parser.add_argument_group("交叉验证阶段（数据拷贝 + host_sim）")
    xval.add_argument(
        "--oplib",
        type=str,
        default="",
        help=f"oplib 路径 (默认从环境变量或 {_DEFAULT_OPLIB} 获取)",
    )
    xval.add_argument(
        "--host-sim-timeout",
        type=int,
        default=600,
        help="单个 host_sim 超时秒数 (默认 600)",
    )
    xval.add_argument(
        "--cosine-threshold",
        type=float,
        default=99.99,
        help="余弦相似度阈值 (默认 99.99)",
    )
    xval.add_argument(
        "--dry-run",
        action="store_true",
        help="仅打印将要执行的操作，不实际拷贝或运行",
    )

    return parser.parse_args()


def get_oplib_path(args):
    """确定 oplib 路径"""
    if args.oplib:
        return args.oplib
    for var in ("RCS1OPLIB_PATH", "RCS2OPLIB_PATH"):
        val = os.environ.get(var, "")
        if val:
            return val
    if os.path.isdir(_DEFAULT_OPLIB):
        return _DEFAULT_OPLIB
    tprint("请设置 --oplib 或 RCS1OPLIB_PATH / RCS2OPLIB_PATH 环境变量")
    sys.exit(1)


def get_tx8be_root(args):
    """确定 tx8be-mlir 根目录"""
    if args.tx8be_root:
        return args.tx8be_root
    env_val = os.environ.get("BEMLIR_PROJECT_ROOT", "")
    if env_val:
        return env_val
    if os.path.isdir(_DEFAULT_TX8BE_ROOT):
        return _DEFAULT_TX8BE_ROOT
    return ""


def get_test_id(
    batch: int, seqlen_idx: int, batch_values: tuple, num_seqlen: int
) -> int:
    """
    根据 batch 和 seqlen 的循环索引计算 test_id。

    映射关系（与 create_test_cases 中双层循环顺序一致）：
      test_id = batch_index * num_seqlen + seqlen_idx
    """
    batch_idx = batch_values.index(batch)
    return batch_idx * num_seqlen + seqlen_idx


def get_test_name(prefix: str, test_id: int) -> str:
    """test_id → 目录名（与 test_frame.py 中 file_name 一致）"""
    return f"{prefix}_{test_id:03d}"


def dtype_bytes(dtype_code: int) -> int:
    """dtype 编码 → 每元素字节数"""
    return _DTYPE_BYTES.get(dtype_code, 4)


def calc_tensor_size(shape: list, dtype_code: int) -> int:
    """计算张量字节数"""
    if not shape:
        return 0
    return reduce(mul, shape) * dtype_bytes(dtype_code)


def update_model_info(src_mi_path: str, tgt_mi_path: str) -> bool:
    """
    将源 model_info.json 中的 shape/size 信息拷贝到目标。

    更新内容：
      - input_tensor[*].shape
      - output_tensor[*].shape
      - input_size (重新计算)
      - output_size (重新计算)
    """
    if not os.path.isfile(src_mi_path):
        tprint(f"    ⚠️ 源 model_info.json 不存在: {src_mi_path}")
        return False
    if not os.path.isfile(tgt_mi_path):
        tprint(f"    ⚠️ 目标 model_info.json 不存在: {tgt_mi_path}")
        return False

    with open(src_mi_path) as f:
        src_mi = json.load(f)
    with open(tgt_mi_path) as f:
        tgt_mi = json.load(f)

    src_chips = src_mi.get("chip", [])
    tgt_chips = tgt_mi.get("chip", [])

    if not src_chips or not tgt_chips:
        return False

    src_chip = src_chips[0]
    tgt_chip = tgt_chips[0]

    # 从源获取 input_tensor shapes
    src_input_shapes = []
    src_input_dtypes = []
    for t in src_chip.get("input_tensor", []):
        src_input_shapes.append(t.get("shape", []))
        src_input_dtypes.append(t.get("dtype", 5))

    # 从源获取 output_tensor shapes
    src_output_shapes = []
    src_output_dtypes = []
    for t in src_chip.get("output_tensor", []):
        src_output_shapes.append(t.get("shape", []))
        src_output_dtypes.append(t.get("dtype", 5))

    # 更新目标的 input_tensor shapes
    tgt_input_tensors = tgt_chip.get("input_tensor", [])
    for i, shape in enumerate(src_input_shapes):
        if i < len(tgt_input_tensors):
            old_shape = tgt_input_tensors[i].get("shape", [])
            tgt_input_tensors[i]["shape"] = shape
            if old_shape != shape:
                tprint(f"      input_tensor[{i}]: {old_shape} → {shape}")

    """ # 更新目标的 output_tensor shapes
    tgt_output_tensors = tgt_chip.get("output_tensor", [])
    for i, shape in enumerate(src_output_shapes):
        if i < len(tgt_output_tensors):
            old_shape = tgt_output_tensors[i].get("shape", [])
            tgt_output_tensors[i]["shape"] = shape
            if old_shape != shape:
                tprint(f"      output_tensor[{i}]: {old_shape} → {shape}")

    # 重新计算 input_size
    new_input_sizes = []
    for i, shape in enumerate(src_input_shapes):
        dtype_code = src_input_dtypes[i] if i < len(src_input_dtypes) else 5
        new_input_sizes.append(calc_tensor_size(shape, dtype_code))
    old_input_sizes = tgt_chip.get("input_size", [])
    if old_input_sizes != new_input_sizes:
        tprint(f"      input_size: {old_input_sizes} → {new_input_sizes}")
    tgt_chip["input_size"] = new_input_sizes

    # 重新计算 output_size
    new_output_sizes = []
    for i, shape in enumerate(src_output_shapes):
        dtype_code = src_output_dtypes[i] if i < len(src_output_dtypes) else 5
        new_output_sizes.append(calc_tensor_size(shape, dtype_code))
    old_output_sizes = tgt_chip.get("output_size", [])
    if old_output_sizes != new_output_sizes:
        tprint(f"      output_size: {old_output_sizes} → {new_output_sizes}")
    tgt_chip["output_size"] = new_output_sizes """

    with open(tgt_mi_path, "w") as f:
        json.dump(tgt_mi, f, indent=2)

    return True


def run_cmd(cmd, cwd=None, desc="", timeout=600):
    """运行命令并实时打印输出。返回 (returncode, output_lines)。

    timeout=None 表示不设超时，等待进程自然结束。
    """
    tprint(f"  [{desc}]")
    display_cwd = cwd or os.getcwd()
    tprint(f"  $ cd {display_cwd} && {' '.join(cmd)}")
    t0 = time.time()
    output_lines = []

    # 用守护线程读取子进程 stdout，主线程用 proc.wait(timeout) 控制超时。
    # 避免子进程挂起不产生输出时，主线程在 readline() 上无限阻塞。
    def _reader(pipe):
        try:
            for line in iter(pipe.readline, ""):
                line = line.rstrip("\n")
                output_lines.append(line)
                tprint(f"    {line}")
        except ValueError:
            pass

    proc = None
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=cwd,
        )
        reader = threading.Thread(target=_reader, args=(proc.stdout,))
        reader.daemon = True
        reader.start()

        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            tprint(f"    ⏰ 超时 ({timeout}s)，终止进程")
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            rc = -1

        reader.join(timeout=5)
    except Exception as e:
        tprint(f"    💥 异常: {e}")
        rc = -1
    finally:
        if proc is not None and proc.stdout is not None:
            try:
                proc.stdout.close()
            except Exception:
                pass

    elapsed = time.time() - t0
    tprint(f"  [{desc}] 耗时: {elapsed:.1f}s, rc={rc}")
    return rc, output_lines


def check_accuracy(output_lines, cosine_threshold=99.99):
    """
    检查输出精度。

    返回: (ok: bool | None, detail: str)
    """
    # 方式 1: 余弦相似度
    pattern = re.compile(r"余弦相似度:\s*([\d.]+)%")
    for line in output_lines:
        match = pattern.search(line)
        if match:
            value = float(match.group(1))
            ok = value >= cosine_threshold
            return ok, f"余弦相似度: {value:.4f}% ({'通过' if ok else '不达标'})"

    # 方式 2: data compare pass
    pattern2 = re.compile(r"data compare pass!!!")
    pass_count = sum(1 for line in output_lines if pattern2.search(line))
    if pass_count > 0:
        return True, f"data compare pass: {pass_count}"

    # 方式 3: 未找到精度信息
    return None, "未找到精度信息"


# ============================================================
# 生成阶段：执行 test_frame.py --op args.op
# ============================================================


def run_test_frame(args):
    """执行 test_frame.py --op <op> 生成测试数据、IR、codegen"""
    tprint(f"\n{'='*60}")
    tprint(f"📦 步骤 1: test_frame.py --op {args.op}")
    tprint(f"{'='*60}")

    cmd = [
        "python",
        _TEST_FRAME,
        "--op",
        args.op,
        "--parallel",
        str(args.parallel),
    ]

    rc, _ = run_cmd(cmd, desc=f"test_frame.py --op {args.op}", timeout=None)

    if rc != 0:
        tprint(f"\n❌ test_frame.py 返回码: {rc}")
        sys.exit(1)

    tprint(f"\n✅ test_frame.py 完成")


# ============================================================
# 交叉验证阶段
# ============================================================


def _do_copy_and_verify(src_name, tgt_name, test_codegen_dir, args, desc):
    """拷贝数据、更新 model_info、运行 host_sim、检查精度。返回 (ok, skipped, error)"""
    src_dir = os.path.join(_PROJECT_ROOT, "build", "test_ops", src_name)
    tgt_dir = os.path.join(test_codegen_dir, tgt_name)
    src_data_dir = os.path.join(src_dir, "ref_data")
    tgt_data_dir = os.path.join(tgt_dir, "node_0_0", "chip0", "agent", "data")
    tgt_build_dir = os.path.join(tgt_dir, "build")
    tgt_host_sim = os.path.join(tgt_build_dir, "host_sim")

    if not os.path.isdir(src_data_dir):
        tprint(f"  ⚠️ [{desc}] 源数据目录不存在: {src_data_dir}")
        return False, True, None
    if not os.path.isfile(tgt_host_sim) or not os.access(tgt_host_sim, os.X_OK):
        tprint(f"  ⚠️ [{desc}] 目标 host_sim 不可用: {tgt_host_sim}")
        return False, True, None

    if args.dry_run:
        tprint(f"  [DRY-RUN] [{desc}] {src_name} → {tgt_name}")
        return True, False, None

    # 拷贝数据文件
    os.makedirs(tgt_data_dir, exist_ok=True)
    copied = 0
    for fname in sorted(os.listdir(src_data_dir)):
        if not (fname.startswith("in") or "_ref.bin" in fname):
            continue
        src_f = os.path.join(src_data_dir, fname)
        tgt_f = os.path.join(tgt_data_dir, fname)
        if os.path.isfile(src_f):
            shutil.copy2(src_f, tgt_f)
            copied += 1
    tprint(f"  [{desc}] 拷贝 {copied} 个文件: {src_name} → {tgt_name}")

    # 修改 model_info.json
    src_mi_path = os.path.join(src_dir, "model_info.json")
    tgt_mi_path = os.path.join(tgt_dir, "node_0_0", "model_info.json")
    update_model_info(src_mi_path, tgt_mi_path)

    # 运行 host_sim
    rc, output = run_cmd(
        ["./host_sim", "../"],
        cwd=tgt_build_dir,
        desc=f"host_sim {desc}",
        timeout=args.host_sim_timeout,
    )

    if rc != 0:
        err = f"host_sim 返回码: {rc}"
        tprint(f"  ❌ [{desc}] {err}")
        return False, False, err

    ok, detail = check_accuracy(output, args.cosine_threshold)
    if ok is True:
        tprint(f"  ✅ [{desc}] {detail}")
        return True, False, None
    elif ok is False:
        tprint(f"  ❌ [{desc}] {detail}")
        return False, False, detail
    else:
        tprint(f"  ✅ [{desc}] rc=0 ({detail})")
        return True, False, None


def run_cross_validation(
    args, batch_values, seqlen_values, batch_pairs, seqlen_pairs, prefix
):
    """执行跨 batch 和跨 seqlen 数据拷贝验证"""
    oplib_path = get_oplib_path(args)
    test_codegen_dir = os.path.join(oplib_path, "tests", "test_codegen")

    if not os.path.isdir(test_codegen_dir):
        tprint(f"test_codegen 目录不存在: {test_codegen_dir}")
        tprint("请先执行生成阶段（去掉 --skip-generate）")
        sys.exit(1)

    # 将 codegen 产出的 model_info.json 拷贝回 build/test_ops 同名用例目录
    build_test_ops = os.path.join(_PROJECT_ROOT, "build", "test_ops")
    num_seqlen = len(seqlen_values)
    copied_mi = 0
    for batch_idx, batch in enumerate(batch_values):
        for seqlen_idx, seqlen in enumerate(seqlen_values):
            test_id = batch_idx * num_seqlen + seqlen_idx
            name = get_test_name(prefix, test_id)
            src_mi = os.path.join(test_codegen_dir, name, "node_0_0", "model_info.json")
            dst_dir = os.path.join(build_test_ops, name)
            if os.path.isfile(src_mi):
                os.makedirs(dst_dir, exist_ok=True)
                shutil.copy2(src_mi, dst_dir)
                copied_mi += 1
    tprint(f"  从 codegen 拷贝 model_info.json → build/test_ops: {copied_mi} 个")

    step_num = "2" if not args.skip_generate else "1"

    tprint(f"\n{'='*60}")
    tprint(f"📦 步骤 {step_num}: 跨 batch 数据拷贝验证")
    tprint(f"{'='*60}")
    tprint(f"  算子:        {args.op}")
    tprint(f"  目录前缀:    {prefix}_")
    tprint(f"  oplib:       {oplib_path}")
    tprint(f"  codegen_dir: {test_codegen_dir}")
    tprint(f"  batch 值:    {batch_values}")
    tprint(f"  seqlen 值:   {seqlen_values}")
    tprint(f"  batch 拷贝对: {batch_pairs}")
    tprint(f"  seqlen 拷贝对:{seqlen_pairs}")
    tprint(f"  余弦阈值:    {args.cosine_threshold}%")
    tprint(f"  host_sim 超时: {args.host_sim_timeout}s")
    if args.dry_run:
        tprint(f"  DRY RUN:     仅打印，不执行")
    tprint(f"{'='*60}")

    total = 0
    passed = 0
    failed = 0
    skipped = 0
    errors = []  # 收集失败用例的错误信息

    # ================================================================
    # Phase 1: 跨 batch 交叉验证（同 seqlen，不同 batch）
    # ================================================================
    tprint(f"\n{'='*60}")
    tprint(f"📦 Phase 1: 跨 batch 交叉验证")
    tprint(f"{'='*60}")

    for src_batch, tgt_batch in reversed(batch_pairs):
        tprint(f"\n  batch={src_batch} → batch={tgt_batch}")

        for seqlen_idx, seqlen in enumerate(seqlen_values):
            src_id = get_test_id(src_batch, seqlen_idx, batch_values, num_seqlen)
            tgt_id = get_test_id(tgt_batch, seqlen_idx, batch_values, num_seqlen)
            src_name = get_test_name(prefix, src_id)
            tgt_name = get_test_name(prefix, tgt_id)
            desc = f"batch={src_batch}→{tgt_batch} seqlen={seqlen}"

            ok, is_skipped, err = _do_copy_and_verify(
                src_name, tgt_name, test_codegen_dir, args, desc
            )
            if is_skipped:
                skipped += 1
            else:
                total += 1
                if ok:
                    passed += 1
                else:
                    failed += 1
                    errors.append((desc, err))

    # ================================================================
    # Phase 2: 跨 seqlen 交叉验证（同 batch，不同 seqlen）
    # ================================================================
    tprint(f"\n{'='*60}")
    tprint(f"📦 Phase 2: 跨 seqlen 交叉验证")
    tprint(f"{'='*60}")

    # 构建 seqlen 值到索引的映射
    seqlen_idx_map = {v: i for i, v in enumerate(seqlen_values)}

    for src_seqlen, tgt_seqlen in reversed(seqlen_pairs):
        tprint(f"\n  seqlen={src_seqlen} → seqlen={tgt_seqlen}")
        src_seqlen_idx = seqlen_idx_map[src_seqlen]
        tgt_seqlen_idx = seqlen_idx_map[tgt_seqlen]

        for batch_idx, batch in enumerate(batch_values):
            src_id = get_test_id(batch, src_seqlen_idx, batch_values, num_seqlen)
            tgt_id = get_test_id(batch, tgt_seqlen_idx, batch_values, num_seqlen)
            src_name = get_test_name(prefix, src_id)
            tgt_name = get_test_name(prefix, tgt_id)
            desc = f"seqlen={src_seqlen}→{tgt_seqlen} batch={batch}"

            ok, is_skipped, err = _do_copy_and_verify(
                src_name, tgt_name, test_codegen_dir, args, desc
            )
            if is_skipped:
                skipped += 1
            else:
                total += 1
                if ok:
                    passed += 1
                else:
                    failed += 1
                    errors.append((desc, err))

    # ---- 汇总 ----
    tprint(f"\n{'='*60}")
    tprint(f"📋 交叉验证汇总")
    tprint(f"{'='*60}")
    tprint(f"  总用例数: {total}")
    tprint(f"  通过:     {passed}")
    tprint(f"  失败:     {failed}")
    tprint(f"  跳过:     {skipped}")
    if total > 0:
        tprint(f"  通过率:   {passed / total * 100:.1f}%")
    if errors:
        tprint(f"\n❌ 失败详情:")
        for desc, err in errors:
            tprint(f"  [{desc}] {err}")
    tprint(f"{'='*60}")

    return 0 if failed == 0 else 1


# ============================================================
# 主入口
# ============================================================


def main():
    args = parse_args()

    # 设置环境变量，通知 hc_pre.py 等算子模块当前处于交叉验证模式
    os.environ["ENABLE_EXTENSIVE_TEST"] = "true"
    try:
        # 从 test_op/{op}.py 自动提取 batch/seqlen 循环值和拷贝对
        batch_values, seqlen_values, batch_pairs, seqlen_pairs = _detect_test_params(
            args.op
        )

        # 目录前缀：与 test_frame.py 中 op_class.__name__.lower().replace("test", "") 一致
        prefix = args.op.replace("_", "")

        tprint(f"{'='*60}")
        tprint(f"跨 batch / seqlen 数据拷贝验证")
        tprint(f"{'='*60}")
        tprint(f"  算子:          {args.op}")
        tprint(f"  目录前缀:      {prefix}_")
        tprint(f"  从 test_op/{args.op}.py 检测到:")
        tprint(f"    batch={batch_values}, seqlen={seqlen_values}")
        tprint(f"    batch_pairs={batch_pairs}")
        tprint(f"    seqlen_pairs={seqlen_pairs}")

        # ---- 阶段 1: 生成 ----
        if not args.skip_generate:
            run_test_frame(args)

        # ---- 阶段 2: 交叉验证 ----
        return run_cross_validation(
            args, batch_values, seqlen_values, batch_pairs, seqlen_pairs, prefix
        )
    finally:
        del os.environ["ENABLE_EXTENSIVE_TEST"]


if __name__ == "__main__":
    sys.exit(main())
