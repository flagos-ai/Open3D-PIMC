#!/usr/bin/env python3
"""
DeepSeek V4 端到端测试入口。

流程：
  ① test_deepseek_v4.py --dump  →  生成 golden 数据
  ② export_deepseek_v4.py       →  出图 (MLIR)
  ③ 生成 shell 脚本 → 编译(codegen) → 修改 model_info.json shapes → host_sim 运行比对

用法：
  # 首次运行
  python run_deepseek_v4_e2e.py --model-path /path/to/model \
      --num-layers 1 --tp 16 --golden-dir ./golden_dsv4

  # 复用 golden，仅重新编译和运行
  python run_deepseek_v4_e2e.py --model-path /path/to/model \
      --num-layers 1 --tp 16 --golden-dir ./golden_dsv4 \
      --skip-export --skip-golden
"""

import argparse
import os
import shutil
import subprocess
import sys
import time

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.join(_SCRIPT_DIR, "..", "..", "..")
_MODEL_TEST_DIR = os.path.join(_PROJECT_ROOT, "tests", "python", "model")
_EXPORT_DIR = os.path.join(_PROJECT_ROOT, "python", "torch_mlir", "export")

# TP → (npu_num, chip_num) 映射
tp_mesh = {1: (1, 1), 2: (1, 2), 4: (2, 2), 8: (2, 4), 16: (2, 8), 32: (4, 8)}


def tprint(*args, **kwargs):
    print(*args, **kwargs)


def parse_args():
    parser = argparse.ArgumentParser(
        description="DeepSeek V4 端到端测试（① golden → ② 出图 → ③ 编译+host_sim）"
    )
    parser.add_argument("--model-path", type=str, default="", help="模型路径")
    parser.add_argument("--num-layers", type=int, default=1, help="层数")
    parser.add_argument("--target-layer", type=int, default=None, help="单层模式")
    parser.add_argument("--max-ctx-len", type=int, default=4096, help="上下文长度")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch 大小")
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=1,
        help="最大生成 token 数。需 >= golden-step 以确保对应 step 存在",
    )
    parser.add_argument("--tp", type=int, default=16, help="TP 大小")
    parser.add_argument("--prompt", type=str, default="你是谁？", help="Prompt 文本")
    parser.add_argument(
        "--prompt-length",
        type=int,
        default=None,
        help="目标 prompt token 长度。若设置，prompt 的 token ID 会重复/截断到该长度",
    )
    parser.add_argument(
        "--target-chip", type=str, default="tx81", choices=["tx81", "tx82"]
    )
    parser.add_argument("--tx8be-root", type=str, default="", help="tx8be-mlir 根目录")
    parser.add_argument("--timeout", type=int, default=3600, help="超时秒数")
    parser.add_argument(
        "--golden-dir", type=str, default="", help="Golden 数据持久化目录"
    )
    parser.add_argument(
        "--skip-export", action="store_true", help="跳过出图（使用已有的 MLIR）"
    )
    parser.add_argument(
        "--skip-golden",
        action="store_true",
        help="跳过 golden 生成（使用已有的 golden 数据）",
    )
    parser.add_argument(
        "--attn-infer",
        action="store_true",
        help="Use paged_sparse_attention_infer_op (default: paged_sparse_attention_op)",
    )
    parser.add_argument(
        "--golden-step",
        type=int,
        default=0,
        help="使用第几个 forward 调用的输出作为 golden (0=prefill, 1=第一个 decode, ...)",
    )
    parser.add_argument(
        "--output-dir", type=str, default="./build/model_e2e_test", help="测试输出目录"
    )
    return parser.parse_args()


def _run_cmd(cmd, desc, timeout=3600, env=None):
    """运行 shell 命令并实时打印输出。"""
    tprint(f"\n  [{desc}]")
    tprint(f"  $ {' '.join(cmd)}")
    t0 = time.time()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        tprint(f"    {line}", end="")
    proc.wait(timeout=timeout)
    elapsed = time.time() - t0
    rc = proc.returncode
    tprint(f"  [{desc}] 完成, 耗时: {elapsed:.1f}s, rc={rc}")
    return rc


def _copy_dump_to_refdata(dump_dir, ref_dir, step_dir_name="step00000"):
    """将 dump 目录的文件复制到 ref_data/ 格式。

    dump 目录结构:
      {dump_dir}/cpu/DeepseekV4Graph/{step_dir_name}/
        DeepseekV4Graph.forward.in.call_00001.txt  (输入文件列表)
        DeepseekV4Graph.forward.out.call_00001.txt (输出文件列表)
        DeepseekV4Graph.forward.input.*.bin        (输入张量)
        DeepseekV4Graph.forward.output.*.bin       (输出张量)

    输出使用 chip0/ 子目录结构，以匹配 tx8be-mlir 中 gen_arg_path 的期望：
      ref_data/chip0/in0.bin, ref_data/chip0/in1.bin, ...
      ref_data/chip0/out0_ref.bin, ref_data/chip0/out1_ref.bin, ...
    """
    # 找到 step 目录
    step_dir = os.path.join(dump_dir, "cpu", "DeepseekV4Graph", step_dir_name)
    if not os.path.isdir(step_dir):
        tprint(f"  ⚠️ dump step 目录不存在: {step_dir}")
        return False

    os.makedirs(ref_dir, exist_ok=True)

    # 查找 in/out txt 文件
    in_txt = out_txt = None
    for f in os.listdir(step_dir):
        if ".forward.in.call_" in f:
            in_txt = os.path.join(step_dir, f)
        elif ".forward.out.call_" in f:
            out_txt = os.path.join(step_dir, f)

    # 复制输入文件到 ref_data/chip0/，并生成相对路径的 in_file_path.txt
    if in_txt:
        with open(in_txt) as f:
            in_files = [p for p in f.read().strip().split(",") if p]
        chip0_dir = os.path.join(ref_dir, "chip0")
        os.makedirs(chip0_dir, exist_ok=True)
        rel_in_paths = []
        for i, fp in enumerate(in_files):
            if os.path.isfile(fp):
                dest = os.path.join(chip0_dir, f"in{i}.bin")
                shutil.copy2(fp, dest)
                rel_in_paths.append(dest)
        # 生成相对路径的 in_file_path.txt（供 TestGraphCompute 直接使用）
        in_path_txt = os.path.join(ref_dir, "in_file_path.txt")
        with open(in_path_txt, "w") as f:
            f.write(",".join(rel_in_paths))
        tprint(f"  dump 输入: {len(in_files)} 个文件")

    # 复制输出文件到 ref_data/chip0/，并生成相对路径的 out_file_path.txt
    if out_txt:
        with open(out_txt) as f:
            out_files = [p for p in f.read().strip().split(",") if p]
        chip0_dir = os.path.join(ref_dir, "chip0")
        os.makedirs(chip0_dir, exist_ok=True)
        rel_out_paths = []
        for i, fp in enumerate(out_files):
            if os.path.isfile(fp):
                dest = os.path.join(chip0_dir, f"out{i}_ref.bin")
                shutil.copy2(fp, dest)
                rel_out_paths.append(dest)
        out_path_txt = os.path.join(ref_dir, "out_file_path.txt")
        with open(out_path_txt, "w") as f:
            f.write(",".join(rel_out_paths))
        tprint(f"  dump 输出: {len(out_files)} 个文件")

    return True


def main():
    args = parse_args()

    model_path = args.model_path
    if not model_path:
        print("请指定 --model-path")
        sys.exit(1)

    # 确定工作目录
    test_name = f"deepseek_v4_{args.num_layers}layers"
    test_dir = os.path.join(args.output_dir, test_name)
    os.makedirs(test_dir, exist_ok=True)

    # Golden 目录
    golden_dir = args.golden_dir or os.path.join(test_dir, "golden")
    os.makedirs(golden_dir, exist_ok=True)

    ref_dir = os.path.join(golden_dir, "ref_data")

    # 校验 golden-step 不超出 max-new-tokens 范围（step 数 = max_new_tokens + 1）
    step_name = f"step{args.golden_step:05d}"
    if args.golden_step > args.max_new_tokens:
        max_step = args.max_new_tokens
        tprint(
            f"⚠️  --golden-step={args.golden_step} > --max-new-tokens={max_step}，"
            f"最大可用 step 为 step{max_step:05d}"
        )
        sys.exit(1)

    # 步骤 ①: 用 test_deepseek_v4.py 生成 golden
    if not args.skip_golden:
        tprint(f"\n{'='*60}")
        tprint(f"📦 步骤 ①: test_deepseek_v4.py 生成 golden")
        tprint(f"{'='*60}")

        dump_dir = os.path.join(golden_dir, "dumps")
        if os.path.exists(dump_dir):
            shutil.rmtree(dump_dir)

        env = os.environ.copy()
        env["DUMP_DIR"] = dump_dir
        env["DUMP_OUTPUTS"] = "1"

        golden_cmd = [
            sys.executable,
            os.path.join(_MODEL_TEST_DIR, "test_deepseek_v4.py"),
            "--model-path",
            model_path,
            "--num-layers",
            str(args.num_layers),
            "--tp-size",
            str(args.tp),
            "--use-tx-ops",
            "--dump",
            "--max-new-tokens",
            str(args.max_new_tokens),
            "--prompt",
            args.prompt,
        ]
        if args.target_layer is not None:
            golden_cmd.extend(["--target-layer", str(args.target_layer)])
        if args.prompt_length is not None:
            golden_cmd.extend(["--prompt-length", str(args.prompt_length)])

        rc = _run_cmd(golden_cmd, "test_deepseek_v4.py", args.timeout, env=env)

        # 复制 dump → ref_data
        tprint(f"\n  [复制 dump → ref_data] (来源: {step_name})")
        _copy_dump_to_refdata(dump_dir, ref_dir, step_dir_name=step_name)
    else:
        tprint(f"⏭️  跳过 golden 生成，使用: {ref_dir}")

    # 步骤 ②: 用 export_deepseek_v4.py 出图
    mlir_path = os.path.join(test_dir, f"{test_name}.mlir")
    if not args.skip_export:
        tprint(f"\n{'='*60}")
        tprint(f"📦 步骤 ②: export_deepseek_v4.py 出图")
        tprint(f"{'='*60}")

        export_cmd = [
            sys.executable,
            os.path.join(_EXPORT_DIR, "export_deepseek_v4.py"),
            "--model-path",
            model_path,
            "--output-file",
            mlir_path,
            "--load-weights",
            "--tp",
            str(args.tp),
            "--num-layers",
            str(args.num_layers),
            "--batch-num",
            str(args.batch_size),
            "--max-ctx-len",
            str(args.max_ctx_len),
        ]
        if args.target_layer is not None:
            export_cmd.extend(["--target-layer", str(args.target_layer)])
        if args.attn_infer:
            export_cmd.append("--attn-infer")

        rc = _run_cmd(export_cmd, "export_deepseek_v4.py", args.timeout)
    else:
        tprint(f"⏭️  跳过出图，使用: {mlir_path}")

    # 步骤 ③: 编译 → 修改 model_info.json → host_sim
    tprint(f"\n{'='*60}")
    tprint(f"🔧 步骤 ③: 编译(codegen) → 修改 model_info.json → host_sim 比对")
    tprint(f"{'='*60}")

    # 确保 test_dir 中有 MLIR 和 ref_data
    test_mlir = os.path.join(test_dir, f"{test_name}.mlir")
    test_ref = os.path.join(test_dir, "ref_data")
    if os.path.isfile(mlir_path) and not os.path.isfile(test_mlir):
        shutil.copy2(mlir_path, test_mlir)
    if os.path.isdir(ref_dir):
        if os.path.islink(test_ref) or os.path.isdir(test_ref):
            shutil.rmtree(test_ref)
        shutil.copytree(ref_dir, test_ref, symlinks=False)

    # 查找 tx8be-mlir 根目录
    tx8be_root = args.tx8be_root or os.environ.get(
        "BEMLIR_PROJECT_ROOT",
        os.path.join(_PROJECT_ROOT, "..", "..", "compiler", "mlir_hlo", "tx8be-mlir"),
    )
    tprint(f"  tx8be_root: {tx8be_root}")

    # 验证 ref_data 目录
    ref_data_dir = test_ref
    if os.path.isdir(test_ref):
        ref_files = [f for f in os.listdir(test_ref) if f.endswith(".bin")]
        if not ref_files:
            chip0_dir = os.path.join(test_ref, "chip0")
            if os.path.isdir(chip0_dir):
                ref_files = [f for f in os.listdir(chip0_dir) if f.endswith(".bin")]
                ref_data_dir = chip0_dir
        tprint(f"  ref_data: {len(ref_files)} 个 bin 文件")
        for f in sorted(ref_files)[:5]:
            fpath = os.path.join(ref_data_dir, f)
            tprint(f"    {f} ({os.path.getsize(fpath)} bytes)")
        if len(ref_files) > 5:
            tprint(f"    ... ({len(ref_files) - 5} more)")
    else:
        tprint(f"  ⚠️ ref_data 目录不存在: {test_ref}")

    # 生成 shell 脚本并调用 run_model_test
    file_name = test_name
    rand_id = int(time.time())
    inference_dir = os.path.join(
        tx8be_root,
        f"external/tx8-model-zoo/tx8be-model/torch/inference_{rand_id}",
    )
    test_env_subdir = os.path.join(inference_dir, file_name)
    os.makedirs(test_env_subdir, exist_ok=True)

    npu_num, chip_num = tp_mesh.get(args.tp, (2, 8))
    option = f' --option="--codegen_path={file_name}'
    if args.target_chip == "tx82":
        option += "--target_chip=tx82"
    option += f"--omp_thread={args.tp}"
    option += f'--debug_mode=4--chip_num={npu_num},{chip_num}--not_run"'

    sh_data = "#!/bin/bash\n"
    sh_data += f"source {tx8be_root}/scripts/regression.sh\n\n"
    sh_data += "function test_cmodel() {\n"
    sh_data += f"  cp -rL {test_dir}/* {test_env_subdir}/\n"
    sh_data += f"  run_model_test torch inference_{rand_id} {file_name}{option}\n"
    sh_data += "\n"
    sh_data += "  # Modify model_info.json input shapes to match golden dump meta\n"
    sh_data += "  python3 << 'PYEOF'\n"
    sh_data += "import json, os, glob, re\n"
    sh_data += "\n"
    sh_data += f"meta_dir = '{golden_dir}/dumps/cpu/DeepseekV4Graph/{step_name}'\n"
    sh_data += "oplib_path = os.environ.get('RCS1OPLIB_PATH') or os.environ.get('RCS2OPLIB_PATH', '')\n"
    sh_data += f"mi_path = os.path.join(oplib_path, 'tests/test_codegen/{file_name}/node_0_0/model_info.json')\n"
    sh_data += "\n"
    sh_data += "if not os.path.isfile(mi_path):\n"
    sh_data += "    print(f'  model_info.json not found: {mi_path}')\n"
    sh_data += "elif not os.path.isdir(meta_dir):\n"
    sh_data += "    print(f'  meta dir not found: {meta_dir}')\n"
    sh_data += "else:\n"
    sh_data += "    with open(mi_path) as f:\n"
    sh_data += "        mi = json.load(f)\n"
    sh_data += "\n"
    sh_data += "    # Read input order from in_txt, then match by name to meta shapes\n"
    sh_data += (
        "    in_txt = glob.glob(os.path.join(meta_dir, '*.forward.in.call_*.txt'))\n"
    )
    sh_data += "    if not in_txt:\n"
    sh_data += "        print('  in_txt not found, fallback to alphabetical order')\n"
    sh_data += "        meta_files = sorted(glob.glob(os.path.join(meta_dir, '*.forward.input.*.call_*.meta')))\n"
    sh_data += "    else:\n"
    sh_data += "        with open(in_txt[0]) as f:\n"
    sh_data += "            in_paths = [p for p in f.read().strip().split(',') if p]\n"
    sh_data += "        meta_shape_map = {}\n"
    sh_data += "        for mf in glob.glob(os.path.join(meta_dir, '*.forward.input.*.call_*.meta')):\n"
    sh_data += "            name = re.search(r'forward\\.input\\.(.+?)\\.call_', os.path.basename(mf))\n"
    sh_data += "            with open(mf) as f:\n"
    sh_data += "                for line in f:\n"
    sh_data += "                    if line.startswith('shape='):\n"
    sh_data += "                        meta_shape_map[name.group(1) if name else ''] = json.loads(line.strip()[6:])\n"
    sh_data += "                        break\n"
    sh_data += "        golden_shapes = []\n"
    sh_data += "        for p in in_paths:\n"
    sh_data += "            name_match = re.search(r'forward\\.input\\.(.+?)\\.call_', os.path.basename(p))\n"
    sh_data += "            key = name_match.group(1) if name_match else ''\n"
    sh_data += "            golden_shapes.append(meta_shape_map.get(key, []))\n"
    sh_data += "\n"
    sh_data += "    print(f'  Golden shapes: {len(golden_shapes)} inputs')\n"
    sh_data += "    for chip_idx, chip in enumerate(mi.get('chip', [])):\n"
    sh_data += "        tensors = chip.get('input_tensor', [])\n"
    sh_data += "        for i, (meta_shape, tensor) in enumerate(zip(golden_shapes, tensors)):\n"
    sh_data += "            old_shape = tensor.get('shape', [])\n"
    sh_data += "            if meta_shape and meta_shape != old_shape:\n"
    sh_data += "                tensor['shape'] = meta_shape\n"
    sh_data += "                print(f'    chip{chip_idx} in{i}: {old_shape} -> {meta_shape}')\n"
    sh_data += "\n"
    sh_data += "    with open(mi_path, 'w') as f:\n"
    sh_data += "        json.dump(mi, f, indent=2)\n"
    sh_data += "    print('  model_info.json updated')\n"
    sh_data += "PYEOF\n"
    sh_data += "\n"
    sh_data += "  # Run host_sim with modified model_info.json\n"
    sh_data += '  oplib_path="${RCS1OPLIB_PATH:-$RCS2OPLIB_PATH}"\n'
    sh_data += f'  build_dir="${{oplib_path}}/tests/test_codegen/{file_name}/build"\n'
    sh_data += '  if [ -d "$build_dir" ] && [ -x "$build_dir/host_sim" ]; then\n'
    sh_data += '    pushd "$build_dir"\n'
    sh_data += "    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1\n"
    sh_data += '    echo "Running host_sim ..."\n'
    sh_data += "    ./host_sim ../\n"
    sh_data += "    ret=$?\n"
    sh_data += "    unset OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS NUMEXPR_NUM_THREADS\n"
    sh_data += "    popd\n"
    sh_data += (
        '    if [[ $ret -ne 0 ]]; then echo "host_sim failed: $ret"; return $ret; fi\n'
    )
    sh_data += "  else\n"
    sh_data += '    echo "host_sim not found in $build_dir"\n'
    sh_data += "  fi\n"
    sh_data += "}\n\n$1\n"

    cmd_file = os.path.join(test_dir, f"{file_name}.sh")
    with open(cmd_file, "w") as f:
        f.write(sh_data)
    os.chmod(cmd_file, 0o777)

    # 执行 shell 脚本（内部完成：run_model_test → 编译 → 修改 shapes → host_sim）
    tprint(f"\n{'='*60}")
    tprint(f"▶ 执行 test_cmodel")
    tprint(f"{'='*60}")
    rc = _run_cmd([cmd_file, "test_cmodel"], "shell script", args.timeout)

    # 结果
    status = "PASS" if rc == 0 else "FAIL"
    tprint(f"\n{'='*60}")
    tprint(f"📋 测试结果: {status}")
    tprint(f"  result_code: {rc}")
    tprint(f"  golden_dir: {golden_dir}")
    tprint(f"  test_dir: {test_dir}")
    tprint(f"{'='*60}")

    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
