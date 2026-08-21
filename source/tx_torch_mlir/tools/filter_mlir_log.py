#!/usr/bin/env python3
"""
处理包含多个编译阶段IR的log文件,过滤权重和dialect_resources后合并到同一个文件
保留原始编译阶段注释和格式
"""

import os
import re
import sys
from pathlib import Path
import time
import subprocess


def remove_dialect_resources(content):
    """
    直接移除 {-# ... #-} 格式的 dialect_resources 块
    """
    lines = content.split("\n")
    result_lines = []
    in_dialect_block = False

    for line in lines:
        stripped = line.strip()

        # 检查是否是 dialect_resources 块的开始
        if stripped.startswith("{-#") or "dialect_resources" in stripped:
            in_dialect_block = True
            continue

        # 如果已经在 dialect_resources 块中
        if in_dialect_block:
            # 检查是否结束
            if stripped.startswith("#-}"):
                in_dialect_block = False
            continue

        # 正常行,保留
        result_lines.append(line)

    # 如果文件结束时仍在块中,确保不添加不完整的块
    if in_dialect_block:
        print(f"警告: 发现未闭合的 dialect_resources 块,已移除")

    return "\n".join(result_lines)


def filter_mlir_weights(mlir_content):
    """
    过滤MLIR中的权重数据
    - 标量权重保留
    - 数组权重简化
    """
    # 查找并保护标量常量
    scalar_constants = []

    # 标量常量模式
    scalar_patterns = [
        # torch.constant.float 标量
        r"(torch\.constant\.float\s+[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
        # arith.constant 标量
        r"(arith\.constant\s+[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?\s*:\s*\S+)",
    ]

    # 收集标量常量
    for pattern in scalar_patterns:
        for match in re.finditer(pattern, mlir_content):
            scalar = match.group(0)
            if scalar and len(scalar) < 100:  # 确保是标量,不是长数组
                scalar_constants.append(scalar)

    # 保护标量常量
    scalar_protection = {}
    protected_content = mlir_content

    for i, scalar in enumerate(scalar_constants):
        placeholder = f"__SCALAR_{i:04d}__"
        scalar_protection[placeholder] = scalar
        protected_content = protected_content.replace(scalar, placeholder)

    # 简化数组权重
    # 简化 dense_resource<...>
    protected_content = re.sub(
        r"dense_resource<[^>]+>", "dense<[...]>", protected_content
    )

    # 简化 dense<"0x..."> 原始 hex 权重（如 tx8be.Constant 的 values 属性）
    protected_content = re.sub(
        r'dense<"0x[0-9A-Fa-f]+">', "dense<[...]>", protected_content
    )

    # 简化 torch.vtensor.literal 中的数组
    def simplify_vtensor_literal(match):
        literal_str = match.group(0)
        # 检查是否是数组
        if "tensor<" in literal_str:
            tensor_match = re.search(r"tensor<([^>]+)>", literal_str)
            if tensor_match:
                shape = tensor_match.group(1)
                if "x" in shape:  # 多维数组
                    return "torch.vtensor.literal(dense<[...]>)"
        # 标量或未知类型,保留
        return literal_str

    protected_content = re.sub(
        r"torch\.vtensor\.literal\([^)]+\)", simplify_vtensor_literal, protected_content
    )

    # 恢复被保护的标量常量
    result_content = protected_content
    for placeholder, scalar in scalar_protection.items():
        result_content = result_content.replace(placeholder, scalar)

    return result_content


def process_log_file(input_file, output_file=None):
    """
    处理log文件,过滤内容后写入到同一个输出文件
    """
    input_path = Path(input_file)

    if not input_path.exists():
        print(f"错误: 文件不存在: {input_path}")
        return False

    # print(f"load file start at: {time.ctime()}")
    # 读取文件
    try:
        if str(input_path).endswith(".bc"):
            log_content = bc2mlir(input_path)
        else:
            with open(input_path, "r", encoding="utf-8") as f:
                log_content = f.read()
    except UnicodeDecodeError:
        try:
            with open(input_path, "r", encoding="latin-1") as f:
                log_content = f.read()
        except Exception as e:
            print(f"读取文件失败: {e}")
            return False

    # print(f"load file finish at: {time.ctime()}")

    # 设置输出文件
    if output_file is None:
        output_path = (
            input_path.parent / f"{input_path.stem}_filtered{input_path.suffix}"
        )
    else:
        output_path = Path(output_file)

    print(f"输入文件: {input_path}")
    print(f"输出文件: {output_path}")

    # 处理文件内容
    try:
        # print(f"remove dialect_resources start at: {time.ctime()}")
        # 首先移除 dialect_resources 块
        content_without_dialect = remove_dialect_resources(log_content)

        # print(f"remove dialect_resources finish at: {time.ctime()}")

        # 统计移除的块数
        # dialect_pattern = r'\{-#[\s\S]*?dialect_resources[\s\S]*?#-\}'
        # dialect_blocks = re.findall(dialect_pattern, log_content, re.DOTALL)

        # 分割内容为块(保留编译阶段注释)
        lines = content_without_dialect.split("\n")
        processed_lines = []
        current_block = []

        # print(f"filter_mlir_weights start at: {time.ctime()}")

        for line in lines:
            # 检查是否是编译阶段注释
            if line.strip().startswith("// -----//"):
                # 处理前一个块
                if current_block:
                    block_content = "\n".join(current_block)
                    filtered_block = filter_mlir_weights(block_content)
                    processed_lines.append(filtered_block)
                    current_block = []
                # 添加编译阶段注释
                processed_lines.append(line)
            else:
                current_block.append(line)

        # print(f"filter_mlir_weights_1 finish at: {time.ctime()}")
        # 处理最后一个块
        if current_block:
            block_content = "\n".join(current_block)
            filtered_block = filter_mlir_weights(block_content)
            processed_lines.append(filtered_block)

        # print(f"filter_mlir_weights_2 finish at: {time.ctime()}")
        # 写入输出文件
        with open(output_path, "w", encoding="utf-8") as f:
            # 合并处理后的内容,保持原始格式
            for i, line_or_block in enumerate(processed_lines):
                if line_or_block.startswith("// -----//"):
                    # 编译阶段注释
                    if i > 0:
                        f.write("\n")  # 在块之间添加空行
                    f.write(line_or_block + "\n")
                else:
                    # MLIR代码块
                    f.write(line_or_block + "\n\n")

        # print(f"save output file finish at: {time.ctime()}")
        # 统计信息
        original_size = len(log_content)
        final_size = output_path.stat().st_size

        print(f"\n处理完成!")

        return True

    except Exception as e:
        print(f"处理文件失败: {e}")
        return False


def _find_mlir_opt():
    """通过 LLVM_DIR 环境变量定位 mlir-opt（由 source scripts/regression.sh 设置）"""
    llvm_dir = os.environ.get("LLVM_DIR")
    if llvm_dir:
        candidate = Path(llvm_dir) / ".." / ".." / "bin" / "mlir-opt"
        candidate = candidate.resolve()
        if candidate.exists():
            return str(candidate)
    # fallback: 以项目根目录为基准的相对路径（后端预编译 LLVM 的默认位置）
    script_dir = Path(__file__).parent
    candidate = (
        script_dir
        / ".."
        / ".."
        / ".."
        / "compiler"
        / "mlir_hlo"
        / "tx8be-mlir"
        / "3rd_party"
        / "llvm_build"
        / "build"
        / "bin"
        / "mlir-opt"
    ).resolve()
    if candidate.exists():
        return str(candidate)
    return None


def bc2mlir(input_path):
    mlir_opt = _find_mlir_opt()
    if mlir_opt is None:
        print(
            "错误: 未找到 mlir-opt，请先 source scripts/regression.sh 设置 LLVM_DIR",
            file=sys.stderr,
        )
        sys.exit(1)

    cmd = [mlir_opt, str(input_path), "-allow-unregistered-dialect"]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as e:
        print(f"错误: mlir-opt 执行失败: {e}", file=sys.stderr)
        sys.exit(1)
    except FileNotFoundError as e:
        print(f"错误: mlir-opt 执行失败 - {e}", file=sys.stderr)
        sys.exit(1)

    return result.stdout


def analyze_file(input_file):
    """
    分析文件内容,显示统计信息
    """
    input_path = Path(input_file)

    if not input_path.exists():
        print(f"错误: 文件不存在: {input_path}")
        return

    try:
        if str(input_path).endswith(".bc") or str(input_path).endswith(".mlir"):
            content = bc2mlir(input_path)
        else:
            with open(input_path, "r", encoding="utf-8") as f:
                content = f.read()
    except Exception as e:
        print(f"读取文件失败: {e}")
        return

    print(f"文件分析: {input_path}")
    print(f"转换为.mlir后总大小: {len(content)} 字符")

    # 统计 dialect_resources 块
    dialect_pattern = r"\{-#[\s\S]*?dialect_resources[\s\S]*?#-\}"
    dialect_blocks = re.findall(dialect_pattern, content, re.DOTALL)
    print(f"\ndialect_resources 块: {len(dialect_blocks)} 个")

    if dialect_blocks:
        total_dialect_size = sum(len(block) for block in dialect_blocks)
        print(f"dialect_resources 总大小: {total_dialect_size} 字符")

        for i, block in enumerate(dialect_blocks[:2]):  # 只显示前2个
            print(f"\n块 {i+1} 预览:")
            lines = block.split("\n")
            for j, line in enumerate(lines[:4]):  # 只显示前4行
                if j == 0:
                    print(f"  {line[:80]}...")
                else:
                    print(f"  {line}")
            if len(lines) > 4:
                print(f"  ... 还有 {len(lines)-4} 行")

    # 统计编译阶段
    stages = re.findall(r"// -----//[^/]+//----- //", content)
    print(f"\n编译阶段: {len(stages)} 个")

    if stages:
        print("前5个编译阶段:")
        for i, stage in enumerate(stages[:5]):
            name_match = re.search(r"IR Dump (?:After|Before) ([^(]+)", stage)
            if name_match:
                name = name_match.group(1).strip()
            else:
                name = stage[11:50] + "..."
            print(f"  {i+1}. {name}")

    # 统计权重信息
    scalars = re.findall(r"torch\.constant\.\s+[^%\n]+", content)
    dense_resources = re.findall(r"dense_resource<", content)

    print(f"\n权重统计:")
    print(f"  标量常量: {len(scalars)} 个")
    print(f"  dense_resource权重: {len(dense_resources)} 个")

    # 过滤估计
    if dialect_blocks:
        dialect_total_size = sum(len(block) for block in dialect_blocks)
        # 估计数组权重平均大小
        estimated_array_reduction = len(dense_resources) * 100  # 假设每个减少100字符
        total_estimated_reduction = dialect_total_size + estimated_array_reduction
        estimated_percent = (
            (total_estimated_reduction / len(content) * 100) if len(content) > 0 else 0
        )

        print(f"\n过滤估计:")
        print(f"  dialect_resources可移除: {dialect_total_size} 字符")
        print(f"  数组权重可简化: ~{estimated_array_reduction} 字符")
        print(
            f"  总计可减少: ~{total_estimated_reduction} 字符 ({estimated_percent:.1f}%)"
        )


def main():
    """主函数"""
    if len(sys.argv) < 2:
        print("""
MLIR日志过滤器
==============

将包含多个编译阶段IR的log文件过滤后合并到同一个文件。
保留原始编译阶段注释和格式,移除dialect_resources块。

用法:
  python filter_mlir_log.py <输入文件> [输出文件]

选项:
  --analyze      分析文件内容,不进行过滤
  --help         显示帮助信息

示例:
  python filter_mlir_log.py compile.log
  python filter_mlir_log.py compile.log filtered.log
  python filter_mlir_log.py compile.log --analyze

过滤规则:
  1. dialect_resources块({-# ... #-})会被完全移除
  2. 标量权重(如 torch.constant.float 1.0)会被保留
  3. 数组权重(如 dense_resource<...>)会被简化为 dense<[...]>
        """)
        return

    # 解析参数
    input_file = sys.argv[1]
    output_file = None
    analyze_only = False

    if len(sys.argv) > 2:
        for arg in sys.argv[2:]:
            if arg == "--analyze":
                analyze_only = True
            elif arg == "--help" or arg == "-h":
                print("""
MLIR日志过滤器
==============

将包含多个编译阶段IR的log文件过滤后合并到同一个文件。
保留原始编译阶段注释和格式,移除dialect_resources块。

用法:
  python filter_mlir_log.py <输入文件> [输出文件]

选项:
  --analyze      分析文件内容,不进行过滤
  --help         显示帮助信息

示例:
  python filter_mlir_log.py compile.log
  python filter_mlir_log.py compile.log filtered.log
  python filter_mlir_log.py compile.log --analyze

过滤规则:
  1. dialect_resources块({-# ... #-})会被完全移除
  2. 标量权重(如 torch.constant.float 1.0)会被保留
  3. 数组权重(如 dense_resource<...>)会被简化为 dense<[...]>
                """)
                return
            elif not arg.startswith("--"):
                output_file = arg

    if analyze_only:
        analyze_file(input_file)
        return

    # print(f"process_log_file start at: {time.ctime()}")
    # 处理文件
    success = process_log_file(input_file, output_file)

    if success:
        print(f"\n处理后的文件已保存")

        output_path = Path(
            output_file
            if output_file
            else f"{Path(input_file).stem}_filtered{Path(input_file).suffix}"
        )

        # 显示文件大小
        if output_path.exists():
            size_kb = output_path.stat().st_size / 1024
            print(f"文件大小: {size_kb:.1f} KB")

        print(f"\n查看文件:")
        print(f" vim {output_path}")
        print(f" cat {output_path} | head -50")


if __name__ == "__main__":
    main()
