import argparse
import os
import re
from graphviz import Digraph


def parse_and_visualize_mlir(file_path, output_filename="mlir_graph", view=False):
    if not os.path.exists(file_path):
        print(f"错误: 找不到输入文件 '{file_path}'")
        return

    dot = Digraph(comment="MLIR Computation Graph", format="svg")
    dot.attr(
        rankdir="TB",
        size="28,40",
        fontname="Arial",
        nodesep="0.5",
        ranksep="0.6",
        bgcolor="#fafafa",
        fontsize="10",
    )
    dot.attr("edge", arrowsize="0.5", color="#b0bec5", penwidth="0.6")

    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    # ── helpers ──────────────────────────────────────────────

    def extract_attrs(line):
        mem = re.search(r"\bmem_layout\s*=\s*(\w+)", line)
        mem_layout = mem.group(1) if mem else ""
        ts = re.search(r"temporal_mem_slice\s*=\s*\[([^\]]*)\]", line)
        tslice = f"[{ts.group(1).replace(' ', '')}]" if ts else ""
        sd = re.search(r"shape_spatial_sharding\s*=\s*\[([^\]]*)\]", line)
        shard = f"[{sd.group(1).replace(' ', '')}]" if sd else ""
        return mem_layout, tslice, shard

    def extract_op_types(line):
        m = re.search(r":\s*\(([^)]*)\)\s*->\s*(.*?)\s*$", line)
        if not m:
            return "", ""
        return m.group(1), m.group(2)

    def fmt_tensor_list(types_str, max_count=5):
        types = re.findall(r"tensor<([^>]+)>", types_str)
        labels = []
        for t in types[:max_count]:
            parts = t.rsplit("x", 1)
            if len(parts) == 2 and not parts[1][0].isdigit():
                labels.append(f"[{parts[0]}]{parts[1]}")
            else:
                labels.append(f"<{t}>")
        rest = len(types) - max_count
        if rest > 0:
            labels.append(f"+{rest}more")
        return " ".join(labels)

    def extract_group_output_type(block):
        last_newline = block.rstrip().rfind("\n")
        last_line = (
            block[last_newline + 1 :].strip() if last_newline >= 0 else block.strip()
        )
        m = re.search(r":\s*\([^)]*\)\s*->\s*(.+?)\s*$", last_line)
        return m.group(1).strip() if m else ""

    SKIP_OPS = {"LoadVar", "LoadConst", "StoreVar", "None"}

    # ── Phase 1: locate every group block ────────────────────

    group_headers = list(re.finditer(r'%\d+(?::\d+)?\s*=\s*"tx8be\.group"\(', content))
    groups_raw = []

    for i, h in enumerate(group_headers):
        block_start = h.start()
        block_end = group_headers[i + 1].start() if i + 1 < len(group_headers) else len(content)
        block = content[block_start:block_end]

        out_m = re.match(r"(%\d+(?::\d+)?)\s*=", block)
        out_var = out_m.group(1) if out_m else ""

        gid_m = re.search(r"\bgroup_id\s*=\s*(-?\d+)", block)
        group_id = int(gid_m.group(1)) if gid_m else -1

        body_m = re.search(r">\s*\(\s*\{(.*?)\}\s*\)\s*\{", block, re.DOTALL)
        if not body_m:
            continue
        body_text = body_m.group(1)

        ga_start = body_m.end() - 1
        depth = 1
        pos = ga_start + 1
        while pos < len(block) and depth > 0:
            if block[pos] == "{":
                depth += 1
            elif block[pos] == "}":
                depth -= 1
            pos += 1
        group_attrs = block[ga_start:pos]

        cost_m = re.search(r"cost_cycle\s*=\s*(\d+)", group_attrs)
        cost_cycle = int(cost_m.group(1)) if cost_m else 0

        inp_m = re.search(r'"tx8be\.group"\((.*?)\)', block)
        input_vars = []
        if inp_m:
            for v in re.findall(r"%(\d+)", inp_m.group(1)):
                if v not in (
                    "arg0", "arg1", "arg2", "arg3", "arg4",
                    "arg5", "arg6", "arg7", "arg8", "arg9",
                ):
                    input_vars.append(v)

        output_type = extract_group_output_type(block)
        groups_raw.append(
            (group_id, body_text, out_var, cost_cycle, input_vars, output_type)
        )

    # ── Phase 2: extract core ops for label text ─────────────

    groups = []
    var_to_group = {}

    for group_id, body_text, out_var, cost_cycle, input_vars, output_type in groups_raw:
        core_ops = []
        for line in body_text.split("\n"):
            line_s = line.strip()
            if '"tx8be.' not in line_s:
                continue

            op_m = re.search(r'"tx8be\.([A-Za-z0-9_]+)"', line_s)
            if not op_m:
                continue
            name = op_m.group(1)

            if name in SKIP_OPS or name == "group.return":
                continue

            in_types, out_types = extract_op_types(line)
            in_shape = fmt_tensor_list(in_types)
            out_shape = fmt_tensor_list(out_types)
            mem_layout, tslice, shard = extract_attrs(line)
            core_ops.append((name, in_shape, out_shape, mem_layout, tslice, shard))

        groups.append((group_id, out_var, core_ops, cost_cycle, output_type))
        var_to_group[str(group_id)] = group_id

    # ── Phase 3: inter-group edges ───────────────────────────

    edges = []
    for group_id, body_text, out_var, cost_cycle, input_vars, output_type in groups_raw:
        for v in input_vars:
            if v in var_to_group and var_to_group[v] != group_id:
                edges.append((var_to_group[v], group_id))

    # ── Phase 4: render ──────────────────────────────────────

    max_cost = max((g[3] for g in groups), default=1)

    def cost_fillcolor(cost):
        ratio = cost / max_cost if max_cost > 0 else 0
        r = int(227 + (255 - 227) * ratio)
        g = int(242 - (242 - 205) * ratio)
        b = int(253 - (253 - 210) * ratio)
        return f"#{r:02x}{g:02x}{b:02x}"

    for group_id, out_var, core_ops, cost_cycle, output_type in groups:
        # 用 HTML-like label 让算子名加粗着色，更突出
        label_parts = [
            '<table border="0" cellborder="0" cellspacing="1" cellpadding="1">',
            f'<tr><td align="left"><font face="Arial" point-size="9">Group {group_id}   cost: {cost_cycle}</font></td></tr>',
        ]

        if core_ops:
            for name, in_shape, out_shape, layout, tslice, shard in core_ops:
                label_parts.append(
                    f'<tr><td align="left"><font face="Arial" color="#1565c0" point-size="9"><b>{name}</b></font></td></tr>'
                )
                for label, text in [("I", in_shape), ("O", out_shape)]:
                    if text:
                        label_parts.append(
                            f'<tr><td align="left"><font face="Arial" point-size="7">  {label}: {text}</font></td></tr>'
                        )
                parts = []
                if layout:
                    parts.append(layout)
                if tslice:
                    parts.append(f"T{tslice}")
                if shard:
                    parts.append(f"S{shard}")
                if parts:
                    label_parts.append(
                        f'<tr><td align="left"><font face="Arial" point-size="7">  {"  ".join(parts)}</font></td></tr>'
                    )
        else:
            label_parts.append(
                '<tr><td align="left"><font face="Arial" point-size="8">(passthrough)</font></td></tr>'
            )

        label_parts.append("</table>")
        html_label = "<" + "\n".join(label_parts) + ">"

        dot.node(
            f"g_{group_id}",
            label=html_label,
            shape="box",
            style="filled,rounded",
            fillcolor=cost_fillcolor(cost_cycle),
            color="#78909c",
            penwidth="1.0",
        )

    for src, dst in edges:
        dot.edge(
            f"g_{src}",
            f"g_{dst}",
            color="#90a4ae",
            penwidth="0.6",
            arrowsize="0.5",
        )

    output_path = f"{output_filename}.svg"
    svg_data = dot.pipe(format="svg")
    with open(output_path, "wb") as f:
        f.write(svg_data)
    print(f"可视化完成！图像已保存为: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="解析 MLIR 代码并生成 Group 计算图（SVG）"
    )
    parser.add_argument("file_path", type=str, help="输入 MLIR 文件的路径")
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default="mlir_graph",
        help="输出文件名（不含扩展名，默认 mlir_graph）",
    )

    args = parser.parse_args()
    output_name = args.output
    if output_name.endswith(".svg"):
        output_name = output_name[:-4]

    parse_and_visualize_mlir(
        file_path=args.file_path,
        output_filename=output_name,
    )
