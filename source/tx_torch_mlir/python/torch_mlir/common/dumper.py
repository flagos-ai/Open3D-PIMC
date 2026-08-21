# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import os
import re
import torch
import numpy as np
from functools import wraps


def sanitize_module_name(name: str):
    if name is None:
        return None
    name = str(name)
    name = name.replace("/", ".")
    name = name.replace("\\", ".")
    name = name.replace(" ", "_")
    name = re.sub(r"[^0-9a-zA-Z_.-]", "_", name)
    return name


def attach_module_names(model, root_name="model"):
    """
    给每个 module 注入完整路径名，适合 transformer:
        model.layers.0.self_attn.q_proj
        model.layers.0.mlp.gate_proj
        ...
    """
    for name, module in model.named_modules():
        if name == "":
            module._dump_name = root_name
        else:
            module._dump_name = f"{root_name}.{name}"


def get_module_name(module):
    if hasattr(module, "_dump_name") and module._dump_name:
        return sanitize_module_name(module._dump_name)
    elif hasattr(module, "layer_name") and module.layer_name:
        return sanitize_module_name(module.layer_name)
    elif hasattr(module, "prefix") and module.prefix:
        return sanitize_module_name(module.prefix)
    elif hasattr(module, "name") and module.name:
        return sanitize_module_name(module.name)
    else:
        return sanitize_module_name(module.__class__.__name__)


def get_module_call_count(module):
    if not hasattr(module, "_dump_call_count"):
        module._dump_call_count = 0
    module._dump_call_count += 1
    return module._dump_call_count


def should_dump():
    return os.getenv("DUMP_OUTPUTS", "0") == "1"


def get_dump_tp_size():
    """
    Explicit TP size for in.txt/out.txt reordering.
    Set via DUMP_TP_SIZE env var. Default 0 (disabled — flat format).

    - List[Tensor] (1D): tp_size is auto-detected from list length.
      DUMP_TP_SIZE is not needed.
    - List[List[Tensor]] (2D): requires explicit DUMP_TP_SIZE because
      the inner dimension semantics are model-dependent
      (layers vs tp_ranks). Only reorders when DUMP_TP_SIZE > 1.
    """
    val = os.getenv("DUMP_TP_SIZE", "0")
    try:
        return int(val)
    except ValueError:
        return 0


def get_dump_format():
    """
    支持:
        txt : 文本格式
        npy : numpy 二进制格式
        bin : 裸二进制格式

    默认:
        bin
    """
    fmt = os.getenv("DUMP_FORMAT", "bin").lower()
    if fmt not in ("txt", "npy", "bin"):
        print(f"[dump_output] unsupported DUMP_FORMAT={fmt}, fallback to bin")
        fmt = "bin"
    return fmt


def get_dump_dtype():
    """
    默认保持 tensor 原始 dtype，不做 cast。

    可选通过环境变量覆盖:
        export DUMP_DTYPE=float32
        export DUMP_DTYPE=float16
        export DUMP_DTYPE=bfloat16
        export DUMP_DTYPE=int32
        export DUMP_DTYPE=int64
    """
    dtype_str = os.getenv("DUMP_DTYPE", "").lower()

    if dtype_str == "":
        return None, "original"

    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "int32": torch.int32,
        "int64": torch.int64,
    }

    if dtype_str not in mapping:
        print(f"[dump_output] unsupported DUMP_DTYPE={dtype_str}, use original dtype")
        return None, "original"

    return mapping[dtype_str], dtype_str


def reshape_for_txt(tensor: torch.Tensor):
    """
    txt 仅为了便于存储和查看:
    - 0维 -> (1, 1)
    - 1维 -> (N, 1)
    - 2维 -> 原样
    - >=3维 -> (-1, last_dim)
    """
    if tensor.dim() == 0:
        tensor = tensor.reshape(1, 1)
    elif tensor.dim() == 1:
        tensor = tensor.reshape(-1, 1)
    elif tensor.dim() == 2:
        pass
    else:
        tensor = tensor.reshape(-1, tensor.shape[-1])
    return tensor


def save_meta(
    orig_tensor: torch.Tensor,
    saved_tensor: torch.Tensor,
    filepath_base: str,
    orig_dtype: str,
    logical_saved_dtype: str,
    file_saved_dtype: str,
):
    meta_path = filepath_base + ".meta"
    with open(meta_path, "w") as f:
        f.write(f"shape={list(orig_tensor.shape)}\n")
        f.write(f"saved_shape={list(saved_tensor.shape)}\n")
        f.write(f"orig_dtype={orig_dtype}\n")
        f.write(f"logical_saved_dtype={logical_saved_dtype}\n")
        f.write(f"file_saved_dtype={file_saved_dtype}\n")
        f.write(f"numel={orig_tensor.numel()}\n")


def tensor_to_numpy_for_file(saved_tensor: torch.Tensor, dump_format: str):
    """
    返回:
        arr                : 可写入文件的 numpy array
        tensor_for_meta    : 用于 meta 的 tensor
        logical_saved_dtype: 逻辑上保存的 dtype
        file_saved_dtype   : 实际文件里的 dtype

    规则:
    1. 非 bf16:
       直接 numpy()

    2. bf16:
       - txt: 转 float32 保存，便于查看
       - npy/bin: 按原始 bf16 位模式保存成 uint16
    """
    dtype = saved_tensor.dtype

    # 非 bfloat16，直接转 numpy
    if dtype != torch.bfloat16:
        arr = saved_tensor.numpy()
        return arr, saved_tensor, str(dtype), str(dtype)

    # bfloat16 特殊处理
    if dump_format == "txt":
        txt_tensor = saved_tensor.to(torch.float32)
        arr = txt_tensor.numpy()
        return arr, txt_tensor, "torch.bfloat16", "torch.float32"

    # 对于 npy / bin：
    # 以 uint16 视图保存其底层 bf16 原始 bit pattern
    raw_uint16_tensor = saved_tensor.view(torch.uint16)
    arr = raw_uint16_tensor.numpy()
    return arr, saved_tensor, "torch.bfloat16", "uint16"


def save_tensor_by_format(tensor, filepath_base):
    """
    默认按模型内部 tensor 的原始 dtype dump。
    只有显式设置 DUMP_DTYPE 时才会转换 dtype。

    特别注意:
    - bfloat16 不能直接 .numpy()
    - txt: bf16 转 float32
    - npy/bin: bf16 以 uint16 原始位模式落盘
    - shape 为 (1,) 的占位 tensor 不落盘

    Returns:
        保存的文件完整路径，如果不是 tensor 则返回 None
    """
    if not isinstance(tensor, torch.Tensor):
        return None
    # SWA placeholder: shape (1,) int64 zeros — not real data, skip silently
    # if tensor.dtype == torch.int64 and tensor.numel() == 1 and tensor.item() == 0:
    #     return None

    dump_format = get_dump_format()
    dump_dtype, dump_dtype_str = get_dump_dtype()

    orig_tensor = tensor.detach().cpu()
    orig_dtype = str(orig_tensor.dtype)

    # 默认保持原始 dtype
    if dump_dtype is None:
        saved_tensor = orig_tensor
        logical_saved_dtype = orig_dtype
    else:
        saved_tensor = orig_tensor.to(dtype=dump_dtype)
        logical_saved_dtype = dump_dtype_str

    if dump_format == "txt":
        tensor_for_txt = saved_tensor
        if tensor_for_txt.dtype == torch.bfloat16:
            tensor_for_txt = tensor_for_txt.to(torch.float32)

        tensor_for_txt = reshape_for_txt(tensor_for_txt)
        filepath = os.path.abspath(filepath_base + ".txt")
        np.savetxt(filepath, tensor_for_txt.numpy(), delimiter=",")
        return filepath

    elif dump_format in ("npy", "bin"):
        arr, tensor_for_meta, logical_dtype_from_arr, file_saved_dtype = (
            tensor_to_numpy_for_file(saved_tensor, dump_format)
        )

        # 如果用户显式设置了 DUMP_DTYPE，逻辑 saved dtype 还是以 override 为准
        if dump_dtype is None:
            logical_saved_dtype = logical_dtype_from_arr

        if dump_format == "npy":
            filepath = os.path.abspath(filepath_base + ".npy")
            np.save(filepath, arr)
        else:
            filepath = os.path.abspath(filepath_base + ".bin")
            arr.tofile(filepath)

        save_meta(
            orig_tensor=orig_tensor,
            saved_tensor=tensor_for_meta,
            filepath_base=filepath_base,
            orig_dtype=orig_dtype,
            logical_saved_dtype=logical_saved_dtype,
            file_saved_dtype=file_saved_dtype,
        )
        return filepath


def dump_tensor_or_collection(obj, name, call_idx, dump_dir, io_type, _seen_ids=None):
    """
    io_type 示例:
        "input"
        "output"
        "input.0"
        "input.hidden_states"
        "output.0"

    保存规则:
    1. Tensor:
        {name}.forward.input.call_00001.xxx
        {name}.forward.output.call_00001.xxx

    2. tuple/list:
        {name}.forward.input.0.call_00001.xxx
        {name}.forward.input.1.call_00001.xxx
        {name}.forward.output.0.call_00001.xxx
        ...

    3. dict:
        {name}.forward.input.attention_mask.call_00001.xxx
        {name}.forward.output.hidden_states.call_00001.xxx
        ...

    _seen_ids: set of tensor id() values already dumped in this call.
    When a list contains shared tensor references, only the first occurrence
    is dumped; subsequent duplicates are skipped.

    Returns:
        list of saved filepaths (absolute paths)
    """
    if _seen_ids is None:
        _seen_ids = set()
    filepaths = []

    if isinstance(obj, torch.Tensor):
        tid = id(obj)
        if tid in _seen_ids:
            return filepaths
        _seen_ids.add(tid)
        filepath_base = os.path.join(
            dump_dir, f"{name}.forward.{io_type}.call_{call_idx:05d}"
        )
        fp = save_tensor_by_format(obj, filepath_base)
        if fp is not None:
            filepaths.append(fp)

    elif isinstance(obj, (tuple, list)):
        for i, item in enumerate(obj):
            if isinstance(item, torch.Tensor):
                tid = id(item)
                if tid in _seen_ids:
                    continue
                _seen_ids.add(tid)
                filepath_base = os.path.join(
                    dump_dir, f"{name}.forward.{io_type}.{i}.call_{call_idx:05d}"
                )
                fp = save_tensor_by_format(item, filepath_base)
                if fp is not None:
                    filepaths.append(fp)
            elif isinstance(item, (tuple, list, dict)):
                filepaths.extend(
                    dump_tensor_or_collection(
                        item,
                        name=name,
                        call_idx=call_idx,
                        dump_dir=dump_dir,
                        io_type=f"{io_type}.{i}",
                        _seen_ids=_seen_ids,
                    )
                )

    elif isinstance(obj, dict):
        for k, v in obj.items():
            key_name = sanitize_module_name(k)
            if isinstance(v, torch.Tensor):
                tid = id(v)
                if tid in _seen_ids:
                    continue
                _seen_ids.add(tid)
                filepath_base = os.path.join(
                    dump_dir, f"{name}.forward.{io_type}.{key_name}.call_{call_idx:05d}"
                )
                fp = save_tensor_by_format(v, filepath_base)
                if fp is not None:
                    filepaths.append(fp)
            elif isinstance(v, (tuple, list, dict)):
                filepaths.extend(
                    dump_tensor_or_collection(
                        v,
                        name=name,
                        call_idx=call_idx,
                        dump_dir=dump_dir,
                        io_type=f"{io_type}.{key_name}",
                        _seen_ids=_seen_ids,
                    )
                )

    return filepaths


def _is_flat_tensor_list(arg):
    """Check if arg is List[Tensor] with len > 1 (auto-detectable TP)."""
    if not isinstance(arg, list) or len(arg) <= 1:
        return False
    return isinstance(arg[0], torch.Tensor)


def _get_arg_tp_size(arg):
    """Determine tp_size for a single arg.
    Returns (tp_size, is_per_rank).
    - List[Tensor] with len > 1: tp_size = len(arg), is_per_rank = True
    - List[List[Tensor]] with DUMP_TP_SIZE > 1: tp_size = DUMP_TP_SIZE, is_per_rank = True
    - Otherwise: tp_size = 1, is_per_rank = False
    """
    explicit_tp = get_dump_tp_size()
    if _is_flat_tensor_list(arg):
        return len(arg), True
    if (
        explicit_tp > 1
        and isinstance(arg, list)
        and len(arg) > 0
        and isinstance(arg[0], list)
    ):
        if len(arg[0]) > 0 and isinstance(arg[0][0], torch.Tensor):
            return explicit_tp, True
    return 1, False


def _split_fps_by_rank(fps, tp_size):
    """Split flat fps list [g0_r0, g0_r1, ..., g0_r{tp-1}, g1_r0, ...]
    into per-rank lists: [[g0_r0, g1_r0, ...], [g0_r1, g1_r1, ...], ...]"""
    num_groups = len(fps) // tp_size
    return [[fps[g * tp_size + r] for g in range(num_groups)] for r in range(tp_size)]


def _build_tp_ordered(entries, tp_size):
    """Build TP-major ordered filepath list from arg entries.
    Each entry is either a flat list (shared) or fps_by_rank list (per-rank).
    """
    ordered = []
    for r in range(tp_size):
        for entry in entries:
            if not entry:
                continue  # empty arg (e.g. []): nothing to dump
            if isinstance(entry[0], list):
                ordered.extend(entry[r])  # per-rank: pick rank r
            else:
                ordered.extend(entry)  # shared: same for all ranks
    return ordered


def _dump_and_classify(items, name, call_idx, dump_dir, io_prefix):
    """Dump a sequence of items and classify each as shared or per-rank.

    Returns (entries, tp_size) where entries is a list of either:
      - flat list of filepaths (shared), or
      - list of per-rank filepath lists (fps_by_rank).
    tp_size is the maximum across all items.
    """
    entries = []
    tp_size = 1

    for i, item in enumerate(items):
        arg_tp, is_per_rank = _get_arg_tp_size(item)

        if is_per_rank:
            fps = dump_tensor_or_collection(
                item,
                name=name,
                call_idx=call_idx,
                dump_dir=dump_dir,
                io_type=f"{io_prefix}.{i}",
            )
            entries.append(_split_fps_by_rank(fps, arg_tp))
            tp_size = max(tp_size, arg_tp)
        elif isinstance(item, torch.Tensor):
            filepath_base = os.path.join(
                dump_dir, f"{name}.forward.{io_prefix}.{i}.call_{call_idx:05d}"
            )
            fp = save_tensor_by_format(item, filepath_base)
            entries.append([fp] if fp is not None else [])
        elif isinstance(item, (tuple, list, dict)):
            fps = dump_tensor_or_collection(
                item,
                name=name,
                call_idx=call_idx,
                dump_dir=dump_dir,
                io_type=f"{io_prefix}.{i}",
            )
            entries.append(fps)
        else:
            entries.append([])

    return entries, tp_size


def dump_inputs(args, kwargs, name, call_idx, dump_dir):
    entries, tp_size = _dump_and_classify(args, name, call_idx, dump_dir, "input")

    for k, v in kwargs.items():
        key_name = sanitize_module_name(k)
        arg_tp, is_per_rank = _get_arg_tp_size(v)

        if is_per_rank:
            fps = dump_tensor_or_collection(
                v,
                name=name,
                call_idx=call_idx,
                dump_dir=dump_dir,
                io_type=f"input.{key_name}",
            )
            entries.append(_split_fps_by_rank(fps, arg_tp))
            tp_size = max(tp_size, arg_tp)
        elif isinstance(v, torch.Tensor):
            filepath_base = os.path.join(
                dump_dir, f"{name}.forward.input.{key_name}.call_{call_idx:05d}"
            )
            fp = save_tensor_by_format(v, filepath_base)
            entries.append([fp] if fp is not None else [])
        elif isinstance(v, (tuple, list, dict)):
            fps = dump_tensor_or_collection(
                v,
                name=name,
                call_idx=call_idx,
                dump_dir=dump_dir,
                io_type=f"input.{key_name}",
            )
            entries.append(fps)
        else:
            entries.append([])

        if get_dump_format() == "bin":
            all_fps = (
                _build_tp_ordered(entries, tp_size)
                if tp_size > 1
                else [fp for e in entries for fp in e]
            )
        if all_fps:
            in_txt_path = os.path.join(
                dump_dir, f"{name}.forward.in.call_{call_idx:05d}.txt"
            )
            with open(in_txt_path, "w") as f:
                f.write(",".join(all_fps))


def dump_outputs(result, name, call_idx, dump_dir):
    if isinstance(result, (tuple, list)):
        entries, tp_size = _dump_and_classify(
            result, name, call_idx, dump_dir, "output"
        )
    else:
        entries, tp_size = [], 1
        fps = dump_tensor_or_collection(
            result,
            name=name,
            call_idx=call_idx,
            dump_dir=dump_dir,
            io_type="output",
        )
        entries.append(fps)

    if get_dump_format() == "bin":
        all_fps = (
            _build_tp_ordered(entries, tp_size)
            if tp_size > 1
            else [fp for e in entries for fp in e]
        )
        if all_fps:
            out_txt_path = os.path.join(
                dump_dir, f"{name}.forward.out.call_{call_idx:05d}.txt"
            )
            with open(out_txt_path, "w") as f:
                f.write(",".join(all_fps))


def dump_output(func=None, *, step=None, output_dir=None, auto_step=False):
    """
    装饰器：自动 dump 模型 forward 的输入输出张量。

    支持三种使用方式:

    1. 无参数（通过环境变量 `DUMP_OUTPUTS=1` 控制，向后兼容）:
        @dump_output
        def forward(self, ...): ...

    2. 带步骤名（固定 step 目录）:
        @dump_output(step="encode", output_dir="./dumps")
        def forward(self, ...): ...

    3. 自动步进（每次 forward 自动创建 step0/step1/... 目录）:
        @dump_output(auto_step=True, output_dir="./dumps")
        def forward(self, ...): ...

    参数:
        step: 步骤名称。如果为 None，尝试从环境变量 DUMP_STEP 读取。
        output_dir: 输出根目录。默认 "dumps"。
                    如果为 None，尝试从环境变量 DUMP_DIR 读取。
        auto_step: 自动步进模式。启用后，每次 forward 调用自动创建
                   {output_dir}/cpu/{name}/step{call_idx-1:05d}/ 目录（从 step00000 开始）。
                   可通过实例属性 self._dump_auto_step 逐实例控制。

    环境变量:
        DUMP_OUTPUTS=1    — 主开关（auto_step 启用时不再需要单独设置）
        DUMP_STEP=encode  — 覆盖 step 参数
        DUMP_DIR=./dumps  — 覆盖 output_dir 参数
        DUMP_FORMAT=bin   — 输出格式 (txt/npy/bin，默认 bin)
        DUMP_DTYPE=       — 强制转换 dtype
        DUMP_TP_SIZE=     — 显式 TP 大小
    """

    def decorator(func):
        @wraps(func)
        def wrapper(self, *args, **kwargs):
            # 从实例属性读取 dump 配置（覆盖装饰器参数和环境变量）
            inst_auto_step = getattr(self, "_dump_auto_step", None)
            inst_step = getattr(self, "_dump_step", None)
            inst_dir = getattr(self, "_dump_dir", None)

            # 确定最终值：实例属性 > 装饰器参数 > 环境变量
            effective_auto_step = (
                inst_auto_step if inst_auto_step is not None else auto_step
            )
            effective_step = (
                inst_step
                if inst_step is not None
                else (step if step is not None else os.getenv("DUMP_STEP"))
            )
            effective_output_dir = (
                inst_dir
                if inst_dir is not None
                else (
                    output_dir
                    if output_dir is not None
                    else os.getenv("DUMP_DIR", "dumps")
                )
            )

            # 确定是否 dump：环境变量 OR 参数显式启用
            env_enabled = should_dump()
            explicit_enabled = effective_auto_step or bool(effective_step)
            if not (env_enabled or explicit_enabled):
                return func(self, *args, **kwargs)

            name = get_module_name(self)
            if name is None:
                return func(self, *args, **kwargs)

            call_idx = get_module_call_count(self)
            step_idx = call_idx - 1
            dump_format = get_dump_format()
            _, dump_dtype_str = get_dump_dtype()

            # 构建目录路径
            if effective_auto_step:
                # 自动步进模式：dumps/cpu/{name}/step{step_idx}/
                dump_dir = os.path.join(
                    effective_output_dir, "cpu", name, f"step{step_idx:05d}"
                )
            elif effective_step:
                # 固定 step 目录：dumps/{step}/cpu/
                dump_dir = os.path.join(effective_output_dir, effective_step, "cpu")
            else:
                # 向后兼容：dumps/cpu/
                dump_dir = os.path.join(effective_output_dir, "cpu")

            os.makedirs(dump_dir, exist_ok=True)
            step_label = (
                f"step{step_idx:05d}"
                if effective_auto_step
                else (effective_step or "(none)")
            )
            print(
                f"[dump_output] name={name}, "
                f"step={step_label}, "
                f"call_idx={call_idx}, "
                f"dir={dump_dir}, "
                f"format={dump_format}, "
                f"dtype={dump_dtype_str}"
            )
            dump_inputs(args, kwargs, name, call_idx, dump_dir)

            result = func(self, *args, **kwargs)

            dump_outputs(result, name, call_idx, dump_dir)

            return result

        return wrapper

    # 兼容两种使用方式：
    # @dump_output  → func 是真正的被装饰函数
    # @dump_output(step=...) → func 是 None，返回 decorator
    if func is not None:
        return decorator(func)
    return decorator
