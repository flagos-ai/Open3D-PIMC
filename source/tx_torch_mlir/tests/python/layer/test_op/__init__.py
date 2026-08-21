# test_op/__init__.py
import importlib
import threading
from typing import Dict, Type
from utils import BaseTestOp

# 算子注册表
OP_REGISTRY: Dict[str, Type[BaseTestOp]] = {}

# 保护 OP_REGISTRY 并发访问的锁（使用可重入锁，避免嵌套调用时死锁）
_registry_lock = threading.RLock()

# 自动注册的算子模块列表
OP_MODULES = [
    "linear",
    "embedding",
    "gather_cache",
    "rms_norm",
    "rotary_pos_emb",
    "paged_attention",
    "paged_mla_attention",
    "set_kv",
    "transpose_head",
    "transpose_int",
    "permute",
    "silu",
    "mul_tensor",
    "mul_scalar",
    "div_scalar",
    "add",
    "sub",
    "softmax",
    "softmaxf32",
    "all_reduce",
    "all_gather",
    "unsqueeze",
    "squeeze",
    "matmul",
    "conv3d",
    "view",
    "expert_mlp",
    "sort",
    "combine_expert",
    "sigmoid",
    "gated_delta_rule",
    "gate_topk",
    "fused_topk",
    "cat",
    "sin",
    "cos",
    "gelu",
    "slice",
    "index",
    "argmax",
    "quant_linear",
    "linear_w8a8",
    "rsqrt",
    "exp",
    "neg",
    "add_scalar",
    "to_dtype",
    "view_dtype",
    "layer_norm",
    "matrix_inv",
    "sum_dim_int_list",
    "softplus",
    "interleaved_rope",
    "scatter_update",
    "clamp",
    "cumsum",
    "constant_pad_nd",
    "quant_expert_mlp",
    "narrow",
    "paged_attn_score_topk",
    "conv1d",
    "pagew",
    "pager",
    "vision_attn_fwd",
    "mrope_section",
    "reshape",
    "causal_conv1d_update",
    "square",
    "reduce_mean",
    "sqrt",
    "paged_sparse_attention",
    "paged_sparse_attention_infer",
    "kv_compressor",
    "repeat_interleave",
    "hc_split_sinkhorn",
    # "mla",
    # "mlp",
    # "moe",
    "paged_mla_sparse_attention",
    "hc_pre",
    "mhc_pre",
    "tp_shared_slice",
    "hc_post",
]


def get_op_name_from_class(op_class: Type[BaseTestOp]) -> str:

    class_name = op_class.__name__
    if class_name.startswith("Test"):
        base_name = class_name[4:]  # 去掉"Test"
    else:
        base_name = class_name

    # 特殊处理 MoE 这种情况
    if base_name == "MoE":
        return "moe"

    # 将大驼峰转换为蛇形命名
    snake_name = ""
    for i, char in enumerate(base_name):
        if char.isupper() and i > 0:
            # 如果前一个字符不是大写，添加下划线
            if not base_name[i - 1].isupper():
                snake_name += "_"
            # 如果下一个字符是小写，添加下划线（处理连续大写的情况）
            elif i < len(base_name) - 1 and base_name[i + 1].islower():
                snake_name += "_"
        snake_name += char.lower()

    return snake_name


def register_op(op_class: Type[BaseTestOp]):
    # 从类名获取算子名称（去掉Test前缀，转为小写, class的类一般是驼峰命名，改成蛇形命名，来匹配上述的OP_MODULES list）
    op_name = get_op_name_from_class(op_class)
    with _registry_lock:
        OP_REGISTRY[op_name] = op_class
    print(f"注册算子: {op_name} -> {op_class.__name__}")


def load_op_module(module_name: str):
    try:
        # 构建完整模块路径
        full_module_name = f"test_op.{module_name}"
        module = importlib.import_module(full_module_name)
        print(f"加载算子模块: {full_module_name}")
        return module
    except ImportError as e:
        print(f"无法加载算子模块 {module_name}: {e}")
        return None


def auto_register_ops():
    with _registry_lock:
        # 已注册则跳过，避免多线程重复注册
        if OP_REGISTRY:
            return
    for module_name in OP_MODULES:
        module = load_op_module(module_name)
        if module:
            # 查找模块中所有BaseTestOp的子类
            for attr_name in dir(module):
                try:
                    attr = getattr(module, attr_name)
                    if (
                        isinstance(attr, type)
                        and issubclass(attr, BaseTestOp)
                        and attr != BaseTestOp
                        and not attr.__name__.startswith("_")
                    ):
                        register_op(attr)
                except TypeError:
                    # 有些对象可能不是类，跳过
                    continue
                except Exception as e:
                    print(f"注册 {attr_name} 时出错: {e}")

    with _registry_lock:
        count = len(OP_REGISTRY)
    print(f"完成自动注册，共注册 {count} 个算子")


# 导出常用函数和类
__all__ = [
    "OP_REGISTRY",
    "register_op",
    "load_op_module",
    "auto_register_ops",
    "_registry_lock",
]
