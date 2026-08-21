# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
import os
import torch
import torch.nn as nn
import torch.distributed as dist
import argparse
import raisa_inductor
from utils import *


@dataclass
class ModelArgs:
    dtype: torch.dtype = torch.bfloat16
    device: str = "cpu"
    tp_size: int = 1


class SimplerLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, args: ModelArgs):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(
            in_features, out_features, bias=False, device=args.device, dtype=args.dtype
        )
        with torch.no_grad():
            self.linear.weight.data = torch.randn(
                out_features, in_features, dtype=args.dtype
            ).to(args.device)

    def forward(self, x):
        return self.linear(x)


class MLP(torch.nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, args: ModelArgs):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.args = args
        self.gate = SimplerLinear(hidden_size, intermediate_size, args)
        self.up = SimplerLinear(hidden_size, intermediate_size, args)
        self.down = SimplerLinear(intermediate_size, hidden_size, args)

        self.act = nn.SiLU()

    def forward(self, x):
        out = self.down(self.act(self.gate(x)) * self.up(x))
        if self.args.tp_size > 1:
            dist.all_reduce(out, op=dist.ReduceOp.SUM)
        return out


class Attention(nn.Module):
    def __init__(self, q_head, kv_head, head_dim, hidden_size, args: ModelArgs):
        super().__init__()
        self.q_head = q_head
        self.kv_head = kv_head
        self.head_dim = head_dim
        self.args = args

        self.qkv = SimplerLinear(hidden_size, (q_head + 2 * kv_head) * head_dim, args)
        self.out_proj = SimplerLinear(q_head * head_dim, hidden_size, args)

    def forward(self, x, KCache, VCache, block_tables, context_length):
        qkv = self.qkv(x)

        attention_out = torch.ops.my_ops.paged_attention(
            qkv,
            KCache,
            VCache,
            block_tables,
            context_length,
            self.q_head,
            self.kv_head,
            self.head_dim,
        )

        out = self.out_proj(attention_out)
        if self.args.tp_size > 1:
            dist.all_reduce(out, op=dist.ReduceOp.SUM)

        return out


class Block(nn.Module):
    def __init__(
        self, hidden_size, q_head, kv_head, head_dim, intermediate_size, args: ModelArgs
    ):
        super().__init__()
        self.attn = Attention(q_head, kv_head, head_dim, hidden_size, args)
        self.mlp = MLP(hidden_size, intermediate_size, args)
        self.pre_rmsnorm = RMSNorm(hidden_size, dtype=args.dtype, device=args.device)
        self.post_rmsnorm = RMSNorm(hidden_size, dtype=args.dtype, device=args.device)

    def forward(self, x, KCache, VCache, block_table, context_length, residual=None):
        if residual is not None:
            residual = x + residual
            hidden_state = self.pre_rmsnorm(residual)
        else:
            residual = x
            hidden_state = self.pre_rmsnorm(x)

        hidden_state = self.attn(
            hidden_state, KCache, VCache, block_table, context_length
        )

        residual = hidden_state + residual
        hidden_state = self.post_rmsnorm(residual)

        hidden_state = self.mlp(hidden_state)

        return hidden_state, residual


class Model(nn.Module):
    def __init__(
        self,
        hidden_size,
        q_head,
        kv_head,
        head_dim,
        intermediate_size,
        num_layers,
        args: ModelArgs,
    ):
        super().__init__()
        self.max_num_blocks = 20
        self.block_size = 16
        self.kcache = torch.empty(
            self.max_num_blocks,
            self.block_size,
            kv_head,
            head_dim,
            dtype=args.dtype,
            device=args.device,
        )
        self.vcache = torch.empty_like(self.kcache)

        self.blocks = nn.ModuleList(
            [
                Block(hidden_size, q_head, kv_head, head_dim, intermediate_size, args)
                for _ in range(num_layers)
            ]
        )

    def forward(self, x, batch: int, context_tensor: int, residual: torch.Tensor):
        hidden_state = x
        for block in self.blocks:
            hidden_state, residual = block(
                hidden_state, self.kcache, self.vcache, context_tensor, residual
            )

        return hidden_state


def init_dist():
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    print(f"{rank=}, {world_size=}")
    dist.init_process_group(backend="gloo", world_size=world_size, rank=rank)


# usage:
# single device: python test_llm_block.py
# multiple device: torchrun --nnodes 1 --nproc_per_node num_device test_llm_block.py --tp_size num_device
if __name__ == "__main__":
    # torch-mlir and tx8be-mlir has some bugs for this test

    # 1. Create the parser
    parser = argparse.ArgumentParser(
        description="Test Raisa Compiler Backend with llm blocks"
    )

    # 2. Add arguments
    parser.add_argument(
        "--num_layers",
        type=int,
        default=1,
        help="Number of Block layers in the model (default: 1)",
    )
    parser.add_argument(
        "--device", type=str, default="cpu", help="the inference device (default: cpu)"
    )
    parser.add_argument(
        "--tp_size", type=int, default=1, help="the tensor parallel size (default: 1)"
    )

    # 3. Parse the arguments
    args = parser.parse_args()

    hidden_size = 64
    q_head = 4
    kv_head = 1
    head_dim = 128
    intermediate_size = 1536
    dtype = torch.bfloat16
    model_args = ModelArgs(dtype=dtype, device=args.device, tp_size=args.tp_size)
    model = Model(
        hidden_size=hidden_size,
        q_head=q_head,
        kv_head=kv_head,
        head_dim=head_dim,
        intermediate_size=intermediate_size,
        num_layers=args.num_layers,
        args=model_args,
    )

    if args.tp_size > 1:
        init_dist()

    batch = 2
    context_length = 10
    hidden_state = torch.randn(batch * context_length, hidden_size, dtype=dtype).to(
        args.device
    )
    context_tensor = torch.full([batch], context_length, dtype=torch.int32)
    residual = torch.empty_like(hidden_state)
    eager_result = model(hidden_state, batch, context_tensor, residual)

    graph_result = torch.compile(model, backend="raisa_backend")(
        hidden_state, batch, context_tensor, residual
    )

    close = torch.allclose(graph_result, eager_result, rtol=1e-3, atol=1e-3)
    cos_sim = torch.nn.functional.cosine_similarity(
            graph_result.flatten(),
            eager_result.flatten(),
            dim=0
    )
    if cos_sim >= 0.9999:
        print("##################### test pass #####################")
    else:
        print(f"{cos_sim=}, {close=}")
        print(f"{graph_result[:, :10]}")
        print(f"{eager_result[:, :10]}")
        raise "test failed for data error"
