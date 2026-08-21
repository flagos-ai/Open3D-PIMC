# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from utils import RMSNorm

import torch
import torch.distributed as dist
import os
import argparse

hidden_size = 4096

class MyGraph(torch.nn.Module):
    def __init__(self, tp_size=1, dist_mode=0):
        super().__init__()
        self.tp_size = tp_size
        self.relu = torch.nn.ReLU()
        self.linear = torch.nn.Linear(
            hidden_size, hidden_size, bias=False, dtype=torch.float16
        )
        self.rmsnorm = RMSNorm(hidden_size, device="cpu", dtype=torch.float16)
        self.dist_mode = dist_mode

    @torch.no_grad()
    def forward(self, x, y):
        z = self.linear(x)
        # z = self.rmsnorm(x) + y
        if self.tp_size > 1: # test distribute communication
            world_size = int(os.environ.get("WORLD_SIZE", "1"))
            if self.dist_mode == 0:
                dist.all_reduce(z, op=dist.ReduceOp.SUM)
                return z
            elif self.dist_mode == 1:
                tensor_list = [torch.empty_like(z) for _ in range(world_size)]
                dist.all_gather(tensor_list, z)
                return tensor_list
            elif self.dist_mode == 2:
                tensor_list = [torch.empty_like(z) for _ in range(world_size)]
                out = torch.empty_like(torch.cat(tensor_list, dim=0))
                dist.all_gather_into_tensor(out, z)
                return out
        return z + x


def init_dist():
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    print(f"{rank=}, {world_size=}")
    dist.init_process_group(backend="gloo", world_size=world_size, rank=rank)

# usage:
# single device: python test_compiler.py
# multiple device: torchrun --nnodes 1 --nproc_per_node num_device test_compiler.py --tp_size num_device --dist_mode 0/1/2
if __name__ == "__main__":
    # 1. Create the parser
    parser = argparse.ArgumentParser(
        description="Test Raisa Compiler Backend with llm blocks"
    )

    # 2. Add arguments
    parser.add_argument(
        "--tp_size", type=int, default=1, help="the tensor parallel size (default: 1)"
    )

    parser.add_argument(
        "--dist_mode", type=int, default=0, help="distribute mode: 0->all_reduce, 1->all_gather, 2->all_gather_to_tensor"
    )

    # 3. Parse the arguments
    args = parser.parse_args()

    if args.tp_size > 1:
        init_dist()

    x = torch.randn(2, hidden_size, dtype=torch.float16)
    y = torch.randn(2, hidden_size, dtype=torch.float16)

    print(f"backends: {torch._dynamo.list_backends()}")
    model = MyGraph(args.tp_size, args.dist_mode)
    eager_result = model(x, y)
    graph_result = torch.compile(model, backend="raisa_backend", dynamic=False)(x, y)

    if args.tp_size > 1:
        dist.destroy_process_group()

    cos_sim = torch.nn.functional.cosine_similarity(
        graph_result.flatten(),
        eager_result.flatten(),
        dim=0
    )
    if cos_sim >= 0.999:
        print("##################### test pass #####################")
    else:
        print(f"{cos_sim=}")
        print(f"{graph_result[:, :10]}")
        print(f"{eager_result[:, :10]}")
        raise "test failed for data error"
