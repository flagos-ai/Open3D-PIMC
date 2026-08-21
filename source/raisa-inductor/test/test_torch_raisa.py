# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from utils import RMSNorm

import torch
import torch.distributed as dist
import os
import torch_raisa

hidden_size = 4096


class MyGraph(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.relu = torch.nn.ReLU()
        self.linear = torch.nn.Linear(
            hidden_size, hidden_size, bias=False, dtype=torch.float16
        )
        self.linear.weight.requires_grad = False
        self.rmsnorm = RMSNorm(hidden_size, device="cpu", dtype=torch.float16)

    def forward(self, x, y):
        z = self.linear(x)
        return z + x
        # z = self.rmsnorm(x) + y
        # dist.all_reduce(z, op=dist.ReduceOp.SUM)
        return z


def init_dist():
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    print(f"{rank=}, {world_size=}")
    dist.init_process_group(backend="gloo", world_size=world_size, rank=rank)


if __name__ == "__main__":
    # init_dist()
    x = torch.randn(2, hidden_size, dtype=torch.float16, device="raisa")
    y = torch.randn(2, hidden_size, dtype=torch.float16, device="raisa")

    print(f"backends: {torch._dynamo.list_backends()}")
    model = MyGraph().to(x.device)
    eager_result = model(x, y)
    graph_result = torch.compile(model, backend="raisa_backend", dynamic=False)(x, y)

    cos_sim = torch.nn.functional.cosine_similarity(
            graph_result.cpu().flatten(),
            eager_result.cpu().flatten(),
            dim=0
    )
    if cos_sim >= 0.999:
        print("##################### test pass #####################")
    else:
        print(f"{cos_sim=}")
        print(f"{graph_result[:, :10]}")
        print(f"{eager_result[:, :10]}")
        raise "test failed for data error"
