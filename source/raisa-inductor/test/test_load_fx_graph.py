# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Load a saved FX graph and run it through raisa_inductor directly.

Usage:
    python test/test_load_fx_graph.py --input ./raisa_fx_debug/fx_graph_0000.pt
"""

import torch
import argparse
from raisa_inductor.compiler import raisa_inductor

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Load a saved FX graph and run raisa_inductor directly"
    )
    parser.add_argument(
        "--input", type=str, required=True, help="Path to saved .pt file"
    )
    args = parser.parse_args()

    data = torch.load(args.input, weights_only=False)
    gm = data["gm"]
    example_inputs = data["example_inputs"]

    print(f"Loaded graph: {gm}")
    print(f"Example inputs: {[tuple(t.shape) for t in example_inputs]}")

    compiled_forward = raisa_inductor(gm, example_inputs)

    result = compiled_forward(*example_inputs)
    if isinstance(result, torch.Tensor):
        print(f"Result shape: {result.shape}")
    elif isinstance(result, (list, tuple)):
        print(f"Result count: {len(result)}, shapes: {[r.shape for r in result]}")
    else:
        print(f"Result type: {type(result)}")
    print("Done.")
