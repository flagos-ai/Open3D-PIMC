
from typing import (
    List,
    Tuple,
)
import shutil
from types import NoneType

import torch
from torch import nn
import torch.nn.functional as F
from torch.fx import symbolic_trace

from torch.fx.node import (
    Argument as NodeArgument,
)

import numpy as np
import os
from torch_mlir import fx


from torch_mlir import ir 
from torch_mlir.dialects import torch as torch_d
from torch_mlir.extras.fx_importer import FxImporter

from torch_mlir.compiler_utils import (
    OutputType,
    run_pipeline_with_repro_report,
    lower_mlir_module,
)

from transformers import AutoConfig

import torch_mlir.layer.tx_ops
from torch_mlir.model.qwen3_model import (
    Qwen3Model,
    WeightLoader,
)

Qwen3Config = None

class TestTxQwen3(nn.Module):

    def __init__(
        self,
        config: Qwen3Config,
        prefix: str = "model",
        model_path = "",
    ) -> None:
        super().__init__()

        model_dtype = getattr(config, "dtype", torch.bfloat16)
        self.config = config
        self.model_path = model_path
        self.model = Qwen3Model(config).to(model_dtype)
        self.vocab_size = config.vocab_size
        self.tp_size = config.pretraining_tp
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False).to(model_dtype)
        self.output_softmax = nn.Softmax(dim=1)

        # load weight
        self.weight_loader = WeightLoader(self.config, self.model_path, 0, 1)
        params_dict = dict(self.named_parameters())

        weights_iterator = self.weight_loader.get_weights_iterator()
        self.model.load_weights(weights_iterator, params_dict)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        q_lens: torch.Tensor,
        cache_loc: torch.Tensor,
        k_buffer: List[List[torch.Tensor]],
        v_buffer: List[List[torch.Tensor]],
        last_index: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[List[torch.Tensor]], List[List[torch.Tensor]]]:

        hidden_states = self.model(
            input_ids,
            positions,
            block_tables,
            seq_lens,
            q_lens,
            cache_loc,
            k_buffer,
            v_buffer,
        )

        pruned_states = torch.ops.rpu.gather_cache_op(hidden_states, last_index, 1)

        if self.tp_size > 1:
            slice = self.vocab_size // self.tp_size
            lm_head_slices = torch.ops.rpu.split_op(self.lm_head.weight, slice, dim=0)
            lm_head_proj = [F.linear(pruned_states, lm_head_slices[i]).squeeze(0) for i in range(self.tp_size)]
            logits = torch.ops.rpu.all_gather_op(lm_head_proj, 1)
        else:
            logits = self.lm_head(pruned_states).squeeze(0)
        token_id = torch.argmax(logits, dim=1, keepdim=True)

        return logits, token_id, k_buffer, v_buffer

def export_bc_file(module, filename):
    binary_data = module.operation.get_asm(binary=True)
    with open(filename, "wb") as f:
        f.write(binary_data)

def export_in_subprocess(model_trace, tp):
    tp_mesh = {1: (1, 1), 2: (1, 2), 4: (2, 2), 8: (4, 2)}
    try:
        module = fx.export_and_import(
            model_trace,
            # output_type=OutputType.TORCH,
            output_type=OutputType.TX8BE,
            enable_ir_printing=False,
            verbose=False,
            tensor_parallel=tp,
            chip_mesh=tp_mesh[tp]
        )
        export_bc_file(module, f"/qw-tcdata/zhangzhao/temp/test_qwen3/test_qwen3.mlir")
        print("=" * 20 + "exported_success" + "=" * 20)
    except Exception as e:
        print("=" * 20 + "exported_fail" + "=" * 20)

if __name__ == "__main__":
    model_path = "/nvme4/zhangzhao/TxQwen3-8B"
    config = AutoConfig.from_pretrained(model_path)
    config.num_hidden_layers = 9 * 2
    config.pretraining_tp = 1

    test_qwen3 = TestTxQwen3(config, model_path=model_path)
    input_path = "/qw-tcdata/zhangzhao/golden_data/qwen3_8B_36block_tp8/"
    tensor_device = test_qwen3.model.embed_tokens.weight.device

    input_ids = torch.load(f"{input_path}/input_ids.pt").to(tensor_device)
    positions = torch.load(f"{input_path}/positions.pt").to(tensor_device)
    block_tables = torch.load(f"{input_path}/block_tables.pt").to(tensor_device)
    block_tables = block_tables.to(torch.int64)
    seq_lens = torch.load(f"{input_path}/seq_lens.pt").to(tensor_device)
    q_lens = torch.load(f"{input_path}/q_lens.pt").to(tensor_device)
    cache_loc = torch.load(f"{input_path}/cache_loc.pt").to(tensor_device)
    last_index = torch.load(f"{input_path}/last_index.pt").to(tensor_device)

    k_buffer = [
        [torch.load(f"{input_path}/k_{outer_idx}_{inner_idx}.pt").to(tensor_device)
            for inner_idx in range(config.num_hidden_layers) 
        ] for outer_idx in range(config.pretraining_tp)
    ]

    v_buffer = [
        [torch.load(f"{input_path}/v_{outer_idx}_{inner_idx}.pt").to(tensor_device)
            for inner_idx in range(config.num_hidden_layers) 
        ] for outer_idx in range(config.pretraining_tp)
    ]

    test_dir = '/qw-tcdata/zhangzhao/temp/test_qwen3'
    os.makedirs(test_dir, exist_ok=True)
    if os.path.exists(f'{test_dir}/ref_data'):
        shutil.rmtree(f'{test_dir}/ref_data')
    os.makedirs(f'{test_dir}/ref_data', exist_ok=True)

    # save input ref data
    input_lists = [
        input_ids, 
        positions, 
        block_tables, 
        seq_lens,
        q_lens, 
        cache_loc,
    ]

    if config.pretraining_tp > 1:
        for tp_rank in range(config.pretraining_tp):
            chip_dir = f'{test_dir}/ref_data/chip{tp_rank}'
            os.makedirs(chip_dir, exist_ok=True)
            kv_start_idx = len(input_lists)

            for i, item in enumerate(input_lists):
                if item.dtype != torch.bfloat16:
                    item.detach().cpu().numpy().tofile(f"{chip_dir}/in{i}.bin")
                else:
                    with open (f"{chip_dir}/in{i}.bin", 'wb') as f:
                        f.write(item.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())

            for layer in range(len(k_buffer[tp_rank])):
                if k_buffer[tp_rank][layer].dtype != torch.bfloat16:
                    np.array(k_buffer[tp_rank][layer]).tofile(f"{chip_dir}/in{kv_start_idx}.bin")
                else:
                    with open (f"{chip_dir}/in{kv_start_idx}.bin", 'wb') as f:
                        f.write(k_buffer[tp_rank][layer].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
                kv_start_idx += 1

            for layer in range(len(v_buffer[tp_rank])):
                if v_buffer[tp_rank][layer].dtype != torch.bfloat16:
                    np.array(v_buffer[tp_rank][layer]).tofile(f"{chip_dir}/in{kv_start_idx}.bin")
                else:
                    with open (f"{chip_dir}/in{kv_start_idx}.bin", 'wb') as f:
                        f.write(v_buffer[tp_rank][layer].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
                kv_start_idx += 1

            if last_index.dtype != torch.bfloat16:
                last_index.detach().cpu().numpy().tofile(f"{chip_dir}/in{kv_start_idx}.bin")
            else:
                with open (f"{chip_dir}/in{kv_start_idx}.bin", 'wb') as f:
                    f.write(last_index.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())         
    else:
        kv_start_idx = len(input_lists)
        chip_dir = f'{test_dir}/ref_data/'
        for i, item in enumerate(input_lists):
            if item.dtype != torch.bfloat16:
                item.detach().cpu().numpy().tofile(f"{chip_dir}/in{i}.bin")
            else:
                with open (f"{chip_dir}/in{i}.bin", 'wb') as f:
                    f.write(item.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())

        tp_rank = 0
        for layer in range(len(k_buffer[tp_rank])):
            with open (f"{chip_dir}/in{kv_start_idx}.bin", 'wb') as f:
                f.write(k_buffer[tp_rank][layer].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
            kv_start_idx += 1

        for layer in range(len(v_buffer[tp_rank])):
            with open (f"{chip_dir}/in{kv_start_idx}.bin", 'wb') as f:
                f.write(v_buffer[tp_rank][layer].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
            kv_start_idx += 1

        if last_index.dtype != torch.bfloat16:
            last_index.detach().cpu().numpy().tofile(f"{chip_dir}/in{kv_start_idx}.bin")
        else:
            with open (f"{chip_dir}/in{kv_start_idx}.bin", 'wb') as f:
                f.write(last_index.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())

    logits, token_ids, k_buffer, v_buffer = test_qwen3.forward(
        input_ids = input_ids,
        positions = positions,
        block_tables = block_tables,
        seq_lens = seq_lens,
        q_lens = q_lens,
        cache_loc = cache_loc,
        k_buffer = k_buffer,
        v_buffer = v_buffer,
        last_index = last_index, 
    )

    output_lists = [logits, token_ids]
    if config.pretraining_tp > 1:
        for tp_rank in range(config.pretraining_tp):
            kv_start_idx = len(output_lists)
            chip_dir = f'{test_dir}/ref_data/chip{tp_rank}'
            for i, item in enumerate(output_lists):
                with open (f"{chip_dir}/out{i}_ref.bin", 'wb') as f:
                    f.write(item.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())

            for layer in range(len(k_buffer[tp_rank])):
                if k_buffer[tp_rank][layer].dtype == torch.bfloat16:
                    with open (f"{chip_dir}/out{kv_start_idx}_ref.bin", 'wb') as f:
                        f.write(k_buffer[tp_rank][layer].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
                else:
                    np.array(k_buffer[tp_rank][layer]).tofile(f"{chip_dir}/out{kv_start_idx}_ref.bin")
                kv_start_idx += 1

            for layer in range(len(v_buffer[tp_rank])):
                if v_buffer[tp_rank][layer].dtype == torch.bfloat16:
                    with open (f"{chip_dir}/out{kv_start_idx}_ref.bin", 'wb') as f:
                        f.write(v_buffer[tp_rank][layer].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
                else:
                    np.array(v_buffer[tp_rank][layer]).tofile(f"{chip_dir}/out{kv_start_idx}_ref.bin")
                kv_start_idx += 1
    else:
        kv_start_idx = len(output_lists)
        chip_dir = f'{test_dir}/ref_data/'
        for i, item in enumerate(output_lists):
            with open (f"{chip_dir}/out{i}_ref.bin", 'wb') as f:
                f.write(item.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())

        tp_rank = 0
        for layer in range(len(k_buffer[tp_rank])):
            if k_buffer[tp_rank][layer].dtype == torch.bfloat16:
                with open (f"{chip_dir}/out{kv_start_idx}_ref.bin", 'wb') as f:
                    f.write(k_buffer[tp_rank][layer].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
            else:
                np.array(k_buffer[tp_rank][layer]).tofile(f"{chip_dir}/out{kv_start_idx}_ref.bin")
            kv_start_idx += 1

        for layer in range(len(v_buffer[tp_rank])):
            if v_buffer[tp_rank][layer].dtype == torch.bfloat16:
                with open (f"{chip_dir}/out{kv_start_idx}_ref.bin", 'wb') as f:
                    f.write(v_buffer[tp_rank][layer].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
            else:
                np.array(v_buffer[tp_rank][layer]).tofile(f"{chip_dir}/out{kv_start_idx}_ref.bin")
            kv_start_idx += 1

    traced = symbolic_trace(test_qwen3)
    prog = torch.export.export(
        traced, 
        (
            input_ids, 
            positions,
            block_tables, 
            seq_lens, 
            q_lens, 
            cache_loc, 
            k_buffer, 
            v_buffer,
            last_index,
        ), 
        strict=False
    )

    print("=" * 20 + "exported_program" + "=" * 20)
    print(prog)

    export_in_subprocess(prog, config.pretraining_tp)

    # cmodel vaild example
    # cp -r /qw-tcdata/zhangzhao/temp/test_qwen3/ /qw-tcdata/zhangzhao/codes/tx81/compiler/mlir_hlo/tx8be-mlir/external/tx8-model-zoo/tx8be-model/torch/inference
    # run_model_test torch inference test_qwen3 --option=\"--codegen_path=test_qwen3--debug_mode=1\" > test_qwen3.log 2>&1
    # run_model_test torch inference test_qwen3 --option=\"--codegen_path=test_qwen3--debug_mode=1--chip_num=4,2\" > test_qwen3.log 2>&1
