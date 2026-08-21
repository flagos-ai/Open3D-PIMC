# Modifications Copyright (c) 2026 TsingMicro  Technologies Co., Ltd. 
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Copyright 2024 The Qwen team.
# Copyright 2023 The vLLM team.
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from itertools import islice
from typing import Optional, Union, Tuple, List, Set
from functools import partial
import numpy as np
import logging
import torch
import torch.nn.functional as F
from torch import nn
import torch_mlir.layer.tx_ops
from torch_mlir.common.utils import (extract_layer_index, get_layer_id, 
                                     add_prefix, make_layers, 
                                     default_weight_loader, WeightLoader)
from torch_mlir.common.base_config import QuantizationConfig
from torch_mlir.model.tx8_quant import TXQuantConfig, TxLinear

import logging
logger = logging.getLogger(__name__)

_ACTIVATION_REGISTRY = {
        "gelu": nn.GELU(),
        "gelu_pytorch_tanh": nn.GELU(approximate="tanh"),
        "relu": nn.ReLU(),
        "silu": nn.SiLU(),
        "tanh": nn.Tanh(),
        "sigmoid": nn.Sigmoid(),
    }


class Qwen3_ViT_Graph(nn.Module):
    def __init__(
        self,
        config,
        model_path: str,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.model = nn.ModuleDict()
        self.model.visual = Qwen3_VisionTransformer(
            config.vision_config,
            norm_eps=getattr(config, "rms_norm_eps", 1e-6),
            quant_config=quant_config,
            prefix=add_prefix("visual", prefix),
            is_export=True
        )
        self.weight_loader = WeightLoader(config, model_path, 
                                    0, config.vision_config.depth)
        self.load_weights_and_postprocess()

    def load_weights_and_postprocess(self):
        params_dict = dict(self.named_parameters())
        weights_iterator = self.weight_loader.get_weights_iterator()
        self.model.visual.load_weights(weights_iterator, params_dict)
        for _, module in self.named_modules():
            quant_method = getattr(module, "quant_method", None)
            if quant_method is not None:
                quant_method.process_weights_after_loading(module)
        # print(self.model.visual.blocks[0].norm1.bias.data)
        # save_bf16_as_hex(self.model.visual.blocks[0].norm1.bias.data, "/login_home/tianyang/code/tx_torch_mlir/bias.txt")
        # torch.save(self.model.visual.blocks[0].norm1.bias.data, "/login_home/tianyang/code/tx_torch_mlir/bias.pt")
        # torch.save(self.model.visual.blocks[0].norm1.weight.data, "/login_home/tianyang/code/tx_torch_mlir/weight.pt")

    def forward(
        self,
        hidden_states: torch.Tensor,
        grid_thw: torch.Tensor,
        max_grid_size_tensor: torch.Tensor,
        pos_ids: torch.Tensor,
        indicesL: torch.Tensor,
        weightsL: torch.Tensor,
        **kwargs
    ) -> torch.Tensor:
        # 输入处理
        # if isinstance(grid_thw, list):
        #     grid_thw_list = grid_thw
        #     grid_thw = np.array(grid_thw, dtype=np.int32)
        # else:
        #     grid_thw_list = grid_thw.tolist()
        #     grid_thw = grid_thw.numpy()
        # max_grid_size = max(max(h, w) for _, h, w in grid_thw_list)
        # max_grid_size_tensor = torch.arange(max_grid_size, dtype=torch.long)
        # pos_ids = [
        #     self.visual.rot_pos_ids(h, w, self.spatial_merge_size)
        #     if t == 1
        #     else self.visual.rot_pos_ids(h, w, self.spatial_merge_size).repeat(t, 1)
        #     for t, h, w in grid_thw_list
        # ]
        # pos_ids = pos_ids[0] #目前只处理只有一个pos_ids的情形
        # indicesL, weightsL = self.visual.fast_pos_embed_interpolate_1_cpu(grid_thw_list)
        #### 
        image_embeds = self.model.visual(
            hidden_states,
            grid_thw,
            max_grid_size_tensor,
            pos_ids,
            indicesL,
            weightsL
        )
        return image_embeds


class Qwen3_VisionTransformer(nn.Module):
    def __init__(
        self,
        vision_config,
        norm_eps: float = 1e-6,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        is_export: bool = False,
    ) -> None:
        super().__init__()
        self.pretraining_tp =  getattr(vision_config, "pretraining_tp", 8)
        self.depth = vision_config.depth
        # self.depth = 1
        self.hidden_size = vision_config.hidden_size
        self.num_heads = vision_config.num_heads
        self.num_position_embeddings = vision_config.num_position_embeddings
        self.patch_size = vision_config.patch_size
        self.spatial_merge_size = vision_config.spatial_merge_size
        self.spatial_merge_unit = self.spatial_merge_size**2
        self.temporal_patch_size = vision_config.temporal_patch_size
        self.deepstack_visual_indexes = (
            vision_config.deepstack_visual_indexes
            if hasattr(vision_config, "deepstack_visual_indexes")
            else []
        )
        self.is_export = is_export
        self.num_grid_per_side = int(self.num_position_embeddings**0.5)
         # NOTE: This is used for creating empty tensor for all_gather for
        # DP ViT. Here out_hidden_size is enlarged due to deepstack
        self.out_hidden_size = vision_config.out_hidden_size * (
            1 + len(self.deepstack_visual_indexes)
        )
        
        self.patch_embed = Qwen3_VisionPatchEmbed(
            patch_size=self.patch_size,
            temporal_patch_size=self.temporal_patch_size,
            in_channels=vision_config.in_channels,
            hidden_size=self.hidden_size,
        )
        self.pos_embed = nn.Embedding(self.num_position_embeddings, self.hidden_size)

        norm_layer = partial(nn.LayerNorm, eps=norm_eps)
        head_dim = self.hidden_size // self.num_heads
        
        self.rotary_pos_emb = TxQwen3_VisionRotaryEmbedding(head_dim // 2)
        self.head_dim = head_dim

        self.merger = TxQwen3_VisionPatchMerger(
            d_model=vision_config.out_hidden_size,
            context_dim=self.hidden_size,
            norm_layer=norm_layer,
            spatial_merge_size=self.spatial_merge_size,
            quant_config=quant_config,
            prefix=f"{prefix}.merger",
            pretraining_tp = self.pretraining_tp
        )

        self.deepstack_merger_list = nn.ModuleList(
            [
                TxQwen3_VisionPatchMerger(
                    d_model=vision_config.out_hidden_size,
                    context_dim=self.hidden_size,
                    spatial_merge_size=self.spatial_merge_size,
                    use_postshuffle_norm=True,
                    norm_layer=norm_layer,
                    quant_config=quant_config,
                    prefix=f"{prefix}.deepstack_merger_list.{layer_idx}",
                    pretraining_tp = self.pretraining_tp
                )
                for layer_idx in range(len(self.deepstack_visual_indexes))
            ]
        )

        self.blocks = nn.ModuleList(
            [
                Qwen3_VisionBlock(
                    dim=self.hidden_size,
                    num_heads=self.num_heads,
                    mlp_hidden_dim=vision_config.intermediate_size,
                    act_fn=_ACTIVATION_REGISTRY[vision_config.hidden_act],
                    norm_layer=norm_layer,
                    quant_config=quant_config,
                    prefix=f"{prefix}.blocks.{layer_idx}",
                    pretraining_tp=self.pretraining_tp
                    
                )
                for layer_idx in range(self.depth)
            ]
        )
            
            
    @staticmethod
    def rot_pos_ids(h: int, w: int, spatial_merge_size: int) -> torch.Tensor:
        hpos_ids = np.broadcast_to(np.arange(h).reshape(h, 1), (h, w))
        h_div = h // spatial_merge_size
        w_div = w // spatial_merge_size
        hpos_ids = hpos_ids.reshape(
            h_div,
            spatial_merge_size,
            w_div,
            spatial_merge_size,
        )
        hpos_ids = hpos_ids.transpose(0, 2, 1, 3)
        hpos_ids = hpos_ids.flatten()

        wpos_ids = np.broadcast_to(np.arange(w).reshape(1, w), (h, w))
        wpos_ids = wpos_ids.reshape(
            h_div,
            spatial_merge_size,
            w_div,
            spatial_merge_size,
        )
        wpos_ids = wpos_ids.transpose(0, 2, 1, 3)
        wpos_ids = wpos_ids.flatten()

        return torch.from_numpy(np.stack([hpos_ids, wpos_ids], axis=-1))

    def fast_pos_embed_interpolate(self, grid_thw: list[list[int]]) -> torch.Tensor:
        num_grid_per_side = self.num_grid_per_side
        m_size = self.spatial_merge_size
        hidden_dim = self.pos_embed.embedding_dim

        outputs = []
        for t, h, w in grid_thw:
            h_idxs = torch.linspace(
                0, num_grid_per_side - 1, h, dtype=torch.float32, device=self.device
            )
            w_idxs = torch.linspace(
                0, num_grid_per_side - 1, w, dtype=torch.float32, device=self.device
            )

            h_floor = h_idxs.to(torch.long)
            w_floor = w_idxs.to(torch.long)
            h_ceil = torch.clamp(h_floor + 1, max=num_grid_per_side - 1)
            w_ceil = torch.clamp(w_floor + 1, max=num_grid_per_side - 1)

            dh = h_idxs - h_floor
            dw = w_idxs - w_floor

            # Create meshgrid view for all h, w vars
            dh_grid, dw_grid = torch.meshgrid(dh, dw, indexing="ij")
            h_floor_grid, w_floor_grid = torch.meshgrid(h_floor, w_floor, indexing="ij")
            h_ceil_grid, w_ceil_grid = torch.meshgrid(h_ceil, w_ceil, indexing="ij")

            # original computation of weights
            # w00 = (1 - dh_grid) * (1 - dw_grid)
            # w01 = (1 - dh_grid) * dw_grid
            # w10 = dh_grid * (1 - dw_grid)
            # w11 = dh_grid * dw_grid
            # we reuse w11 here to avoid duplicate
            # dh_grid * dw_grid computation
            w11 = dh_grid * dw_grid
            w10 = dh_grid - w11
            w01 = dw_grid - w11
            w00 = 1 - dh_grid - w01

            h_grid = torch.stack([h_floor_grid, h_floor_grid, h_ceil_grid, h_ceil_grid])
            w_grid = torch.stack([w_floor_grid, w_ceil_grid, w_floor_grid, w_ceil_grid])
            h_grid_idx = h_grid * num_grid_per_side

            indices = (h_grid_idx + w_grid).reshape(4, -1)
            weights = torch.stack([w00, w01, w10, w11], dim=0).reshape(4, -1, 1)
            weights = weights.to(dtype=self.dtype)

            embeds = self.pos_embed(indices)
            embeds *= weights
            combined = embeds.sum(dim=0)

            combined = combined.reshape(
                h // m_size, m_size, w // m_size, m_size, hidden_dim
            )
            combined = combined.permute(0, 2, 1, 3, 4).reshape(1, -1, hidden_dim)
            repeated = combined.expand(t, -1, -1).reshape(-1, hidden_dim)
            outputs.append(repeated)

        return torch.cat(outputs, dim=0)

    def fast_pos_embed_interpolate_1_cpu(self, grid_thw: list[list[int]]) -> torch.Tensor:
        num_grid_per_side = self.num_grid_per_side
        weights_list = []
        index_list = []
        for t, h, w in grid_thw:
            h_idxs = torch.linspace(
                0, num_grid_per_side - 1, h, dtype=torch.float32, device=self.device
            )
            w_idxs = torch.linspace(
                0, num_grid_per_side - 1, w, dtype=torch.float32, device=self.device
            )

            h_floor = h_idxs.to(torch.long)
            w_floor = w_idxs.to(torch.long)
            h_ceil = torch.clamp(h_floor + 1, max=num_grid_per_side - 1)
            w_ceil = torch.clamp(w_floor + 1, max=num_grid_per_side - 1)

            dh = h_idxs - h_floor
            dw = w_idxs - w_floor

            # Create meshgrid view for all h, w vars
            dh_grid, dw_grid = torch.meshgrid(dh, dw, indexing="ij")
            h_floor_grid, w_floor_grid = torch.meshgrid(h_floor, w_floor, indexing="ij")
            h_ceil_grid, w_ceil_grid = torch.meshgrid(h_ceil, w_ceil, indexing="ij")

            w11 = dh_grid * dw_grid
            w10 = dh_grid - w11
            w01 = dw_grid - w11
            w00 = 1 - dh_grid - w01

            h_grid = torch.stack([h_floor_grid, h_floor_grid, h_ceil_grid, h_ceil_grid])
            w_grid = torch.stack([w_floor_grid, w_ceil_grid, w_floor_grid, w_ceil_grid])
            h_grid_idx = h_grid * num_grid_per_side

            indices = (h_grid_idx + w_grid).reshape(4, -1)
            weights = torch.stack([w00, w01, w10, w11], dim=0).reshape(4, -1, 1)
            weights = weights.to(dtype=self.dtype)
            weights_list.append(weights)
            index_list.append(indices)
        return index_list[0], weights_list[0]
    
    def fast_pos_embed_interpolate_2_npu_single_pic(self, indices: torch.Tensor, weights: torch.Tensor, h: int, w: int) -> torch.Tensor:
        ## 仅支持单图输入，方便npu出图:
        embeds = self.pos_embed(indices)
        embeds *= weights
        combined = embeds.sum(dim=0)

        combined = combined.reshape(
            h // self.spatial_merge_size,
            self.spatial_merge_size,
            w // self.spatial_merge_size,
            self.spatial_merge_size * self.pos_embed.embedding_dim
        )
        # combined = combined.permute(0, 2, 1, 3, 4).reshape(-1, hidden_dim)
        combined = combined.transpose(1, 2).reshape(-1, self.pos_embed.embedding_dim)
        return combined

    def fast_pos_embed_interpolate_2_npu(self, indiceslL: list[torch.Tensor], weightsL: list[torch.Tensor], grid_thw: list[list[int]]) -> torch.Tensor:
        ## 支持原生逻辑：多图输入
        m_size = self.spatial_merge_size
        hidden_dim = self.pos_embed.embedding_dim
        outputs = []
        for idx, (t, h, w) in enumerate(grid_thw):
            embeds = self.pos_embed(indiceslL[idx])
            embeds *= weightsL[idx]
            combined = embeds.sum(dim=0)

            combined = combined.reshape(
                h // m_size, m_size, w // m_size, m_size, hidden_dim
            )
            combined = combined.permute(0, 2, 1, 3, 4).reshape(1, -1, hidden_dim)
            repeated = combined.expand(t, -1, -1).reshape(-1, hidden_dim)
            outputs.append(repeated)

        return torch.cat(outputs, dim=0)

    def forward(
        self,
        x: torch.Tensor,
        grid_thw: torch.Tensor | list[list[int]],
        max_grid_size_tensor: torch.Tensor,
        pos_ids: torch.Tensor,
        indicesL: torch.Tensor,
        weightsL: torch.Tensor,
    ) -> torch.Tensor:
        if not self.is_export:
            grid_thw_list = grid_thw.tolist()
            grid_thw = grid_thw.numpy()
        
        hidden_states = x.to(device=self.device, dtype=self.dtype, non_blocking=True)
        hidden_states = self.patch_embed(hidden_states)
        
        if self.is_export:
            pos_embeds = self.fast_pos_embed_interpolate_2_npu_single_pic(indicesL, weightsL, 68, 120)
        else:
            pos_embeds = self.fast_pos_embed_interpolate_2_npu_single_pic(indicesL, weightsL, grid_thw_list[0][1], grid_thw_list[0][2])
        hidden_states = hidden_states + pos_embeds

        cos, sin = self.rotary_pos_emb.forward()
        cos = torch.ops.rpu.gather_cache_op(cos, max_grid_size_tensor, 0)
        sin = torch.ops.rpu.gather_cache_op(sin, max_grid_size_tensor, 0)
        pos_ids = pos_ids.flatten()
        rotary_pos_emb_cos = torch.ops.rpu.gather_cache_op(cos, pos_ids, 0).reshape(-1, self.head_dim // 2)
        rotary_pos_emb_sin = torch.ops.rpu.gather_cache_op(sin, pos_ids, 0).reshape(-1, self.head_dim // 2)
        rotary_pos_emb_cos = torch.cat([rotary_pos_emb_cos, rotary_pos_emb_cos], dim=1).unsqueeze(1)
        rotary_pos_emb_sin = torch.cat([rotary_pos_emb_sin, rotary_pos_emb_sin], dim=1).unsqueeze(1)

        # cu_seqlens = np.repeat(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).cumsum(
        #     axis=0, dtype=np.int32
        # )
        # cu_seqlens = np.concatenate([np.zeros(1, dtype=np.int32), cu_seqlens])
        # sequence_lengths = MMEncoderAttention.maybe_compute_sequence_lengths(
        #     self.attn_backend, cu_seqlens
        # )
        # if sequence_lengths is not None:
        #     sequence_lengths = torch.from_numpy(sequence_lengths).to(
        #         self.device, non_blocking=True
        #     )
        # max_seqlen = torch.tensor(
        #     MMEncoderAttention.compute_max_seqlen(self.attn_backend, cu_seqlens),
        #     dtype=torch.int32,
        #     device=self.device,
        # )
        # cu_seqlens = MMEncoderAttention.maybe_recompute_cu_seqlens(
        #     self.attn_backend,
        #     cu_seqlens,
        #     self.hidden_size,
        #     self.tp_size,
        # )
        # cu_seqlens = torch.from_numpy(cu_seqlens).to(self.device, non_blocking=True)
        cu_seqlens = None
        max_seqlen = None
        sequence_lengths = None
        hidden_states = hidden_states.unsqueeze(1)

        deepstack_feature_lists = []
        for layer_num, blk in enumerate(self.blocks):
            hidden_states = blk(
                hidden_states,
                cu_seqlens=cu_seqlens,
                rotary_pos_emb_cos=rotary_pos_emb_cos,
                rotary_pos_emb_sin=rotary_pos_emb_sin,
                max_seqlen=max_seqlen,
                sequence_lengths=sequence_lengths,
            )
            if layer_num in self.deepstack_visual_indexes:
                deepstack_merger_idx = self.deepstack_visual_indexes.index(layer_num)
                deepstack_feature = self.deepstack_merger_list[deepstack_merger_idx](
                    hidden_states
                )
                deepstack_feature_lists.append(deepstack_feature)
        hidden_states = self.merger(hidden_states)
        hidden_states = torch.cat(
            [hidden_states] + deepstack_feature_lists, dim=1
        )  # [seq_len, hidden_size * (1 + depth_of_deepstack)]
        return hidden_states
    
    @property
    def dtype(self) -> torch.dtype:
        return self.patch_embed.proj.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.patch_embed.proj.weight.device
    
    def load_weights(self, weights: Iterable[Tuple[str,torch.Tensor]],
                        params_dict: dict = None) -> Set[str]:
        if params_dict is None:
            params_dict = dict(self.named_parameters(remove_duplicate=False))
        # print(f"params_dict={params_dict.keys()}, len={len(params_dict.keys())}")
        loaded_params: set[str] = set()
        
        cos, sin = self.rotary_pos_emb.compute_cache(8192)
        for key_suffix, target in [("cos", cos), ("sin", sin)]:
            full_key1 = f"model.visual.rotary_pos_emb.{key_suffix}"
            full_key2 = f"visual.rotary_pos_emb.{key_suffix}"
            full_key3 = f"rotary_pos_emb.{key_suffix}"
            if full_key1 in params_dict:
                default_weight_loader(params_dict[full_key1], target)
                loaded_params.add(full_key1)
            elif full_key2 in params_dict:
                default_weight_loader(params_dict[full_key2], target)
                loaded_params.add(full_key2)
            elif full_key3 in params_dict:
                default_weight_loader(params_dict[full_key3], target)
                loaded_params.add(full_key3)
        
        for name, loaded_weight in weights:
            if "mtp" in name:
                continue
            
            if "language_model" in name:
                continue
            
            if name in params_dict.keys():
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader",
                                        default_weight_loader)
                weight_loader(param, loaded_weight)
                loaded_params.add(name)
            else:
                # logger.warning(f"Parameter {name} not found in params_dict")
                pass
            
        for i, block in enumerate(self.blocks):
            block.attn.qkv.weight.data = block.attn.qkv.weight.data.reshape(3, self.num_heads, -1, self.hidden_size).permute(1, 0, 2, 3).reshape(-1, self.hidden_size)
            block.attn.qkv.bias.data = block.attn.qkv.bias.data.reshape(3, self.num_heads, -1).permute(1, 0, 2).reshape(-1,)
        # print(f"loaded_params={loaded_params}, len={len(loaded_params)}")
        # self.patch_embed.conv3d_bias = self.patch_embed.proj.bias.to(torch.bfloat16).clone()
        # self.patch_embed.proj.bias = None
        return loaded_params


class TxQwen3_VisionRotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor  # fix linting for `register_buffer`

    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.theta = theta
        # cos_cache, sin_cache = self.compute_cache(8192)
        # self.register_buffer("cos", cos_cache, persistent=False)
        # self.register_buffer("sin", sin_cache, persistent=False)
        self.cos = nn.Parameter(torch.ones([8192, self.dim // 2]), requires_grad=False)
        self.sin = nn.Parameter(torch.ones([8192, self.dim // 2]), requires_grad=False)

    def forward(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.cos, self.sin
    
    def compute_cache(self, max_seqlen: int) -> torch.Tensor:
        inv_freq = 1.0 / (self.theta ** (torch.arange(0, self.dim, 2, dtype=torch.float) / self.dim))
        seq = torch.arange(max_seqlen, device=inv_freq.device, dtype=inv_freq.dtype)
        freqs = torch.outer(seq, inv_freq)
        # 全维度频率：有问题，还是按照源码的半维度freq取cache，后面在forward中cat拼回来
        # freqs = torch.cat((freqs, freqs), dim=-1)
        cos_cache = freqs.cos()
        sin_cache = freqs.sin()
        return cos_cache, sin_cache

class Qwen3_VisionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_hidden_dim: int,
        act_fn: Callable[[torch.Tensor], torch.Tensor] = F.silu,
        norm_layer: Callable[[int], nn.Module] | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        pretraining_tp: int = 1
    ) -> None:
        super().__init__()
        if norm_layer is None:
            norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.norm1 = norm_layer(dim)
        self.norm2 = norm_layer(dim)
        self.attn = TxQwen3_VisionAttention(
            embed_dim=dim,
            num_heads=num_heads,
            projection_size=dim,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
            pretraining_tp=pretraining_tp
            
        )
        self.mlp = TxQwen3_VisionMLP(
            dim,
            mlp_hidden_dim,
            act_fn=act_fn,
            bias=True,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
            pretraining_tp=pretraining_tp
        )

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb_cos: torch.Tensor,
        rotary_pos_emb_sin: torch.Tensor,
        max_seqlen: torch.Tensor,  # Only used for Flash Attention
        sequence_lengths: torch.Tensor,  # Only used for FlashInfer CuDNN backend
    ) -> torch.Tensor:
        # tensor_to_bin(x, "/login_home/tianyang/code/tx_torch_mlir/input.pt", "/login_home/tianyang/code/tx_torch_mlir/input.bin")
        x = x + self.attn(
            self.norm1(x),
            cu_seqlens=cu_seqlens,
            rotary_pos_emb_cos=rotary_pos_emb_cos,
            rotary_pos_emb_sin=rotary_pos_emb_sin,
            max_seqlen=max_seqlen,
            sequence_lengths=sequence_lengths,
        )

        x = x + self.mlp(self.norm2(x))
        return x

class Qwen3_VisionPatchEmbed(nn.Module):
    def __init__(
        self,
        patch_size: int = 14,
        temporal_patch_size: int = 2,
        in_channels: int = 3,
        hidden_size: int = 1152,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.hidden_size = hidden_size
        self.conv3d_bias = None

        kernel_size = (temporal_patch_size, patch_size, patch_size)
        self.proj = nn.Conv3d(
            in_channels,
            hidden_size,
            kernel_size=kernel_size,
            stride=kernel_size,
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L, C = x.shape
        x = x.view(L, -1, self.temporal_patch_size, self.patch_size, self.patch_size)
        x = self.proj(x).view(L, self.hidden_size)
        # x = self.proj(x)
        # x = x + self.conv3d_bias.view(1, -1, 1, 1, 1)
        # x = x.view(L, self.hidden_size)
        return x

class TxQwen3_VisionMLP(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        bias: bool = False,
        act_fn: Callable[[torch.Tensor], torch.Tensor] = F.silu,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        pretraining_tp: int = 1
    ):
        super().__init__()
        self.pretraining_tp = pretraining_tp
        self.linear_fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.linear_fc2 = nn.Linear(hidden_features, in_features, bias=bias)
        self.act_fn = act_fn
        self.hidden_size = hidden_features

    def forward(self, x: torch.Tensor):
        if self.pretraining_tp > 1:
            slice = self.hidden_size // self.pretraining_tp
            up_proj_slices = torch.ops.rpu.split_op(self.linear_fc1.weight, slice, dim=0)
            up_bias_slices = torch.ops.rpu.split_op(self.linear_fc1.bias, slice, dim=0)
            down_proj_slices = torch.ops.rpu.split_op(self.linear_fc2.weight, slice, dim=1)
            up_proj = [F.linear(x, up_proj_slices[i], bias = up_bias_slices[i]) for i in range(self.pretraining_tp)]
            intermediate_states = [self.act_fn(up_proj[i]) for i in range(self.pretraining_tp)]
            down_proj = [F.linear(intermediate_states[i], down_proj_slices[i], bias = None) for i in range(self.pretraining_tp)]
            
            mlp_output = torch.ops.rpu.reduce_sum_op(down_proj, self.pretraining_tp)
            mlp_output = mlp_output + self.linear_fc2.bias
        else:
            mlp_output = self.linear_fc2(self.act_fn(self.linear_fc1(x)))
        return mlp_output
    
    
class TxQwen3_VisionPatchMerger(nn.Module):
    def __init__(
        self,
        d_model: int,
        context_dim: int,
        norm_layer: Callable[[int], nn.Module] | None = None,
        spatial_merge_size: int = 2,
        use_postshuffle_norm: bool = False,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        pretraining_tp: int = 1
    ) -> None:
        super().__init__()
        self.pretraining_tp = pretraining_tp
        self.hidden_size = context_dim * (spatial_merge_size**2)

        self.use_postshuffle_norm = use_postshuffle_norm
        if self.use_postshuffle_norm:
            context_dim = self.hidden_size

        if norm_layer is None:
            norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.norm = norm_layer(context_dim)
        self.linear_fc1 = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        self.act_fn = nn.GELU()
        self.linear_fc2 = nn.Linear(self.hidden_size, d_model, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_postshuffle_norm:
            x = self.norm(x.view(-1, self.hidden_size))
        else:
            x = self.norm(x).view(-1, self.hidden_size)

        if self.pretraining_tp > 1:
            slice = self.hidden_size // self.pretraining_tp
            up_proj_slices = torch.ops.rpu.split_op(self.linear_fc1.weight, slice, dim=0)
            up_bias_slices = torch.ops.rpu.split_op(self.linear_fc1.bias, slice, dim=0)
            down_proj_slices = torch.ops.rpu.split_op(self.linear_fc2.weight, slice, dim=1)
            up_proj = [F.linear(x, up_proj_slices[i], bias = up_bias_slices[i]) for i in range(self.pretraining_tp)]
            intermediate_states = [self.act_fn(up_proj[i]) for i in range(self.pretraining_tp)]
            down_proj = [F.linear(intermediate_states[i], down_proj_slices[i], bias = None) for i in range(self.pretraining_tp)]
            
            mlp_output = torch.ops.rpu.reduce_sum_op(down_proj, self.pretraining_tp)
            mlp_output = mlp_output + self.linear_fc2.bias
        else:
            mlp_output = self.linear_fc2(self.act_fn(self.linear_fc1(x)))
        
        return mlp_output
    
    
class TxQwen3_VisionAttention(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        projection_size: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        pretraining_tp: int = 1
    ) -> None:
        super().__init__()
        # Per attention head and per partition values.
        self.pretraining_tp = pretraining_tp # config.pretraining_tp 
        self.hidden_size = projection_size
        self.head_dim = projection_size // num_heads
        self.num_heads = num_heads
        self.qkv = nn.Linear(self.hidden_size, self.hidden_size * 3, bias=True)
        self.proj = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        self.scaling = self.head_dim**-0.5

        # self.qkv.weight.data = self.qkv.weight.data.reshape(3, self.num_heads, -1, self.hidden_size).permute(1, 0, 2, 3).reshape(-1, self.hidden_size)
        # self.qkv.bias.data = self.qkv.bias.data.reshape(3, self.num_heads, -1).permute(1, 0, 2).reshape(-1,)
        # self.move_qkv = False
        # before exchange weight
        # 
        # x = self.qkv(x)
        # x = x.view(-1, 3, self.num_heads, self.head_dim)
        # q, k, v = x.transpose(0, 1).unbind(dim=0)

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb_cos: torch.Tensor,
        rotary_pos_emb_sin: torch.Tensor,
        max_seqlen: torch.Tensor,  # Only used for Flash Attention
        sequence_lengths: torch.Tensor,  # Only used for FlashInfer CuDNN backend
    ) -> torch.Tensor:
        if self.pretraining_tp > 1:
            slice =  (self.num_heads * 3 * self.head_dim) // self.pretraining_tp
            qkv_slices = torch.ops.rpu.split_op(self.qkv.weight, slice, dim=0)
            qkv_bias_slices = torch.ops.rpu.split_op(self.qkv.bias, slice, dim=0)

            seq_length = x.shape[0]
            qkv_states = [F.linear(x, qkv_slices[i], qkv_bias_slices[i]).reshape(seq_length, -1, 3, self.head_dim).permute(2, 0, 1, 3).unbind(0) for i in range(self.pretraining_tp)]

            # cos, sin = rotary_pos_emb_cos, rotary_pos_emb_sin
            cos = rotary_pos_emb_cos.unsqueeze(0)
            sin = rotary_pos_emb_sin.unsqueeze(0)

            query_states = [torch.ops.rpu.apply_rotary_pos_op(qkv_states[i][0].unsqueeze(0), cos, sin) for i in range(self.pretraining_tp)]
            key_states = [torch.ops.rpu.apply_rotary_pos_op(qkv_states[i][1].unsqueeze(0), cos, sin) for i in range(self.pretraining_tp)]
            
            query_states = [query_states[i].squeeze(0).transpose(0, 1) for i in range(self.pretraining_tp)]
            key_states = [key_states[i].squeeze(0).transpose(0, 1) for i in range(self.pretraining_tp)]
            value_states = [qkv_states[i][2].transpose(0, 1) for i in range(self.pretraining_tp)]

            attn_weights = [torch.matmul(query_states[i], key_states[i].transpose(1, 2)) * self.scaling for i in range(self.pretraining_tp)]
            attn_weights = [nn.functional.softmax(attn_weights[i], dim=-1, dtype=query_states[i].dtype) for i in range(self.pretraining_tp)]
            attn_output = [torch.matmul(attn_weights[i], value_states[i]) for i in range(self.pretraining_tp)]
            attn_output = [attn_output[i].transpose(0, 1) for i in range(self.pretraining_tp)]
            attn_output = [attn_output[i].reshape(seq_length, 1, -1) for i in range(self.pretraining_tp)]

            proj_slices = torch.ops.rpu.split_op(self.proj.weight, (self.num_heads * self.head_dim) // self.pretraining_tp, dim=1)

            attn_output = [F.linear(attn_output[i], proj_slices[i], bias=None) for i in range(self.pretraining_tp)]
            attn_output = torch.ops.rpu.reduce_sum_op(attn_output, self.pretraining_tp)
            attn_output = attn_output + self.proj.bias
        else:
            x = self.qkv(x)
            q, k, v = x.view(-1, self.num_heads, 3, self.head_dim).permute(2, 0, 1, 3).unbind(dim=0)
            q = q.unsqueeze(0)
            k = k.unsqueeze(0)
            rotary_pos_emb_cos = rotary_pos_emb_cos.unsqueeze(0)
            rotary_pos_emb_sin = rotary_pos_emb_sin.unsqueeze(0)
            q = torch.ops.rpu.apply_rotary_pos_op(q, rotary_pos_emb_cos, rotary_pos_emb_sin)
            k = torch.ops.rpu.apply_rotary_pos_op(k, rotary_pos_emb_cos, rotary_pos_emb_sin)
            q = q.squeeze(0)
            k = k.squeeze(0)
            query_states = q.transpose(0, 1)
            key_states = k.transpose(0, 1)
            value_states = v.transpose(0, 1)
            
            attn_weights = torch.matmul(query_states, key_states.transpose(1, 2)) * self.scaling
            attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=query_states.dtype)
            attn_output = torch.matmul(attn_weights, value_states)
            attn_output = attn_output.transpose(0, 1)
            
            attn_output = attn_output.reshape(-1, 1, self.num_heads * self.head_dim)
            
            attn_output = self.proj(attn_output)
        
        return attn_output