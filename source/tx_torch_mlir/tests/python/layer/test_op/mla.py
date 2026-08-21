import torch
import math
from typing import List
from dataclasses import dataclass, field
from utils import BaseTestOp, BaseOpConfig
import torch_mlir.layer.tx_ops
from torch_mlir.model.tx8_quant import TxLinear


@dataclass
class MLAConfig(BaseOpConfig):
    lshape: List[int]
    dtype: str = "float16"
    seed: int = 0
    input_range: float = 0.05
    num_blocks: int = 256
    block_size: int = 512
    q_lora_rank: int = 1536
    num_attention_heads: int = 128
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64
    kv_lora_rank: int = 512
    v_head_dim: int = 0
    max_seq_len: int = 131072
    rms_norm_eps: float = 1e-6
    tp: int = 1
    chip_num: list[int] = field(default_factory=list)


class TestMLA(BaseTestOp):
    CONFIG_CLS = MLAConfig

    def __init__(self, config, show=False):
        super().__init__(config, show)

    def _init_txlinear_weights(self, layer: TxLinear, seed: int, scale: float = 0.02):
        torch.manual_seed(int(seed))
        w = layer.weight
        w.uniform_(-scale, scale)
        if getattr(layer, "bias", None) is not None:
            layer.bias.zero_()

    def _init_params(self):
        if not isinstance(self.config, MLAConfig):
            cfg_dict = (
                self.config.to_dict()
                if hasattr(self.config, "to_dict")
                else vars(self.config)
            )
            self.config = MLAConfig.from_dict(cfg_dict)

        cfg = self.config
        torch.manual_seed(int(cfg.seed))

        dtype_map = {
            "float16": torch.float16,
            "float32": torch.float32,
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
        }
        self.target_dtype = dtype_map.get(cfg.dtype, torch.float16)

        self.batch_size = int(cfg.lshape[0])
        assert self.batch_size == 1

        self.seq_len = int(cfg.lshape[1])
        self.hidden_size = int(cfg.lshape[2])

        self.num_blocks = int(cfg.num_blocks)
        self.block_size = int(cfg.block_size)

        self.num_heads = int(cfg.num_attention_heads)
        self.tp = int(getattr(cfg, "tp", 1))
        assert self.tp >= 1
        assert self.num_heads % self.tp == 0
        self.heads_per_tp = self.num_heads // self.tp

        self.q_lora_rank = int(cfg.q_lora_rank)
        self.kv_lora_rank = int(cfg.kv_lora_rank)
        self.qk_nope_head_dim = int(cfg.qk_nope_head_dim)
        self.qk_rope_head_dim = int(cfg.qk_rope_head_dim)
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim

        vhd = int(getattr(cfg, "v_head_dim", 0))
        self.v_head_dim = vhd if vhd > 0 else self.qk_nope_head_dim

        self.rms_norm_eps = float(cfg.rms_norm_eps)
        self.scaling = 1.0 / math.sqrt(self.qk_head_dim)

        self.q_a_proj = TxLinear(
            self.hidden_size,
            self.q_lora_rank,
            bias=False,
            params_dtype=self.target_dtype,
            pretraining_tp=1,
            tp_dim=0,
            prefix="mla.q_a_proj",
        )
        self.q_b_proj = TxLinear(
            self.q_lora_rank,
            self.num_heads * self.qk_head_dim,
            bias=False,
            params_dtype=self.target_dtype,
            pretraining_tp=self.tp,
            tp_dim=0,
            prefix="mla.q_b_proj",
        )
        self.kv_a_proj_with_mqa = TxLinear(
            self.hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=False,
            params_dtype=self.target_dtype,
            pretraining_tp=1,
            tp_dim=0,
            prefix="mla.kv_a_proj_with_mqa",
        )
        self.wkv_b1 = TxLinear(
            self.qk_nope_head_dim,
            self.kv_lora_rank,
            bias=False,
            params_dtype=self.target_dtype,
            pretraining_tp=self.tp,
            tp_dim=0,
            prefix="mla.wkv_b1",
            num_heads=self.num_heads,
        )
        self.wkv_b2 = TxLinear(
            self.kv_lora_rank,
            self.v_head_dim,
            bias=False,
            params_dtype=self.target_dtype,
            pretraining_tp=self.tp,
            tp_dim=0,
            prefix="mla.wkv_b2",
            num_heads=self.num_heads,
        )
        self.o_proj = TxLinear(
            self.num_heads * self.v_head_dim,
            self.hidden_size,
            bias=False,
            params_dtype=self.target_dtype,
            pretraining_tp=self.tp,
            tp_dim=1,
            prefix="mla.o_proj",
        )

        self.wkv_b1_slicing = self.num_heads // self.tp
        self.wkv_b2_slicing = self.num_heads // self.tp
        self.q_slicing = (self.num_heads * self.qk_head_dim) // self.tp
        self.o_input_slicing = (self.num_heads * self.v_head_dim) // self.tp

        base = int(cfg.seed) + 123
        self._init_txlinear_weights(self.q_a_proj, base + 1)
        self._init_txlinear_weights(self.q_b_proj, base + 2)
        self._init_txlinear_weights(self.kv_a_proj_with_mqa, base + 3)
        self._init_txlinear_weights(self.wkv_b1, base + 4)
        self._init_txlinear_weights(self.wkv_b2, base + 5)
        self._init_txlinear_weights(self.o_proj, base + 6)

    def _create_weights(self):
        cfg = self.config
        in_dtype = self.get_input_dtypes()[0]

        self.q_norm_weight = torch.nn.Parameter(
            torch.ones((int(cfg.q_lora_rank),), dtype=in_dtype),
            requires_grad=False,
        )
        self.register_parameter("q_norm_weight", self.q_norm_weight)

        self.kv_norm_weight = torch.nn.Parameter(
            torch.ones((int(cfg.kv_lora_rank),), dtype=in_dtype),
            requires_grad=False,
        )
        self.register_parameter("kv_norm_weight", self.kv_norm_weight)

    def gen_input_data(self) -> List[torch.Tensor]:
        cfg = self.config
        dtype = self.get_input_dtypes()[0]

        amp = float(getattr(cfg, "input_range", 0.05))
        if amp <= 0:
            amp = 0.05
        amp = min(0.05, amp)

        hidden_states = torch.empty(tuple(cfg.lshape), dtype=dtype).uniform_(-amp, amp)
        cos = torch.empty((cfg.lshape[1], self.qk_rope_head_dim), dtype=dtype).uniform_(
            -1.0, 1.0
        )
        sin = torch.empty((cfg.lshape[1], self.qk_rope_head_dim), dtype=dtype).uniform_(
            -1.0, 1.0
        )

        k_rope_cache = torch.zeros(
            (self.num_blocks, self.block_size, self.qk_rope_head_dim), dtype=dtype
        )
        kv_cache = torch.zeros(
            (self.num_blocks, self.block_size, self.kv_lora_rank), dtype=dtype
        )

        cache_loc = torch.arange(self.seq_len, dtype=torch.int64).unsqueeze(0)
        seq_lens = torch.full((self.batch_size, 1), self.seq_len, dtype=torch.int64)
        q_lens = torch.full((self.batch_size, 1), self.seq_len, dtype=torch.int64)

        block_tables = torch.zeros(
            (self.batch_size, self.num_blocks), dtype=torch.int64
        )
        block_num = (self.seq_len - 1) // self.block_size + 1
        for j in range(int(block_num)):
            block_tables[0, j] = j + 1

        return [
            hidden_states,
            cos,
            sin,
            k_rope_cache,
            kv_cache,
            cache_loc,
            q_lens,
            seq_lens,
            block_tables,
        ]

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        hidden_states = inputs[0]
        cos = inputs[1]
        sin = inputs[2]
        k_rope_cache = inputs[3]
        kv_cache = inputs[4]
        cache_loc = inputs[5]
        q_lens = inputs[6]
        seq_lens = inputs[7]
        block_tables = inputs[8]

        batch_size = self.batch_size
        seqlen = self.seq_len

        if self.tp > 1:
            q_down = self.q_a_proj(hidden_states)
            q_down = torch.ops.rpu.rms_norm_op(
                q_down, self.q_norm_weight, self.rms_norm_eps
            )

            q_b_args = self.q_b_proj.get_slice_args(slice_size=self.q_slicing)
            q_multihead = [self.q_b_proj(q_down, **q_b_args[i]) for i in range(self.tp)]

            q = [
                q_multihead[i].view(batch_size, seqlen, -1, self.qk_head_dim)
                for i in range(self.tp)
            ]
            q_nope = [q[i][..., : self.qk_nope_head_dim] for i in range(self.tp)]
            q_rope = [
                q[i][..., self.qk_nope_head_dim :].permute(0, 2, 1, 3)
                for i in range(self.tp)
            ]
            q_rope = [
                torch.ops.rpu.apply_rotary_pos_op(q_rope[i], cos, sin)
                for i in range(self.tp)
            ]

            kv_combine = self.kv_a_proj_with_mqa(hidden_states)
            kv = kv_combine[..., : self.kv_lora_rank]
            kv = torch.ops.rpu.rms_norm_op(kv, self.kv_norm_weight, self.rms_norm_eps)
            k_rope = kv_combine[..., self.kv_lora_rank :].unsqueeze(1)
            k_rope = torch.ops.rpu.apply_rotary_pos_op(k_rope, cos, sin).squeeze(1)

            wkv_b1_args = self.wkv_b1.get_slice_args(slice_size=self.wkv_b1_slicing)
            q_nope = [
                self.wkv_b1(q_nope[i].permute(0, 2, 1, 3), **wkv_b1_args[i])
                for i in range(self.tp)
            ]

            torch.ops.rpu.set_paged_kv_op(k_rope_cache, k_rope, cache_loc, q_lens)
            torch.ops.rpu.set_paged_kv_op(kv_cache, kv, cache_loc, q_lens)

            attn_output = [
                torch.ops.rpu.paged_mla_attention_op(
                    q_rope[i],
                    q_nope[i],
                    k_rope_cache,
                    kv_cache,
                    block_tables,
                    seq_lens,
                    q_lens,
                    self.scaling,
                )
                for i in range(self.tp)
            ]

            attn_output = [
                attn_output[i]
                .view(batch_size, seqlen, -1, self.kv_lora_rank)
                .permute(0, 2, 1, 3)
                for i in range(self.tp)
            ]

            wkv_b2_args = self.wkv_b2.get_slice_args(slice_size=self.wkv_b2_slicing)
            attn_output = [
                self.wkv_b2(attn_output[i], **wkv_b2_args[i])
                .permute(0, 2, 1, 3)
                .reshape(batch_size, seqlen, -1)
                for i in range(self.tp)
            ]

            o_args = self.o_proj.get_slice_args(slice_size=self.o_input_slicing)
            out_parts = [
                self.o_proj(attn_output[i], **o_args[i]) for i in range(self.tp)
            ]
            return (
                torch.ops.rpu.reduce_sum_op(out_parts, self.tp),
                kv_cache,
                k_rope_cache,
            )
        else:
            q_down = self.q_a_proj(hidden_states)
            q_down = torch.ops.rpu.rms_norm_op(
                q_down, self.q_norm_weight, self.rms_norm_eps
            )

            kv_combine = self.kv_a_proj_with_mqa(hidden_states)
            kv = kv_combine[..., : self.kv_lora_rank]
            kv = torch.ops.rpu.rms_norm_op(kv, self.kv_norm_weight, self.rms_norm_eps)
            k_rope = kv_combine[..., self.kv_lora_rank :].unsqueeze(1)
            k_rope = torch.ops.rpu.apply_rotary_pos_op(k_rope, cos, sin).squeeze(1)

            torch.ops.rpu.set_paged_kv_op(k_rope_cache, k_rope, cache_loc, q_lens)
            torch.ops.rpu.set_paged_kv_op(kv_cache, kv, cache_loc, q_lens)

            q_multihead = self.q_b_proj(q_down)
            q = q_multihead.view(batch_size, seqlen, self.num_heads, self.qk_head_dim)
            q_nope = q[..., : self.qk_nope_head_dim]
            q_rope = q[..., self.qk_nope_head_dim :].permute(0, 2, 1, 3)
            q_rope = torch.ops.rpu.apply_rotary_pos_op(q_rope, cos, sin)

            q_nope_kv = self.wkv_b1(q_nope.permute(0, 2, 1, 3))

            attn_output = torch.ops.rpu.paged_mla_attention_op(
                q_rope,
                q_nope_kv,
                k_rope_cache,
                kv_cache,
                block_tables,
                seq_lens,
                q_lens,
                self.scaling,
            )

            attn_output = attn_output.view(
                batch_size, seqlen, self.num_heads, self.kv_lora_rank
            ).permute(0, 2, 1, 3)
            attn_output = (
                self.wkv_b2(attn_output)
                .permute(0, 2, 1, 3)
                .reshape(batch_size, seqlen, self.num_heads * self.v_head_dim)
            )
            return (self.o_proj(attn_output), kv_cache, k_rope_cache)

    @classmethod
    def create_test_cases(cls) -> List[MLAConfig]:
        return [
            MLAConfig(
                lshape=[1, 2, 64],
                q_lora_rank=16,
                num_attention_heads=32,
                qk_nope_head_dim=8,
                qk_rope_head_dim=64,
                kv_lora_rank=16,
                v_head_dim=8,
                dtype="float16",
                tp=1,
                input_range=0.05,
                chip_num=[1, 1],
            ),
            MLAConfig(
                lshape=[1, 2, 64],
                q_lora_rank=16,
                num_attention_heads=32,
                qk_nope_head_dim=8,
                qk_rope_head_dim=64,
                kv_lora_rank=16,
                v_head_dim=8,
                dtype="float16",
                tp=2,
                input_range=0.05,
                chip_num=[1, 2],
            ),
        ]
