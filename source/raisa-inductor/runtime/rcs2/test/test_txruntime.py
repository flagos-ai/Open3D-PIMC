# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Python counterpart of test/test_engine.cpp.

Mirrors the canonical Engine flow:
  1. stream_create
  2. module_load(path)       (the base oplib, loaded by the user up-front)
  3. Engine(model_path)
  4. malloc + memcpy (H2D) for inputs
  5. Engine.launch
  6. memcpy (D2H) of outputs
  7. Software FP16 decode + numerical check
  8. Cleanup: free, stream_destroy, module_unload

Run with:
    cd runtime/rcs2 && PYTHONPATH=build python test/test_txruntime.py
"""

import os
import struct
import sys

import txruntime

# ---- Paths ------------------------------------------------------------------
ARTIFACT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifact-add")
OPLIB_PATH = os.path.join(ARTIFACT_DIR, "librcs2_oplib.so")
KERNEL_PATH = os.path.join(ARTIFACT_DIR, "kernel.so")

# ---- FP16 <-> FP32 software decode (port of f16_to_fp32_software in
#      test/test_engine.cpp:13-41) -------------------------------------------
def f16_to_fp32(h: int) -> float:
    """Decode a 16-bit IEEE 754 half-precision value to a Python float."""
    sign = (h & 0x8000) << 16
    exp = (h & 0x7C00) >> 10
    mant = h & 0x03FF
    if exp == 0:
        if mant != 0:
            # subnormal: renormalize
            exp = 127 - 15 + 1
            while (mant & 0x0400) == 0:
                mant <<= 1
                exp -= 1
            mant &= 0x03FF
            bits = sign | (exp << 23) | (mant << 13)
        else:
            bits = sign
    elif exp == 31:
        bits = sign | (0xFF << 23) | (mant << 13)
    else:
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def _make_fp16_pattern(seed: int) -> int:
    """Reproduce the test_engine.cpp:99-100 pattern: exponent=15, mantissa=rand()."""
    # Python's random isn't bit-deterministic across runs; we use a simple LCG
    # seeded by the caller to mirror std::rand()'s behavior enough for testing.
    return (15 << 10) | (seed & 0x3FF)


# ---- Tests ------------------------------------------------------------------
def test_memcpy_round_trip() -> None:
    """A 256-byte H2D/D2H round-trip must be byte-exact."""
    print("[ RUN  ] test_memcpy_round_trip")
    N = 256
    dev = txruntime.malloc(N)
    try:
        host = bytes([0xAB] * N)
        txruntime.memcpy(dev, host, N, txruntime.memcpy_host_to_device)
        back = bytearray(N)
        txruntime.memcpy(back, dev, N, txruntime.memcpy_device_to_host)
        assert bytes(back) == host, "byte mismatch in H2D/D2H round-trip"
    finally:
        txruntime.free(dev)
    print("[  OK  ] test_memcpy_round_trip")


def test_kernel_launch_add() -> None:
    """FP16 elementwise add: out[i] ~= in0[i] + in1[i] (matches test_engine.cpp)."""
    print("[ RUN  ] test_kernel_launch_add")
    if not (os.path.exists(OPLIB_PATH) and os.path.exists(KERNEL_PATH)):
        print(
            "[ SKIP ] test_kernel_launch_add — build artifacts first via:\n"
            "        cd runtime/rcs2 && bash scripts/compile.sh test/artifact-add"
        )
        return

    N_ELEMS = 2 * 4
    N_BYTES = N_ELEMS * 2  # uint16 each

    base_module = txruntime.module_load(OPLIB_PATH)

    stream = txruntime.stream_create()
    try:
        engine = txruntime.Engine(ARTIFACT_DIR)

        in0_dev = txruntime.malloc(N_BYTES)
        in1_dev = txruntime.malloc(N_BYTES)
        out_dev = txruntime.malloc(N_BYTES)
        try:
            # Reproduce test_engine.cpp:99-100 host payloads.
            in0_words = [_make_fp16_pattern(0xC0FFEE + i) for i in range(N_ELEMS)]
            in1_words = [_make_fp16_pattern(0xDEADBE ^ (i * 31)) for i in range(N_ELEMS)]
            in0_host = struct.pack(f"<{N_ELEMS}H", *in0_words)
            in1_host = struct.pack(f"<{N_ELEMS}H", *in1_words)

            txruntime.memcpy(in0_dev, in0_host, N_BYTES, txruntime.memcpy_host_to_device)
            txruntime.memcpy(in1_dev, in1_host, N_BYTES, txruntime.memcpy_host_to_device)

            in0_t = txruntime.Tensor(addr=in0_dev, shape=[2, 4], dtype=txruntime.Dtype.float16)
            in1_t = txruntime.Tensor(addr=in1_dev, shape=[2, 4], dtype=txruntime.Dtype.float16)
            out_t = txruntime.Tensor(addr=out_dev, shape=[2, 4], dtype=txruntime.Dtype.float16)

            engine.launch([in0_t, in1_t], [out_t], stream)

            back = bytearray(N_BYTES)
            txruntime.memcpy(back, out_dev, N_BYTES, txruntime.memcpy_device_to_host)
            out_words = struct.unpack(f"<{N_ELEMS}H", bytes(back))

            for i in range(N_ELEMS):
                ref = f16_to_fp32(in0_words[i]) + f16_to_fp32(in1_words[i])
                got = f16_to_fp32(out_words[i])
                assert abs(got - ref) < 5e-3, (
                    f"element {i}: got {got} expected {ref} (in0={in0_words[i]:#06x} "
                    f"in1={in1_words[i]:#06x} out={out_words[i]:#06x})"
                )
        finally:
            txruntime.free(in0_dev)
            txruntime.free(in1_dev)
            txruntime.free(out_dev)
    finally:
        txruntime.stream_destroy(stream)
        txruntime.module_unload(base_module)
    print("[  OK  ] test_kernel_launch_add")


if __name__ == "__main__":
    test_memcpy_round_trip()
    test_kernel_launch_add()
    print("OK")
