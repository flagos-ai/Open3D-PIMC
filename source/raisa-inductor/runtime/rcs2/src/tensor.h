// Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

typedef enum Data_Format {
    Fmt_INT8,
    Fmt_INT16,
    Fmt_FP16,
    Fmt_BF16,
    Fmt_INT32,
    Fmt_FP32,
    Fmt_TF32,
    Fmt_BOOL,  // 1/8 BYTE
    Fmt_UINT8,
    Fmt_UINT16,
    Fmt_UINT32,
    Fmt_INT64,
    Fmt_UINT64,
    Fmt_FP8_E4M3,
    Fmt_FP4,
    Fmt_UNUSED,
} txDataType_t;

#ifndef MAX_SHAPE_DIM
#define MAX_SHAPE_DIM (6)
#endif

typedef struct {
    uint64_t dim;
    uint64_t shape[MAX_SHAPE_DIM];
    txDataType_t dtype;
    uint64_t addr;
} txTensor_t;