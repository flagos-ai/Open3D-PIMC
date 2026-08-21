// Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// these definitions must be same with the definitions in tx82-oplib

#ifndef MAX_SHAPE_DIM
#define MAX_SHAPE_DIM (6)
#endif
#ifndef MAX_TILE_NUM
#define MAX_TILE_NUM (32)
#endif
#ifndef MAX_DIE_NUM
#define MAX_DIE_NUM (4)
#endif

typedef enum {
    LAYOUT_Tuple  = 13,
    LAYOUT_TENSOR = 0,  // Flatten tensor for any shape, include vector
    // LAYOUT_NTENSOR = 1,
    LAYOUT_MCxA  = 2,
    LAYOUT_MCxW  = 3,
    LAYOUT_NMCxA = 4,
    LAYOUT_NMCxW = 5,
    LAYOUT_CxA   = 6,
    LAYOUT_CxW   = 7,
    LAYOUT_NCxA  = 8,
    LAYOUT_NCxW  = 9,

    // warning:后续老的Cx跟NCx会移除，NTENSOR还是34标号
    LAYOUT_Cx      = 32 + 1,
    LAYOUT_NTENSOR = 32 + 2,
    LAYOUT_NCx     = 32 + 3,

    LAYOUT_MODE_END = 36
} LayoutMode;

typedef enum {
    MEMORY_SPMA      = 0,
    MEMORY_SPMW      = 1,
    MEMORY_LOCAL_3D  = 2,  // N3D 3DDRAM
    MEMORY_LPDDR     = 3,
    MEMORY_GLOBAL_3D = 4,  // G3D
    MEMORY_MODE_END
} MemoryMode;

typedef struct D_BootParamHead {
    uint32_t maxLen;  // BootParamHead + n * BootParamDyninfo + ParamNum * D_BootParamConstinfo + md5校验（uint64_t）
                      // n = inputnum + outputnum
    uint32_t bootType;
    /*
        0: 正常启动参数
        1: 地址优化启动参数
            思路: 减少in/out的L1地址,输入输出使用D_BootParamTensorOptInfo
                常驻N3D的(除const外，如kvcache，训练权重)，由host(应用侧)分配一个L1GeneralAddr
                编译器测对于这种，也按照统一地址编码来分配偏移
                btw:这样会约束前端的行为
        2: const preload
                Gmem可能很小，需要一次搬运一个tile或者多个tile(单可能不是全部)的权重
                每次配置的param_gaddr都是对应的起始tile的
        3: prefetch n3d常驻数据(从gmem->n3d)
        4: flush n3d常驻数据(从n3d->gmem)
            把preloadop按照loadstore方式生成出来，不用去codegen l0 group了
        5: debug/dump控制，待补充
    */
    uint32_t inputNum;
    uint32_t outputNum;
    uint32_t paramNum;
    uint32_t reverse;

    uint64_t gmemImmSize;
    uint64_t gmemImmAddr;
    uint64_t outputShapeAddr;
    uint64_t l1ImmSize;
    uint64_t l1ImmAddr[MAX_TILE_NUM];  //  128M以内，16M的起始地址, 当imm超标的生活，针对每个tile另外分配当imm
    uint64_t md5sum;
} D_BootParamHead;

typedef struct D_BootParamTensorInfo {
    uint64_t dim;
    uint64_t gaddr;                 // gaddr
    uint64_t addr[MAX_TILE_NUM];    // L1 addr
    uint64_t shape[MAX_SHAPE_DIM];  // L1 shape
} D_BootParamTensorInfo;

typedef struct D_BootParamConstInfo {
    uint64_t addrGmem;
    uint64_t addrL1[MAX_TILE_NUM];  // device
    uint64_t paramSize;
    uint64_t paramL1Size;
    uint64_t paramHash;
} D_BootParamConstInfo;