#include "main.h"

uint32_t kcore_op_limit = INT32_MAX;

G_SHAPE  main_gshape_buf[3] = {0}; // Gmem上的数据shape
L_SHAPE  main_l1shape_buf[5] = {0};   // 每个tile的n3d上的数据shape
L_SHAPE  main_l0shape_buf[7] = {0};   // 每个tile的spm上的数据shape

uint64_t main_param_gaddr;   // 静态参数的Gmem地址，host申请
uint64_t main_imm_gaddr;     // 中间层临时存储的Gmem地址，host申请

uint64_t main_in_addr[2];   // 输入地址, gmem或者l1地址(l1常驻)
uint64_t main_out_addr[1];  // 输出地址, gmem或者l1地址(l1常驻)

uint64_t main_imm_l1addr   = 0x100000000 + 0x1000000;  // 地址预设N是3D基地址 + 偏移16MB
uint64_t main_param_l1addr = 0x100000000 + 0x9000000;  // 地址预设是N3D基地址 + 偏移128+16MB

uint32_t chip_id_x = 0;
uint32_t chip_id_y = 0;
uint32_t die_id    = 0;
uint32_t tile_id   = 0;

#include "../stream.inc"

void init_gshape(void *arg) {
    D_BootParamTensorInfo *info = NULL;
    info              = (D_BootParamTensorInfo *)((char *)arg + sizeof(D_BootParamHead) + sizeof(D_BootParamTensorInfo) * 0);
    main_gshape_buf[0].dim      = info->dim;
    main_gshape_buf[0].shape[0] = info->shape[0];
    main_gshape_buf[0].shape[1] = info->shape[1];
    info              = (D_BootParamTensorInfo *)((char *)arg + sizeof(D_BootParamHead) + sizeof(D_BootParamTensorInfo) * 1);
    main_gshape_buf[1].dim      = info->dim;
    main_gshape_buf[1].shape[0] = info->shape[0];
    main_gshape_buf[1].shape[1] = info->shape[1];
}

void update_out_gshape(void *arg) {
    D_BootParamTensorInfo *info = NULL;
    info              = (D_BootParamTensorInfo *)((char *)arg + sizeof(D_BootParamHead) + sizeof(D_BootParamTensorInfo) * 2);
    info->dim      = main_gshape_buf[2].dim;
    info->shape[0] = main_gshape_buf[2].shape[0];
    info->shape[1] = main_gshape_buf[2].shape[1];
}

void init_addr(void *arg) {
    D_BootParamHead    *head = (D_BootParamHead *)arg;
    D_BootParamTensorInfo *info = NULL;
    info              = (D_BootParamTensorInfo *)((char *)arg + sizeof(D_BootParamHead) + sizeof(D_BootParamTensorInfo) * 0);
    main_in_addr[0]  = info->addr[tile_id];
    info              = (D_BootParamTensorInfo *)((char *)arg + sizeof(D_BootParamHead) + sizeof(D_BootParamTensorInfo) * 1);
    main_in_addr[1]  = info->addr[tile_id];
    info              = (D_BootParamTensorInfo *)((char *)arg + sizeof(D_BootParamHead) + sizeof(D_BootParamTensorInfo) * 2);
    main_out_addr[0] = info->addr[tile_id];

    D_BootParamConstInfo *param = (D_BootParamConstInfo *)((char *)arg + sizeof(D_BootParamHead) + sizeof(D_BootParamTensorInfo) * 3);
    main_param_gaddr  = param->addrGmem;
    main_imm_gaddr    = head->gmemImmAddr;
    main_imm_l1addr   = head->l1ImmAddr[tile_id];
}

int main_preload(void *arg) {
    D_BootParamHead      *head  = (D_BootParamHead *)arg;
    D_BootParamConstInfo *param =
    (D_BootParamConstInfo *)((char *)arg + sizeof(D_BootParamHead) +
                      sizeof(D_BootParamTensorInfo) * (head->inputNum + head->outputNum));
    uint64_t     param_hash = param->paramHash;
    table_info_t info       = {0};
    KRT_RETCODE  ret        = krt_constant_query(param_hash, &info);
    if (ret != KRT_SUCCESS) {
         int cur_tile_param_size = param->paramSize - tile_id * param->paramL1Size;
         if (cur_tile_param_size <= 0) {
             cur_tile_param_size = 0;
         } else if (cur_tile_param_size >= param->paramL1Size) {
             cur_tile_param_size = param->paramL1Size;
         }
         info.size = cur_tile_param_size;
         if (krt_constant_create(param_hash, &info) != KRT_SUCCESS) {
             return -1;
         }
         op_preload(main_param_gaddr + tile_id * param->paramL1Size, info.addr, info.size);
    }
    main_param_l1addr = info.addr;
    return 0;
 }

int8_t l0group_0() {
    LOADN3D_PARAM load_0_param;
    load_0_param.temporal_slice[0] = 2;
    load_0_param.temporal_slice[1] = 4;
    main_l1shape_buf[2].shape_l0start[0] = 0;
    main_l1shape_buf[2].shape_l0start[1] = 0;
    LOADN3D_PARAM load_1_param;
    load_1_param.temporal_slice[0] = 2;
    load_1_param.temporal_slice[1] = 4;
    main_l1shape_buf[3].shape_l0start[0] = 0;
    main_l1shape_buf[3].shape_l0start[1] = 0;

    int32_t nh_loop_cnt = 0;
    int8_t nh_loop_done = 0;
    while(!nh_loop_done) {
        nh_loop_done = 1;
        TSR_N3D load_0_tsr_n3d_in0;
        op_init_tsr(&load_0_tsr_n3d_in0, LAYOUT_TENSOR, Fmt_FP16, main_imm_l1addr + 0x00000000, &main_l1shape_buf[2]);
        TSR_SPM load_0_tsr_spm_out0;
        op_init_tsr(&load_0_tsr_spm_out0, LAYOUT_TENSOR, Fmt_FP16, 0x40000000, &main_l0shape_buf[4]);
        op_load_l1_to_l0_tensor(&load_0_param, &load_0_tsr_n3d_in0, &load_0_tsr_spm_out0);

        TSR_N3D load_1_tsr_n3d_in0;
        op_init_tsr(&load_1_tsr_n3d_in0, LAYOUT_TENSOR, Fmt_FP16, main_imm_l1addr + 0x00000040, &main_l1shape_buf[3]);
        TSR_SPM load_1_tsr_spm_out0;
        op_init_tsr(&load_1_tsr_spm_out0, LAYOUT_TENSOR, Fmt_FP16, 0x40020000, &main_l0shape_buf[5]);
        op_load_l1_to_l0_tensor(&load_1_param, &load_1_tsr_n3d_in0, &load_1_tsr_spm_out0);

        ARITH2_PARAM arith_vv_2_param;
        arith_vv_2_param.op_code = CT_ARITHMETIC2_OP_ADD;
        arith_vv_2_param.layout = LAYOUT_TENSOR;
        TSR_SPM arith_vv_2_tsr_spm_in0;
        op_init_tsr(&arith_vv_2_tsr_spm_in0, LAYOUT_TENSOR, Fmt_FP16, 0x40000000, &main_l0shape_buf[4]);
        TSR_SPM arith_vv_2_tsr_spm_in1;
        op_init_tsr(&arith_vv_2_tsr_spm_in1, LAYOUT_TENSOR, Fmt_FP16, 0x40020000, &main_l0shape_buf[5]);
        TSR_SPM arith_vv_2_tsr_spm_out0;
        op_init_tsr(&arith_vv_2_tsr_spm_out0, LAYOUT_TENSOR, Fmt_FP16, 0x40040000, &main_l0shape_buf[6]);
        op_arith_vv(&arith_vv_2_param, &arith_vv_2_tsr_spm_in0, &arith_vv_2_tsr_spm_in1, &arith_vv_2_tsr_spm_out0);

        STOREN3D_PARAM store_3_param;
        TSR_SPM store_3_tsr_spm_in0;
        op_init_tsr(&store_3_tsr_spm_in0, LAYOUT_TENSOR, Fmt_FP16, 0x40040000, &main_l0shape_buf[6]);
        TSR_N3D store_3_tsr_n3d_out0;
        op_init_tsr(&store_3_tsr_n3d_out0, LAYOUT_TENSOR, Fmt_FP16, main_imm_l1addr + 0x00000080, &main_l1shape_buf[4]);
        op_store_l0_to_l1_tensor(&store_3_param, &store_3_tsr_spm_in0, &store_3_tsr_n3d_out0);

        nh_loop_done = load_update_loop_l0group(&load_0_param, &main_l1shape_buf[2], (int32_t[]){1, 0}, 2);
        (void)load_update_loop_l0group(&load_1_param, &main_l1shape_buf[3], (int32_t[]){1, 0}, 2);
        ++nh_loop_cnt;
    }
    return 0;
}

int8_t l1group_0() {
    int first_time  = 1;
    int nh_loop_cnt = -1;
    int nh_done     = 0;
    while (nh_done <= 0) {
        nh_done = (nh_done == 0) ? 1 : 2;
        nh_loop_cnt++;
        first_time = first_time && (nh_loop_cnt == 0);

        LOADGMEM_PARAM load_0_param;
        load_0_param.layout              = LAYOUT_TENSOR;
        load_0_param.spatial_sharding[0] = 1;
        load_0_param.spatial_sharding[1] = 32;
        load_0_param.tile_id_this        = tile_id;
        load_0_param.addr                = main_in_addr[0];
        load_0_param.loop_idx            = nh_loop_cnt;
        load_0_param.execute             = 1;
        load_0_param.temporal_slice[0]   = 2;
        load_0_param.temporal_slice[1]   = 4;
        load_0_param.total_tile_num      = 32;
        load_0_param.dp_inner            = 0;
        TSR_N3D load_0_tsr_n3d_out0;
        op_init_tsr(&load_0_tsr_n3d_out0, LAYOUT_TENSOR, Fmt_FP16, main_imm_l1addr + 0x00000000, &main_l1shape_buf[2]);
        op_load_gmem_to_l1_tensor(&load_0_param, &main_gshape_buf[0], &load_0_tsr_n3d_out0);
        nh_done &= load_update_loop_l1group(&load_0_param, &main_gshape_buf[0], &main_l1shape_buf[2], (int32_t[]){1, 0}, 2);

        LOADGMEM_PARAM load_1_param;
        load_1_param.layout              = LAYOUT_TENSOR;
        load_1_param.spatial_sharding[0] = 1;
        load_1_param.spatial_sharding[1] = 32;
        load_1_param.tile_id_this        = tile_id;
        load_1_param.addr                = main_in_addr[1];
        load_1_param.loop_idx            = nh_loop_cnt;
        load_1_param.execute             = 1;
        load_1_param.temporal_slice[0]   = 2;
        load_1_param.temporal_slice[1]   = 4;
        load_1_param.total_tile_num      = 32;
        load_1_param.dp_inner            = 0;
        TSR_N3D load_1_tsr_n3d_out0;
        op_init_tsr(&load_1_tsr_n3d_out0, LAYOUT_TENSOR, Fmt_FP16, main_imm_l1addr + 0x00000040, &main_l1shape_buf[3]);
        op_load_gmem_to_l1_tensor(&load_1_param, &main_gshape_buf[1], &load_1_tsr_n3d_out0);
        nh_done &= load_update_loop_l1group(&load_1_param, &main_gshape_buf[1], &main_l1shape_buf[3], (int32_t[]){1, 0}, 2);

        l0group_0();

        STOREGMEM_PARAM store_2_param;
        store_2_param.addr = main_out_addr[0];
        TSR_N3D store_2_tsr_n3d_in0;
        op_init_tsr(&store_2_tsr_n3d_in0, LAYOUT_TENSOR, Fmt_FP16, main_imm_l1addr + 0x00000080, &main_l1shape_buf[4]);
        op_store_l1_to_gmem_tensor(&store_2_param, &store_2_tsr_n3d_in0, &main_gshape_buf[2]);

    }
    return 0;
}

int main_subgraph0(void *arg) {
    int gret = 0;

    gret = l1group_0();
    CHECKL1GROUPSTATUS(gret, 0, kcore_op_limit, gfailed);
    Barrier(krt_get_die_id(), krt_get_tile_id());

    update_out_gshape(arg);
    return 0;
gfailed:
    return gret;
}

void simd_main_kernel(void *arg) {
    chip_id_x = (krt_get_chip_id() >> 8) & 0xFF;
    chip_id_y = krt_get_chip_id() & 0xFF;
    die_id    = krt_get_die_id();
    tile_id   = krt_get_die_id() * PER_DIE_COUNT + krt_get_tile_id();
    
    init_gshape(arg);
    init_addr(arg);
    main_preload(arg);
    main_subgraph0(arg);
}

KERNEL_FUNC_EXPORT(simd_main_kernel)

int main(void) {}

