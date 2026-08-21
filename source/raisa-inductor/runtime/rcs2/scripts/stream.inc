
enum { Sem_DieSync = 0x10, Sem_DieSyncAck = 0x11, Sem_ChipSync = 0x12, Sem_ChipSyncAck = 0x13 };
void Barrier(uint32_t die_id_this, uint32_t tile_id_this) {
    if (die_id_this == 0 && tile_id_this == 0) {  // Die0的Tile0作为整个Chip中Master
        wait_sync(7, Sem_DieSync);                // 先等Die内的普通tile发起同步请求
        wait_sync(3, Sem_ChipSync);               // 再等其他Die的Master发来同步请求
        for (int die = 1; die <= 3; die++) {
            send_sync(0, 0, die, 0, Sem_ChipSyncAck);  // 给其他Die的Master回复
        }
        for (int tile = 1; tile <= 7; tile++) {
            send_sync(0, 0, die_id_this, tile,
                      Sem_DieSyncAck);  // 给本Die的普通Tile回复
        }
    } else if (tile_id_this == 0) {           // 非Die0的Tile0作为本die的Master
        wait_sync(7, Sem_DieSync);            // 先等Die内的普通tile发起同步请求
        send_sync(0, 0, 0, 0, Sem_ChipSync);  // 给Chip的Master发起同步请求
        wait_sync(1, Sem_ChipSyncAck);        // 等待Chip的Master回复
        for (int tile = 1; tile <= 7; tile++) {
            send_sync(0, 0, die_id_this, tile,
                      Sem_DieSyncAck);  // 给本Die的普通Tile回复
        }
    } else {                                           // 普通Tile
        send_sync(0, 0, die_id_this, 0, Sem_DieSync);  // 给本Die的Master发起同步请求
        wait_sync(1, Sem_DieSyncAck);                  // 等待本Die的Master回复
    }
}

// debug functions
static void wait_cmd_done() {
  while (1) {
    int rd = __builtin_riscv_kcore_wait();
    if (rd == 1) break;
  }
}
static void print(uint64_t addr, int cnt, Data_Format dtype, char *info) {
    wait_cmd_done();
    const uint8_t *ptr = (const uint8_t *)addr;
    printf("%s\n", info);
    for (int i = 0; i < cnt; ++i) {
        if (dtype == Fmt_BF16 || dtype == Fmt_FP16) {
            printf("ok %d ", ((uint16_t *)ptr)[i]);
        } else if (dtype == Fmt_INT32 || dtype == Fmt_UINT32) {
            printf("ok %d ", ((uint32_t *)ptr)[i]);
        } else if (dtype == Fmt_INT64 || dtype == Fmt_UINT64) {
            printf("ok %ld ", ((uint64_t *)ptr)[i]);
        } else if (dtype == Fmt_FP32) {
            printf("ok %.4f ", ((float *)ptr)[i]);
        } else {
            printf("unsupported dtype: %d\n", dtype);
        }
    }
    printf("\n");
}