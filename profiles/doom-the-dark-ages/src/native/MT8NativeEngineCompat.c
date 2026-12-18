// Fresh-framework glue for the preserved engine hub capture module (MT8NativeEngine.c).
//
// The preserved engine hub wrappers only become active when a renderer bridge is bound through
// mt8_engine_native_bind_bridge(). The native Metal 4 guest driver records all guest Vulkan commands
// directly, so no bridge is bound and the capture context is never entered. If a replay is ever requested
// without a bridge, fail loudly instead of silently dropping state.
#include <stdint.h>
#include <stdio.h>

int mt8_engine_replay_vulkan_op(uint64_t cmd_handle, int opcode, const uint8_t *payload, uint32_t payload_bytes) {
    (void)cmd_handle;
    (void)payload;
    (void)payload_bytes;
    fprintf(stderr, "[MT8-ENGINE] Vulkan replay requested for opcode %d without a bound engine bridge; "
                    "engine hub capture is unavailable in this build\n", opcode);
    return -1;
}
