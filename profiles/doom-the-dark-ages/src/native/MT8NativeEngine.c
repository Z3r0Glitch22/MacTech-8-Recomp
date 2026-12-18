/*
 * V14A158 native engine-call hub overrides (Objective A draw/indirect hubs +
 * Objective B compute hub entry). The preserved generated engine hubs are
 * wrapped, and their Vulkan slot calls (pipeline, descriptor sets, push
 * constants, dynamic state, vertex/index buffers, draw/dispatch) are captured
 * into a compact serialized MT8HubBatch. The final draw/dispatch op hands the
 * aggregate batch to the strict Metal 4 renderer bridge which records ONE
 * native command; captured state is applied immediately before the native M4
 * draw/dispatch encodes. If capture is disabled, overflows or the bridge
 * rejects a batch, pending ops replay in exact original order through the
 * historical renderer procs.
 */
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <stdatomic.h>

#include "rt.h"
#include "MT8NativeHubBatch.h"

extern int mt8_engine_replay_vulkan_op(uint64_t cmdHandle, int opcode, const uint8_t *payload, uint32_t payload_bytes);

_Thread_local int mt8_engine_capture_depth = 0;

static MT8BridgeRecordHubBatchFn g_record_batch_fn = NULL;
static MT8BridgeNoteHubEventFn g_note_event_fn = NULL;
static MT8BridgeGetHubStatsFn g_get_stats_fn = NULL;

int mt8_engine_global_cmd_capture = 0;
static int g_native_enabled = -1;
static int g_native_enabled_value = 0;
static int g_native_cmd_stats_on = 0;
static _Atomic unsigned long long g_native_cmd_ops[64];
static _Atomic unsigned long long g_native_cmd_batches;
static _Atomic unsigned long long g_native_cmd_replays;
static _Atomic unsigned long long g_native_cmd_last_log_ns;

static int mt8_engine_native_is_enabled(void) {
    if (g_native_enabled < 0) {
        const char *v = getenv("MT8_NATIVE_ENGINE_HUBS");
        g_native_enabled_value = (!v || !*v || v[0] != '0') ? 1 : 0;
        g_native_enabled = 1;
    }
    return g_native_enabled_value;
}

void mt8_engine_native_bind_bridge(void *library) {
    if (!library) { return; }
    g_record_batch_fn = (MT8BridgeRecordHubBatchFn)dlsym(library, "mt8_bridge_record_native_hub_batch");
    g_note_event_fn = (MT8BridgeNoteHubEventFn)dlsym(library, "mt8_bridge_note_hub_event");
    g_get_stats_fn = (MT8BridgeGetHubStatsFn)dlsym(library, "mt8_bridge_get_hub_stats");
    const char *gv = getenv("MT8_NATIVE_GLOBAL_CMDS");
    /* V14A163 perf finding: global capture of non-hub commands measured a
     * ~5 ms/frame regression vs V162 under matched interleaved runs
     * (85.30 vs 77.10 ms sustained; MT8_NATIVE_GLOBAL_CMDS=0 gave 79.98 ms).
     * Default OFF preserves V163 candidate performance; opt-in =1 enables
     * global capture and native trace-ray batches for future optimization. */
    int globalRequested = (gv && gv[0] == '1' && gv[1] == '\0');
    /* Preserve MT8_NATIVE_ENGINE_HUBS=0 as the fully selectable historical
     * fallback: global command capture is active only when the hub bridge is
     * available and engine-hub native mode is not explicitly disabled. */
    mt8_engine_global_cmd_capture = (g_record_batch_fn != NULL && globalRequested && mt8_engine_native_is_enabled()) ? 1 : 0;
    const char *sv = getenv("MT8_NATIVE_CMD_STATS");
    g_native_cmd_stats_on = (sv && sv[0] == '1' && sv[1] == '\0') ? 1 : 0;
    fprintf(stderr, "[MT8-ENGINE] native hub bridge record=%d note=%d stats=%d enabled=%d global_cmds=%d\n",
            g_record_batch_fn != NULL, g_note_event_fn != NULL, g_get_stats_fn != NULL,
            mt8_engine_native_is_enabled(), mt8_engine_global_cmd_capture);
}

int mt8_engine_native_bridge_ready(void) {
    return g_record_batch_fn != NULL;
}

uint64_t mt8_engine_native_get_stats(char *out, size_t cap) {
    if (g_get_stats_fn && out && cap) { g_get_stats_fn(out, cap); return (uint64_t)strlen(out); }
    return 0;
}

static void mt8_engine_cmd_stats_maybe_log(void) {
    if (!g_native_cmd_stats_on) { return; }
    uint64_t now = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    uint64_t last = atomic_load_explicit(&g_native_cmd_last_log_ns, memory_order_relaxed);
    if (last && now - last < 2000000000ull) { return; }
    uint64_t expect = last;
    if (!atomic_compare_exchange_strong(&g_native_cmd_last_log_ns, &expect, now)) { return; }
    fprintf(stderr,
        "[MT8-NATIVE-CMDS] bind_pipeline=%llu bind_sets=%llu push_const=%llu viewport=%llu scissor=%llu depth_bias=%llu line_width=%llu stencil_cm=%llu stencil_wm=%llu stencil_ref=%llu bind_vb=%llu bind_ib=%llu draw_indexed=%llu draw_indexed_ind=%llu draw_indexed_ind_count=%llu dispatch=%llu dispatch_ind=%llu draw=%llu draw_ind=%llu draw_ind_count=%llu trace_rays=%llu trace_rays_ind=%llu batches=%llu fallback_replays=%llu\n",
        atomic_load(&g_native_cmd_ops[MT8_HUB_OP_BIND_PIPELINE]),
        atomic_load(&g_native_cmd_ops[MT8_HUB_OP_BIND_DESCRIPTOR_SETS]),
        atomic_load(&g_native_cmd_ops[MT8_HUB_OP_PUSH_CONSTANTS]),
        atomic_load(&g_native_cmd_ops[MT8_HUB_OP_SET_VIEWPORT]),
        atomic_load(&g_native_cmd_ops[MT8_HUB_OP_SET_SCISSOR]),
        atomic_load(&g_native_cmd_ops[MT8_HUB_OP_SET_DEPTH_BIAS]),
        atomic_load(&g_native_cmd_ops[MT8_HUB_OP_SET_LINE_WIDTH]),
        atomic_load(&g_native_cmd_ops[MT8_HUB_OP_SET_STENCIL_COMPARE_MASK]),
        atomic_load(&g_native_cmd_ops[MT8_HUB_OP_SET_STENCIL_WRITE_MASK]),
        atomic_load(&g_native_cmd_ops[MT8_HUB_OP_SET_STENCIL_REFERENCE]),
        atomic_load(&g_native_cmd_ops[MT8_HUB_OP_BIND_VERTEX_BUFFERS]),
        atomic_load(&g_native_cmd_ops[MT8_HUB_OP_BIND_INDEX_BUFFER]),
        atomic_load(&g_native_cmd_ops[MT8_HUB_OP_DRAW_INDEXED]),
        atomic_load(&g_native_cmd_ops[MT8_HUB_OP_DRAW_INDEXED_INDIRECT]),
        atomic_load(&g_native_cmd_ops[MT8_HUB_OP_DRAW_INDEXED_INDIRECT_COUNT]),
        atomic_load(&g_native_cmd_ops[MT8_HUB_OP_DISPATCH]),
        atomic_load(&g_native_cmd_ops[MT8_HUB_OP_DISPATCH_INDIRECT]),
        atomic_load(&g_native_cmd_ops[MT8_HUB_OP_DRAW]),
        atomic_load(&g_native_cmd_ops[MT8_HUB_OP_DRAW_INDIRECT]),
        atomic_load(&g_native_cmd_ops[MT8_HUB_OP_DRAW_INDIRECT_COUNT]),
        atomic_load(&g_native_cmd_ops[MT8_HUB_OP_TRACE_RAYS]),
        atomic_load(&g_native_cmd_ops[MT8_HUB_OP_TRACE_RAYS_INDIRECT]),
        atomic_load(&g_native_cmd_batches), atomic_load(&g_native_cmd_replays));
    fflush(stderr);
}

typedef struct {
    int active;
    uint64_t hub_id;
    uint32_t hub_id32;
    uint32_t seq;
    uint32_t op_count;
    uint64_t cmd_handle;
    uint8_t *pending;
    uint32_t used;
    uint32_t cap;
} MT8EngineHubCtx;

#define MT8_ENGINE_HUB_STACK_MAX 4
static _Thread_local MT8EngineHubCtx t_hubs[MT8_ENGINE_HUB_STACK_MAX];
static _Thread_local MT8EngineHubCtx t_global_ctx;
static _Thread_local int t_hub_depth = 0;

static inline MT8EngineHubCtx *mt8_top_ctx(void) {
    return (t_hub_depth > 0) ? &t_hubs[t_hub_depth - 1] : NULL;
}

static void mt8_ctx_reset_pending(MT8EngineHubCtx *ctx) {
    ctx->used = 0;
    ctx->op_count = 0;
}

static int mt8_ctx_reserve_slow(MT8EngineHubCtx *ctx, uint32_t add) {
    if (add > 0x7fffffffu) { return 0; }
    uint32_t need = ctx->used + add;
    uint32_t newCap = ctx->cap ? ctx->cap : 4096;
    while (newCap < need) {
        if (newCap > 0x40000000u) { newCap = need; break; }
        newCap *= 2;
    }
    uint8_t *p = (uint8_t *)realloc(ctx->pending, newCap);
    if (!p) { return 0; }
    ctx->pending = p;
    ctx->cap = newCap;
    return 1;
}

static inline __attribute__((always_inline)) int mt8_ctx_append(MT8EngineHubCtx *ctx, uint16_t code, const void *payload,
                          uint32_t payload_bytes, uint16_t flags) {
    uint32_t total = (uint32_t)sizeof(MT8HubOpHeader) + payload_bytes;
    uint32_t need = ctx->used + total;
    if (__builtin_expect(need > ctx->cap || need < ctx->used, 0)) {
        if (!mt8_ctx_reserve_slow(ctx, total)) { return 0; }
    }
    MT8HubOpHeader *h = (MT8HubOpHeader *)(ctx->pending + ctx->used);
    h->code = code;
    h->flags = flags;
    h->payload_bytes = payload_bytes;
    h->seq = ctx->seq++;
    h->reserved = 0;
    if (payload_bytes && payload) {
        memcpy((uint8_t *)(h + 1), payload, payload_bytes);
    }
    ctx->used = need;
    ctx->op_count += 1;
    if (g_native_cmd_stats_on && code < 64) {
        atomic_fetch_add_explicit(&g_native_cmd_ops[code], 1, memory_order_relaxed);
    }
    return 1;
}

static void mt8_engine_replay_pending(MT8EngineHubCtx *ctx) {
    if (!ctx || ctx->used == 0) { return; }
    uint32_t off = 0;
    while (off + sizeof(MT8HubOpHeader) <= ctx->used) {
        const MT8HubOpHeader *h = (const MT8HubOpHeader *)(ctx->pending + off);
        if (off + sizeof(MT8HubOpHeader) + h->payload_bytes > ctx->used) { break; }
        const uint8_t *payload = (const uint8_t *)(h + 1);
        (void)mt8_engine_replay_vulkan_op(ctx->cmd_handle, (int)h->code, payload, h->payload_bytes);
        off += (uint32_t)sizeof(MT8HubOpHeader) + h->payload_bytes;
    }
    mt8_ctx_reset_pending(ctx);
}

static int mt8_flush_native_draw(MT8EngineHubCtx *ctx, uint16_t drawOpcode,
                                 uint64_t cmdHandle, uint32_t batchFlags) {
    if (!ctx || ctx->used == 0) { return 0; }
    if (!g_record_batch_fn) {
        mt8_engine_replay_pending(ctx);
        return 1;
    }
    MT8HubBatch *batch = (MT8HubBatch *)malloc(sizeof(MT8HubBatch));
    if (!batch) {
        mt8_engine_replay_pending(ctx);
        return 1;
    }
    batch->data = (uint8_t *)malloc(ctx->used);
    if (!batch->data) {
        free(batch);
        mt8_engine_replay_pending(ctx);
        return 1;
    }
    memcpy(batch->data, ctx->pending, ctx->used);
    batch->used = ctx->used;
    batch->capacity = ctx->cap;
    batch->op_count = ctx->op_count;
    batch->draw_opcode = drawOpcode;
    batch->hub_id = ctx->hub_id;
    batch->flags = batchFlags;
    batch->reserved = 0;
    /* Bridge owns batch and frees it on both success and failure. */
    int rc = g_record_batch_fn(cmdHandle, batch);
    if (rc == 0) {
        if (g_native_cmd_stats_on) {
            atomic_fetch_add_explicit(&g_native_cmd_batches, 1, memory_order_relaxed);
            mt8_engine_cmd_stats_maybe_log();
        }
        mt8_ctx_reset_pending(ctx);
        return 1;
    }
    if (g_native_cmd_stats_on) {
        atomic_fetch_add_explicit(&g_native_cmd_replays, 1, memory_order_relaxed);
    }
    /* Record-side fallback: replay the exact captured stream through the original procs. */
    mt8_engine_replay_pending(ctx);
    return 1;
}

static inline int mt8_payload_fits(uint32_t payloadBytes, uint32_t minSize) {
    return payloadBytes >= minSize;
}

int mt8_engine_capture_pre(CPU *c, int opcode) {
    MT8EngineHubCtx *ctx = mt8_top_ctx();
    if (!ctx) {
        if (!mt8_engine_global_cmd_capture || !g_record_batch_fn || !c) { return 0; }
        ctx = &t_global_ctx;
        if (!ctx->active) {
            memset(ctx, 0, sizeof(*ctx));
            ctx->active = 1;
            ctx->hub_id = 0;
            ctx->hub_id32 = 0;
            ctx->cmd_handle = A0;
        }
    }
    if (!ctx->active || !c) { return 0; }
    if (ctx->used > 0 && ctx->cmd_handle != A0) {
        /* Command buffer changed with only pending state ops and no draw:
         * Vulkan state does not carry across command buffers; drop them. */
        mt8_ctx_reset_pending(ctx);
    }
    ctx->cmd_handle = A0;
    uint16_t flags = 0;
    switch (opcode) {
        case MT8_HUB_OP_BIND_PIPELINE: {
            MT8HubBindPipeline p = {0};
            p.bind_point = (uint32_t)A1;
            p.pipeline = A2;
            return mt8_ctx_append(ctx, (uint16_t)opcode, &p, sizeof(p), 0);
        }
        case MT8_HUB_OP_BIND_DESCRIPTOR_SETS: {
            uint32_t setCount = (uint32_t)AN(4);
            uint32_t dynCount = (uint32_t)AN(6);
            if (setCount > MT8_HUB_MAX_DESC_SETS || dynCount > MT8_HUB_MAX_DYN_OFFSETS) {
                mt8_engine_replay_pending(ctx);
                return 0;
            }
            MT8HubBindDescriptorSets p = {0};
            p.bind_point = (uint32_t)A1;
            p.layout = A2;
            p.first_set = (uint32_t)A3;
            p.set_count = setCount;
            p.dynamic_offset_count = dynCount;
            const uint64_t *sets = (const uint64_t *)(uintptr_t)AN(5);
            for (uint32_t i = 0; i < setCount; ++i) { p.sets[i] = sets ? sets[i] : 0; }
            const uint32_t *dyn = (const uint32_t *)(uintptr_t)AN(7);
            for (uint32_t i = 0; i < dynCount; ++i) { p.dynamic_offsets[i] = dyn ? dyn[i] : 0; }
            return mt8_ctx_append(ctx, (uint16_t)opcode, &p, sizeof(p), 0);
        }
        case MT8_HUB_OP_PUSH_CONSTANTS: {
            uint32_t stageFlags = (uint32_t)A2;
            uint32_t offset = (uint32_t)A3;
            uint32_t size = (uint32_t)AN(4);
            const void *values = (const void *)(uintptr_t)AN(5);
            if (size > 4096) { mt8_engine_replay_pending(ctx); return 0; }
            uint32_t padded = (size + 7u) & ~7u;
            uint32_t payloadBytes = (uint32_t)sizeof(MT8HubPushConstantsHeader) + padded;
            uint8_t stackBuf[16 + 256];
            uint8_t *buf = (payloadBytes <= sizeof(stackBuf)) ? stackBuf : (uint8_t *)malloc(payloadBytes);
            if (!buf) { mt8_engine_replay_pending(ctx); return 0; }
            MT8HubPushConstantsHeader *h = (MT8HubPushConstantsHeader *)buf;
            h->stage_flags = stageFlags;
            h->offset = offset;
            h->size = size;
            h->reserved = 0;
            h->layout = A1;
            if (size && values) { memcpy(buf + sizeof(*h), values, size); }
            if (padded > size) { memset(buf + sizeof(*h) + size, 0, padded - size); }
            int ok = mt8_ctx_append(ctx, (uint16_t)opcode, buf, payloadBytes, 0);
            if (buf != stackBuf) { free(buf); }
            if (!ok) { mt8_engine_replay_pending(ctx); return 0; }
            return 1;
        }
        case MT8_HUB_OP_SET_VIEWPORT: {
            uint32_t first = (uint32_t)A1;
            uint32_t count = (uint32_t)A2;
            if (count > MT8_HUB_MAX_VIEWPORTS) { mt8_engine_replay_pending(ctx); return 0; }
            MT8HubSetViewport p = {0};
            p.first = first;
            p.count = count;
            const MT8HubViewport *src = (const MT8HubViewport *)(uintptr_t)A3;
            if (src && count) { memcpy(p.viewports, src, count * sizeof(MT8HubViewport)); }
            return mt8_ctx_append(ctx, (uint16_t)opcode, &p, sizeof(p), 0);
        }
        case MT8_HUB_OP_SET_SCISSOR: {
            uint32_t first = (uint32_t)A1;
            uint32_t count = (uint32_t)A2;
            if (count > MT8_HUB_MAX_SCISSORS) { mt8_engine_replay_pending(ctx); return 0; }
            MT8HubSetScissor p = {0};
            p.first = first;
            p.count = count;
            const MT8HubRect2D *src = (const MT8HubRect2D *)(uintptr_t)A3;
            if (src && count) { memcpy(p.scissors, src, count * sizeof(MT8HubRect2D)); }
            return mt8_ctx_append(ctx, (uint16_t)opcode, &p, sizeof(p), 0);
        }
        case MT8_HUB_OP_SET_DEPTH_BIAS: {
            MT8HubSetDepthBias p = {0};
            p.constant_factor = c->xmm[1].f[0];
            p.clamp = c->xmm[2].f[0];
            p.slope_factor = c->xmm[3].f[0];
            return mt8_ctx_append(ctx, (uint16_t)opcode, &p, sizeof(p), 0);
        }
        case MT8_HUB_OP_SET_LINE_WIDTH: {
            MT8HubSetLineWidth p = {0};
            p.width = c->xmm[1].f[0];
            return mt8_ctx_append(ctx, (uint16_t)opcode, &p, sizeof(p), 0);
        }
        case MT8_HUB_OP_SET_STENCIL_COMPARE_MASK:
        case MT8_HUB_OP_SET_STENCIL_WRITE_MASK:
        case MT8_HUB_OP_SET_STENCIL_REFERENCE: {
            MT8HubStencilMask p = {0};
            p.face_mask = (uint32_t)A1;
            p.value = (uint32_t)A2;
            return mt8_ctx_append(ctx, (uint16_t)opcode, &p, sizeof(p), 0);
        }
        case MT8_HUB_OP_BIND_VERTEX_BUFFERS: {
            uint32_t first = (uint32_t)A1;
            uint32_t count = (uint32_t)A2;
            if (count > MT8_HUB_MAX_VERTEX_BUFFERS) { mt8_engine_replay_pending(ctx); return 0; }
            MT8HubBindVertexBuffers p = {0};
            p.first_binding = first;
            p.binding_count = count;
            const uint64_t *buffers = (const uint64_t *)(uintptr_t)A3;
            const uint64_t *offsets = (const uint64_t *)(uintptr_t)AN(4);
            for (uint32_t i = 0; i < count; ++i) {
                p.bindings[i].buffer = buffers ? buffers[i] : 0;
                p.bindings[i].offset = offsets ? offsets[i] : 0;
                p.bindings[i].size = 0;
                p.bindings[i].stride = 0;
            }
            return mt8_ctx_append(ctx, (uint16_t)opcode, &p, sizeof(p), 0);
        }
        case MT8_HUB_OP_BIND_INDEX_BUFFER: {
            MT8HubBindIndexBuffer p = {0};
            p.buffer = A1;
            p.offset = A2;
            p.index_type = (uint32_t)A3;
            return mt8_ctx_append(ctx, (uint16_t)opcode, &p, sizeof(p), 0);
        }
        case MT8_HUB_OP_DRAW_INDEXED: {
            MT8HubDrawIndexed p = {0};
            p.index_count = (uint32_t)A1;
            p.instance_count = (uint32_t)A2;
            p.first_index = (uint32_t)A3;
            p.vertex_offset = (int32_t)(uint32_t)AN(4);
            p.first_instance = (uint32_t)AN(5);
            if (!mt8_ctx_append(ctx, (uint16_t)opcode, &p, sizeof(p), 0)) {
                mt8_engine_replay_pending(ctx);
                return 0;
            }
            return mt8_flush_native_draw(ctx, (uint16_t)opcode, A0, 0);
        }
        case MT8_HUB_OP_DRAW_INDEXED_INDIRECT: {
            MT8HubDrawIndexedIndirect p = {0};
            p.buffer = A1;
            p.offset = A2;
            p.draw_count = (uint32_t)A3;
            p.stride = (uint32_t)AN(4);
            flags = MT8_HUB_BATCH_FROM_INDIRECT;
            if (!mt8_ctx_append(ctx, (uint16_t)opcode, &p, sizeof(p), flags)) {
                mt8_engine_replay_pending(ctx);
                return 0;
            }
            return mt8_flush_native_draw(ctx, (uint16_t)opcode, A0, flags);
        }
        case MT8_HUB_OP_DRAW_INDEXED_INDIRECT_COUNT: {
            MT8HubDrawIndexedIndirectCount p = {0};
            p.buffer = A1;
            p.offset = A2;
            p.count_buffer = A3;
            p.count_buffer_offset = AN(4);
            p.max_draw_count = (uint32_t)AN(5);
            p.stride = (uint32_t)AN(6);
            flags = MT8_HUB_BATCH_FROM_INDIRECT | MT8_HUB_BATCH_FROM_INDIRECT_COUNT;
            if (!mt8_ctx_append(ctx, (uint16_t)opcode, &p, sizeof(p), flags)) {
                mt8_engine_replay_pending(ctx);
                return 0;
            }
            return mt8_flush_native_draw(ctx, (uint16_t)opcode, A0, flags);
        }
        case MT8_HUB_OP_DRAW: {
            MT8HubDraw p = {0};
            p.vertex_count = (uint32_t)A1;
            p.instance_count = (uint32_t)A2;
            p.first_vertex = (uint32_t)A3;
            p.first_instance = (uint32_t)AN(4);
            if (!mt8_ctx_append(ctx, (uint16_t)opcode, &p, sizeof(p), 0)) {
                mt8_engine_replay_pending(ctx);
                return 0;
            }
            return mt8_flush_native_draw(ctx, (uint16_t)opcode, A0, 0);
        }
        case MT8_HUB_OP_DRAW_INDIRECT: {
            MT8HubDrawIndirect p = {0};
            p.buffer = A1;
            p.offset = A2;
            p.draw_count = (uint32_t)A3;
            p.stride = (uint32_t)AN(4);
            flags = MT8_HUB_BATCH_FROM_INDIRECT;
            if (!mt8_ctx_append(ctx, (uint16_t)opcode, &p, sizeof(p), flags)) {
                mt8_engine_replay_pending(ctx);
                return 0;
            }
            return mt8_flush_native_draw(ctx, (uint16_t)opcode, A0, flags);
        }
        case MT8_HUB_OP_DRAW_INDIRECT_COUNT: {
            MT8HubDrawIndirectCount p = {0};
            p.buffer = A1;
            p.offset = A2;
            p.count_buffer = A3;
            p.count_buffer_offset = AN(4);
            p.max_draw_count = (uint32_t)AN(5);
            p.stride = (uint32_t)AN(6);
            flags = MT8_HUB_BATCH_FROM_INDIRECT | MT8_HUB_BATCH_FROM_INDIRECT_COUNT;
            if (!mt8_ctx_append(ctx, (uint16_t)opcode, &p, sizeof(p), flags)) {
                mt8_engine_replay_pending(ctx);
                return 0;
            }
            return mt8_flush_native_draw(ctx, (uint16_t)opcode, A0, flags);
        }
        case MT8_HUB_OP_TRACE_RAYS: {
            MT8HubTraceRays p = {0};
            const uint64_t *ptrs = (const uint64_t *)(uintptr_t)AN(4);
            (void)ptrs;
            const MT8HubSbtRegion *r1 = (const MT8HubSbtRegion *)(uintptr_t)A1;
            const MT8HubSbtRegion *r2 = (const MT8HubSbtRegion *)(uintptr_t)A2;
            const MT8HubSbtRegion *r3 = (const MT8HubSbtRegion *)(uintptr_t)A3;
            const MT8HubSbtRegion *r4 = (const MT8HubSbtRegion *)(uintptr_t)AN(4);
            if (r1) p.regions[0] = *r1;
            if (r2) p.regions[1] = *r2;
            if (r3) p.regions[2] = *r3;
            if (r4) p.regions[3] = *r4;
            p.width = (uint32_t)AN(5);
            p.height = (uint32_t)AN(6);
            p.depth = (uint32_t)AN(7);
            if (!mt8_ctx_append(ctx, (uint16_t)opcode, &p, sizeof(p), 0)) {
                mt8_engine_replay_pending(ctx);
                return 0;
            }
            return mt8_flush_native_draw(ctx, (uint16_t)opcode, A0, 0);
        }
        case MT8_HUB_OP_TRACE_RAYS_INDIRECT: {
            MT8HubTraceRaysIndirect p = {0};
            const MT8HubSbtRegion *r1 = (const MT8HubSbtRegion *)(uintptr_t)A1;
            const MT8HubSbtRegion *r2 = (const MT8HubSbtRegion *)(uintptr_t)A2;
            const MT8HubSbtRegion *r3 = (const MT8HubSbtRegion *)(uintptr_t)A3;
            const MT8HubSbtRegion *r4 = (const MT8HubSbtRegion *)(uintptr_t)AN(4);
            if (r1) p.regions[0] = *r1;
            if (r2) p.regions[1] = *r2;
            if (r3) p.regions[2] = *r3;
            if (r4) p.regions[3] = *r4;
            p.indirect_device_address = AN(5);
            if (!mt8_ctx_append(ctx, (uint16_t)opcode, &p, sizeof(p), 0)) {
                mt8_engine_replay_pending(ctx);
                return 0;
            }
            return mt8_flush_native_draw(ctx, (uint16_t)opcode, A0, 0);
        }
        case MT8_HUB_OP_DISPATCH: {
            MT8HubDispatch p = {0};
            p.x = (uint32_t)A1;
            p.y = (uint32_t)A2;
            p.z = (uint32_t)A3;
            if (!mt8_ctx_append(ctx, (uint16_t)opcode, &p, sizeof(p), 0)) {
                mt8_engine_replay_pending(ctx);
                return 0;
            }
            return mt8_flush_native_draw(ctx, (uint16_t)opcode, A0, 0);
        }
        case MT8_HUB_OP_DISPATCH_INDIRECT: {
            MT8HubDispatchIndirect p = {0};
            p.buffer = A1;
            p.offset = A2;
            if (!mt8_ctx_append(ctx, (uint16_t)opcode, &p, sizeof(p), 0)) {
                mt8_engine_replay_pending(ctx);
                return 0;
            }
            return mt8_flush_native_draw(ctx, (uint16_t)opcode, A0, 0);
        }
        default:
            return 0;
    }
    (void)mt8_payload_fits;
    (void)flags;
}

void mt8_engine_capture_barrier(CPU *c) {
    (void)c;
    MT8EngineHubCtx *ctx = mt8_top_ctx();
    if (ctx && ctx->active && ctx->used > 0) {
        mt8_engine_replay_pending(ctx);
    }
}

void mt8_engine_capture_drop_pending(CPU *c) {
    (void)c;
    if (t_global_ctx.active && t_global_ctx.used > 0) {
        mt8_ctx_reset_pending(&t_global_ctx);
    }
}

void mt8_engine_capture_flush_pending_vulkan(CPU *c) {
    (void)c;
    if (t_global_ctx.active && t_global_ctx.used > 0) {
        if (g_native_cmd_stats_on) {
            atomic_fetch_add_explicit(&g_native_cmd_replays, 1, memory_order_relaxed);
        }
        mt8_engine_replay_pending(&t_global_ctx);
    }
}

void mt8_engine_hub_enter(uint64_t hubId) {
    int localDepth = t_hub_depth;
    if (localDepth >= MT8_ENGINE_HUB_STACK_MAX) { return; }
    MT8EngineHubCtx *parent = mt8_top_ctx();
    if (parent && parent->active && parent->used > 0) {
        mt8_engine_replay_pending(parent);
    }
    MT8EngineHubCtx *ctx = &t_hubs[localDepth];
    memset(ctx, 0, sizeof(*ctx));
    if (t_hub_depth == 0 && t_global_ctx.active && t_global_ctx.used > 0) {
        /* Carry pending global state capture into the hub batch so state ops
         * immediately preceding a hub call are applied in order natively. */
        ctx->pending = t_global_ctx.pending;
        ctx->used = t_global_ctx.used;
        ctx->cap = t_global_ctx.cap;
        ctx->op_count = t_global_ctx.op_count;
        ctx->cmd_handle = t_global_ctx.cmd_handle;
        ctx->seq = t_global_ctx.seq;
        t_global_ctx.pending = NULL;
        t_global_ctx.used = 0;
        t_global_ctx.cap = 0;
        t_global_ctx.op_count = 0;
        t_global_ctx.seq = 0;
    }
    ctx->active = 1;
    ctx->hub_id = hubId;
    ctx->hub_id32 = (uint32_t)(hubId & 0xffffffffu);
    t_hub_depth = localDepth + 1;
    int useNative = mt8_engine_native_is_enabled() && g_record_batch_fn != NULL;
    mt8_engine_capture_depth = useNative ? 1 : 0;
    if (g_note_event_fn) { g_note_event_fn(ctx->hub_id32, 1); }
}

void mt8_engine_hub_leave(uint64_t hubId) {
    (void)hubId;
    int localDepth = t_hub_depth;
    if (localDepth <= 0) { return; }
    MT8EngineHubCtx *ctx = &t_hubs[localDepth - 1];
    if (ctx->active && ctx->used > 0) {
        if (localDepth == 1 && mt8_engine_global_cmd_capture && g_record_batch_fn &&
            (!t_global_ctx.active || t_global_ctx.used == 0)) {
            /* State-only hub invocations (early-out/no draw) remain pending in
             * the global native capture context instead of replaying through
             * Vulkan; the next draw (hub or global) applies them natively. */
            memset(&t_global_ctx, 0, sizeof(t_global_ctx));
            t_global_ctx.active = 1;
            t_global_ctx.pending = ctx->pending;
            t_global_ctx.used = ctx->used;
            t_global_ctx.cap = ctx->cap;
            t_global_ctx.op_count = ctx->op_count;
            t_global_ctx.cmd_handle = ctx->cmd_handle;
            t_global_ctx.seq = ctx->seq;
            ctx->pending = NULL;
            ctx->used = 0;
            ctx->cap = 0;
            ctx->op_count = 0;
            ctx->seq = 0;
        } else {
            mt8_engine_replay_pending(ctx);
        }
    }
    ctx->active = 0;
    t_hub_depth = localDepth - 1;
    MT8EngineHubCtx *parent = mt8_top_ctx();
    mt8_engine_capture_depth = (parent && parent->active && g_record_batch_fn && mt8_engine_native_is_enabled()) ? 1 : 0;
}
