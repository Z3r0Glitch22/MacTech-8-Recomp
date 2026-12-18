// MT8 Full Native Integration Mandate (V14A167) — native engine hub batch frontend.
// Consumes serialized MT8HubBatch streams from the engine capture overrides and
// records directly into independent native Metal 4 command objects. No Vulkan
// or MoltenVK types/resources are referenced.

#import <Foundation/Foundation.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "MT8NativeEngineBridge.h"
#include "../MT8NativeHubBatch.h"

@interface MT8NROEngineBridge : NSObject
@property (nonatomic) MT8NRContext ctx;
@property (nonatomic, strong) NSMutableDictionary *pipelines;
@property (nonatomic, strong) NSMutableDictionary *sets;
@property (nonatomic, strong) NSMutableDictionary *buffers;
@property (nonatomic, strong) NSMutableDictionary *commands;
@end
@implementation MT8NROEngineBridge
@end

static void nrb_err(char *err, size_t cap, const char *msg) {
    if (err && cap) snprintf(err, cap, "%s", msg);
}
static void *nrb_get(NSDictionary *map, uint64_t token) {
    NSValue *v = map[@(token)];
    return v ? v.pointerValue : NULL;
}
static int nrb_put(NSMutableDictionary *map, uint64_t token, void *handle) {
    if (!token || !handle) return MT8NR_ERR_INVALID;
    map[@(token)] = [NSValue valueWithPointer:handle];
    return MT8NR_OK;
}
static void nrb_free_batch(struct MT8HubBatch *batch) {
    if (!batch) return;
    if (batch->data) { free(batch->data); batch->data = NULL; }
    free(batch);
}

int mt8nr_engine_bridge_create(MT8NRContext ctx, MT8NREngineBridge *out, char *err, size_t err_cap) {
    if (!ctx || !out) { nrb_err(err, err_cap, "invalid bridge create args"); return MT8NR_ERR_INVALID; }
    *out = NULL;
    MT8NROEngineBridge *b = [MT8NROEngineBridge new];
    b.ctx = ctx;
    b.pipelines = [NSMutableDictionary new];
    b.sets = [NSMutableDictionary new];
    b.buffers = [NSMutableDictionary new];
    b.commands = [NSMutableDictionary new];
    *out = (__bridge_retained void *)b;
    return MT8NR_OK;
}
void mt8nr_engine_bridge_destroy(MT8NREngineBridge bridge) {
    if (!bridge) return;
    @autoreleasepool {
        MT8NROEngineBridge *b = (__bridge_transfer MT8NROEngineBridge *)bridge;
        [b.pipelines removeAllObjects]; [b.sets removeAllObjects];
        [b.buffers removeAllObjects]; [b.commands removeAllObjects];
        b.ctx = NULL;
    }
}
int mt8nr_engine_bridge_register_pipeline(MT8NREngineBridge bridge, uint64_t token, MT8NRPipeline pipeline) {
    if (!bridge) return MT8NR_ERR_INVALID;
    MT8NROEngineBridge *b = (__bridge MT8NROEngineBridge *)bridge;
    @synchronized (b) { return nrb_put(b.pipelines, token, pipeline); }
}
int mt8nr_engine_bridge_unregister_pipeline(MT8NREngineBridge bridge, uint64_t token) {
    if (!bridge) return MT8NR_ERR_INVALID;
    MT8NROEngineBridge *b = (__bridge MT8NROEngineBridge *)bridge;
    @synchronized (b) { [b.pipelines removeObjectForKey:@(token)]; }
    return MT8NR_OK;
}
int mt8nr_engine_bridge_register_descriptor_set(MT8NREngineBridge bridge, uint64_t token, MT8NRDescriptorSet set) {
    if (!bridge) return MT8NR_ERR_INVALID;
    MT8NROEngineBridge *b = (__bridge MT8NROEngineBridge *)bridge;
    @synchronized (b) { return nrb_put(b.sets, token, set); }
}
int mt8nr_engine_bridge_unregister_descriptor_set(MT8NREngineBridge bridge, uint64_t token) {
    if (!bridge) return MT8NR_ERR_INVALID;
    MT8NROEngineBridge *b = (__bridge MT8NROEngineBridge *)bridge;
    @synchronized (b) { [b.sets removeObjectForKey:@(token)]; }
    return MT8NR_OK;
}
int mt8nr_engine_bridge_register_buffer(MT8NREngineBridge bridge, uint64_t token, MT8NRBuffer buffer) {
    if (!bridge) return MT8NR_ERR_INVALID;
    MT8NROEngineBridge *b = (__bridge MT8NROEngineBridge *)bridge;
    @synchronized (b) { return nrb_put(b.buffers, token, buffer); }
}
int mt8nr_engine_bridge_unregister_buffer(MT8NREngineBridge bridge, uint64_t token) {
    if (!bridge) return MT8NR_ERR_INVALID;
    MT8NROEngineBridge *b = (__bridge MT8NROEngineBridge *)bridge;
    @synchronized (b) { [b.buffers removeObjectForKey:@(token)]; }
    return MT8NR_OK;
}
int mt8nr_engine_bridge_register_command(MT8NREngineBridge bridge, uint64_t token, MT8NRCommand cmd) {
    if (!bridge) return MT8NR_ERR_INVALID;
    MT8NROEngineBridge *b = (__bridge MT8NROEngineBridge *)bridge;
    @synchronized (b) { return nrb_put(b.commands, token, cmd); }
}
int mt8nr_engine_bridge_unregister_command(MT8NREngineBridge bridge, uint64_t token) {
    if (!bridge) return MT8NR_ERR_INVALID;
    MT8NROEngineBridge *b = (__bridge MT8NROEngineBridge *)bridge;
    @synchronized (b) { [b.commands removeObjectForKey:@(token)]; }
    return MT8NR_OK;
}

static uint32_t nrb_stage_bits(uint32_t vk_stage_flags) {
    uint32_t out = 0;
    if (vk_stage_flags & 0x1u) out |= MT8NR_STAGE_VERTEX;
    if (vk_stage_flags & 0x10u) out |= MT8NR_STAGE_FRAGMENT;
    if (vk_stage_flags & 0x20u) out |= MT8NR_STAGE_COMPUTE;
    if (vk_stage_flags & 0x80u) out |= MT8NR_STAGE_COMPUTE;
    if (!out && vk_stage_flags) out = MT8NR_STAGE_ALL;
    return out;
}

/* Validation pass: ensures every token resolves and every opcode is natively
 * supported before any command state is mutated. */
static int nrb_validate(MT8NROEngineBridge *b, const MT8HubBatch *batch) {
    if (!batch || !batch->data || !batch->used) return MT8NR_ERR_INVALID;
    uint32_t off = 0;
    int saw_final = 0;
    while (off < batch->used) {
        if (off + sizeof(MT8HubOpHeader) > batch->used) return MT8NR_ERR_INVALID;
        const MT8HubOpHeader *h = (const MT8HubOpHeader *)(batch->data + off);
        uint32_t payload_bytes = h->payload_bytes;
        if (off + (uint32_t)sizeof(*h) + payload_bytes > batch->used) return MT8NR_ERR_INVALID;
        const uint8_t *p = batch->data + off + sizeof(*h);
        switch (h->code) {
            case MT8_HUB_OP_BIND_PIPELINE: {
                if (payload_bytes < sizeof(MT8HubBindPipeline)) return MT8NR_ERR_INVALID;
                const MT8HubBindPipeline *op = (const MT8HubBindPipeline *)p;
                void *pipe = nrb_get(b.pipelines, op->pipeline);
                if (!pipe) return MT8NR_ERR_INVALID;
                uint32_t kind = mt8nr_pipeline_kind(pipe);
                if ((op->bind_point == 0 && kind != 2) || (op->bind_point == 1 && kind != 1) || op->bind_point > 1)
                    return MT8NR_ERR_INVALID;
                break;
            }
            case MT8_HUB_OP_BIND_DESCRIPTOR_SETS: {
                if (payload_bytes < sizeof(MT8HubBindDescriptorSets)) return MT8NR_ERR_INVALID;
                const MT8HubBindDescriptorSets *op = (const MT8HubBindDescriptorSets *)p;
                if (op->set_count > MT8_HUB_MAX_DESC_SETS || op->dynamic_offset_count > MT8_HUB_MAX_DYN_OFFSETS) return MT8NR_ERR_INVALID;
                uint32_t needed = 0;
                for (uint32_t i = 0; i < op->set_count; i++) {
                    void *set = nrb_get(b.sets, op->sets[i]);
                    if (!set) return MT8NR_ERR_INVALID;
                    needed += mt8nr_descriptor_set_dynamic_count(set);
                }
                if (needed > op->dynamic_offset_count) return MT8NR_ERR_INVALID;
                break;
            }
            case MT8_HUB_OP_PUSH_CONSTANTS: {
                if (payload_bytes < sizeof(MT8HubPushConstantsHeader)) return MT8NR_ERR_INVALID;
                const MT8HubPushConstantsHeader *op = (const MT8HubPushConstantsHeader *)p;
                if (op->size > 4096 || payload_bytes < sizeof(*op) + op->size) return MT8NR_ERR_INVALID;
                break;
            }
            case MT8_HUB_OP_SET_VIEWPORT: {
                if (payload_bytes < sizeof(MT8HubSetViewport)) return MT8NR_ERR_INVALID;
                const MT8HubSetViewport *op = (const MT8HubSetViewport *)p;
                if (op->count > MT8_HUB_MAX_VIEWPORTS) return MT8NR_ERR_INVALID;
                if (op->count > 1 || (op->count == 1 && op->first != 0)) return MT8NR_ERR_UNSUPPORTED;
                break;
            }
            case MT8_HUB_OP_SET_SCISSOR: {
                if (payload_bytes < sizeof(MT8HubSetScissor)) return MT8NR_ERR_INVALID;
                const MT8HubSetScissor *op = (const MT8HubSetScissor *)p;
                if (op->count > MT8_HUB_MAX_SCISSORS) return MT8NR_ERR_INVALID;
                if (op->count > 1 || (op->count == 1 && op->first != 0)) return MT8NR_ERR_UNSUPPORTED;
                break;
            }
            case MT8_HUB_OP_SET_DEPTH_BIAS: if (payload_bytes < sizeof(MT8HubSetDepthBias)) return MT8NR_ERR_INVALID; break;
            case MT8_HUB_OP_SET_LINE_WIDTH: if (payload_bytes < sizeof(MT8HubSetLineWidth)) return MT8NR_ERR_INVALID; break;
            case MT8_HUB_OP_SET_STENCIL_REFERENCE: if (payload_bytes < sizeof(MT8HubStencilMask)) return MT8NR_ERR_INVALID; break;
            case MT8_HUB_OP_SET_STENCIL_COMPARE_MASK:
            case MT8_HUB_OP_SET_STENCIL_WRITE_MASK:
                return MT8NR_ERR_UNSUPPORTED;
            case MT8_HUB_OP_BIND_VERTEX_BUFFERS: {
                if (payload_bytes < sizeof(MT8HubBindVertexBuffers)) return MT8NR_ERR_INVALID;
                const MT8HubBindVertexBuffers *op = (const MT8HubBindVertexBuffers *)p;
                if (op->binding_count > MT8_HUB_MAX_VERTEX_BUFFERS) return MT8NR_ERR_INVALID;
                for (uint32_t i = 0; i < op->binding_count; i++)
                    if (!nrb_get(b.buffers, op->bindings[i].buffer)) return MT8NR_ERR_INVALID;
                break;
            }
            case MT8_HUB_OP_BIND_INDEX_BUFFER: {
                if (payload_bytes < sizeof(MT8HubBindIndexBuffer)) return MT8NR_ERR_INVALID;
                const MT8HubBindIndexBuffer *op = (const MT8HubBindIndexBuffer *)p;
                if (!nrb_get(b.buffers, op->buffer)) return MT8NR_ERR_INVALID;
                break;
            }
            case MT8_HUB_OP_DRAW: if (payload_bytes < sizeof(MT8HubDraw)) return MT8NR_ERR_INVALID; saw_final = 1; break;
            case MT8_HUB_OP_DRAW_INDEXED: if (payload_bytes < sizeof(MT8HubDrawIndexed)) return MT8NR_ERR_INVALID; saw_final = 1; break;
            case MT8_HUB_OP_DRAW_INDIRECT: if (payload_bytes < sizeof(MT8HubDrawIndirect)) return MT8NR_ERR_INVALID;
                if (!nrb_get(b.buffers, ((const MT8HubDrawIndirect *)p)->buffer)) return MT8NR_ERR_INVALID; saw_final = 1; break;
            case MT8_HUB_OP_DRAW_INDEXED_INDIRECT: if (payload_bytes < sizeof(MT8HubDrawIndexedIndirect)) return MT8NR_ERR_INVALID;
                if (!nrb_get(b.buffers, ((const MT8HubDrawIndexedIndirect *)p)->buffer)) return MT8NR_ERR_INVALID; saw_final = 1; break;
            case MT8_HUB_OP_DRAW_INDIRECT_COUNT: if (payload_bytes < sizeof(MT8HubDrawIndirectCount)) return MT8NR_ERR_INVALID;
                if (!nrb_get(b.buffers, ((const MT8HubDrawIndirectCount *)p)->buffer)) return MT8NR_ERR_INVALID; saw_final = 1; break;
            case MT8_HUB_OP_DRAW_INDEXED_INDIRECT_COUNT: if (payload_bytes < sizeof(MT8HubDrawIndexedIndirectCount)) return MT8NR_ERR_INVALID;
                if (!nrb_get(b.buffers, ((const MT8HubDrawIndexedIndirectCount *)p)->buffer)) return MT8NR_ERR_INVALID; saw_final = 1; break;
            case MT8_HUB_OP_DISPATCH: if (payload_bytes < sizeof(MT8HubDispatch)) return MT8NR_ERR_INVALID; saw_final = 1; break;
            case MT8_HUB_OP_DISPATCH_INDIRECT: if (payload_bytes < sizeof(MT8HubDispatchIndirect)) return MT8NR_ERR_INVALID;
                if (!nrb_get(b.buffers, ((const MT8HubDispatchIndirect *)p)->buffer)) return MT8NR_ERR_INVALID; saw_final = 1; break;
            case MT8_HUB_OP_TRACE_RAYS:
            case MT8_HUB_OP_TRACE_RAYS_INDIRECT:
                return MT8NR_ERR_UNSUPPORTED; // wired when B6 RT bridge lands
            default:
                return MT8NR_ERR_UNSUPPORTED;
        }
        off += (uint32_t)sizeof(*h) + payload_bytes;
    }
    if (off != batch->used) return MT8NR_ERR_INVALID;
    if (batch->draw_opcode && !saw_final) return MT8NR_ERR_INVALID;
    return MT8NR_OK;
}

int mt8nr_engine_bridge_record_hub_batch(MT8NREngineBridge bridge_handle, uint64_t vk_command_buffer,
                                         struct MT8HubBatch *batch) {
    if (!bridge_handle) { nrb_free_batch(batch); return MT8NR_ERR_INVALID; }
    MT8NROEngineBridge *b = (__bridge MT8NROEngineBridge *)bridge_handle;
    MT8NRCommand cmd = NULL;
    @synchronized (b) { cmd = nrb_get(b.commands, vk_command_buffer); }
    if (!cmd) { nrb_free_batch(batch); return MT8NR_ERR_INVALID; }
    int rc = MT8NR_OK;
    @synchronized (b) { rc = nrb_validate(b, batch); }
    if (rc != MT8NR_OK) { nrb_free_batch(batch); return rc; }

    uint32_t off = 0;
    while (off < batch->used && rc == MT8NR_OK) {
        const MT8HubOpHeader *h = (const MT8HubOpHeader *)(batch->data + off);
        const uint8_t *p = batch->data + off + sizeof(*h);
        switch (h->code) {
            case MT8_HUB_OP_BIND_PIPELINE: {
                const MT8HubBindPipeline *op = (const MT8HubBindPipeline *)p;
                void *pipe = nrb_get(b.pipelines, op->pipeline);
                rc = mt8nr_cmd_bind_pipeline(cmd, pipe);
                break;
            }
            case MT8_HUB_OP_BIND_DESCRIPTOR_SETS: {
                const MT8HubBindDescriptorSets *op = (const MT8HubBindDescriptorSets *)p;
                uint32_t dynUsed = 0;
                for (uint32_t i = 0; i < op->set_count && rc == MT8NR_OK; i++) {
                    void *set = nrb_get(b.sets, op->sets[i]);
                    uint32_t needed = mt8nr_descriptor_set_dynamic_count(set);
                    const uint32_t *dyn = needed ? &op->dynamic_offsets[dynUsed] : NULL;
                    rc = mt8nr_cmd_bind_descriptor_set(cmd, op->first_set + i, set, needed, dyn);
                    dynUsed += needed;
                }
                break;
            }
            case MT8_HUB_OP_PUSH_CONSTANTS: {
                const MT8HubPushConstantsHeader *op = (const MT8HubPushConstantsHeader *)p;
                rc = mt8nr_cmd_push_constants(cmd, nrb_stage_bits(op->stage_flags), op->offset, op->size,
                                              p + sizeof(*op));
                break;
            }
            case MT8_HUB_OP_SET_VIEWPORT: {
                const MT8HubSetViewport *op = (const MT8HubSetViewport *)p;
                if (op->count == 1) {
                    const MT8HubViewport *v = &op->viewports[0];
                    rc = mt8nr_cmd_set_viewport(cmd, v->x, v->y, v->width, v->height, v->min_depth, v->max_depth);
                }
                break;
            }
            case MT8_HUB_OP_SET_SCISSOR: {
                const MT8HubSetScissor *op = (const MT8HubSetScissor *)p;
                if (op->count == 1) {
                    const MT8HubRect2D *s = &op->scissors[0];
                    rc = mt8nr_cmd_set_scissor(cmd, s->x, s->y, s->width, s->height);
                }
                break;
            }
            case MT8_HUB_OP_SET_DEPTH_BIAS: {
                const MT8HubSetDepthBias *op = (const MT8HubSetDepthBias *)p;
                rc = mt8nr_cmd_set_depth_bias(cmd, op->constant_factor, op->clamp, op->slope_factor);
                break;
            }
            case MT8_HUB_OP_SET_LINE_WIDTH: {
                const MT8HubSetLineWidth *op = (const MT8HubSetLineWidth *)p;
                rc = mt8nr_cmd_set_line_width(cmd, op->width);
                break;
            }
            case MT8_HUB_OP_SET_STENCIL_REFERENCE: {
                const MT8HubStencilMask *op = (const MT8HubStencilMask *)p;
                rc = mt8nr_cmd_set_stencil_reference(cmd, op->value);
                break;
            }
            case MT8_HUB_OP_BIND_VERTEX_BUFFERS: {
                const MT8HubBindVertexBuffers *op = (const MT8HubBindVertexBuffers *)p;
                for (uint32_t i = 0; i < op->binding_count && rc == MT8NR_OK; i++) {
                    void *buf = nrb_get(b.buffers, op->bindings[i].buffer);
                    rc = mt8nr_cmd_bind_vertex_buffer(cmd, op->first_binding + i, buf,
                                                      op->bindings[i].offset, op->bindings[i].stride);
                }
                break;
            }
            case MT8_HUB_OP_BIND_INDEX_BUFFER: {
                const MT8HubBindIndexBuffer *op = (const MT8HubBindIndexBuffer *)p;
                void *buf = nrb_get(b.buffers, op->buffer);
                rc = mt8nr_cmd_bind_index_buffer(cmd, buf, op->offset, op->index_type);
                break;
            }
            case MT8_HUB_OP_DRAW: {
                const MT8HubDraw *op = (const MT8HubDraw *)p;
                rc = mt8nr_cmd_draw(cmd, op->vertex_count, op->instance_count, op->first_vertex, op->first_instance);
                break;
            }
            case MT8_HUB_OP_DRAW_INDEXED: {
                const MT8HubDrawIndexed *op = (const MT8HubDrawIndexed *)p;
                rc = mt8nr_cmd_draw_indexed(cmd, op->index_count, op->instance_count, op->first_index,
                                            op->vertex_offset, op->first_instance);
                break;
            }
            case MT8_HUB_OP_DRAW_INDIRECT: {
                const MT8HubDrawIndirect *op = (const MT8HubDrawIndirect *)p;
                void *buf = nrb_get(b.buffers, op->buffer);
                rc = mt8nr_cmd_draw_indirect(cmd, buf, op->offset, op->draw_count, op->stride);
                break;
            }
            case MT8_HUB_OP_DRAW_INDEXED_INDIRECT: {
                const MT8HubDrawIndexedIndirect *op = (const MT8HubDrawIndexedIndirect *)p;
                void *buf = nrb_get(b.buffers, op->buffer);
                rc = mt8nr_cmd_draw_indexed_indirect(cmd, buf, op->offset, op->draw_count, op->stride);
                break;
            }
            case MT8_HUB_OP_DRAW_INDIRECT_COUNT: {
                // Matches the legacy native expansion: unused indirect records are expected
                // to carry zero counts and become GPU no-ops.
                const MT8HubDrawIndirectCount *op = (const MT8HubDrawIndirectCount *)p;
                void *buf = nrb_get(b.buffers, op->buffer);
                rc = mt8nr_cmd_draw_indirect(cmd, buf, op->offset, op->max_draw_count, op->stride);
                break;
            }
            case MT8_HUB_OP_DRAW_INDEXED_INDIRECT_COUNT: {
                const MT8HubDrawIndexedIndirectCount *op = (const MT8HubDrawIndexedIndirectCount *)p;
                void *buf = nrb_get(b.buffers, op->buffer);
                rc = mt8nr_cmd_draw_indexed_indirect(cmd, buf, op->offset, op->max_draw_count, op->stride);
                break;
            }
            case MT8_HUB_OP_DISPATCH: {
                const MT8HubDispatch *op = (const MT8HubDispatch *)p;
                rc = mt8nr_cmd_dispatch_workgroups(cmd, op->x, op->y, op->z);
                break;
            }
            case MT8_HUB_OP_DISPATCH_INDIRECT: {
                const MT8HubDispatchIndirect *op = (const MT8HubDispatchIndirect *)p;
                void *buf = nrb_get(b.buffers, op->buffer);
                rc = mt8nr_cmd_dispatch_indirect_workgroups(cmd, buf, op->offset);
                break;
            }
            default:
                rc = MT8NR_ERR_UNSUPPORTED;
                break;
        }
        off += (uint32_t)sizeof(*h) + h->payload_bytes;
    }
    nrb_free_batch(batch);
    return rc;
}
