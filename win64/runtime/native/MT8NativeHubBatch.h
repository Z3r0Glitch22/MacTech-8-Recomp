/*
 * V14A158 native engine hub batch ABI shared by recompiled engine capture code
 * and the strict Metal 4 renderer bridge. Plain C structures only: the engine
 * side never dereferences Vulkan/MoltenVK objects; it copies scalar arguments
 * and arrays into this serialized op stream. The renderer bridge owns the
 * batch allocation after handoff and frees it after encoding.
 */
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum MT8HubOpCode {
    MT8_HUB_OP_BIND_PIPELINE = 1,
    MT8_HUB_OP_BIND_DESCRIPTOR_SETS = 2,
    MT8_HUB_OP_PUSH_CONSTANTS = 3,
    MT8_HUB_OP_SET_VIEWPORT = 4,
    MT8_HUB_OP_SET_SCISSOR = 5,
    MT8_HUB_OP_SET_DEPTH_BIAS = 6,
    MT8_HUB_OP_SET_LINE_WIDTH = 7,
    MT8_HUB_OP_SET_STENCIL_COMPARE_MASK = 8,
    MT8_HUB_OP_SET_STENCIL_WRITE_MASK = 9,
    MT8_HUB_OP_SET_STENCIL_REFERENCE = 10,
    MT8_HUB_OP_BIND_VERTEX_BUFFERS = 11,
    MT8_HUB_OP_BIND_INDEX_BUFFER = 12,
    MT8_HUB_OP_DRAW_INDEXED = 50,
    MT8_HUB_OP_DRAW_INDEXED_INDIRECT = 51,
    MT8_HUB_OP_DRAW_INDEXED_INDIRECT_COUNT = 52,
    MT8_HUB_OP_DISPATCH = 53,
    MT8_HUB_OP_DISPATCH_INDIRECT = 54,
    /* V14A163 global engine command-capture group: non-indexed draw variants */
    MT8_HUB_OP_DRAW = 55,
    MT8_HUB_OP_DRAW_INDIRECT = 56,
    MT8_HUB_OP_DRAW_INDIRECT_COUNT = 57,
    MT8_HUB_OP_TRACE_RAYS = 58,
    MT8_HUB_OP_TRACE_RAYS_INDIRECT = 59,
} MT8HubOpCode;

#define MT8_HUB_MAX_DESC_SETS 8u
#define MT8_HUB_MAX_DYN_OFFSETS 8u
#define MT8_HUB_MAX_VIEWPORTS 4u
#define MT8_HUB_MAX_SCISSORS 4u
#define MT8_HUB_MAX_VERTEX_BUFFERS 8u

typedef struct MT8HubBatch {
    uint8_t *data;          /* serialized MT8HubOpHeader + payload stream */
    uint32_t used;          /* bytes used in data */
    uint32_t capacity;      /* bytes allocated in data */
    uint32_t op_count;      /* state ops plus final draw/dispatch op */
    uint32_t draw_opcode;  /* final MT8HubOpCode */
    uint64_t hub_id;        /* engine hub address */
    uint32_t flags;         /* MT8_HUB_BATCH_* */
    uint32_t reserved;
} MT8HubBatch;

enum {
    MT8_HUB_BATCH_FROM_INDIRECT_COUNT = 1u << 0,
    MT8_HUB_BATCH_FROM_INDIRECT = 1u << 1,
};

typedef struct MT8HubOpHeader {
    uint16_t code;
    uint16_t flags;
    uint32_t payload_bytes;
    uint32_t seq;
    uint32_t reserved;
} MT8HubOpHeader;           /* 16 bytes */

typedef struct MT8HubBindPipeline {
    uint32_t bind_point;
    uint32_t reserved;
    uint64_t pipeline;
} MT8HubBindPipeline;       /* 16 bytes */

typedef struct MT8HubBindDescriptorSets {
    uint32_t bind_point;
    uint32_t first_set;
    uint32_t set_count;
    uint32_t dynamic_offset_count;
    uint64_t layout;
    uint64_t sets[MT8_HUB_MAX_DESC_SETS];
    uint32_t dynamic_offsets[MT8_HUB_MAX_DYN_OFFSETS];
} MT8HubBindDescriptorSets;

typedef struct MT8HubPushConstantsHeader {
    uint32_t stage_flags;
    uint32_t offset;
    uint32_t size;
    uint32_t reserved;
    uint64_t layout;
    /* followed by size bytes of push-constant values, zero-padded to 8 bytes */
} MT8HubPushConstantsHeader; /* 24 bytes */

typedef struct MT8HubViewport {
    float x, y, width, height, min_depth, max_depth;
} MT8HubViewport;           /* 24 bytes, matches VkViewport layout */

typedef struct MT8HubRect2D {
    int32_t x, y;
    uint32_t width, height;
} MT8HubRect2D;             /* 16 bytes, matches VkRect2D layout */

typedef struct MT8HubSetViewport {
    uint32_t first;
    uint32_t count;
    MT8HubViewport viewports[MT8_HUB_MAX_VIEWPORTS];
} MT8HubSetViewport;

typedef struct MT8HubSetScissor {
    uint32_t first;
    uint32_t count;
    MT8HubRect2D scissors[MT8_HUB_MAX_SCISSORS];
} MT8HubSetScissor;

typedef struct MT8HubSetDepthBias {
    float constant_factor;
    float clamp;
    float slope_factor;
    uint32_t reserved;
} MT8HubSetDepthBias;       /* 16 bytes */

typedef struct MT8HubSetLineWidth {
    float width;
    uint32_t reserved;
} MT8HubSetLineWidth;       /* 8 bytes */

typedef struct MT8HubStencilMask {
    uint32_t face_mask;
    uint32_t value;
} MT8HubStencilMask;        /* 8 bytes */

typedef struct MT8HubVertexBinding {
    uint64_t buffer;
    uint64_t offset;
    uint64_t size;
    uint32_t stride;
    uint32_t reserved;
} MT8HubVertexBinding;      /* 32 bytes */

typedef struct MT8HubBindVertexBuffers {
    uint32_t first_binding;
    uint32_t binding_count;
    MT8HubVertexBinding bindings[MT8_HUB_MAX_VERTEX_BUFFERS];
} MT8HubBindVertexBuffers;

typedef struct MT8HubBindIndexBuffer {
    uint64_t buffer;
    uint64_t offset;
    uint64_t size;
    uint32_t index_type;
    uint32_t reserved;
} MT8HubBindIndexBuffer;    /* 32 bytes */

typedef struct MT8HubDraw {
    uint32_t vertex_count;
    uint32_t instance_count;
    uint32_t first_vertex;
    uint32_t first_instance;
} MT8HubDraw;               /* 16 bytes */

typedef struct MT8HubDrawIndirect {
    uint64_t buffer;
    uint64_t offset;
    uint32_t draw_count;
    uint32_t stride;
    uint64_t reserved;
} MT8HubDrawIndirect;       /* 32 bytes */

typedef struct MT8HubDrawIndirectCount {
    uint64_t buffer;
    uint64_t offset;
    uint64_t count_buffer;
    uint64_t count_buffer_offset;
    uint32_t max_draw_count;
    uint32_t stride;
    uint64_t reserved;
} MT8HubDrawIndirectCount;  /* 48 bytes */

typedef struct MT8HubSbtRegion {
    uint64_t device_address;
    uint64_t stride;
    uint64_t size;
} MT8HubSbtRegion;          /* 24 bytes, matches VkStridedDeviceAddressRegionKHR */

typedef struct MT8HubTraceRays {
    MT8HubSbtRegion regions[4];  /* raygen, miss, hit, callable */
    uint32_t width;
    uint32_t height;
    uint32_t depth;
    uint32_t reserved;
} MT8HubTraceRays;          /* 112 bytes */

typedef struct MT8HubTraceRaysIndirect {
    MT8HubSbtRegion regions[4];
    uint64_t indirect_device_address;
} MT8HubTraceRaysIndirect;  /* 104 bytes */

typedef struct MT8HubDrawIndexed {
    uint32_t index_count;
    uint32_t instance_count;
    uint32_t first_index;
    int32_t vertex_offset;
    uint32_t first_instance;
    uint32_t reserved;
} MT8HubDrawIndexed;        /* 24 bytes */

typedef struct MT8HubDrawIndexedIndirect {
    uint64_t buffer;
    uint64_t offset;
    uint32_t draw_count;
    uint32_t stride;
    uint64_t reserved;
} MT8HubDrawIndexedIndirect; /* 32 bytes */

typedef struct MT8HubDrawIndexedIndirectCount {
    uint64_t buffer;
    uint64_t offset;
    uint64_t count_buffer;
    uint64_t count_buffer_offset;
    uint32_t max_draw_count;
    uint32_t stride;
    uint64_t reserved;
} MT8HubDrawIndexedIndirectCount; /* 48 bytes */

typedef struct MT8HubDispatch {
    uint32_t x, y, z;
    uint32_t reserved;
} MT8HubDispatch;           /* 16 bytes */

typedef struct MT8HubDispatchIndirect {
    uint64_t buffer;
    uint64_t offset;
} MT8HubDispatchIndirect;   /* 16 bytes */

/* Renderer bridge entry points exported by the V14A158 renderer dylib. */
typedef int (*MT8BridgeRecordHubBatchFn)(uint64_t vk_command_buffer, MT8HubBatch *batch);
typedef void (*MT8BridgeNoteHubEventFn)(uint32_t hub_id, uint32_t phase);
typedef void (*MT8BridgeGetHubStatsFn)(char *out, size_t out_cap);

#ifdef __cplusplus
} /* extern "C" */

class MVKCommandEncoder;
bool mt8ApplyNativeHubBatchState(MVKCommandEncoder *cmdEncoder, const MT8HubBatch *batch);
void mt8FreeNativeHubBatch(MT8HubBatch *batch);
bool mt8NativeHubStatsEnabled();
uint64_t mt8HubStatsNowNs();
void mt8HubStatsNoteEncode(uint64_t hub_id, uint32_t opcode, uint64_t start_ns,
                           uint64_t encoded_calls, uint64_t capacity, uint32_t flags);
void mt8HubStatsNoteStateOnlyBatch(uint64_t hub_id, uint32_t op_count, uint32_t flags);
void mt8HubNotifyMetal4DirectDraw();
void mt8HubNotifyMetal4IndirectDraw();

struct MT8NativeHubEncodeScope {
    uint64_t hub_id = 0;
    uint64_t capacity = 0;
    uint64_t encoded_calls = 0;
    uint64_t start_ns = 0;
    uint32_t opcode = 0;
    uint32_t flags = 0;
    bool active = false;

    void begin(MT8HubBatch *batch, uint64_t cap, uint64_t calls);
    void noteDirectDrawCall() { if (active) encoded_calls += 1; }
    void noteIndirectDrawCall() { if (active) encoded_calls += 1; }
    ~MT8NativeHubEncodeScope();
};
#endif
