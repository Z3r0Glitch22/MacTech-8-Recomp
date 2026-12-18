/*
 * MT8 Full Native Integration Mandate (V14A167) — independent native Metal 4
 * renderer C ABI.
 *
 * This is the engine-facing native renderer, NOT a Vulkan emulation layer.
 * Handles are opaque native objects owned by one authoritative MT8NRContext
 * registry (generations, in-flight refs, dependency refs, completion-based
 * retirement). Every operation executes directly on Metal 4 (MTL4CommandQueue,
 * MTL4CommandBuffer, MTL4 encoders, MTL4ArgumentTable, MTL4CounterHeap and
 * placement sparse resources). There are no MoltenVK/Vulkan dependencies.
 */
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void *MT8NRContext;
typedef void *MT8NRMemory;
typedef void *MT8NRBuffer;
typedef void *MT8NRImage;
typedef void *MT8NRImageView;
typedef void *MT8NRSampler;
typedef void *MT8NRShaderLibrary;
typedef void *MT8NRShaderModule;
typedef void *MT8NRPipeline;
typedef void *MT8NRDescriptorLayout;
typedef void *MT8NRPipelineLayout;
typedef void *MT8NRDescriptorPool;
typedef void *MT8NRDescriptorSet;
typedef void *MT8NRCommandPool;
typedef void *MT8NRCommand;
typedef void *MT8NRFence;
typedef void *MT8NRSemaphore;
typedef void *MT8NRTimestampPool;
typedef void *MT8NRRenderTarget;
typedef void *MT8NRSurface;
typedef void *MT8NRSwapchain;
typedef void *MT8NRMetalFXSpatial;

typedef enum MT8NRResult {
    MT8NR_OK = 0,
    MT8NR_NOT_READY = 1,
    MT8NR_TIMEOUT = 2,
    MT8NR_ERR_INVALID = -1,
    MT8NR_ERR_UNSUPPORTED = -2,
    MT8NR_ERR_OOM = -3,
    MT8NR_ERR_DEVICE = -4,
    MT8NR_ERR_SHADER = -5,
    MT8NR_ERR_PIPELINE = -6,
    MT8NR_ERR_REGISTRY = -7,
} MT8NRResult;

typedef enum MT8NRFormat {
    MT8NR_FMT_UNDEFINED = 0,
    MT8NR_FMT_R8_UNORM,
    MT8NR_FMT_R8_UINT,
    MT8NR_FMT_R16_UINT,
    MT8NR_FMT_R16G16_UINT,
    MT8NR_FMT_R32_UINT,
    MT8NR_FMT_R32_SFLOAT,
    MT8NR_FMT_R16G16_SFLOAT,
    MT8NR_FMT_R16G16B16A16_SFLOAT,
    MT8NR_FMT_R32G32_SFLOAT,
    MT8NR_FMT_R32G32B32A32_SFLOAT,
    MT8NR_FMT_R8G8B8A8_UNORM,
    MT8NR_FMT_B8G8R8A8_UNORM,
    MT8NR_FMT_R8G8_UNORM,
    MT8NR_FMT_R16_UNORM,
    MT8NR_FMT_R16_SFLOAT,
    MT8NR_FMT_DEPTH32_SFLOAT,
    MT8NR_FMT_DEPTH32_SFLOAT_STENCIL8,
    MT8NR_FMT_BC7_RGBA_UNORM,
} MT8NRFormat;

typedef enum MT8NRStorage {
    MT8NR_STORAGE_SHARED = 0,
    MT8NR_STORAGE_PRIVATE = 1,
} MT8NRStorage;

enum {
    MT8NR_BUF_VERTEX = 1u << 0,
    MT8NR_BUF_INDEX = 1u << 1,
    MT8NR_BUF_UNIFORM = 1u << 2,
    MT8NR_BUF_STORAGE = 1u << 3,
    MT8NR_BUF_INDIRECT = 1u << 4,
    MT8NR_BUF_TRANSFER_SRC = 1u << 5,
    MT8NR_BUF_TRANSFER_DST = 1u << 6,
    MT8NR_BUF_DEVICE_ADDRESS = 1u << 7,
    MT8NR_BUF_SPARSE = 1u << 8,
    MT8NR_BUF_ACCELERATION_STRUCTURE = 1u << 9,
    MT8NR_BUF_MAPPABLE = 1u << 10,
};

enum {
    MT8NR_IMG_SAMPLED = 1u << 0,
    MT8NR_IMG_STORAGE = 1u << 1,
    MT8NR_IMG_COLOR_ATTACHMENT = 1u << 2,
    MT8NR_IMG_DEPTH_ATTACHMENT = 1u << 3,
    MT8NR_IMG_TRANSFER_SRC = 1u << 4,
    MT8NR_IMG_TRANSFER_DST = 1u << 5,
    MT8NR_IMG_PRESENT = 1u << 6,
    MT8NR_IMG_SPARSE = 1u << 7,
};

enum {
    MT8NR_STAGE_VERTEX = 1u << 0,
    MT8NR_STAGE_FRAGMENT = 1u << 1,
    MT8NR_STAGE_COMPUTE = 1u << 2,
    MT8NR_STAGE_BLIT = 1u << 3,
    MT8NR_STAGE_TRANSFER = 1u << 3,
    MT8NR_STAGE_ACCELERATION_STRUCTURE = 1u << 4,
    MT8NR_STAGE_ALL_GRAPHICS = MT8NR_STAGE_VERTEX | MT8NR_STAGE_FRAGMENT,
    MT8NR_STAGE_ALL = 0x1fu,
};

typedef struct MT8NRRegistryStats {
    uint64_t live_total, live_memories, live_buffers, live_images, live_image_views, live_samplers;
    uint64_t live_shader_libraries, live_shader_modules, live_pipelines, live_descriptor_layouts;
    uint64_t live_pipeline_layouts, live_descriptor_pools, live_descriptor_sets, live_command_pools;
    uint64_t live_commands, live_fences, live_semaphores, live_timestamp_pools, live_render_targets;
    uint64_t live_surfaces, live_swapchains, live_metalfx;
    uint64_t destroy_pending, retired_total, rejected_invalid_handles, bind_updates, committed_commands;
    uint64_t memory_bytes_live, buffer_bytes_live, image_bytes_live;
    uint64_t next_generation;
    uint64_t timestamp_frequency_hz;
} MT8NRRegistryStats;

typedef struct MT8NRBufferDesc {
    uint64_t size;
    uint32_t usage;          /* MT8NR_BUF_* */
    uint32_t storage;        /* MT8NRStorage */
    uint32_t flags;          /* bit0 = sparse placement buffer */
    uint32_t _pad;
    const char *label;
} MT8NRBufferDesc;

typedef struct MT8NRImageDesc {
    uint32_t width, height, depth;
    uint32_t mip_levels, array_layers;
    uint32_t format;         /* MT8NRFormat */
    uint32_t usage;          /* MT8NR_IMG_* */
    uint32_t storage;        /* MT8NRStorage */
    uint32_t sparse;
    const char *label;
} MT8NRImageDesc;

typedef struct MT8NRImageViewDesc {
    MT8NRImage image;
    uint32_t format;         /* 0 = same */
    uint32_t first_mip, mip_count;
    uint32_t first_layer, layer_count;
    const char *label;
} MT8NRImageViewDesc;

typedef struct MT8NRSamplerDesc {
    uint32_t min_filter;     /* 0 nearest, 1 linear */
    uint32_t mag_filter;
    uint32_t mip_filter;     /* 0 not mipmapped, 1 nearest, 2 linear */
    uint32_t address_u;      /* 0 repeat, 1 mirrored repeat, 2 clamp edge, 3 clamp zero */
    uint32_t address_v;
    uint32_t address_w;
    uint32_t max_anisotropy;
    uint32_t compare_enable;
    uint32_t compare_func;
    float min_lod, max_lod, lod_bias;
    const char *label;
} MT8NRSamplerDesc;

typedef struct MT8NRMemoryRequirements {
    uint64_t size;
    uint64_t alignment;
    uint32_t memory_type_bits;
    uint32_t sparse_page_size;
} MT8NRMemoryRequirements;

typedef struct MT8NRSparseBind {
    MT8NRBuffer buffer;
    uint64_t offset;
    uint64_t size;
    MT8NRMemory memory;
    uint64_t memory_offset;
} MT8NRSparseBind;

typedef enum MT8NRDescriptorType {
    MT8NR_DESC_UNIFORM_BUFFER = 0,
    MT8NR_DESC_STORAGE_BUFFER = 1,
    MT8NR_DESC_SAMPLED_IMAGE = 2,
    MT8NR_DESC_STORAGE_IMAGE = 3,
    MT8NR_DESC_SAMPLER = 4,
    MT8NR_DESC_COMBINED_IMAGE_SAMPLER = 5,
    MT8NR_DESC_ACCELERATION_STRUCTURE = 6,
    MT8NR_DESC_INPUT_ATTACHMENT = 7,
} MT8NRDescriptorType;

/* Native descriptor binding maps a descriptor set binding directly onto
 * physical Metal 4 argument-table slots (buffer_index / texture_index /
 * sampler_index). This avoids reconstructing MoltenVK descriptor-set objects. */
typedef struct MT8NRDescriptorBinding {
    uint32_t binding;
    uint32_t type;           /* MT8NRDescriptorType */
    uint32_t count;
    uint32_t stages;
    uint32_t buffer_index;
    uint32_t texture_index;
    uint32_t sampler_index;
    uint32_t _pad;
} MT8NRDescriptorBinding;

typedef struct MT8NRDescriptorWrite {
    uint32_t binding;
    uint32_t array_index;
    uint32_t type;           /* MT8NRDescriptorType */
    uint32_t _pad;
    MT8NRBuffer buffer;
    uint64_t offset;
    uint64_t range;
    MT8NRImage image;
    MT8NRImageView image_view;
    MT8NRSampler sampler;
} MT8NRDescriptorWrite;

typedef struct MT8NRPushConstantRange {
    uint32_t stages;
    uint32_t offset;
    uint32_t size;
    uint32_t msl_buffer_index;
} MT8NRPushConstantRange;

typedef struct MT8NRGraphicsPipelineDesc {
    MT8NRFormat color_formats[8];
    uint32_t color_count;
    MT8NRFormat depth_format;
    MT8NRFormat stencil_format;
    uint8_t blend_enable[8];
    uint8_t write_r, write_g, write_b, write_a;
    uint8_t depth_test, depth_write, depth_compare;
    uint8_t cull_mode;       /* 0 none, 1 front, 2 back */
    uint8_t triangle_fill;   /* 0 fill, 1 lines */
    uint8_t topology;        /* 0 triangles */
    uint8_t _pad[3];
    float blend_constant[4];
    const char *label;
} MT8NRGraphicsPipelineDesc;

typedef struct MT8NRRenderAttachmentDesc {
    MT8NRImageView view;
    uint32_t load_op;        /* 0 load, 1 clear, 2 dont care */
    uint32_t store_op;       /* 0 store, 1 dont care */
    float clear_color[4];
    uint32_t _pad;
} MT8NRRenderAttachmentDesc;

typedef struct MT8NRRenderTargetDesc {
    MT8NRRenderAttachmentDesc colors[8];
    uint32_t color_count;
    MT8NRImageView depth;
    uint32_t depth_load_op, depth_store_op;
    float depth_clear;
    uint32_t stencil_load_op, stencil_store_op;
    uint32_t width, height;
    uint32_t layers;
    const char *label;
} MT8NRRenderTargetDesc;

typedef struct MT8NRTimestampResult {
    uint64_t value;
    uint32_t available;
    uint32_t _pad;
} MT8NRTimestampResult;

/* ---------------- B1/B2 context, memory, resources ---------------- */
int mt8nr_context_create(MT8NRContext *out, char *name, size_t name_cap,
                         uint64_t *working_set, uint32_t *metal4,
                         char *err, size_t err_cap);
void mt8nr_context_destroy(MT8NRContext ctx);
void *mt8nr_context_device(MT8NRContext ctx);   /* bridged id<MTLDevice> for RT integration */
void *mt8nr_context_queue(MT8NRContext ctx);    /* bridged id<MTL4CommandQueue> */
void *mt8nr_context_residency(MT8NRContext ctx); /* bridged id<MTLResidencySet> for shared RT residency */
int mt8nr_context_registry_stats(MT8NRContext ctx, MT8NRRegistryStats *out);
uint64_t mt8nr_context_timestamp_frequency(MT8NRContext ctx);
double mt8nr_context_timestamp_period_ns(MT8NRContext ctx);
uint64_t mt8nr_sparse_page_size(MT8NRContext ctx);
int mt8nr_context_set_aot_path(MT8NRContext ctx, const char *aot_dir, char *err, size_t err_cap);
int mt8nr_context_aot_stats(MT8NRContext ctx, uint32_t *targets, uint32_t *pipelines,
                            uint32_t *loaded_metallibs, char *err, size_t err_cap);

int mt8nr_memory_create(MT8NRContext ctx, uint64_t size, uint32_t placement,
                        const char *label, MT8NRMemory *out, char *err, size_t err_cap);
void mt8nr_memory_destroy(MT8NRMemory memory);
uint64_t mt8nr_memory_size(MT8NRMemory memory);
uint64_t mt8nr_memory_used(MT8NRMemory memory);
uint64_t mt8nr_resource_generation(void *handle);
uint32_t mt8nr_resource_kind(void *handle);

int mt8nr_buffer_plan(MT8NRContext ctx, const MT8NRBufferDesc *desc, MT8NRMemoryRequirements *out);
int mt8nr_buffer_create(MT8NRContext ctx, const MT8NRBufferDesc *desc,
                        MT8NRBuffer *out, char *err, size_t err_cap);
int mt8nr_buffer_bind_memory(MT8NRBuffer buffer, MT8NRMemory memory, uint64_t offset,
                             char *err, size_t err_cap);
int mt8nr_buffer_create_bound(MT8NRContext ctx, uint64_t size, uint32_t usage, uint32_t storage,
                              const void *initial_bytes, const char *label,
                              MT8NRBuffer *out, char *err, size_t err_cap);
void mt8nr_buffer_destroy(MT8NRBuffer buffer);
uint64_t mt8nr_buffer_size(MT8NRBuffer buffer);
uint64_t mt8nr_buffer_device_address(MT8NRBuffer buffer);
void *mt8nr_buffer_map(MT8NRBuffer buffer, uint64_t offset, uint64_t size);
void mt8nr_buffer_unmap(MT8NRBuffer buffer);

int mt8nr_image_plan(MT8NRContext ctx, const MT8NRImageDesc *desc, MT8NRMemoryRequirements *out);
int mt8nr_image_create(MT8NRContext ctx, const MT8NRImageDesc *desc,
                       MT8NRImage *out, char *err, size_t err_cap);
int mt8nr_image_bind_memory(MT8NRImage image, MT8NRMemory memory, uint64_t offset,
                            char *err, size_t err_cap);
int mt8nr_image_create_bound(MT8NRContext ctx, const MT8NRImageDesc *desc,
                             MT8NRImage *out, char *err, size_t err_cap);
void mt8nr_image_destroy(MT8NRImage image);
MT8NRImageView mt8nr_image_native_view(MT8NRImage image);
int mt8nr_image_view_create(const MT8NRImageViewDesc *desc, MT8NRImageView *out,
                            char *err, size_t err_cap);
void mt8nr_image_view_destroy(MT8NRImageView view);
int mt8nr_sampler_create(MT8NRContext ctx, const MT8NRSamplerDesc *desc,
                         MT8NRSampler *out, char *err, size_t err_cap);
void mt8nr_sampler_destroy(MT8NRSampler sampler);
int mt8nr_queue_bind_sparse(MT8NRContext ctx, uint32_t bind_count, const MT8NRSparseBind *binds,
                            char *err, size_t err_cap);

/* ---------------- B2 shaders, AOT, descriptor/pipeline objects ---------------- */
int mt8nr_shader_library_from_msl(MT8NRContext ctx, const char *msl, const char *label,
                                  MT8NRShaderLibrary *out, char *err, size_t err_cap);
int mt8nr_shader_library_from_metallib(MT8NRContext ctx, const char *path, const char *entry_name,
                                       MT8NRShaderLibrary *out, char *err, size_t err_cap);
void mt8nr_shader_library_destroy(MT8NRShaderLibrary library);
int mt8nr_shader_module_create_from_library(MT8NRShaderLibrary library, const char *entry_name,
                                            const char *label, MT8NRShaderModule *out,
                                            char *err, size_t err_cap);
int mt8nr_shader_module_create_from_msl(MT8NRContext ctx, const char *msl, const char *entry_name,
                                        const char *label, MT8NRShaderModule *out,
                                        char *err, size_t err_cap);
int mt8nr_shader_module_create_from_spirv(MT8NRContext ctx, const void *words, size_t byte_size,
                                          const char *entry_point, const char *label,
                                          MT8NRShaderModule *out, char *err, size_t err_cap);
void mt8nr_shader_module_destroy(MT8NRShaderModule module);
uint32_t mt8nr_shader_module_kind(MT8NRShaderModule module);

int mt8nr_descriptor_layout_create(MT8NRContext ctx, const MT8NRDescriptorBinding *bindings,
                                   uint32_t binding_count, const char *label,
                                   MT8NRDescriptorLayout *out, char *err, size_t err_cap);
/* Argument-buffer descriptor sets: bindings are encoded with MTLArgumentEncoder at
 * each binding's physical indices and the encoded buffer is bound at [[buffer(set_index)]].
 * Required for MoltenVK/SPIRV-Cross captured MSL (`spvDescriptorSetBufferN` structs). */
int mt8nr_descriptor_layout_create_argument(MT8NRContext ctx, const MT8NRDescriptorBinding *bindings,
                                            uint32_t binding_count, const char *label,
                                            MT8NRDescriptorLayout *out, char *err, size_t err_cap);
void mt8nr_descriptor_layout_destroy(MT8NRDescriptorLayout layout);
int mt8nr_pipeline_layout_create(MT8NRContext ctx, const MT8NRDescriptorLayout *sets,
                                 uint32_t set_count, const MT8NRPushConstantRange *ranges,
                                 uint32_t range_count, const char *label,
                                 MT8NRPipelineLayout *out, char *err, size_t err_cap);
void mt8nr_pipeline_layout_destroy(MT8NRPipelineLayout layout);

int mt8nr_descriptor_pool_create(MT8NRContext ctx, uint32_t max_sets, uint32_t max_bindings,
                                 const char *label, MT8NRDescriptorPool *out,
                                 char *err, size_t err_cap);
void mt8nr_descriptor_pool_destroy(MT8NRDescriptorPool pool);
int mt8nr_descriptor_pool_reset(MT8NRDescriptorPool pool);
int mt8nr_descriptor_set_allocate(MT8NRDescriptorPool pool, MT8NRDescriptorLayout layout,
                                  MT8NRDescriptorSet *out, char *err, size_t err_cap);
int mt8nr_descriptor_set_free(MT8NRDescriptorSet set);
int mt8nr_descriptor_set_write(MT8NRDescriptorSet set, const MT8NRDescriptorWrite *write);
int mt8nr_descriptor_set_copy(MT8NRDescriptorSet dst, MT8NRDescriptorSet src);

int mt8nr_compute_pipeline_create(MT8NRContext ctx, MT8NRPipelineLayout layout,
                                  MT8NRShaderModule module, const char *entry_name,
                                  const char *label, MT8NRPipeline *out,
                                  char *err, size_t err_cap);
int mt8nr_graphics_pipeline_create(MT8NRContext ctx, MT8NRPipelineLayout layout,
                                   MT8NRShaderModule vertex_module, const char *vertex_entry,
                                   MT8NRShaderModule fragment_module, const char *fragment_entry,
                                   const MT8NRGraphicsPipelineDesc *desc,
                                   MT8NRPipeline *out, char *err, size_t err_cap);
void mt8nr_pipeline_destroy(MT8NRPipeline pipeline);
uint32_t mt8nr_pipeline_kind(MT8NRPipeline pipeline); /* 1 compute, 2 graphics */

/* ---------------- B3/B4/B5 commands, sync, queries ---------------- */
int mt8nr_command_pool_create(MT8NRContext ctx, const char *label, MT8NRCommandPool *out,
                              char *err, size_t err_cap);
void mt8nr_command_pool_destroy(MT8NRCommandPool pool);
int mt8nr_command_pool_reset(MT8NRCommandPool pool);
int mt8nr_command_allocate(MT8NRCommandPool pool, MT8NRCommand *out, char *err, size_t err_cap);
void mt8nr_command_destroy(MT8NRCommand cmd);
int mt8nr_command_begin(MT8NRCommand cmd, char *err, size_t err_cap);
int mt8nr_command_end(MT8NRCommand cmd, char *err, size_t err_cap);
int mt8nr_command_reset(MT8NRCommand cmd, char *err, size_t err_cap);

int mt8nr_fence_create(MT8NRContext ctx, MT8NRFence *out, char *err, size_t err_cap);
void mt8nr_fence_destroy(MT8NRFence fence);
int mt8nr_fence_reset(MT8NRFence fence);
int mt8nr_fence_status(MT8NRFence fence, uint32_t *signaled);
int mt8nr_fence_wait(MT8NRFence fence, uint64_t timeout_ms);
int mt8nr_semaphore_create(MT8NRContext ctx, MT8NRSemaphore *out, char *err, size_t err_cap);
void mt8nr_semaphore_destroy(MT8NRSemaphore semaphore);
int mt8nr_queue_submit(MT8NRContext ctx, MT8NRCommand cmd, MT8NRFence fence,
                       uint64_t *out_fence_value, char *err, size_t err_cap);
int mt8nr_queue_submit_batch(MT8NRContext ctx, const MT8NRCommand *cmds, uint32_t cmd_count,
                             const MT8NRSemaphore *wait_sems, const uint64_t *wait_values,
                             uint32_t wait_count, const MT8NRSemaphore *signal_sems,
                             const uint64_t *signal_values, uint32_t signal_count,
                             MT8NRFence fence, uint64_t *out_fence_value,
                             char *err, size_t err_cap);
int mt8nr_queue_wait_idle(MT8NRContext ctx, uint64_t timeout_ms);
int mt8nr_command_wait_feedback(MT8NRCommand cmd, uint64_t timeout_ms);
int mt8nr_command_gpu_times(MT8NRCommand cmd, double *out_start_s, double *out_end_s);

int mt8nr_render_target_create(MT8NRContext ctx, const MT8NRRenderTargetDesc *desc,
                               MT8NRRenderTarget *out, char *err, size_t err_cap);
void mt8nr_render_target_destroy(MT8NRRenderTarget target);

int mt8nr_cmd_begin_render_pass(MT8NRCommand cmd, MT8NRRenderTarget target, char *err, size_t err_cap);
int mt8nr_cmd_end_render_pass(MT8NRCommand cmd);
int mt8nr_cmd_bind_pipeline(MT8NRCommand cmd, MT8NRPipeline pipeline);
int mt8nr_cmd_bind_descriptor_set(MT8NRCommand cmd, uint32_t set_index, MT8NRDescriptorSet set,
                                  uint32_t dynamic_offset_count, const uint32_t *dynamic_offsets);
int mt8nr_cmd_push_constants(MT8NRCommand cmd, uint32_t stages, uint32_t offset, uint32_t size,
                             const void *data);
int mt8nr_cmd_set_viewport(MT8NRCommand cmd, float x, float y, float w, float h, float min_depth, float max_depth);
int mt8nr_cmd_set_scissor(MT8NRCommand cmd, int32_t x, int32_t y, uint32_t w, uint32_t h);
int mt8nr_cmd_set_depth_bias(MT8NRCommand cmd, float constant_factor, float clamp, float slope_factor);
int mt8nr_cmd_set_line_width(MT8NRCommand cmd, float width);
int mt8nr_cmd_set_stencil_reference(MT8NRCommand cmd, uint32_t ref);
int mt8nr_cmd_bind_vertex_buffer(MT8NRCommand cmd, uint32_t binding, MT8NRBuffer buffer,
                                 uint64_t offset, uint32_t stride);
int mt8nr_cmd_bind_index_buffer(MT8NRCommand cmd, MT8NRBuffer buffer, uint64_t offset, uint32_t index_type);
int mt8nr_cmd_draw(MT8NRCommand cmd, uint32_t vertex_count, uint32_t instance_count,
                   uint32_t first_vertex, uint32_t first_instance);
int mt8nr_cmd_draw_indexed(MT8NRCommand cmd, uint32_t index_count, uint32_t instance_count,
                           uint32_t first_index, int32_t vertex_offset, uint32_t first_instance);
int mt8nr_cmd_draw_indirect(MT8NRCommand cmd, MT8NRBuffer args, uint64_t offset,
                            uint32_t draw_count, uint32_t stride);
int mt8nr_cmd_draw_indexed_indirect(MT8NRCommand cmd, MT8NRBuffer args, uint64_t offset,
                                    uint32_t draw_count, uint32_t stride);
int mt8nr_cmd_dispatch(MT8NRCommand cmd, uint32_t x, uint32_t y, uint32_t z);
int mt8nr_cmd_dispatch_threadgroups(MT8NRCommand cmd, uint32_t gx, uint32_t gy, uint32_t gz,
                                    uint32_t tx, uint32_t ty, uint32_t tz);
int mt8nr_cmd_dispatch_indirect(MT8NRCommand cmd, MT8NRBuffer args, uint64_t offset);
/* Vulkan-shaped dispatch: x/y/z are workgroup counts using the compute pipeline's
 * recorded local workgroup size (mt8nr_pipeline_set_threadgroup). */
int mt8nr_cmd_dispatch_workgroups(MT8NRCommand cmd, uint32_t gx, uint32_t gy, uint32_t gz);
int mt8nr_cmd_dispatch_indirect_workgroups(MT8NRCommand cmd, MT8NRBuffer args, uint64_t offset);
int mt8nr_pipeline_set_threadgroup(MT8NRPipeline pipeline, uint32_t tx, uint32_t ty, uint32_t tz);
/* Dynamic descriptor bindings are marked by bit0 of MT8NRDescriptorBinding._pad;
 * this returns the per-set dynamic offset count consumed at bind time. */
uint32_t mt8nr_descriptor_set_dynamic_count(MT8NRDescriptorSet set);
int mt8nr_cmd_copy_buffer(MT8NRCommand cmd, MT8NRBuffer src, uint64_t src_offset,
                          MT8NRBuffer dst, uint64_t dst_offset, uint64_t size);
int mt8nr_cmd_fill_buffer(MT8NRCommand cmd, MT8NRBuffer dst, uint64_t offset, uint64_t size, uint32_t value);
int mt8nr_cmd_copy_buffer_to_image(MT8NRCommand cmd, MT8NRBuffer src, uint64_t src_offset,
                                   MT8NRImage dst, uint32_t mip, uint32_t layer,
                                   uint32_t width, uint32_t height, uint32_t bytes_per_row);
int mt8nr_cmd_copy_image_to_buffer(MT8NRCommand cmd, MT8NRImage src, uint32_t mip, uint32_t layer,
                                   MT8NRBuffer dst, uint64_t dst_offset,
                                   uint32_t width, uint32_t height, uint32_t bytes_per_row);
int mt8nr_cmd_copy_image(MT8NRCommand cmd, MT8NRImage src, uint32_t src_mip, uint32_t src_layer,
                         MT8NRImage dst, uint32_t dst_mip, uint32_t dst_layer,
                         uint32_t width, uint32_t height);
int mt8nr_cmd_clear_color_image(MT8NRCommand cmd, MT8NRImage dst, uint32_t mip, uint32_t layer,
                                const float rgba[4]);
int mt8nr_cmd_barrier(MT8NRCommand cmd, uint32_t src_stage_mask, uint32_t dst_stage_mask,
                      uint32_t memory_mask);

int mt8nr_timestamp_pool_create(MT8NRContext ctx, uint32_t count, const char *label,
                                MT8NRTimestampPool *out, char *err, size_t err_cap);
void mt8nr_timestamp_pool_destroy(MT8NRTimestampPool pool);
uint32_t mt8nr_timestamp_pool_count(MT8NRTimestampPool pool);
int mt8nr_timestamp_pool_reset(MT8NRTimestampPool pool, uint32_t first, uint32_t count);
int mt8nr_cmd_write_timestamp(MT8NRCommand cmd, MT8NRTimestampPool pool, uint32_t index);
int mt8nr_timestamp_pool_get_results(MT8NRTimestampPool pool, uint32_t first, uint32_t count,
                                     MT8NRTimestampResult *out, uint64_t timeout_ms);

/* ---------------- B7 presentation / MetalFX ---------------- */
int mt8nr_surface_create(MT8NRContext ctx, void *metal_layer, const char *label,
                         MT8NRSurface *out, char *err, size_t err_cap);
void mt8nr_surface_destroy(MT8NRSurface surface);
int mt8nr_swapchain_create(MT8NRSurface surface, uint32_t width, uint32_t height,
                           MT8NRFormat format, uint32_t image_count,
                           MT8NRSwapchain *out, char *err, size_t err_cap);
void mt8nr_swapchain_destroy(MT8NRSwapchain swapchain);
int mt8nr_swapchain_acquire_next_image(MT8NRSwapchain swapchain, uint64_t timeout_ms,
                                       MT8NRImage *out_image, char *err, size_t err_cap);
int mt8nr_swapchain_present(MT8NRSwapchain swapchain, MT8NRImage image, char *err, size_t err_cap);

int mt8nr_metalfx_spatial_create(MT8NRContext ctx, MT8NRFormat input_format,
                                 MT8NRFormat output_format, uint32_t input_width,
                                 uint32_t input_height, uint32_t output_width,
                                 uint32_t output_height, uint32_t color_processing_mode,
                                 MT8NRMetalFXSpatial *out, char *err, size_t err_cap);
void mt8nr_metalfx_spatial_destroy(MT8NRMetalFXSpatial scaler);
int mt8nr_metalfx_spatial_encode(MT8NRMetalFXSpatial scaler, MT8NRCommand cmd,
                                 MT8NRImage input, MT8NRImage output, char *err, size_t err_cap);

/* Focused native GPU selftest and engine wrapper binding helpers. */
int mt8nr_selftest_run(void);

#ifdef __cplusplus
}
#endif
