/*
 * MT8 native Metal 4 engine-call replacement foundation (V14A157 batch B1/B2 seed).
 *
 * C ABI consumed by the recompiled engine/runtime. Every handle is an opaque
 * retained object token; never dereference it in C. The implementation owns
 * the Metal objects, residency membership and command-buffer lifetimes.
 *
 * The first consumers are the focused GPU regression and the env-gated retail
 * self-test. This is deliberately independent of MoltenVK/Vulkan types: native
 * engine call sites can be moved onto this API without reconstructing Vulkan
 * state objects.
 */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void *MT8NativeGPU;
typedef void *MT8NativeBuffer;
typedef void *MT8NativeTexture;
typedef void *MT8NativeShaderLibrary;
typedef void *MT8NativeComputePipeline;
typedef void *MT8NativeRenderPipeline;
typedef void *MT8NativeArgumentTable;
typedef void *MT8NativeCommand;
typedef void *MT8NativeComputeEncoder;
typedef void *MT8NativeRenderEncoder;
typedef void *MT8NativeFence;
typedef void *MT8NativeHeap;
typedef void *MT8NativeTextureView;
typedef void *MT8NativeSampler;
typedef void *MT8NativeTimestampPool;

/* Opaque native resource kinds/generations tracked by the single authoritative
 * MT8 native GPU resource registry. */
typedef enum MT8NativeResourceKind {
    MT8_NATIVE_RK_NONE = 0,
    MT8_NATIVE_RK_BUFFER = 1,
    MT8_NATIVE_RK_TEXTURE = 2,
    MT8_NATIVE_RK_TEXTURE_VIEW = 3,
    MT8_NATIVE_RK_SAMPLER = 4,
    MT8_NATIVE_RK_HEAP = 5,
    MT8_NATIVE_RK_SHADER_LIBRARY = 6,
    MT8_NATIVE_RK_COMPUTE_PIPELINE = 7,
    MT8_NATIVE_RK_RENDER_PIPELINE = 8,
    MT8_NATIVE_RK_ARGUMENT_TABLE = 9,
    MT8_NATIVE_RK_TIMESTAMP_POOL = 10,
    MT8_NATIVE_RK_FENCE = 11,
    MT8_NATIVE_RK_COMMAND = 12,
} MT8NativeResourceKind;

typedef struct MT8NativeRegistryStats {
    uint64_t live_total;
    uint64_t live_buffers;
    uint64_t live_textures;
    uint64_t live_texture_views;
    uint64_t live_samplers;
    uint64_t live_heaps;
    uint64_t live_shader_libraries;
    uint64_t live_compute_pipelines;
    uint64_t live_render_pipelines;
    uint64_t live_argument_tables;
    uint64_t live_timestamp_pools;
    uint64_t live_fences;
    uint64_t live_commands;
    uint64_t destroy_pending;
    uint64_t retired_total;
    uint64_t rejected_invalid_handles;
    uint64_t bind_updates;
    uint64_t committed_commands;
    uint64_t buffer_bytes_live;
    uint64_t texture_bytes_live;
    uint64_t heap_bytes_live;
    uint64_t next_generation;
} MT8NativeRegistryStats;

typedef enum MT8NativeFilter {
    MT8_NATIVE_FILTER_NEAREST = 0,
    MT8_NATIVE_FILTER_LINEAR = 1,
} MT8NativeFilter;

typedef enum MT8NativeAddressMode {
    MT8_NATIVE_ADDRESS_REPEAT = 0,
    MT8_NATIVE_ADDRESS_MIRRORED_REPEAT = 1,
    MT8_NATIVE_ADDRESS_CLAMP_TO_EDGE = 2,
    MT8_NATIVE_ADDRESS_CLAMP_TO_ZERO = 3,
} MT8NativeAddressMode;

typedef struct MT8NativeSamplerDesc {
    uint32_t min_filter;       /* MT8NativeFilter */
    uint32_t mag_filter;       /* MT8NativeFilter */
    uint32_t mip_filter;       /* MT8NativeFilter */
    uint32_t address_u;        /* MT8NativeAddressMode */
    uint32_t address_v;        /* MT8NativeAddressMode */
    uint32_t address_w;        /* MT8NativeAddressMode */
    uint32_t max_anisotropy;   /* 1..16, 0 means 1 */
    uint32_t compare_enable;
    uint32_t compare_func;     /* MTLCompareFunction value */
    float min_lod;
    float max_lod;
    float lod_bias;
} MT8NativeSamplerDesc;

enum {
    MT8_NATIVE_TIMESTAMP_64BIT = 1u << 0,
    MT8_NATIVE_TIMESTAMP_WAIT = 1u << 1,
    MT8_NATIVE_TIMESTAMP_WITH_AVAILABILITY = 1u << 2,
    MT8_NATIVE_TIMESTAMP_PARTIAL = 1u << 3,
};

typedef enum MT8NativeStorage {
    MT8_NATIVE_STORAGE_SHARED = 0,
    MT8_NATIVE_STORAGE_PRIVATE = 1,
} MT8NativeStorage;

typedef enum MT8NativePixelFormat {
    MT8_NATIVE_PF_RGBA8_UNORM = 0,
    MT8_NATIVE_PF_BGRA8_UNORM,
    MT8_NATIVE_PF_RGBA16_FLOAT,
    MT8_NATIVE_PF_R32_FLOAT,
    MT8_NATIVE_PF_R32_UINT,
    MT8_NATIVE_PF_DEPTH32_FLOAT,
} MT8NativePixelFormat;

enum {
    MT8_NATIVE_USAGE_SHADER_READ = 1u << 0,
    MT8_NATIVE_USAGE_SHADER_WRITE = 1u << 1,
    MT8_NATIVE_USAGE_RENDER_TARGET = 1u << 2,
};

enum {
    MT8_NATIVE_RENDER_STAGE_VERTEX = 1u << 0,
    MT8_NATIVE_RENDER_STAGE_FRAGMENT = 1u << 1,
};

/* Device / queue bring-up. Returns 0 on success, negative on failure. */
int mt8_native_gpu_create(MT8NativeGPU *out, char *name, size_t name_cap,
                          uint64_t *working_set, uint32_t *metal4,
                          char *err, size_t err_cap);
void mt8_native_gpu_destroy(MT8NativeGPU gpu);

/* Buffers and 2D textures. Residency is registered when created and removed
 * after the last in-flight command using the object completes. */
int mt8_native_buffer_create(MT8NativeGPU gpu, uint64_t length,
                             MT8NativeStorage storage, const void *initial_bytes,
                             const char *label, MT8NativeBuffer *out,
                             char *err, size_t err_cap);
void mt8_native_buffer_destroy(MT8NativeBuffer buffer);
uint64_t mt8_native_buffer_length(MT8NativeBuffer buffer);
uint64_t mt8_native_buffer_gpu_address(MT8NativeBuffer buffer);
void *mt8_native_buffer_contents(MT8NativeBuffer buffer);

int mt8_native_texture_create_2d(MT8NativeGPU gpu, uint32_t width, uint32_t height,
                                 uint32_t mipmaps, MT8NativePixelFormat format,
                                 uint32_t usage, MT8NativeStorage storage,
                                 const char *label, MT8NativeTexture *out,
                                 char *err, size_t err_cap);
void mt8_native_texture_destroy(MT8NativeTexture texture);
uint32_t mt8_native_texture_width(MT8NativeTexture texture);
uint32_t mt8_native_texture_height(MT8NativeTexture texture);
uint32_t mt8_native_texture_pixel_format(MT8NativeTexture texture);

/* Shader libraries and pipeline-state objects. Libraries can be loaded from an
 * AOT .metallib or compiled from MSL for self-tests and late shaders. */
int mt8_native_shader_library_from_source(MT8NativeGPU gpu, const char *msl,
                                          MT8NativeShaderLibrary *out,
                                          char *err, size_t err_cap);
int mt8_native_shader_library_from_file(MT8NativeGPU gpu, const char *metallib_path,
                                        MT8NativeShaderLibrary *out,
                                        char *err, size_t err_cap);
void mt8_native_shader_library_destroy(MT8NativeShaderLibrary library);

int mt8_native_compute_pipeline_create(MT8NativeShaderLibrary library,
                                       const char *function_name, const char *label,
                                       MT8NativeComputePipeline *out,
                                       char *err, size_t err_cap);
void mt8_native_compute_pipeline_destroy(MT8NativeComputePipeline pipeline);

int mt8_native_render_pipeline_create(MT8NativeShaderLibrary library,
                                      const char *vertex_function,
                                      const char *fragment_function,
                                      MT8NativePixelFormat color_format,
                                      const char *label,
                                      MT8NativeRenderPipeline *out,
                                      char *err, size_t err_cap);
void mt8_native_render_pipeline_destroy(MT8NativeRenderPipeline pipeline);

/* Argument tables replace descriptor-set reconstruction on the draw path:
 * bindings are GPU addresses / texture resource IDs written once per batch. */
int mt8_native_argtable_create(MT8NativeGPU gpu, uint32_t max_buffers,
                               uint32_t max_textures, uint32_t max_samplers,
                               MT8NativeArgumentTable *out, char *err, size_t err_cap);
void mt8_native_argtable_destroy(MT8NativeArgumentTable table);
int mt8_native_argtable_set_buffer(MT8NativeArgumentTable table, uint32_t index,
                                   MT8NativeBuffer buffer, uint64_t offset);
int mt8_native_argtable_set_texture(MT8NativeArgumentTable table, uint32_t index,
                                    MT8NativeTexture texture);
int mt8_native_argtable_set_texture_view(MT8NativeArgumentTable table, uint32_t index,
                                         MT8NativeTextureView view);
int mt8_native_argtable_set_sampler(MT8NativeArgumentTable table, uint32_t index,
                                    MT8NativeSampler sampler);

/* Native heap allocation, texture views and samplers: complete resource
 * lifecycle (allocation, descriptor updates, GPU consumption, sync, deferred
 * completion retirement). */
int mt8_native_heap_create(MT8NativeGPU gpu, uint64_t size, MT8NativeStorage storage,
                           const char *label, MT8NativeHeap *out, char *err, size_t err_cap);
void mt8_native_heap_destroy(MT8NativeHeap heap);
uint64_t mt8_native_heap_size(MT8NativeHeap heap);
uint64_t mt8_native_heap_used_bytes(MT8NativeHeap heap);
int mt8_native_buffer_create_from_heap(MT8NativeHeap heap, uint64_t length,
                                       const void *initial_bytes, const char *label,
                                       MT8NativeBuffer *out, char *err, size_t err_cap);
int mt8_native_texture_create_2d_from_heap(MT8NativeHeap heap, uint32_t width, uint32_t height,
                                           uint32_t mipmaps, MT8NativePixelFormat format,
                                           uint32_t usage, const char *label,
                                           MT8NativeTexture *out, char *err, size_t err_cap);
int mt8_native_texture_view_create(MT8NativeTexture texture, MT8NativePixelFormat format,
                                   uint32_t first_mip, uint32_t mip_count,
                                   uint32_t first_slice, uint32_t slice_count,
                                   const char *label, MT8NativeTextureView *out,
                                   char *err, size_t err_cap);
void mt8_native_texture_view_destroy(MT8NativeTextureView view);
uint32_t mt8_native_texture_view_width(MT8NativeTextureView view);
uint32_t mt8_native_texture_view_height(MT8NativeTextureView view);
int mt8_native_sampler_create(MT8NativeGPU gpu, const MT8NativeSamplerDesc *desc,
                              const char *label, MT8NativeSampler *out, char *err, size_t err_cap);
void mt8_native_sampler_destroy(MT8NativeSampler sampler);
int mt8_native_registry_stats(MT8NativeGPU gpu, MT8NativeRegistryStats *out);
uint64_t mt8_native_resource_generation(void *handle);
uint32_t mt8_native_resource_kind(void *handle);

/* Fences are MTLSharedEvent values; a commit signals the fence after all work
 * submitted to the queue before it. */
int mt8_native_fence_create(MT8NativeGPU gpu, MT8NativeFence *out,
                            char *err, size_t err_cap);
void mt8_native_fence_destroy(MT8NativeFence fence);
int mt8_native_fence_wait(MT8NativeFence fence, uint64_t value,
                          uint64_t timeout_ms);

int mt8_native_cmd_create(MT8NativeGPU gpu, MT8NativeCommand *out,
                          char *err, size_t err_cap);
int mt8_native_cmd_begin(MT8NativeCommand cmd, char *err, size_t err_cap);
int mt8_native_cmd_commit(MT8NativeCommand cmd, MT8NativeFence fence,
                          uint64_t *out_fence_value, char *err, size_t err_cap);
int mt8_native_cmd_wait_feedback(MT8NativeCommand cmd, uint64_t timeout_ms);
void mt8_native_cmd_destroy(MT8NativeCommand cmd);

int mt8_native_compute_begin(MT8NativeCommand cmd, MT8NativeComputeEncoder *out,
                             char *err, size_t err_cap);
int mt8_native_compute_set_pipeline(MT8NativeComputeEncoder encoder,
                                    MT8NativeComputePipeline pipeline);
int mt8_native_compute_set_args(MT8NativeComputeEncoder encoder,
                                MT8NativeArgumentTable table);
int mt8_native_compute_dispatch(MT8NativeComputeEncoder encoder,
                                uint32_t threads_x, uint32_t threads_y, uint32_t threads_z,
                                uint32_t tg_x, uint32_t tg_y, uint32_t tg_z);
int mt8_native_compute_dispatch_indirect(MT8NativeComputeEncoder encoder,
                                         MT8NativeBuffer args, uint64_t offset,
                                         uint32_t tg_x, uint32_t tg_y, uint32_t tg_z);
int mt8_native_compute_barrier(MT8NativeComputeEncoder encoder);
int mt8_native_compute_copy_texture_to_buffer(MT8NativeComputeEncoder encoder,
                                              MT8NativeTexture texture,
                                              MT8NativeBuffer buffer,
                                              uint64_t offset, uint32_t bytes_per_row);
int mt8_native_compute_end(MT8NativeComputeEncoder encoder);

int mt8_native_render_begin(MT8NativeCommand cmd, MT8NativeTexture color,
                            bool clear, const float clear_rgba[4],
                            MT8NativeRenderEncoder *out, char *err, size_t err_cap);
int mt8_native_render_set_pipeline(MT8NativeRenderEncoder encoder,
                                   MT8NativeRenderPipeline pipeline);
int mt8_native_render_set_args(MT8NativeRenderEncoder encoder,
                               MT8NativeArgumentTable table, uint32_t stage_mask);
int mt8_native_render_set_viewport(MT8NativeRenderEncoder encoder,
                                   double x, double y, double w, double h);
int mt8_native_render_set_scissor(MT8NativeRenderEncoder encoder,
                                  uint32_t x, uint32_t y, uint32_t w, uint32_t h);
int mt8_native_render_draw(MT8NativeRenderEncoder encoder, uint32_t vertex_start,
                           uint32_t vertex_count, uint32_t instance_count);
int mt8_native_render_draw_indexed(MT8NativeRenderEncoder encoder, MT8NativeBuffer index_buffer,
                                   uint64_t index_offset, uint32_t index_count,
                                   uint32_t instance_count);
int mt8_native_render_draw_indexed_indirect(MT8NativeRenderEncoder encoder,
                                            MT8NativeBuffer index_buffer, uint64_t index_offset,
                                            MT8NativeBuffer indirect_buffer,
                                            uint64_t indirect_offset);
int mt8_native_render_end(MT8NativeRenderEncoder encoder);

/* Genuine Metal 4 GPU execution timestamps through MTL4CounterHeap and
 * MTL4CommandBuffer/encoder timestamp writes. Timestamp results are raw GPU
 * ticks; timestampPeriodNs = 1e9 / queryTimestampFrequency. Ordering,
 * availability, reset, wait/partial flags and result layout follow Vulkan
 * query semantics for the native backend. The engine's hybrid host-clock
 * query path remains provisional and separate until native command recording
 * uses these facilities. */
int mt8_native_timestamp_pool_create(MT8NativeGPU gpu, uint32_t count, const char *label,
                                     MT8NativeTimestampPool *out, char *err, size_t err_cap);
void mt8_native_timestamp_pool_destroy(MT8NativeTimestampPool pool);
uint32_t mt8_native_timestamp_pool_count(MT8NativeTimestampPool pool);
int mt8_native_timestamp_pool_reset(MT8NativeTimestampPool pool, uint32_t first, uint32_t count);
int mt8_native_cmd_write_timestamp(MT8NativeCommand cmd, MT8NativeTimestampPool pool, uint32_t index);
int mt8_native_compute_write_timestamp(MT8NativeComputeEncoder encoder, MT8NativeTimestampPool pool,
                                       uint32_t index, uint32_t precise);
int mt8_native_render_write_timestamp(MT8NativeRenderEncoder encoder, MT8NativeTimestampPool pool,
                                      uint32_t index, uint32_t stage_mask, uint32_t precise);
int mt8_native_timestamp_pool_get_results(MT8NativeTimestampPool pool, uint32_t first, uint32_t count,
                                          size_t data_size, void *data, uint64_t stride,
                                          uint32_t flags, uint32_t *out_vk_result);
int mt8_native_gpu_timestamp_frequency(MT8NativeGPU gpu, uint64_t *out_hz);
double mt8_native_gpu_timestamp_period_ns(MT8NativeGPU gpu);
int mt8_native_cmd_gpu_times(MT8NativeCommand cmd, double *out_start_s, double *out_end_s);

/* Focused native GPU regression: device/queue, argument-table buffer and
 * texture bindings, AOT/runtime shader pipelines, compute dispatch, render pass
 * draw, barrier/copy, fence ordering and deferred resource lifetime. */
int mt8_native_selftest_run(void);
/* Idempotent env-gated entry called by the historical renderer open path after
 * runtime/Steam/guest boot (not as a pre-main constructor, which perturbs fixed
 * address-space/module setup). Runs only when MT8_NATIVE_METAL4_SELFTEST is set. */
void mt8_native_maybe_run_selftest(void);

#ifdef __cplusplus
}
#endif
