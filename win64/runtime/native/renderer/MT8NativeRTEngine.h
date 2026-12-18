/*
 * MT8 Native Engine Ray-Tracing Bridge (V14A168 batch B6 engine integration).
 *
 * Engine-level ray-tracing subsystem layered directly on the B6 native Metal 4
 * core (MT8NativeRT.h). It owns NO Metal 3 / Vulkan / MoltenVK concepts: the
 * engine token registries, pipeline model, shader binding table (SBT) records
 * and trace recording below are implemented with MTL4 compute pipelines,
 * MTLIntersectionFunctionTable / MTLVisibleFunctionTable, MTL4ArgumentTable
 * bindings and MTL4ComputeCommandEncoder dispatches.
 *
 * ---------------------------------------------------------------------------
 * WHAT THIS LAYER ADDS ON TOP OF MT8NativeRT
 * ---------------------------------------------------------------------------
 *  1. Opaque engine context (`MT8NRteContext`) that attaches to the shared
 *     host renderer objects (bridged id<MTLDevice>, id<MTL4CommandQueue>,
 *     id<MTLResidencySet> passed as void*) or creates a standalone RT context
 *     for tests. It wraps one MT8RTContext (created internally or attached via
 *     MT8NRteContextDesc.rt_context).
 *  2. Token registries:
 *       - `pipeline_token` (uint64_t) -> native MT8RTPipeline + resolved
 *         argument-table layout + linked-function metadata. Each registration
 *         consumes a context-monotonic `pipeline_generation` that is never
 *         reused, so a stale token/generation can be detected with
 *         MT8NRE_ERR_STALE.
 *       - `accel_token` (uint64_t) -> native MT8RTAccel (BLAS or TLAS) with a
 *         context-monotonic `accel_generation`. `mt8nr_rtengine_unregister_accel`
 *         unregisters the token immediately and retires the native acceleration
 *         structure completion-safely (residency removal + deallocation happen
 *         once the last noted commit serial has completed). Retired generations
 *         remain queryable (PENDING -> FINALIZED) through a bounded history.
 *  3. Engine RT pipeline model (`MT8NRtePipelineDesc`): trace kernel name,
 *     linked intersection / callable / private function names, named groups,
 *     max call stack depth, threadgroup metadata, static / dynamic / legacy
 *     linking flags and the argument-table binding layout. It compiles a native
 *     MT8RTPipeline via MT8NativeRT and registers it under the engine token.
 *     `mt8nr_rtengine_pipeline_function_handle` returns native shader-group
 *     handles (intersection / visible) for SBT record population.
 *  4. Native shader binding table (`MT8NRteSbtTable`) with Vulkan KHR SBT
 *     region *semantics* lowered onto Metal function tables + an optional
 *     argument-buffer metadata record (see "SBT MAPPING" below).
 *  5. Trace recording directly on a caller-provided open
 *     `id<MTL4ComputeCommandEncoder>` (bridged void*) inside the primary
 *     renderer's command timeline: direct, threadgroups and GPU-driven indirect
 *     variants, plus a callback-style engine entry point for
 *     MT8NativeEngineBridge's MT8_HUB_OP_TRACE_RAYS / TRACE_RAYS_INDIRECT.
 *
 * ---------------------------------------------------------------------------
 * SBT MAPPING (Vulkan KHR ray-tracing SBT -> native Metal 4 records)
 * ---------------------------------------------------------------------------
 * A Vulkan trace call passes four strided regions (raygen, miss, hit, callable)
 * of `{device_address, stride, size}`. Metal has no SBT record blob; ray
 * generation, miss handling and closest-hit shading are fused into one trace
 * compute kernel (see MT8NativeRT.h). The native table `MT8NRteSbtTable` holds
 * per-region record arrays created from the pipeline's shader-group handles:
 *
 *   raygen   (region[0]) -> trace kernel of the bound pipeline. Raygen records
 *                           carry opaque 64-bit `user_data` and optional
 *                           per-raygen hit/callable/miss table overrides. The
 *                           resolved raygen record index selects which record's
 *                           metadata/overrides are active for the trace; Metal
 *                           still dispatches the single pipeline kernel.
 *   hit      (region[2]) -> MTLIntersectionFunctionTable entries. Record index
 *                           `i` is populated with an intersection function
 *                           handle (`mt8nr_rtengine_sbt_set_hit_function`) or an
 *                           builtin opaque-triangle signature
 *                           (`mt8nr_rtengine_sbt_set_hit_signature`). At trace
 *                           time the TLAS instance's
 *                           `intersectionFunctionTableOffset` + geometry's
 *                           `intersectionFunctionTableOffset` index the table
 *                           (use MT8NRteAccelInfo.gpu_resource_id and
 *                           MT8RTInstanceIndirect when building the TLAS). This
 *                           is exact Vulkan hit-group indexing semantics; the
 *                           guest adapter maps `instanceShaderBindingTableRecordOffset`
 *                           to the Metal IFT offset when it fills instances.
 *   callable (region[3]) -> MTLVisibleFunctionTable entries populated from
 *                           `[[visible]]` handles
 *                           (`mt8nr_rtengine_sbt_set_callable_function`), index
 *                           = callable record index.
 *   miss     (region[1]) -> MTLVisibleFunctionTable entries populated from
 *                           `[[visible]]` handles
 *                           (`mt8nr_rtengine_sbt_set_miss_function`), index =
 *                           miss record index. Lowering miss shaders to a
 *                           visible function table is a native convention for
 *                           kernels compiled to call `miss_table[idx]()`;
 *                           kernels that fuse misses into the trace kernel
 *                           simply never set miss functions (no miss table is
 *                           bound). The flag MT8NRE_TRACE_FLAG_MISS_VISIBLE_TABLE
 *                           forces the bind when miss_count > 0.
 *   metadata (optional)  -> argument-buffer dispatch record `MT8NRteSbtMetadata`
 *                           in a ring of MT8NRE_SBT_METADATA_SLOTS slots inside
 *                           a GPU buffer owned by the table. Bound via
 *                           `setAddress` when MT8NRE_TRACE_FLAG_BIND_METADATA is
 *                           passed and `layout.sbt_metadata_buffer_index != 0`.
 *                           Shaders read the active raygen/resolved region
 *                           base/count/mode fields and per-record `user_data`
 *                           (opaque engine payload, e.g. push-constant/material
 *                           index). The struct layout is shared with MSL.
 *
 * Region resolution at trace time:
 *   - `regions == NULL`, or all four regions zero, or flag
 *     MT8NRE_TRACE_FLAG_USE_TABLE_DEFAULTS -> "table defaults": raygen record 0
 *     and the full capacity of every region are active.
 *   - Otherwise every non-empty region must lie inside a device span previously
 *     bound with `mt8nr_rtengine_sbt_bind_device_region`
 *     (`device_address`, `stride`, `size`, `first_record`). Structural
 *     validation requires: non-zero address, stride > 0 and a multiple of 8,
 *     size a multiple of stride, region stride equal to the span stride, region
 *     address aligned to the span stride relative to the span base, and the
 *     resolved record range within the table capacity. The resolved base record
 *     index is `span.first_record + (region.device_address - span.device_address)
 *     / span.stride`. `mt8nr_rtengine_sbt_resolve_regions` exposes this
 *     resolution without recording anything, so the guest adapter can
 *     pre-validate. `regions` may be cast directly from the 4-entry
 *     `MT8HubSbtRegion` array in MT8HubTraceRays / MT8HubTraceRaysIndirect
 *     (identical layout, verified by static asserts in the implementation).
 *   - Stateless traces: when the pipeline token has no default SBT table and
 *     opts->sbt_table is NULL, regions must be empty/zero. Only the scene
 *     binding (and caller bindings) are used; this is the path for plain
 *     trace kernels that do not use function tables.
 *
 * Approximated / deferred by design (no Metal 4 API exists or out of scope):
 *   - Multiple distinct ray-generation shader entry points per pipeline: one
 *     trace kernel per pipeline; multiple raygen SBT records only switch
 *     metadata/table overrides.
 *   - Closest-hit / any-hit / intersection shader separation: MSL fuses them
 *     into the trace kernel + linked `[[intersection(...)]]` functions.
 *   - SBT record payloads larger than one 64-bit user_data word: engines index
 *     their own resident material buffer with the user_data value.
 *   - Vulkan's opaque 32-byte shader-group handle blobs: native handles are
 *     MT8RTFunctionHandle values queried per function name; the guest adapter
 *     maps `vkGetRayTracingShaderGroupHandlesKHR` onto these records.
 *   - Runtime shader-group linking beyond MTL4 static/dynamic linking
 *     (`maxCallStackDepth`), intersection-function-buffer bindings and
 *     per-instance "SBT record offsets" that exceed the IFT entry range
 *     (table capacity is bounded by MT8NRE_SBT_MAX_HIT_RECORDS).
 *   - Trace dispatch is a normal compute dispatch of the trace kernel:
 *     `width x height x depth` map to grid threads (or threadgroups with
 *     MT8NRE_TRACE_FLAG_THREADGROUPS); indirect traces read
 *     MTLDispatchThreadsIndirectArguments (24 bytes) or
 *     MTLDispatchThreadgroupsIndirectArguments (12 bytes) from GPU memory.
 *
 * ---------------------------------------------------------------------------
 * RESIDENCY / SYNCHRONIZATION CONTRACT (Metal 4 is untracked)
 * ---------------------------------------------------------------------------
 *  - When attached to the renderer (bridged device/queue/residency_set), every
 *    pipeline state, intersection/visible function table, acceleration
 *    structure and SBT metadata buffer created here is added to the shared
 *    MTLResidencySet (which the renderer has already attached to its queue and
 *    command buffers). Caller-owned ray/output/count buffers must be made
 *    resident by the renderer's residency set.
 *  - Trace recording takes an already-open MTL4ComputeCommandEncoder; this
 *    layer binds the pipeline state + argument table and encodes the dispatch.
 *    It never opens, ends or commits the encoder/command buffer. The caller
 *    owns ordering barriers (e.g. ACCELERATION -> DISPATCH after a TLAS build,
 *    via MT8NativeRT's barrier or the renderer's own barrier encoding).
 *  - After committing a command buffer on the shared queue, call
 *    `mt8nr_rtengine_note_commit(ctx, &serial)` so completion serials advance;
 *    `mt8nr_rtengine_unregister_accel` retires against the latest serial, and
 *    `mt8nr_rtengine_wait_serial` / `mt8nr_rtengine_reap` finalize retired
 *    acceleration structures. `mt8nr_rtengine_commit_feedback` returns GPU
 *    start/end times for serials submitted through mt8_rt_context_submit.
 *  - Destroying an SBT table or unregistering a pipeline token invalidates
 *    those handles immediately: do it only after GPU work referencing them has
 *    completed (wait on the renderer fence / wait_serial).
 *
 * ---------------------------------------------------------------------------
 * INTEGRATION RECIPE
 * ---------------------------------------------------------------------------
 *   // 1. Adapter creation (primary guest adapter, B1-B5 context):
 *   MT8NRteContextDesc cd = {0};
 *   cd.struct_size = sizeof(cd);
 *   cd.device = mt8nr_context_device(nrCtx);       // bridged id<MTLDevice>
 *   cd.queue  = mt8nr_context_queue(nrCtx);        // bridged id<MTL4CommandQueue>
 *   cd.residency_set = mt8nr_context_residency(nrCtx); // bridged id<MTLResidencySet>
 *   MT8NRteContext te = NULL;
 *   mt8nr_rtengine_context_create(&te, &cd, err, sizeof err);
 *
 *   // 2. RT pipeline token (vkCreateRayTracingPipelinesKHR):
 *   MT8NRtePipelineDesc pd = {0};
 *   pd.struct_size = sizeof(pd);
 *   pd.rt_library = rtLibrary;                     // from mt8nr_rtengine_library_* (or mt8_rt_library_*)
 *   pd.kernel_name = "rt_trace_kernel";
 *   pd.intersection_function_names = ...; pd.intersection_function_count = ...;
 *   pd.callable_function_names = ...;     pd.callable_function_count = ...;
 *   pd.max_call_stack_depth = 16; pd.flags = MT8NRE_PIPELINE_FLAG_DYNAMIC_LINKING;
 *   pd.layout = (MT8NRteBindingLayout){ .struct_size = sizeof(MT8NRteBindingLayout),
 *                                       .scene_buffer_index = 0, .hit_table_buffer_index = 1,
 *                                       .callable_table_buffer_index = 2,
 *                                       .miss_table_buffer_index = 3,
 *                                       .sbt_metadata_buffer_index = 7 };
 *   mt8nr_rtengine_create_pipeline(te, enginePipelineToken, &pd, NULL, err, sizeof err);
 *
 *   // 3. Acceleration structures: create BLAS/TLAS with the B6 core APIs on
 *   //    mt8nr_rtengine_context_rt(te) (mt8_rt_blas_create / mt8_rt_tlas_create,
 *   //    build with mt8_rt_cmd_build) and register the handles:
 *   mt8nr_rtengine_register_accel(te, engineBlasToken, blas, 0, err, sizeof err);
 *   mt8nr_rtengine_register_accel(te, engineTlasToken, tlas, 0, err, sizeof err);
 *
 *   // 4. SBT (vkCmdTraceRaysKHR region setup): create a native table for the
 *   //    pipeline, populate records from queried function handles, bind the
 *   //    engine's SBT device address spans, then record traces.
 *   MT8NRteSbtTableDesc sd = {0};
 *   sd.struct_size = sizeof(sd); sd.pipeline_token = enginePipelineToken;
 *   sd.raygen_count = 1; sd.miss_count = 4; sd.hit_count = 8; sd.callable_count = 4;
 *   mt8nr_rtengine_sbt_table_create(te, &sd, &sbt, err, sizeof err);
 *   mt8nr_rtengine_sbt_set_hit_function(sbt, 0, hitHandle, 0);
 *   mt8nr_rtengine_sbt_bind_device_region(sbt, &(MT8NRteSbtDeviceRegion){
 *       .struct_size = sizeof(MT8NRteSbtDeviceRegion), .kind = MT8NRE_SBT_REGION_HIT,
 *       .device_address = engineSbtHitBase, .stride = 64, .size = 8 * 64 }, err, sizeof err);
 *   // ... miss/callable/raygen spans likewise ...
 *
 *   // 5. Inside the primary renderer's open MTL4ComputeCommandEncoder:
 *   MT8NRteTraceOptions to = {0};
 *   to.struct_size = sizeof(to);
 *   to.bridged_argument_table = (__bridge void *)rendererArgumentTable; // holds rays/out/count
 *   mt8nr_rtengine_record_trace_on_encoder(te, (__bridge void *)computeEncoder,
 *       enginePipelineToken, engineTlasToken, &hubRegions, width, height, depth,
 *       MT8NRE_TRACE_FLAG_BIND_METADATA, &to, &result, err, sizeof err);
 *
 *   // 6. After the primary commits its command buffer on the shared queue:
 *   uint64_t serial = 0;
 *   mt8nr_rtengine_note_commit(te, &serial, err, sizeof err);
 *   // On TLAS destroy: mt8nr_rtengine_unregister_accel(te, engineTlasToken, &retireSerial, ...);
 *   //                  mt8nr_rtengine_wait_serial(te, retireSerial, 5000, err, sizeof err);
 *   //                  mt8nr_rtengine_reap(te, &reaped, err, sizeof err);
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "MT8NativeRT.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------------- */
/* Opaque handles (retained native objects; never dereference in C).          */
/* ------------------------------------------------------------------------- */
typedef void *MT8NRteContext;    /* engine RT context (token registries + underlying MT8RTContext) */
typedef void *MT8NRteSbtTable;   /* native SBT table (IFT/VFT records + metadata buffer + spans) */

/* ------------------------------------------------------------------------- */
/* Result codes                                                               */
/* ------------------------------------------------------------------------- */
typedef enum MT8NRteResult {
    MT8NRE_OK = 0,
    MT8NRE_NOT_READY = 1,
    MT8NRE_ERR_INVALID = -1,     /* NULL / malformed descriptor / bad argument */
    MT8NRE_ERR_NOT_FOUND = -2,   /* unknown token, region not mapped, missing function */
    MT8NRE_ERR_METAL = -3,       /* Metal allocation / compilation / encoder failure */
    MT8NRE_ERR_UNSUPPORTED = -4, /* capability or feature unavailable */
    MT8NRE_ERR_STATE = -5,       /* wrong object kind, destroyed handle, mismatched context */
    MT8NRE_ERR_LIMIT = -6,       /* index / count / record range out of bounds */
    MT8NRE_ERR_TIMEOUT = -7,     /* fence wait timed out */
    MT8NRE_ERR_EXISTS = -8,      /* token already registered as live */
    MT8NRE_ERR_STALE = -9,       /* expected generation does not match live generation */
    MT8NRE_ERR_ABORTED = -10,    /* will_record callback declined the trace */
} MT8NRteResult;

/* ------------------------------------------------------------------------- */
/* Context                                                                    */
/* ------------------------------------------------------------------------- */
enum {
    MT8NRE_CONTEXT_FLAG_NONE = 0,
    MT8NRE_CONTEXT_ATTACH_DEVICE = 1u << 0,      /* descriptive; presence of desc->device selects attach */
    MT8NRE_CONTEXT_ATTACH_QUEUE = 1u << 1,       /* descriptive; presence of desc->queue selects attach */
    MT8NRE_CONTEXT_SHARED_RESIDENCY = 1u << 2,   /* descriptive; presence of desc->residency_set selects attach */
    MT8NRE_CONTEXT_ATTACH_RT_CONTEXT = 1u << 3,  /* descriptive; presence of desc->rt_context selects wrap */
};

typedef struct MT8NRteContextDesc {
    uint32_t struct_size;       /* sizeof(MT8NRteContextDesc) or 0 */
    uint32_t flags;             /* MT8NRE_CONTEXT_* (informational) */
    void *device;               /* optional bridged id<MTLDevice>; NULL => system default device */
    void *queue;                /* optional bridged id<MTL4CommandQueue>; NULL => RT-owned queue */
    void *residency_set;        /* optional bridged id<MTLResidencySet>; NULL => RT-owned set */
    MT8RTContext rt_context;    /* optional existing B6 context to wrap (borrowed; not destroyed by this ctx) */
    const char *label;
} MT8NRteContextDesc;

typedef struct MT8NRteContextInfo {
    uint64_t device_registry_id;
    uint64_t recommended_max_working_set_size;
    uint64_t timestamp_frequency_hz;
    uint64_t completed_serial;              /* last completed retire serial (GPU signaled) */
    uint32_t supports_raytracing;
    uint32_t supports_metal4;
    uint32_t owns_rt_context;               /* 1 when this layer created the MT8RTContext */
    uint32_t queue_is_attached;             /* 1 when the queue is borrowed from the host renderer */
    uint32_t residency_is_attached;         /* 1 when the RT residency set is attached to the queue */
    uint32_t shared_residency_attached;     /* 1 when residency_set was borrowed */
    uint32_t live_pipeline_tokens;
    uint32_t live_accel_tokens;
    uint32_t retired_pending;
    uint32_t reserved0;
    char device_name[128];
    char label[64];
} MT8NRteContextInfo;

typedef struct MT8NRteStats {
    uint64_t pipelines_registered;          /* create_pipeline calls that produced a live token */
    uint64_t pipelines_registered_external; /* register_pipeline calls that produced a live token */
    uint64_t pipelines_unregistered;
    uint64_t pipeline_replacements;         /* token re-registered after unregister */
    uint64_t accels_registered;             /* register_accel successes (including replacements) */
    uint64_t accels_replaced;               /* live token replaced via MT8NRE_ACCEL_REGISTER_REPLACE */
    uint64_t accels_retired;                /* unregister_accel / replacement retire operations */
    uint64_t accels_finalized;              /* retired AS handles whose serial completed */
    uint64_t accel_tokens_reused;           /* registrations reusing a previously used token */
    uint64_t sbt_tables_created;
    uint64_t sbt_tables_destroyed;
    uint64_t sbt_record_updates;            /* record setter calls that changed table state */
    uint64_t sbt_device_regions_bound;
    uint64_t sbt_device_regions_unbound;
    uint64_t sbt_resolve_calls;             /* region resolutions (public + trace-time) */
    uint64_t sbt_resolve_rejects;           /* validation failures inside resolution */
    uint64_t traces_recorded;               /* dispatches actually encoded */
    uint64_t traces_direct;
    uint64_t traces_indirect;
    uint64_t traces_engine_call;            /* record_engine_trace_on_encoder dispatches encoded */
    uint64_t traces_aborted_by_callback;    /* will_record declined */
    uint64_t trace_region_defaults_used;
    uint64_t trace_region_explicit_used;
    uint64_t trace_stateless;
    uint64_t trace_metadata_writes;
    uint64_t trace_argtable_wraps;          /* bridged_argument_table wrapped for a trace */
    uint64_t trace_external_argtables;      /* opts->arg_table used directly */
    uint64_t pipeline_handle_queries;
    uint64_t stale_generation_rejects;
    uint64_t rejected_invalid_handles;
    uint64_t commits_noted;                 /* note_commit successes */
    uint64_t feedback_queries;              /* commit_feedback calls */
    uint64_t live_sbt_tables;
    uint64_t live_pipeline_tokens;
    uint64_t live_accel_tokens;
    uint64_t retired_pending;               /* retired accel generations not finalized yet */
    uint64_t retired_finalized;             /* retired accel generations finalized */
    uint64_t next_pipeline_generation;      /* next value to be assigned (context-monotonic) */
    uint64_t next_accel_generation;         /* next value to be assigned (context-monotonic) */
    uint64_t next_trace_sequence;           /* next trace serial (1-based) */
} MT8NRteStats;

/* Create an engine RT context. When desc->rt_context is non-NULL it is wrapped
 * (borrowed; caller keeps ownership). Otherwise an MT8RTContext is created from
 * desc->device / desc->queue / desc->residency_set (NULL => standalone
 * RT-owned default device/queue/residency set). The context requires
 * MTLGPUFamilyMetal4 + hardware ray tracing. */
int mt8nr_rtengine_context_create(MT8NRteContext *out, const MT8NRteContextDesc *desc,
                                  char *err, size_t err_cap);
int mt8nr_rtengine_context_create_standalone(MT8NRteContext *out, char *err, size_t err_cap);
/* Destroys every live token, SBT table and owned native object, then releases
 * the underlying MT8RTContext when it was created by this layer. */
void mt8nr_rtengine_context_destroy(MT8NRteContext ctx);
int mt8nr_rtengine_context_query(MT8NRteContext ctx, MT8NRteContextInfo *out);
int mt8nr_rtengine_context_stats(MT8NRteContext ctx, MT8NRteStats *out);
/* Borrowed underlying B6 context for advanced calls (BLAS/TLAS creation, builds,
 * argtables, fences, handle destruction). Valid while ctx is alive. */
MT8RTContext mt8nr_rtengine_context_rt(MT8NRteContext ctx);

/* Convenience library creation on the underlying B6 context. Returned
 * MT8RTLibrary handles are owned by the caller (destroy with
 * mt8_rt_library_destroy) and outlive pipelines that reference them. */
int mt8nr_rtengine_library_from_source(MT8NRteContext ctx, const char *msl, const char *label,
                                       MT8RTLibrary *out, char *err, size_t err_cap);
int mt8nr_rtengine_library_from_file(MT8NRteContext ctx, const char *metallib_path,
                                     MT8RTLibrary *out, char *err, size_t err_cap);
int mt8nr_rtengine_library_wrap(MT8NRteContext ctx, void *mtl_library, const char *label,
                                MT8RTLibrary *out, char *err, size_t err_cap);

/* ------------------------------------------------------------------------- */
/* Argument-table binding layout                                              */
/* ------------------------------------------------------------------------- */
/* Buffer slots used by trace kernels. Zero-initialized layout selects the
 * defaults: scene 0, hit table 1, callable table 2, miss table 3, metadata
 * disabled. hit/callable/miss table index 0 selects the default (1/2/3).
 * metadata index 0 disables metadata binding; 1..30 enables it when
 * MT8NRE_TRACE_FLAG_BIND_METADATA is passed. Indexes are MTL4 argument-table
 * buffer indices (0..30). Bound slots must be distinct. */
typedef struct MT8NRteBindingLayout {
    uint32_t struct_size;                  /* sizeof(MT8NRteBindingLayout) or 0 */
    uint32_t scene_buffer_index;           /* default 0 */
    uint32_t hit_table_buffer_index;       /* default 1 */
    uint32_t callable_table_buffer_index;  /* default 2 */
    uint32_t miss_table_buffer_index;      /* default 3 */
    uint32_t sbt_metadata_buffer_index;    /* default 0 (disabled) */
} MT8NRteBindingLayout;

/* ------------------------------------------------------------------------- */
/* Engine RT pipeline tokens                                                  */
/* ------------------------------------------------------------------------- */
enum {
    MT8NRE_PIPELINE_FLAG_NONE = 0,
    MT8NRE_PIPELINE_FLAG_STATIC_LINKING = 1u << 0,   /* MTL4StaticLinkingDescriptor (default when neither static nor dynamic set) */
    MT8NRE_PIPELINE_FLAG_DYNAMIC_LINKING = 1u << 1,  /* MTL4PipelineStageDynamicLinkingDescriptor (implied by max_call_stack_depth > 0) */
    MT8NRE_PIPELINE_FLAG_SUPPORT_BINARY_LINKING = 1u << 2,
    MT8NRE_PIPELINE_FLAG_SUPPORT_INDIRECT_COMMAND_BUFFERS = 1u << 3,
    MT8NRE_PIPELINE_FLAG_LEGACY_LINKING = 1u << 4,  /* compatibility: MTLComputePipelineDescriptor + MTLLinkedFunctions */
};

/* Engine pipeline descriptor: native trace kernel + linked function names +
 * threadgroup metadata + static/dynamic linking flags + binding layout.
 * Provide exactly one of rt_library (MT8RTLibrary from this context) or
 * mtl_library (bridged id<MTLLibrary>, wrapped internally and released when
 * the token is unregistered). */
typedef struct MT8NRtePipelineDesc {
    uint32_t struct_size;                  /* sizeof(MT8NRtePipelineDesc) or 0 */
    uint32_t flags;                        /* MT8NRE_PIPELINE_FLAG_* */
    MT8RTLibrary rt_library;               /* optional native RT library handle (caller-owned) */
    void *mtl_library;                     /* optional bridged id<MTLLibrary> (wrapped internally) */
    const char *kernel_name;               /* ray-generation / trace compute kernel (required) */
    const char * const *intersection_function_names; /* [[intersection(...)]] functions linked for IFT hit groups */
    uint32_t intersection_function_count;
    const char * const *callable_function_names;     /* [[visible]] functions linked for callable/miss VFTs */
    uint32_t callable_function_count;
    /* Linked private functions (no exported handle). MSL note (verified under
     * MTL_DEBUG_LAYER=1 on macOS 27.2): the functions must be exported as
     * [[visible]] in the MSL library so that
     * MTL4StaticLinkingDescriptor.privateFunctionDescriptors resolves; a plain
     * / static MSL helper is not present in the MTL4 library function table and
     * fails validation. */
    const char * const *private_function_names;
    uint32_t private_function_count;
    const char * const *group_names;                 /* optional named function groups */
    const char * const * const *group_function_names;
    const uint32_t *group_function_counts;
    uint32_t group_count;
    uint32_t max_call_stack_depth;         /* > 0 => dynamic linking descriptor path; 0 => Metal default */
    uint32_t max_total_threads_per_threadgroup;      /* 0 => Metal default */
    uint32_t required_threads_per_threadgroup[3];    /* all zero => none */
    uint32_t threadgroup_size_is_multiple_of_execution_width;
    /* Recorded engine / MSL traversal metadata (tooling + parity; Metal host
     * pipeline fields do not exist for these; see MT8NativeRT.h). */
    uint32_t max_recursion_depth;
    uint32_t max_triangle_stack_depth;
    uint32_t max_instance_stack_depth;
    uint32_t payload_size;
    uint32_t attribute_size;
    uint32_t shader_group_count;           /* VkRayTracingPipelineCreateInfoKHR.groupCount (recorded) */
    uint32_t shader_group_handle_size;     /* VkPhysicalDeviceRayTracingPipelinePropertiesKHR (recorded) */
    uint32_t shader_group_handle_alignment;/* recorded */
    uint32_t shader_group_base_alignment;  /* recorded (SBT base alignment hint) */
    MT8NRteBindingLayout layout;           /* argument-table slots for trace binding */
    uint64_t engine_pipeline;              /* opaque engine handle recorded for diagnostics */
    const char *label;
} MT8NRtePipelineDesc;

/* Flags / identifiers for the disposable per-query info helpers. */
typedef struct MT8NRtePipelineInfo {
    uint64_t token;                        /* engine pipeline token */
    uint64_t generation;                   /* unique context-monotonic token generation */
    uint64_t engine_pipeline;              /* opaque engine handle from the descriptor */
    uint32_t flags;                        /* MT8NRE_PIPELINE_FLAG_* as accepted */
    uint32_t dynamic_linking;              /* 1 when compiled via dynamic-linking descriptor */
    uint32_t legacy_linking;               /* 1 when compiled via legacy MTLLinkedFunctions fallback */
    uint32_t linked_kernel_count;
    uint32_t linked_intersection_count;
    uint32_t linked_callable_count;
    uint32_t linked_private_count;
    uint32_t linked_group_member_count;
    uint32_t max_total_threads_per_threadgroup;
    uint32_t thread_execution_width;
    uint32_t max_call_stack_depth;
    uint32_t requires_threadgroup_size;
    uint32_t required_threads_per_threadgroup[3];
    uint32_t max_recursion_depth;
    uint32_t max_triangle_stack_depth;
    uint32_t max_instance_stack_depth;
    uint32_t payload_size;
    uint32_t attribute_size;
    uint32_t shader_group_count;
    uint32_t shader_group_handle_size;
    uint32_t shader_group_handle_alignment;
    uint32_t shader_group_base_alignment;
    uint32_t live;                         /* 1 while the token is registered */
    uint32_t live_sbt_tables;              /* tables currently created for this pipeline token */
    MT8NRteBindingLayout layout;           /* resolved argument-table slots */
    char kernel_name[128];
    char label[64];
} MT8NRtePipelineInfo;

/* Compile + register a native MT8RTPipeline under pipeline_token (non-zero,
 * not currently live; returns MT8NRE_ERR_EXISTS if live). The context owns the
 * pipeline and destroys it on unregister / context destroy. */
int mt8nr_rtengine_create_pipeline(MT8NRteContext ctx, uint64_t pipeline_token,
                                   const MT8NRtePipelineDesc *desc, MT8NRtePipelineInfo *out_info,
                                   char *err, size_t err_cap);
/* Register an already-created MT8RTPipeline (must belong to this context's B6
 * context). Ownership transfers to the engine context. layout may be NULL
 * (defaults). */
int mt8nr_rtengine_register_pipeline(MT8NRteContext ctx, uint64_t pipeline_token,
                                     MT8RTPipeline pipeline, const MT8NRteBindingLayout *layout,
                                     const char *label, MT8NRtePipelineInfo *out_info,
                                     char *err, size_t err_cap);
/* Unregister token and destroy the owned native pipeline handle immediately.
 * Call only after GPU work using the pipeline completed (or retire the token
 * after a wait). SBT tables created for the token become unusable for tracing
 * (MT8NRE_ERR_STALE / NOT_FOUND) and should be destroyed separately. */
int mt8nr_rtengine_unregister_pipeline(MT8NRteContext ctx, uint64_t pipeline_token,
                                       char *err, size_t err_cap);
int mt8nr_rtengine_pipeline_info(MT8NRteContext ctx, uint64_t pipeline_token,
                                 MT8NRtePipelineInfo *out);
/* Shader-group handle query (delegates to MTLComputePipelineState
 * functionHandleWithName:). Returns a caller-owned MT8RTFunctionHandle; destroy
 * with mt8_rt_function_handle_destroy. Kind via mt8_rt_function_handle_kind
 * (intersection/visible), name via mt8_rt_function_handle_name. */
int mt8nr_rtengine_pipeline_function_handle(MT8NRteContext ctx, uint64_t pipeline_token,
                                            const char *name, MT8RTFunctionHandle *out,
                                            char *err, size_t err_cap);
int mt8nr_rtengine_pipeline_linked_function_count(MT8NRteContext ctx, uint64_t pipeline_token);
int mt8nr_rtengine_pipeline_linked_function_info(MT8NRteContext ctx, uint64_t pipeline_token,
                                                 uint32_t index, char *name_out, size_t name_cap,
                                                 uint32_t *kind_out);

/* ------------------------------------------------------------------------- */
/* Acceleration-structure tokens                                              */
/* ------------------------------------------------------------------------- */
enum {
    MT8NRE_ACCEL_REGISTER_REPLACE = 1u << 0, /* live token: completion-safe retire old AS and replace */
};
enum {
    MT8NRE_ACCEL_KIND_BLAS = 1, /* MT8_RT_ACCEL_KIND_BLAS */
    MT8NRE_ACCEL_KIND_TLAS = 2, /* MT8_RT_ACCEL_KIND_TLAS */
};
enum {
    MT8NRE_RETIRE_STATE_LIVE = 0,
    MT8NRE_RETIRE_STATE_PENDING = 1,   /* retired; waiting for retire serial to complete */
    MT8NRE_RETIRE_STATE_FINALIZED = 2, /* native AS residency removal + deallocation done */
    MT8NRE_RETIRE_STATE_UNKNOWN = 0xFFFFFFFFu,
};

typedef struct MT8NRteAccelInfo {
    uint64_t token;
    uint64_t generation;                   /* unique context-monotonic generation */
    uint64_t gpu_resource_id;              /* MTLResourceID._impl for instance buffers / argtables */
    uint64_t size_bytes;                   /* MTLAccelerationStructure.size */
    uint64_t allocated_size_bytes;
    uint64_t build_scratch_bytes;
    uint64_t refit_scratch_bytes;
    uint32_t kind;                         /* MT8NRE_ACCEL_KIND_BLAS / TLAS */
    uint32_t state;                        /* MT8NRE_RETIRE_STATE_LIVE */
    uint32_t flags;                        /* registration flags used */
    uint32_t reserved0;
    char label[64];
} MT8NRteAccelInfo;

typedef struct MT8NRteAccelRetireInfo {
    uint64_t token;
    uint64_t generation;
    uint64_t retire_serial;                /* commit serial the retirement waited on (0 if none) */
    uint32_t kind;
    uint32_t state;                        /* MT8NRE_RETIRE_STATE_* */
    uint32_t reserved0;
    uint32_t reserved1;
    char label[64];
} MT8NRteAccelRetireInfo;

/* Register an MT8RTAccel (BLAS or TLAS, must belong to this context's B6
 * context) under accel_token (non-zero). Ownership of the handle transfers to
 * the engine context. If the token is live and flags lacks
 * MT8NRE_ACCEL_REGISTER_REPLACE -> MT8NRE_ERR_EXISTS. With REPLACE the old AS
 * is retired completion-safely (same semantics as unregister_accel) and the
 * new AS takes the token with a fresh generation. */
int mt8nr_rtengine_register_accel(MT8NRteContext ctx, uint64_t accel_token, MT8RTAccel accel,
                                  uint32_t flags, char *err, size_t err_cap);
/* Unregister accel_token immediately and completion-safely retire the native
 * AS: residency removal + deallocation happen once the last noted commit serial
 * completes. Consumes the underlying MT8RTAccel handle. out_retire_serial
 * receives that serial (0 when nothing was committed yet: destroyed at once). */
int mt8nr_rtengine_unregister_accel(MT8NRteContext ctx, uint64_t accel_token,
                                    uint64_t *out_retire_serial, char *err, size_t err_cap);
int mt8nr_rtengine_accel_info(MT8NRteContext ctx, uint64_t accel_token, MT8NRteAccelInfo *out);
/* Query the lifecycle of a generation previously returned in
 * MT8NRteAccelInfo.generation: LIVE (0) / PENDING (1) / FINALIZED (2). Returns
 * MT8NRE_ERR_NOT_FOUND when the generation was never issued (or pruned after
 * finalization beyond the bounded history). */
int mt8nr_rtengine_accel_generation_state(MT8NRteContext ctx, uint64_t generation,
                                          MT8NRteAccelRetireInfo *out);

/* ------------------------------------------------------------------------- */
/* Completion / feedback                                                      */
/* ------------------------------------------------------------------------- */
/* Call immediately after committing command buffer(s) on the shared queue;
 * enqueues the internal retire-event signal and returns the new serial. */
int mt8nr_rtengine_note_commit(MT8NRteContext ctx, uint64_t *out_serial,
                               char *err, size_t err_cap);
/* MTL4CommitFeedback GPU times for a serial produced by mt8_rt_context_submit
 * (returns MT8NRE_NOT_READY while pending). */
int mt8nr_rtengine_commit_feedback(MT8NRteContext ctx, uint64_t serial,
                                   double *out_gpu_start_s, double *out_gpu_end_s,
                                   char *err, size_t err_cap);
/* Wait until the retire event reaches serial (0 = non-blocking reap), then
 * finalize completed retired accel generations. */
int mt8nr_rtengine_wait_serial(MT8NRteContext ctx, uint64_t serial, uint64_t timeout_ms,
                               char *err, size_t err_cap);
/* Non-blocking: finalize retired accel generations whose serial completed.
 * out_reaped (optional) receives the number of newly finalized generations. */
int mt8nr_rtengine_reap(MT8NRteContext ctx, uint64_t *out_reaped, char *err, size_t err_cap);
uint64_t mt8nr_rtengine_completed_serial(MT8NRteContext ctx);

/* ------------------------------------------------------------------------- */
/* Native SBT tables (Vulkan KHR SBT region semantics)                        */
/* ------------------------------------------------------------------------- */
typedef enum MT8NRteSbtRegionKind {
    MT8NRE_SBT_REGION_RAYGEN = 0,
    MT8NRE_SBT_REGION_MISS = 1,
    MT8NRE_SBT_REGION_HIT = 2,
    MT8NRE_SBT_REGION_CALLABLE = 3,
    MT8NRE_SBT_REGION_COUNT = 4,
} MT8NRteSbtRegionKind;

enum {
    MT8NRE_SBT_REGION_NONE = 0,
    MT8NRE_SBT_REGION_EXPLICIT = 1,
    MT8NRE_SBT_REGION_TABLE_DEFAULT = 2,
};
enum {
    MT8NRE_SBT_MODE_NONE = 0,
    MT8NRE_SBT_MODE_KERNEL = 1,             /* raygen -> trace kernel of the pipeline */
    MT8NRE_SBT_MODE_INTERSECTION_TABLE = 2, /* hit -> MTLIntersectionFunctionTable entry */
    MT8NRE_SBT_MODE_VISIBLE_TABLE = 3,      /* miss/callable -> MTLVisibleFunctionTable entry */
};
enum {
    MT8NRE_SBT_FLAG_NONE = 0,
    MT8NRE_SBT_FLAG_NO_DEFAULT = 1u << 0,   /* do not become the pipeline's default SBT table */
};
enum {
    MT8NRE_SBT_RESOLVE_NONE = 0,
    MT8NRE_SBT_RESOLVE_EXPLICIT = 1,        /* explicit regions resolved through bound spans */
    MT8NRE_SBT_RESOLVE_TABLE_DEFAULTS = 2,  /* full table defaults (NULL / all-zero regions or USE_TABLE_DEFAULTS) */
};

#define MT8NRE_SBT_MAX_RAYGEN_RECORDS   16u
#define MT8NRE_SBT_MAX_MISS_RECORDS     128u
#define MT8NRE_SBT_MAX_HIT_RECORDS      512u
#define MT8NRE_SBT_MAX_CALLABLE_RECORDS 128u
#define MT8NRE_SBT_METADATA_SLOTS       8u
#define MT8NRE_SBT_METADATA_MAGIC       0x4D534254u /* 'MSBT' */
#define MT8NRE_SBT_METADATA_VERSION     1u
#define MT8NRE_SBT_METADATA_INVALID_SLOT 0xFFFFFFFFu
/* Opaque-triangle builtin signature used for hit entries that are not set
 * explicitly and as the default when default_hit_signature == 0. */
#define MT8NRE_SBT_IF_SIGNATURE_DEFAULT \
    ((uint32_t)(MT8_RT_IF_SIGNATURE_INSTANCING | MT8_RT_IF_SIGNATURE_TRIANGLE_DATA))

#define MT8NRE_SBT_USERDATA_RAYGEN_BASE   0u
#define MT8NRE_SBT_USERDATA_MISS_BASE     (MT8NRE_SBT_USERDATA_RAYGEN_BASE + MT8NRE_SBT_MAX_RAYGEN_RECORDS)
#define MT8NRE_SBT_USERDATA_HIT_BASE      (MT8NRE_SBT_USERDATA_MISS_BASE + MT8NRE_SBT_MAX_MISS_RECORDS)
#define MT8NRE_SBT_USERDATA_CALLABLE_BASE (MT8NRE_SBT_USERDATA_HIT_BASE + MT8NRE_SBT_MAX_HIT_RECORDS)
#define MT8NRE_SBT_USERDATA_COUNT         (MT8NRE_SBT_USERDATA_CALLABLE_BASE + MT8NRE_SBT_MAX_CALLABLE_RECORDS)

/* Shared with MSL: per-region dispatch record mirrored in the metadata buffer.
 * Layout stable (48 bytes). */
typedef struct MT8NRteSbtRegionRecord {
    uint64_t device_address;   /* engine SBT region device_address (0 in table-defaults mode for miss/hit/callable unless supplied) */
    uint64_t stride;           /* engine SBT stride bytes (0 in table-defaults mode when no region was supplied) */
    uint64_t size;             /* engine SBT region size bytes */
    uint32_t base_record;      /* first table record index mapped to the region */
    uint32_t record_count;     /* number of active records in the region */
    uint32_t mode;             /* MT8NRE_SBT_MODE_* (KERNEL / INTERSECTION_TABLE / VISIBLE_TABLE) */
    uint32_t source;           /* MT8NRE_SBT_REGION_* (EXPLICIT / TABLE_DEFAULT) */
    uint32_t reserved0;
    uint32_t reserved1;
} MT8NRteSbtRegionRecord;      /* 48 bytes */

/* Shared with MSL: argument-buffer SBT metadata record written once per trace
 * (ring of MT8NRE_SBT_METADATA_SLOTS slots in the table's GPU buffer). Bind by
 * GPU address at layout.sbt_metadata_buffer_index with
 * MT8NRE_TRACE_FLAG_BIND_METADATA; kernel parameter type must mirror this
 * layout (e.g. `constant SbtMeta *meta [[buffer(7)]]`). */
typedef struct MT8NRteSbtMetadata {
    uint32_t magic;                    /* MT8NRE_SBT_METADATA_MAGIC */
    uint32_t version;                  /* MT8NRE_SBT_METADATA_VERSION */
    uint32_t pipeline_generation;      /* low 32 bits of the pipeline token generation */
    uint32_t sbt_generation;           /* low 32 bits of the SBT table generation */
    uint32_t raygen_index;             /* active raygen record index */
    uint32_t hit_table_entries;        /* IFT entries bound (0 when none) */
    uint32_t callable_table_entries;   /* callable VFT entries bound (0 when none) */
    uint32_t miss_table_entries;       /* miss VFT entries bound (0 when none) */
    uint64_t raygen_user_data;         /* active raygen record user_data */
    uint64_t pipeline_token;           /* engine pipeline token */
    uint64_t reserved0;
    MT8NRteSbtRegionRecord regions[4]; /* [0]=raygen [1]=miss [2]=hit [3]=callable */
    uint64_t reserved1;
    uint64_t record_user_data[MT8NRE_SBT_USERDATA_COUNT]; /* indexed by *_USERDATA_BASE + record index */
} MT8NRteSbtMetadata;

typedef struct MT8NRteSbtTableDesc {
    uint32_t struct_size;                  /* sizeof(MT8NRteSbtTableDesc) or 0 */
    uint32_t flags;                        /* MT8NRE_SBT_FLAG_* */
    uint64_t pipeline_token;               /* live pipeline token this table belongs to */
    uint64_t expected_pipeline_generation; /* optional: 0 => bind whatever generation is live */
    uint32_t raygen_count;                 /* 0 => 1; 1..MT8NRE_SBT_MAX_RAYGEN_RECORDS */
    uint32_t miss_count;                   /* 0..MT8NRE_SBT_MAX_MISS_RECORDS */
    uint32_t hit_count;                    /* 0..MT8NRE_SBT_MAX_HIT_RECORDS hit-group records */
    uint32_t callable_count;               /* 0..MT8NRE_SBT_MAX_CALLABLE_RECORDS */
    uint32_t hit_table_function_count;     /* 0 => hit_count; otherwise IFT entry count >= hit_count (<= max) */
    uint32_t default_hit_signature;        /* opaque-triangle signature mask for unset entries; 0 => MT8NRE_SBT_IF_SIGNATURE_DEFAULT */
    const char *label;
} MT8NRteSbtTableDesc;

typedef struct MT8NRteSbtTableInfo {
    uint64_t pipeline_token;
    uint64_t pipeline_generation;
    uint64_t sbt_generation;               /* bumped on every record mutation */
    uint64_t metadata_buffer_gpu_address;
    uint32_t raygen_count;
    uint32_t miss_count;
    uint32_t hit_count;
    uint32_t callable_count;
    uint32_t hit_table_function_count;
    uint32_t default_hit_signature;
    uint32_t raygen_records_explicit;      /* raygen records set via set_raygen_record */
    uint32_t miss_functions_set;
    uint32_t hit_functions_set;            /* entries set to an intersection function handle */
    uint32_t hit_signatures_set;           /* entries set to an opaque signature */
    uint32_t callable_functions_set;
    uint32_t bound_region_count;           /* device spans currently bound */
    uint32_t live;                         /* 1 while registered */
    MT8NRteBindingLayout layout;           /* resolved layout copied from the pipeline token */
    char label[64];
} MT8NRteSbtTableInfo;

/* Create a native SBT table bound to the live pipeline token/generation.
 * Allocates the native IFT (hit) and VFTs (callable, miss) on the underlying
 * MT8RTPipeline, initializes every IFT entry to the opaque-triangle signature,
 * and allocates a resident metadata ring buffer. Without
 * MT8NRE_SBT_FLAG_NO_DEFAULT it becomes the pipeline's default table. */
int mt8nr_rtengine_sbt_table_create(MT8NRteContext ctx, const MT8NRteSbtTableDesc *desc,
                                    MT8NRteSbtTable *out, char *err, size_t err_cap);
/* Destroy immediately (caller guarantees no in-flight GPU work references it).
 * Removes the metadata buffer from the residency set and destroys the native
 * IFT/VFT wrappers. */
void mt8nr_rtengine_sbt_table_destroy(MT8NRteSbtTable table);
int mt8nr_rtengine_sbt_table_info(MT8NRteSbtTable table, MT8NRteSbtTableInfo *out);
/* Borrowed default table handle for pipeline_token (NULL when none/invalid). */
MT8NRteSbtTable mt8nr_rtengine_sbt_default_table(MT8NRteContext ctx, uint64_t pipeline_token);
/* Borrowed native table handles owned by the SBT table (NULL when not created). */
MT8RTIntersectionTable mt8nr_rtengine_sbt_table_hit_table(MT8NRteSbtTable table);
MT8RTVisibleTable mt8nr_rtengine_sbt_table_callable_table(MT8NRteSbtTable table);
MT8RTVisibleTable mt8nr_rtengine_sbt_table_miss_table(MT8NRteSbtTable table);
void *mt8nr_rtengine_sbt_table_metadata_buffer(MT8NRteSbtTable table); /* bridged id<MTLBuffer> */

/* Record population. Each successful mutation bumps sbt_generation. */
/* Raygen record: opaque user_data + optional native table overrides used when
 * this raygen record is active (replace the table's own IFT/VFT bindings for
 * the trace; overrides must belong to the same RT context). The metadata
 * record's user_data arrays are copied as listed in the table verbatim; a
 * raygen record whose overrides point at another table's native IFT/VFT does
 * not merge that table's record user_data into the metadata record. */
int mt8nr_rtengine_sbt_set_raygen_record(MT8NRteSbtTable table, uint32_t index, uint64_t user_data,
                                         MT8RTIntersectionTable hit_table_override,
                                         MT8RTVisibleTable callable_table_override,
                                         MT8RTVisibleTable miss_table_override,
                                         char *err, size_t err_cap);
/* Miss record -> MTLVisibleFunctionTable entry `index` (visible handle). */
int mt8nr_rtengine_sbt_set_miss_function(MT8NRteSbtTable table, uint32_t index,
                                         MT8RTFunctionHandle callable_handle, uint64_t user_data);
/* Hit record -> MTLIntersectionFunctionTable entry `index` (intersection handle). */
int mt8nr_rtengine_sbt_set_hit_function(MT8NRteSbtTable table, uint32_t index,
                                        MT8RTFunctionHandle intersection_handle, uint64_t user_data);
/* Hit record -> builtin opaque-triangle signature slot `index`. */
int mt8nr_rtengine_sbt_set_hit_signature(MT8NRteSbtTable table, uint32_t index,
                                         uint32_t signature_mask, uint64_t user_data);
/* Callable record -> MTLVisibleFunctionTable entry `index` (visible handle). */
int mt8nr_rtengine_sbt_set_callable_function(MT8NRteSbtTable table, uint32_t index,
                                             MT8RTFunctionHandle callable_handle, uint64_t user_data);
/* Update only the opaque 64-bit user_data of a record (mirrored to metadata). */
int mt8nr_rtengine_sbt_set_record_user_data(MT8NRteSbtTable table, uint32_t region_kind,
                                            uint32_t index, uint64_t user_data);

/* Engine SBT device span binding: declares that `first_record`.. records of
 * `kind` live at device_address + i*stride for `size/stride` records. Spans of
 * the same kind must not overlap. */
typedef struct MT8NRteSbtDeviceRegion {
    uint32_t struct_size;   /* sizeof(MT8NRteSbtDeviceRegion) or 0 */
    uint32_t flags;         /* reserved; must be 0 */
    uint32_t kind;          /* MT8NRteSbtRegionKind */
    uint32_t first_record;  /* table record index mapped to device_address */
    uint64_t device_address;/* non-zero base GPU address of the engine SBT span */
    uint64_t stride;        /* bytes per record (> 0, multiple of 8, <= 1 MiB) */
    uint64_t size;          /* span bytes (> 0, multiple of stride) */
    const char *label;
} MT8NRteSbtDeviceRegion;

int mt8nr_rtengine_sbt_bind_device_region(MT8NRteSbtTable table,
                                          const MT8NRteSbtDeviceRegion *region,
                                          char *err, size_t err_cap);
int mt8nr_rtengine_sbt_unbind_device_region(MT8NRteSbtTable table, uint32_t kind,
                                            uint64_t device_address, char *err, size_t err_cap);

/* ABI-identical to VkStridedDeviceAddressRegionKHR / MT8HubSbtRegion (24 bytes). */
typedef struct MT8NRteSbtRegion {
    uint64_t device_address;
    uint64_t stride;
    uint64_t size;
} MT8NRteSbtRegion;

/* 96 bytes; region[0]=raygen, [1]=miss, [2]=hit, [3]=callable. Castable from
 * MT8HubTraceRays.regions / MT8HubTraceRaysIndirect.regions. */
typedef struct MT8NRteSbtRegions {
    MT8NRteSbtRegion region[4];
} MT8NRteSbtRegions;

typedef struct MT8NRteSbtRegionResolution {
    uint32_t kind;                 /* 0..3 */
    uint32_t active;               /* 1 when the region is used by this trace */
    uint32_t source;               /* MT8NRE_SBT_REGION_* */
    uint32_t mode;                 /* MT8NRE_SBT_MODE_* */
    uint32_t base_record;          /* first table record index for the region */
    uint32_t record_count;         /* number of records resolved in the region */
    uint32_t table_record_count;   /* table capacity for this kind */
    uint32_t reserved0;
    uint64_t device_address;       /* region address as supplied (0 in defaults mode without explicit span) */
    uint64_t stride;
    uint64_t size;
} MT8NRteSbtRegionResolution;

typedef struct MT8NRteSbtResolved {
    uint32_t struct_size;          /* sizeof(MT8NRteSbtResolved) */
    uint32_t mode;                 /* MT8NRE_SBT_RESOLVE_* */
    uint64_t pipeline_token;
    uint64_t pipeline_generation;
    uint64_t sbt_generation;
    uint32_t raygen_index;         /* active raygen record index */
    uint32_t hit_table_entries;    /* IFT entry count available (full table capacity) */
    uint32_t callable_table_entries;
    uint32_t miss_table_entries;
    MT8NRteSbtRegionResolution region[4];
} MT8NRteSbtResolved;

/* Pure validation + region resolution (records nothing). flags recognizes
 * MT8NRE_TRACE_FLAG_USE_TABLE_DEFAULTS. Returns MT8NRE_ERR_INVALID /
 * MT8NRE_ERR_LIMIT / MT8NRE_ERR_NOT_FOUND with a diagnostic in err. */
int mt8nr_rtengine_sbt_resolve_regions(MT8NRteSbtTable table, const MT8NRteSbtRegions *regions,
                                       uint32_t flags, MT8NRteSbtResolved *out,
                                       char *err, size_t err_cap);

/* ------------------------------------------------------------------------- */
/* Trace recording                                                            */
/* ------------------------------------------------------------------------- */
enum {
    MT8NRE_TRACE_FLAG_NONE = 0,
    MT8NRE_TRACE_FLAG_USE_TABLE_DEFAULTS = 1u << 0,  /* ignore regions; use full selected table */
    MT8NRE_TRACE_FLAG_INDIRECT_THREADS = 1u << 1,    /* indirect: MTLDispatchThreadsIndirectArguments (24 B) */
    MT8NRE_TRACE_FLAG_INDIRECT_THREADGROUPS = 1u << 2,/* indirect: MTLDispatchThreadgroupsIndirectArguments (12 B); tg from options/pipeline */
    MT8NRE_TRACE_FLAG_THREADGROUPS = 1u << 3,        /* direct: width/height/depth are threadgroup counts */
    MT8NRE_TRACE_FLAG_KEEP_SCENE = 1u << 4,          /* do not touch scene slot (caller pre-bound TLAS in argtable; tlas_token ignored) */
    MT8NRE_TRACE_FLAG_NO_SBT_BINDINGS = 1u << 5,     /* do not bind IFT/VFT/metadata slots */
    MT8NRE_TRACE_FLAG_MISS_VISIBLE_TABLE = 1u << 6,  /* bind miss VFT whenever miss_count > 0 (even if no miss functions set) */
    MT8NRE_TRACE_FLAG_BIND_METADATA = 1u << 7,       /* write + bind SBT metadata record (requires layout.sbt_metadata_buffer_index != 0) */
};

/* Options for both trace entry points. Exactly one of arg_table or
 * bridged_argument_table must be supplied: the trace overwrites the scene /
 * hit / callable / miss / metadata slots of that argument table per the
 * pipeline's layout and preserves every other binding (rays, output, count...). */
typedef struct MT8NRteTraceOptions {
    uint32_t struct_size;                  /* sizeof(MT8NRteTraceOptions) or 0 */
    uint32_t flags;                        /* reserved; must be 0 */
    MT8NRteSbtTable sbt_table;             /* optional explicit table; NULL => pipeline's default table */
    MT8RTArgTable arg_table;               /* RT argtable already holding caller bindings (external) */
    void *bridged_argument_table;          /* bridged id<MTL4ArgumentTable> (wrapped for the call) when arg_table == NULL */
    uint32_t threads_per_threadgroup[3];   /* optional; all zero => pipeline required size or {min(64,maxTotal),1,1} */
    uint32_t reserved0;
    uint64_t expected_pipeline_generation; /* optional (0 = no check); mismatch => MT8NRE_ERR_STALE */
    uint64_t expected_tlas_generation;     /* optional (0 = no check); mismatch => MT8NRE_ERR_STALE */
    uint64_t expected_sbt_generation;      /* optional (0 = no check); mismatch => MT8NRE_ERR_STALE */
} MT8NRteTraceOptions;

enum {
    MT8NRE_TRACE_RESULT_NONE = 0,
    MT8NRE_TRACE_RESULT_WRAPPED_ARGTABLE = 1u << 0,
    MT8NRE_TRACE_RESULT_EXTERNAL_ARGTABLE = 1u << 1,
    MT8NRE_TRACE_RESULT_STATELESS = 1u << 2,
    MT8NRE_TRACE_RESULT_TABLE_DEFAULTS = 1u << 3,
    MT8NRE_TRACE_RESULT_INDIRECT = 1u << 4,
    MT8NRE_TRACE_RESULT_METADATA_BOUND = 1u << 5,
    MT8NRE_TRACE_RESULT_MISS_TABLE_BOUND = 1u << 6,
    MT8NRE_TRACE_RESULT_HIT_TABLE_BOUND = 1u << 7,
    MT8NRE_TRACE_RESULT_CALLABLE_TABLE_BOUND = 1u << 8,
};

typedef struct MT8NRteTraceResult {
    uint32_t struct_size;                  /* filled with sizeof(MT8NRteTraceResult) */
    uint32_t flags;                        /* MT8NRE_TRACE_RESULT_* */
    uint64_t trace_sequence;               /* context-monotonic 1-based trace counter */
    uint64_t pipeline_token;
    uint64_t pipeline_generation;
    uint64_t tlas_token;                   /* 0 when KEEP_SCENE was used */
    uint64_t tlas_generation;
    uint64_t sbt_generation;               /* 0 when stateless */
    uint32_t raygen_index;
    uint32_t hit_table_entries;            /* bound IFT entries (0 when not bound) */
    uint32_t callable_table_entries;
    uint32_t miss_table_entries;
    uint32_t metadata_slot;                /* ring slot written, or MT8NRE_SBT_METADATA_INVALID_SLOT */
    uint32_t metadata_bound;
    uint32_t grid[3];                      /* direct dispatch grid; zeros for indirect */
    uint32_t threads_per_threadgroup[3];
    uint32_t indirect;                     /* 1 for indirect trace */
    uint32_t reserved0;
    uint64_t metadata_gpu_address;         /* GPU address of the metadata record written (0 if not bound) */
    MT8NRteSbtResolved resolved;           /* region resolution snapshot (mode NONE when stateless) */
} MT8NRteTraceResult;

/* Record a direct trace (width x height x depth threads, or threadgroups with
 * MT8NRE_TRACE_FLAG_THREADGROUPS) on an already-open caller-owned
 * MTL4ComputeCommandEncoder (bridged void*). The encoder is never ended. */
int mt8nr_rtengine_record_trace_on_encoder(MT8NRteContext ctx, void *bridged_compute_encoder,
                                           uint64_t pipeline_token, uint64_t tlas_token,
                                           const MT8NRteSbtRegions *regions,
                                           uint32_t width, uint32_t height, uint32_t depth,
                                           uint32_t flags, const MT8NRteTraceOptions *opts,
                                           MT8NRteTraceResult *out_result,
                                           char *err, size_t err_cap);

/* Record a GPU-driven indirect trace on an already-open caller-owned
 * MTL4ComputeCommandEncoder. indirect_dispatch_address is the GPU address of
 * MTLDispatchThreadsIndirectArguments (flags INDIRECT_THREADS / default) or
 * MTLDispatchThreadgroupsIndirectArguments (flags INDIRECT_THREADGROUPS). */
int mt8nr_rtengine_record_trace_indirect_on_encoder(MT8NRteContext ctx,
                                           void *bridged_compute_encoder,
                                           uint64_t pipeline_token, uint64_t tlas_token,
                                           const MT8NRteSbtRegions *regions,
                                           uint64_t indirect_dispatch_address,
                                           uint32_t flags, const MT8NRteTraceOptions *opts,
                                           MT8NRteTraceResult *out_result,
                                           char *err, size_t err_cap);

/* ------------------------------------------------------------------------- */
/* Bridge-facing callback-style entry point                                   */
/* ------------------------------------------------------------------------- */
typedef enum MT8NRteEngineTraceOp {
    MT8NRE_ENGINE_TRACE_DIRECT = 1,   /* MT8_HUB_OP_TRACE_RAYS */
    MT8NRE_ENGINE_TRACE_INDIRECT = 2, /* MT8_HUB_OP_TRACE_RAYS_INDIRECT */
} MT8NRteEngineTraceOp;

/* One decoded engine trace op. Primary's MT8NativeEngineBridge fills this from
 * MT8HubTraceRays / MT8HubTraceRaysIndirect plus the currently bound RT
 * pipeline token and TLAS token. */
typedef struct MT8NRteEngineTraceCall {
    uint32_t struct_size;                  /* sizeof(MT8NRteEngineTraceCall) or 0 */
    uint32_t op;                           /* MT8NRteEngineTraceOp */
    uint64_t pipeline_token;               /* bound RT pipeline token */
    uint64_t tlas_token;                   /* bound TLAS token (ignored with KEEP_SCENE) */
    MT8NRteSbtRegions regions;             /* all-zero => selected SBT table defaults */
    uint32_t width, height, depth;         /* direct dims (ignored for INDIRECT) */
    uint64_t indirect_dispatch_address;    /* GPU address of indirect dispatch args (INDIRECT) */
    uint32_t flags;                        /* MT8NRE_TRACE_FLAG_* */
    uint32_t reserved0;
    MT8NRteSbtTable sbt_table;             /* optional explicit table; NULL => pipeline default */
    MT8RTArgTable arg_table;               /* optional RT argtable */
    void *bridged_argument_table;          /* optional bridged id<MTL4ArgumentTable> */
    uint32_t threads_per_threadgroup[3];
    uint32_t reserved1;
    uint64_t expected_pipeline_generation;
    uint64_t expected_tlas_generation;
    uint64_t expected_sbt_generation;
} MT8NRteEngineTraceCall;

/* will_record: called first; return 0 to proceed, non-zero to decline the
 * trace (MT8NRE_ERR_ABORTED, nothing encoded, did_record not called).
 * did_record: called once after an attempted trace with the result snapshot
 * (may be NULL for failures before a result exists) and the result code. */
typedef int (*MT8NRteTraceWillRecordFn)(void *user, const MT8NRteEngineTraceCall *call);
typedef void (*MT8NRteTraceDidRecordFn)(void *user, const MT8NRteEngineTraceCall *call,
                                        const MT8NRteTraceResult *result, int rc);

/* Callback-style entry point for MT8NativeEngineBridge's
 * MT8_HUB_OP_TRACE_RAYS / TRACE_RAYS_INDIRECT handling. Dispatches to the
 * direct or indirect recorder based on call->op. For INDIRECT, flags selects the
 * argument layout (INDIRECT_THREADGROUPS selects threadgroups; otherwise
 * threads). */
int mt8nr_rtengine_record_engine_trace_on_encoder(MT8NRteContext ctx,
                                           void *bridged_compute_encoder,
                                           const MT8NRteEngineTraceCall *call,
                                           MT8NRteTraceWillRecordFn will_record_cb, void *will_user,
                                           MT8NRteTraceDidRecordFn did_record_cb, void *did_user,
                                           MT8NRteTraceResult *out_result,
                                           char *err, size_t err_cap);

#ifdef __cplusplus
}
#endif

/*
 * ---------------------------------------------------------------------------
 * SUPPORTED vs DEFERRED (verified by tests/native_rt_engine_selftest.m on
 * Apple M4 Pro, macOS 27.2 SDK 27.2):
 *   Supported:
 *   - Engine context standalone + attached to shared device/queue/residency.
 *   - Token registries for RT pipelines and acceleration structures with
 *     context-monotonic generations, stale-generation rejection, token
 *     replacement, and completion-safe accel retire/reap/feedback.
 *   - RT pipeline tokens from descriptor (MTL4 static linking, dynamic linking
 *     with maxCallStackDepth, legacy MTLLinkedFunctions fallback) or wrapping an
 *     existing MT8RTPipeline; shader-group handle queries by name.
 *   - Native SBT tables: raygen/miss/hit/callable records built from function
 *     handles or opaque signatures; device-span binding; strict region
 *     validation (address/stride/size/capacity/alignment); defaults mode;
 *     metadata ring buffer; per-raygen table overrides.
 *   - Trace recording on a caller-provided open MTL4ComputeCommandEncoder:
 *     direct threads, direct threadgroups, bridge-owned argument table,
 *     RT-owned bridged argument table (wrapped), GPU-driven indirect
 *     threads/threadgroups, expected-generation pinning, metadata binding,
 *     miss visible function table binding.
 *   - Callback-style engine trace entry point (will_record/did_record).
 *   Deferred / not provided (no Metal 4 SDK operation or out of batch scope):
 *   - Distinct raygen entry points per pipeline; closest-hit/any-hit split.
 *   - SBT payload records wider than the 64-bit user_data word (engine indexes
 *     its own material buffer).
 *   - Intersection function buffers (MTLIntersectionFunctionBuffer) and
 *     bindless per-instance SBT offsets beyond the IFT table capacity.
 *   - Trace dispatch inside an indirect command buffer (ICB) command; record
 *     on a normal encoder as with MT8NativeRT.
 *   - Automatic barrier insertion around acceleration-structure builds: the
 *     caller encodes barriers on its own timeline (MT8NativeRT barriers or the
 *     renderer's encoder transition) before calling the trace recorder.
 */
