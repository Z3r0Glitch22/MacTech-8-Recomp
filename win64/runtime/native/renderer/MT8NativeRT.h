/*
 * MT8 Native Ray Tracing & Acceleration-Structure Subsystem (V14A167 batch B6).
 *
 * Independent, Metal-4-native hardware ray tracing subsystem. Zero Vulkan /
 * MoltenVK / Metal-3-encoder dependencies: acceleration structures are built,
 * refit, copied and compacted with MTL4 acceleration-structure descriptors and
 * MTL4ComputeCommandEncoder commands; ray-tracing pipelines are compiled with
 * MTL4Compiler + MTL4ComputePipelineDescriptor (+ MTL4StaticLinkingDescriptor /
 * MTL4PipelineStageDynamicLinkingDescriptor) into MTLComputePipelineState used
 * by MTL4ComputeCommandEncoder; resources are bound through MTL4ArgumentTable
 * and kept resident through MTLResidencySet; completion is tracked through
 * MTL4CommitOptions feedback handlers and MTLSharedEvent fences; timings use
 * MTL4CounterHeap. Libraries, pipelines and shaders are landed at runtime from
 * MSL source or AOT .metallib, or wrapped from the host renderer.
 *
 * ---------------------------------------------------------------------------
 * HOW METAL 4 RAY TRACING MAPS TO THIS C ABI
 * ---------------------------------------------------------------------------
 * Metal does not have DX12/Vulkan-style "ray tracing pipelines" made of
 * separate raygen / miss / closest-hit / any-hit shader groups. Instead:
 *
 *   * Ray generation, miss handling and closest-hit shading are ordinary MSL
 *     compute-kernel code that executes `intersector<Tags...>::intersect(...)`
 *     (or `intersection_query<Tags...>`) from <metal_raytracing>. The kernel is
 *     the "ray generation" entry point (`MT8RTPipelineDesc.kernel_name`).
 *   * Procedural / custom-hit groups are MSL functions declared with
 *     `[[intersection(...)]]`. They are statically linked into the pipeline
 *     (MTL4StaticLinkingDescriptor.functionDescriptors) and selected at trace
 *     time through an MTLIntersectionFunctionTable. The table index is
 *     `instance.intersectionFunctionTableOffset + geometry.intersectionFunctionTableOffset`.
 *     Each function is addressed by an opaque MT8RTFunctionHandle produced by
 *     `mt8_rt_pipeline_get_function_handle` ("shader group handle query").
 *   * Callable groups are MSL `[[visible]]` functions linked the same way and
 *     invoked through an MTLVisibleFunctionTable ("callable table").
 *   * Traversal limits (recursion depth, triangle / instance stack depth,
 *     payload and attribute sizes) are shader-side template/parameter choices in
 *     Metal (`intersector<triangle_data, instancing, max_levels<N>>`,
 *     `intersection_params`, `ray_data` payload structs). Metal pipelines have
 *     no host-side descriptor fields for them. The matching MT8RTPipelineDesc
 *     fields are accepted, recorded in MT8RTPipelineInfo for tooling/parity, and
 *     do not alter compilation. `max_call_stack_depth` *is* a real Metal
 *     pipeline property and is applied.
 *   * "Tracing rays" is a normal compute dispatch of that kernel with the
 *     acceleration structure bound as a resource in an MTL4ArgumentTable
 *     (`mt8_rt_argtable_set_accel`). Direct grids and GPU-driven indirect
 *     dispatch buffers are supported (`mt8_rt_cmd_trace` / `mt8_rt_cmd_trace_rays`).
 *
 * ---------------------------------------------------------------------------
 * RESIDENCY, LIFETIME AND SYNCHRONIZATION (METAL 4 IS UNTRACKED)
 * ---------------------------------------------------------------------------
 *   * Every MT8RTContext owns (or borrows) an MTLResidencySet. Acceleration
 *     structures, intersection/visible function tables and pipelines are added
 *     to it automatically (addAllocation + commit) at creation/destroy. The set
 *     is attached to the queue when the context owns the queue or the set; for
 *     borrowed-queue + borrowed-residency setups `mt8_rt_command_begin` also
 *     calls `useResidencySet:` on the open command buffer. Caller-supplied
 *     vertex / index / instance / scratch / ray / output buffers referenced by
 *     GPU address must be made resident through the host renderer's residency
 *     set or with `mt8_rt_context_add_resident_buffer` (tested: untracked
 *     buffers that are not resident produce silent ray misses, not errors).
 *     Note: intersection/visible function tables are untracked in Metal 4 and
 *     MUST be made resident (the context does this) or ray queries silently
 *     ignore them.
 *   * Handles are opaque retained Objective-C objects validated through a
 *     pointer-keyed per-context registry (kind + generation). Never dereference
 *     or free a handle in C. Destroyed or wrong-kind handles are rejected and
 *     counted in MT8RTStats.rejected_invalid_handles.
 *   * `mt8_rt_accel_destroy` releases immediately (caller guarantees no
 *     in-flight GPU work still reads the structure). `mt8_rt_accel_retire`
 *     removes the handle from the registry immediately but defers residency
 *     removal and deallocation until the completion serial of the last commit
 *     recorded with `mt8_rt_context_submit` / `mt8_rt_context_note_commit` has
 *     completed (queried through the context's internal MTLSharedEvent during
 *     `mt8_rt_context_reap` / `mt8_rt_context_wait_serial`).
 *
 * ---------------------------------------------------------------------------
 * INTEGRATION RECIPE (host renderer shares its device / queue)
 * ---------------------------------------------------------------------------
 *   MT8RTContextDesc cd = {0};
 *   cd.device        = (__bridge void *)rendererDevice;     // id<MTLDevice>
 *   cd.queue         = (__bridge void *)rendererQueue;      // optional id<MTL4CommandQueue>; NULL => RT-owned queue
 *   cd.residency_set = (__bridge void *)rendererResidency;  // optional id<MTLResidencySet>; NULL => RT-owned set
 *   MT8RTContext rt = NULL;
 *   mt8_rt_context_create(&rt, &cd, err, sizeof err);
 *
 *   // A. Attach to an MTL4ComputeCommandEncoder the renderer already opened
 *   //    (finish any earlier encoder work first; or open a dedicated encoder):
 *   MT8RTCommand rc = NULL;
 *   mt8_rt_command_attach_encoder(rt, (__bridge void *)computeEncoder, "rt",
 *                                 &rc, err, sizeof err);
 *   mt8_rt_cmd_build(rc, blas, scratch.gpuAddress, scratch.length, err, sizeof err);
 *   mt8_rt_cmd_barrier(rc, MT8_RT_STAGE_ACCELERATION, MT8_RT_STAGE_ACCELERATION,
 *                      MT8_RT_VISIBILITY_DEVICE);
 *   mt8_rt_cmd_build(rc, tlas, tlasScratch.gpuAddress, tlasScratch.length, err, sizeof err);
 *   mt8_rt_cmd_barrier(rc, MT8_RT_STAGE_ACCELERATION, MT8_RT_STAGE_DISPATCH,
 *                      MT8_RT_VISIBILITY_DEVICE);
 *   mt8_rt_cmd_trace_rays(rc, pipeline, argTable, W, H, 1, 8, 8, 1, err, sizeof err);
 *   mt8_rt_command_end(rc);               // attached encoder stays open for the renderer
 *   [computeEncoder endEncoding];
 *
 *   // B. Or let the RT subsystem open its own compute encoder on the renderer's
 *   //    already-begun MTL4CommandBuffer (it calls useResidencySet: then
 *   //    computeCommandEncoder; mt8_rt_command_end calls endEncoding):
 *   mt8_rt_command_begin(rt, (__bridge void *)commandBuffer, "rt", &rc, err, sizeof err);
 *   ... same mt8_rt_cmd_* calls ...
 *   mt8_rt_command_end(rc);               // ends the RT-owned encoder
 *   [commandBuffer endCommandBuffer];
 *   // Then either commit on the renderer queue yourself and call
 *   // mt8_rt_context_note_commit(rt, NULL) right after the queue commit, or let
 *   // mt8_rt_context_submit(rt, (__bridge void *)commandBuffer, fence, ...,
 *   //                       &fenceValue, &serial, err, sizeof err)
 *   // commit on the context queue (which is the renderer queue when shared) with
 *   // MTL4CommitOptions feedback, an optional MT8RTFence signal and retire serial.
 *
 *   // Buffer addresses: mt8_rt_buffer_gpu_address((__bridge void *)mtlBuffer) or
 *   // buffer.gpuAddress. Acceleration-structure identity for instance descriptors
 *   // and argument tables: mt8_rt_accel_gpu_resource_id(accel) (MTLResourceID._impl).
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------------- */
/* Opaque handles (retained native objects; never dereference in C).          */
/* ------------------------------------------------------------------------- */
typedef void *MT8RTContext;           /* subsystem context (device/queue/compiler/residency/registry) */
typedef void *MT8RTLibrary;           /* wrapper around id<MTLLibrary> */
typedef void *MT8RTAccel;             /* acceleration structure (BLAS or TLAS) */
typedef void *MT8RTPipeline;          /* ray-tracing compute pipeline (id<MTLComputePipelineState>) */
typedef void *MT8RTFunctionHandle;    /* linked shader-group handle (id<MTLFunctionHandle>) */
typedef void *MT8RTIntersectionTable; /* MTLIntersectionFunctionTable + residency */
typedef void *MT8RTVisibleTable;      /* MTLVisibleFunctionTable + residency */
typedef void *MT8RTArgTable;          /* MTL4ArgumentTable wrapper with bound-object retention */
typedef void *MT8RTCommand;           /* command recording wrapper (own encoder or attached encoder) */
typedef void *MT8RTTimestampPool;     /* MTL4CounterHeap (timestamp type) */
typedef void *MT8RTFence;             /* MTLSharedEvent wrapper */

/* ------------------------------------------------------------------------- */
/* Result codes (all fallible functions return enum MT8RTResult as int).      */
/* ------------------------------------------------------------------------- */
typedef enum MT8RTResult {
    MT8_RT_OK = 0,
    MT8_RT_NOT_READY = 1,
    MT8_RT_ERR_INVALID = -1,     /* NULL / malformed descriptor / bad argument */
    MT8_RT_ERR_NOT_FOUND = -2,   /* missing library function, handle, or entry */
    MT8_RT_ERR_METAL = -3,       /* Metal allocation / compilation / encoder failure */
    MT8_RT_ERR_UNSUPPORTED = -4, /* capability or descriptor feature not available on this device */
    MT8_RT_ERR_STATE = -5,       /* wrong object kind, ended encoder, mismatched context */
    MT8_RT_ERR_LIMIT = -6,       /* index / size / count out of range */
    MT8_RT_ERR_TIMEOUT = -7,     /* fence wait timed out */
} MT8RTResult;

/* Acceleration-structure kinds (mt8_rt_accel_kind). */
enum {
    MT8_RT_ACCEL_KIND_NONE = 0,
    MT8_RT_ACCEL_KIND_BLAS = 1,
    MT8_RT_ACCEL_KIND_TLAS = 2,
};

/* Context creation flags (MT8RTContextDesc.flags). */
enum {
    MT8_RT_CONTEXT_FLAG_NONE = 0,
    /* Device / queue / residency_set pointers in the descriptor are borrowed
     * from the host renderer and must outlive the context. When flags is 0 the
     * presence of each non-NULL pointer is enough; these bits are descriptive
     * and recorded in the context info. */
    MT8_RT_CONTEXT_ATTACH_DEVICE = 1u << 0,
    MT8_RT_CONTEXT_ATTACH_QUEUE = 1u << 1,
    MT8_RT_CONTEXT_SHARED_RESIDENCY = 1u << 2,
    /* Defer residency set commits; caller flushes with mt8_rt_context_commit_residency(). */
    MT8_RT_CONTEXT_DEFER_RESIDENCY_COMMITS = 1u << 3,
};

/* Acceleration-structure usage flags (MT8_RT_ACCEL_USAGE_*). */
enum {
    MT8_RT_ACCEL_USAGE_NONE = 0,
    MT8_RT_ACCEL_USAGE_REFIT = 1u << 0,               /* MTLAccelerationStructureUsageRefit */
    MT8_RT_ACCEL_USAGE_PREFER_FAST_BUILD = 1u << 1,   /* MTLAccelerationStructureUsagePreferFastBuild */
    MT8_RT_ACCEL_USAGE_EXTENDED_LIMITS = 1u << 2,     /* MTLAccelerationStructureUsageExtendedLimits */
    MT8_RT_ACCEL_USAGE_PREFER_FAST_INTERSECTION = 1u << 3, /* macOS 26+ */
    MT8_RT_ACCEL_USAGE_MINIMIZE_MEMORY = 1u << 4,     /* macOS 26+ */
};

/* Geometry flags (MT8RTTriangleGeometryDesc.flags / MT8RTBoundingBoxGeometryDesc.flags). */
enum {
    MT8_RT_GEOM_FLAG_NONE = 0,
    MT8_RT_GEOM_FLAG_OPAQUE = 1u << 0,                 /* opaque hint: skip intersection functions */
    MT8_RT_GEOM_FLAG_FORBID_DUPLICATE_INTERSECTION = 1u << 1, /* allowDuplicateIntersectionFunctionInvocation = NO */
    MT8_RT_GEOM_FLAG_ROW_MAJOR_TRANSFORM = 1u << 2,   /* transformation matrix buffer is row-major (default column-major) */
};

/* Vertex formats for triangle geometry (MT8RTTriangleGeometryDesc.vertex_format). */
typedef enum MT8RTVertexFormat {
    MT8_RT_VERTEX_FLOAT3 = 0, /* MTLAttributeFormatFloat3 (packed float3, 12 bytes; default) */
    MT8_RT_VERTEX_FLOAT4 = 1, /* MTLAttributeFormatFloat4 (16 bytes) */
    MT8_RT_VERTEX_HALF3 = 2,  /* MTLAttributeFormatHalf3 (packed half3, 6 bytes) */
    MT8_RT_VERTEX_HALF4 = 3,  /* MTLAttributeFormatHalf4 (8 bytes) */
    MT8_RT_VERTEX_FLOAT2 = 4, /* MTLAttributeFormatFloat2 (8 bytes) */
    MT8_RT_VERTEX_HALF2 = 5,  /* MTLAttributeFormatHalf2 (4 bytes) */
    MT8_RT_VERTEX_USHORT2_NORM = 6, /* MTLAttributeFormatUShort2Normalized (4 bytes) */
    MT8_RT_VERTEX_USHORT4_NORM = 7, /* MTLAttributeFormatUShort4Normalized (8 bytes) */
    MT8_RT_VERTEX_SHORT2_NORM = 8,  /* MTLAttributeFormatShort2Normalized (4 bytes) */
    MT8_RT_VERTEX_SHORT4_NORM = 9,  /* MTLAttributeFormatShort4Normalized (8 bytes) */
} MT8RTVertexFormat;

/* Index buffer type for triangle geometry (MT8RTTriangleGeometryDesc.index_type). */
typedef enum MT8RTIndexType {
    MT8_RT_INDEX_NONE = 0,   /* non-indexed geometry; index_buffer_address ignored */
    MT8_RT_INDEX_UINT16 = 1, /* MTLIndexTypeUInt16 */
    MT8_RT_INDEX_UINT32 = 2, /* MTLIndexTypeUInt32 */
} MT8RTIndexType;

/* Instance descriptor layouts (MT8RTLASDesc.instance_descriptor_type). */
typedef enum MT8RTInstanceDescriptorType {
    /* Metal 4 native TLAS accepts the indirect layouts only. 0 and 3 both select
     * MTLAccelerationStructureInstanceDescriptorTypeIndirect:
     * MTLIndirectAccelerationStructureInstanceDescriptor (72 bytes, init with
     * mt8_rt_instance_indirect_init / MT8RTInstanceIndirect). */
    MT8_RT_INSTANCE_INDIRECT = 3,
    /* MTLIndirectAccelerationStructureMotionInstanceDescriptor + motion
     * transform buffer (MTLTransformTypePackedFloat4x3 / component). */
    MT8_RT_INSTANCE_INDIRECT_MOTION = 4,
    /* Legacy MTLInstanceAccelerationStructureDescriptor layouts are rejected on
     * the Metal 4 native path; kept as named values for diagnostics. */
    MT8_RT_INSTANCE_DEFAULT = 0,   /* treated as INDIRECT when 0 in a zeroed descriptor */
    MT8_RT_INSTANCE_USER_ID = 1,   /* unsupported on Metal 4 TLAS */
    MT8_RT_INSTANCE_MOTION = 2,    /* unsupported on Metal 4 TLAS */
} MT8RTInstanceDescriptorType;

/* Matrix layout (transforms / instance descriptors). */
typedef enum MT8RTMatrixLayout {
    MT8_RT_MATRIX_COLUMN_MAJOR = 0,
    MT8_RT_MATRIX_ROW_MAJOR = 1,
} MT8RTMatrixLayout;

/* Motion transform type (MT8RTLASDesc.motion_transform_type). */
typedef enum MT8RTMotionTransformType {
    MT8_RT_MOTION_TRANSFORM_PACKED_FLOAT4X3 = 0,
    MT8_RT_MOTION_TRANSFORM_COMPONENT = 1,
} MT8RTMotionTransformType;

/* Instance options matching MTLAccelerationStructureInstanceOptions bit values.
 * Used in MT8RTInstanceIndirectDesc.options and the instance struct itself. */
enum {
    MT8_RT_INSTANCE_OPTION_NONE = 0,
    MT8_RT_INSTANCE_OPTION_DISABLE_TRIANGLE_CULLING = 1u << 0,
    MT8_RT_INSTANCE_OPTION_TRIANGLE_FRONT_FACING_WINDING_COUNTER_CLOCKWISE = 1u << 1,
    MT8_RT_INSTANCE_OPTION_OPAQUE = 1u << 2,
    MT8_RT_INSTANCE_OPTION_NON_OPAQUE = 1u << 3,
};

/* Refit option bits (mt8_rt_cmd_refit / mt8_rt_cmd_refit_with_desc). */
enum {
    MT8_RT_REFIT_OPTION_NONE = 0,
    MT8_RT_REFIT_OPTION_VERTEX_DATA = 1u << 0,        /* MTLAccelerationStructureRefitOptionVertexData */
    MT8_RT_REFIT_OPTION_PER_PRIMITIVE_DATA = 1u << 1, /* MTLAccelerationStructureRefitOptionPerPrimitiveData */
};

/* Stage masks for mt8_rt_cmd_barrier (mapped to MTLStages by the backend). */
enum {
    MT8_RT_STAGE_NONE = 0,
    MT8_RT_STAGE_DISPATCH = 1u << 0,      /* MTLStageDispatch: ray-tracing compute kernels */
    MT8_RT_STAGE_BLIT = 1u << 1,          /* MTLStageBlit */
    MT8_RT_STAGE_ACCELERATION = 1u << 2,  /* MTLStageAccelerationStructure: AS build / refit / copy */
    MT8_RT_STAGE_ALL = (1u << 0) | (1u << 1) | (1u << 2),
};

/* Visibility options for mt8_rt_cmd_barrier (match MTL4VisibilityOptions). */
enum {
    MT8_RT_VISIBILITY_NONE = 0,
    MT8_RT_VISIBILITY_DEVICE = 1u << 0,
    MT8_RT_VISIBILITY_RESOURCE_ALIAS = 1u << 1,
};

/* Signature mask for opaque-triangle intersection functions. Bit values match
 * MTLIntersectionFunctionSignature. */
enum {
    MT8_RT_IF_SIGNATURE_NONE = 0,
    MT8_RT_IF_SIGNATURE_INSTANCING = 1u << 0,
    MT8_RT_IF_SIGNATURE_TRIANGLE_DATA = 1u << 1,
    MT8_RT_IF_SIGNATURE_WORLD_SPACE_DATA = 1u << 2,
    MT8_RT_IF_SIGNATURE_INSTANCE_MOTION = 1u << 3,
    MT8_RT_IF_SIGNATURE_PRIMITIVE_MOTION = 1u << 4,
    MT8_RT_IF_SIGNATURE_EXTENDED_LIMITS = 1u << 5,
    MT8_RT_IF_SIGNATURE_MAX_LEVELS = 1u << 6,
    MT8_RT_IF_SIGNATURE_CURVE_DATA = 1u << 7,
    MT8_RT_IF_SIGNATURE_INTERSECTION_FUNCTION_BUFFER = 1u << 8,
    MT8_RT_IF_SIGNATURE_USER_DATA = 1u << 9,
};

/* Pipeline creation flags (MT8RTPipelineDesc.flags). */
enum {
    MT8_RT_PIPELINE_FLAG_NONE = 0,
    MT8_RT_PIPELINE_FLAG_SUPPORT_BINARY_LINKING = 1u << 0, /* enables later binary-function linking */
    MT8_RT_PIPELINE_FLAG_SUPPORT_INDIRECT_COMMAND_BUFFERS = 1u << 1,
    /* Use MTL4PipelineStageDynamicLinkingDescriptor (maxCallStackDepth / preloaded libraries).
     * Implied automatically when max_call_stack_depth > 0. */
    MT8_RT_PIPELINE_FLAG_DYNAMIC_LINKING = 1u << 2,
    /* Compatibility fallback: build through MTLComputePipelineDescriptor +
     * MTLLinkedFunctions instead of MTL4 static linking. Native Metal 4 static
     * linking is the default path and is what the selftest exercises. */
    MT8_RT_PIPELINE_FLAG_LEGACY_LINKING = 1u << 3,
};

/* Linked-function kinds reported by mt8_rt_pipeline_linked_function_info. */
typedef enum MT8RTFunctionKind {
    MT8_RT_FN_KIND_UNKNOWN = 0,
    MT8_RT_FN_KIND_KERNEL = 1,      /* ray-generation / trace entry compute kernel */
    MT8_RT_FN_KIND_INTERSECTION = 2,/* [[intersection(...)]] procedural/hit group */
    MT8_RT_FN_KIND_CALLABLE = 3,    /* [[visible]] callable group */
    MT8_RT_FN_KIND_PRIVATE = 4,     /* linked private function (no exported handle) */
    MT8_RT_FN_KIND_GROUP = 5,       /* member of a named function group */
} MT8RTFunctionKind;

/* Function-handle kinds (mt8_rt_function_handle_kind). */
typedef enum MT8RTFunctionHandleKind {
    MT8_RT_HANDLE_KIND_NONE = 0,
    MT8_RT_HANDLE_KIND_VISIBLE = 1,      /* MTLFunctionTypeVisible: callable handle */
    MT8_RT_HANDLE_KIND_INTERSECTION = 2, /* MTLFunctionTypeIntersection: intersection handle */
} MT8RTFunctionHandleKind;

/* Trace flags (MT8RTTraceDesc.flags). */
enum {
    MT8_RT_TRACE_FLAG_NONE = 0,
    /* GPU-driven dispatchThreadsWithIndirectBuffer: (indirect_dispatch_address
     * points to MTLDispatchThreadsIndirectArguments: threadsPerGrid[3] then
     * threadsPerThreadgroup[3], 24 bytes). */
    MT8_RT_TRACE_FLAG_INDIRECT_THREADS = 1u << 0,
    /* GPU-driven dispatchThreadgroupsWithIndirectBuffer:threadsPerThreadgroup:
     * (indirect_dispatch_address points to MTLDispatchThreadgroupsIndirectArguments:
     * threadgroupsPerGrid[3], 12 bytes; threads_per_threadgroup[3] is taken
     * from this descriptor). */
    MT8_RT_TRACE_FLAG_INDIRECT_THREADGROUPS = 1u << 1,
    /* Direct dispatchThreadgroups:threadsPerThreadgroup: (grid = threadgroups). */
    MT8_RT_TRACE_FLAG_THREADGROUPS = 1u << 2,
};

/* ------------------------------------------------------------------------- */
/* Descriptor structs                                                         */
/* ------------------------------------------------------------------------- */

/* Context attachment. Zero-initialize; NULL pointers select standalone
 * behavior. `device` is a bridged id<MTLDevice>, `queue` a bridged
 * id<MTL4CommandQueue>, `residency_set` a bridged id<MTLResidencySet>. */
typedef struct MT8RTContextDesc {
    uint32_t struct_size;       /* sizeof(MT8RTContextDesc) or 0 */
    uint32_t flags;             /* MT8_RT_CONTEXT_* */
    void *device;               /* optional bridged id<MTLDevice>; NULL => system default device */
    void *queue;                /* optional bridged id<MTL4CommandQueue>; NULL => context creates own queue */
    void *residency_set;        /* optional bridged id<MTLResidencySet>; NULL => context creates own set */
    const char *label;
} MT8RTContextDesc;

/* Host-side mirror of MTLIndirectAccelerationStructureInstanceDescriptor
 * (72 bytes, verified by compile-time layout asserts in MT8NativeRT.m). Lay out
 * an instance buffer as an array of these with stride 72 (or pass a larger
 * instance_descriptor_stride). `acceleration_structure_id` must be
 * mt8_rt_accel_gpu_resource_id(blas). */
typedef struct MT8RTInstanceIndirect {
    float transform_column_major_4x3[12]; /* 4 columns x (x,y,z); column 3 is translation */
    uint32_t options;                     /* MT8_RT_INSTANCE_OPTION_* */
    uint32_t mask;                        /* 8-bit visibility mask, e.g. 0xFF */
    uint32_t intersection_function_table_offset;
    uint32_t user_id;
    uint64_t acceleration_structure_id;   /* MTLResourceID._impl of the BLAS */
} MT8RTInstanceIndirect;

typedef struct MT8RTInstanceIndirectDesc {
    uint32_t struct_size;
    uint32_t options;                     /* MT8_RT_INSTANCE_OPTION_* */
    uint32_t mask;
    uint32_t intersection_function_table_offset;
    uint32_t user_id;
    uint64_t acceleration_structure_id;   /* mt8_rt_accel_gpu_resource_id(blas) */
    const float *transform_column_major_4x3; /* 12 floats; NULL => identity */
} MT8RTInstanceIndirectDesc;

/* Triangle geometry for a BLAS. All addresses are GPU addresses (buffer.gpuAddress
 * + byte offset) as returned by MTLBuffer.gpuAddress / mt8_rt_buffer_gpu_address.
 * Lengths are byte lengths of the referenced ranges; 0 means "to end of buffer"
 * ((uint64_t)-1 MTL4BufferRange sentinel) when the address is non-zero. */
typedef struct MT8RTTriangleGeometryDesc {
    uint32_t struct_size;                     /* sizeof(...) or 0 */
    uint32_t flags;                           /* MT8_RT_GEOM_FLAG_* */
    uint32_t intersection_function_table_offset;
    uint32_t vertex_format;                   /* MT8RTVertexFormat */
    uint32_t vertex_stride;                   /* bytes between vertices; 0 => packed format size */
    uint32_t index_type;                      /* MT8RTIndexType */
    uint32_t triangle_count;                  /* 0 => non-indexed vertexCount/3 when no index buffer, else indexed count */
    uint32_t primitive_data_stride;           /* bytes per primitive in primitive_data buffer (0 => element size) */
    uint64_t vertex_buffer_address;
    uint64_t vertex_buffer_length;
    uint64_t index_buffer_address;            /* optional; 0 for non-indexed geometry */
    uint64_t index_buffer_length;
    uint64_t transform_buffer_address;        /* optional packed float4x3; 0 => none */
    uint64_t transform_buffer_length;
    uint64_t primitive_data_address;          /* optional per-primitive data (MTL4 primitiveDataBuffer) */
    uint64_t primitive_data_length;
    uint32_t primitive_data_element_size;     /* bytes per primitive element (multiple of 4) */
    uint32_t reserved0;
    const char *label;                        /* optional geometry label */
} MT8RTTriangleGeometryDesc;

/* Axis-aligned bounding-box geometry for procedural primitives (requires a
 * linked [[intersection(bounding_box, ...)]] function and an intersection
 * function table at trace time). Buffer holds MTLAxisAlignedBoundingBox data
 * (min.xyz, max.xyz; 24 bytes packed, 8-byte alignment padding allowed via stride). */
typedef struct MT8RTBoundingBoxGeometryDesc {
    uint32_t struct_size;
    uint32_t flags;                           /* MT8_RT_GEOM_FLAG_* */
    uint32_t intersection_function_table_offset;
    uint32_t bounding_box_count;
    uint32_t bounding_box_stride;             /* >= 24 and multiple of 4; 0 => 24 */
    uint32_t primitive_data_stride;
    uint64_t bounding_box_buffer_address;
    uint64_t bounding_box_buffer_length;
    uint64_t primitive_data_address;
    uint64_t primitive_data_length;
    uint32_t primitive_data_element_size;
    uint32_t reserved0;
    const char *label;
} MT8RTBoundingBoxGeometryDesc;

/* Bottom-level acceleration structure (BLAS) descriptor.
 *
 * A BLAS holds one homogeneous geometry array: either `geometry_count` triangle
 * geometries (`triangles != NULL`) or `geometry_count` bounding-box geometries
 * (`bounding_boxes != NULL`). Mixing triangle and bounding-box geometries in a
 * single MTL4 BLAS is intentionally rejected because the installed macOS 27.2
 * AGX Metal 4 driver raises NSInvalidArgumentException while converting such a
 * heterogeneous MTL4 descriptor array; create separate BLAS objects and
 * instance them in one TLAS instead. Multiple same-type geometries in one BLAS
 * are fully supported and tested. */
typedef struct MT8RTBLASDesc {
    uint32_t struct_size;
    uint32_t flags;                           /* MT8_RT_ACCEL_USAGE_* */
    uint32_t geometry_count;
    uint32_t reserved0;
    const MT8RTTriangleGeometryDesc *triangles;        /* geometry_count entries, or NULL */
    const MT8RTBoundingBoxGeometryDesc *bounding_boxes;/* geometry_count entries, or NULL */
    const char *label;
} MT8RTBLASDesc;

/* Top-level instance acceleration structure (TLAS) descriptor.
 *
 * Instance descriptors are Metal 4 indirect instance descriptors
 * (MT8RTInstanceIndirect / MTLIndirectAccelerationStructureInstanceDescriptor)
 * whose acceleration_structure_id points at a BLAS `gpuResourceID`. The BLAS
 * objects referenced by the instance buffer must be alive and resident (the RT
 * context keeps its BLAS objects resident in its residency set; keep them alive
 * until the TLAS is no longer traced). When `instance_count_address != 0` the
 * TLAS is built with MTL4IndirectInstanceAccelerationStructureDescriptor: the
 * GPU buffer at that address holds a uint32 instance count (<= instance_count,
 * which then acts as max_instance_count), enabling GPU-driven instance counts. */
typedef struct MT8RTLASDesc {
    uint32_t struct_size;
    uint32_t flags;                           /* MT8_RT_ACCEL_USAGE_* */
    uint32_t instance_descriptor_type;        /* MT8RTInstanceDescriptorType: 0/3 => INDIRECT, 4 => INDIRECT_MOTION */
    uint32_t instance_count;                  /* fixed instance count, or max_instance_count when instance_count_address != 0 */
    uint64_t instance_descriptor_address;     /* GPU address of instance descriptor array */
    uint64_t instance_descriptor_length;
    uint32_t instance_descriptor_stride;      /* bytes; 0 => packed sizeof(type) (72 for indirect) */
    uint32_t matrix_layout;                   /* MT8RTMatrixLayout */
    uint64_t instance_count_address;          /* optional GPU address of uint32 count (GPU-driven count) */
    uint64_t motion_transform_address;        /* optional motion transform buffer (INDIRECT_MOTION) */
    uint64_t motion_transform_length;
    uint64_t motion_transform_count_address;  /* optional GPU address of uint32 motion transform count */
    uint32_t motion_transform_count;
    uint32_t motion_transform_stride;         /* 0 => packed */
    uint32_t motion_transform_type;           /* MT8RTMotionTransformType */
    uint32_t reserved0;
    const char *label;
} MT8RTLASDesc;

/* Sizes returned by MTLDevice accelerationStructureSizesWithDescriptor:. */
typedef struct MT8RTBuildSizes {
    uint64_t acceleration_structure_size;
    uint64_t build_scratch_size;
    uint64_t refit_scratch_size;
} MT8RTBuildSizes;

/* Ray-tracing pipeline descriptor.
 *
 * `library` is an MT8RTLibrary handle (source, AOT file, or wrapped
 * id<MTLLibrary>). `kernel_name` is the ray-generation/trace compute kernel.
 * `intersection_function_names` are [[intersection(...)]] functions exported as
 * shader-group handles for intersection tables. `callable_function_names` are
 * [[visible]] functions exported for visible (callable) tables. Group lists map
 * to MTL4StaticLinkingDescriptor.groups / MTLLinkedFunctions.groups; private
 * functions are linked without exported handles. `max_call_stack_depth` enables
 * the dynamic-linking descriptor path when > 0 (callable/indirect calls).
 *
 * The stack/payload/attribute fields below have no Metal host-side equivalent
 * (they live in MSL intersector<> template tags and intersection_params); they
 * are stored as pipeline metadata and reported by mt8_rt_pipeline_info. */
typedef struct MT8RTPipelineDesc {
    uint32_t struct_size;
    uint32_t flags;                                  /* MT8_RT_PIPELINE_FLAG_* */
    MT8RTLibrary library;
    const char *kernel_name;
    const char * const *intersection_function_names; /* may be NULL when count == 0 */
    uint32_t intersection_function_count;
    const char * const *callable_function_names;     /* may be NULL when count == 0 */
    uint32_t callable_function_count;
    const char * const *private_function_names;      /* may be NULL */
    uint32_t private_function_count;
    const char * const *group_names;                 /* optional named function groups */
    const char * const * const *group_function_names;/* group_function_counts[g] names for group g */
    const uint32_t *group_function_counts;
    uint32_t group_count;
    uint32_t max_call_stack_depth;                   /* 0 => Metal default */
    uint32_t max_total_threads_per_threadgroup;      /* 0 => Metal default */
    uint32_t required_threads_per_threadgroup[3];    /* all zero => none */
    uint32_t threadgroup_size_is_multiple_of_execution_width; /* bool */
    /* Recorded MSL-side traversal metadata (not host pipeline properties). */
    uint32_t max_recursion_depth;
    uint32_t max_triangle_stack_depth;
    uint32_t max_instance_stack_depth;
    uint32_t payload_size;
    uint32_t attribute_size;
    const char *label;
} MT8RTPipelineDesc;

typedef struct MT8RTPipelineInfo {
    uint32_t max_total_threads_per_threadgroup;
    uint32_t thread_execution_width;
    uint32_t requires_threadgroup_size;               /* 1 when required_threads_per_threadgroup is non-zero */
    uint32_t required_threads_per_threadgroup[3];
    uint32_t max_call_stack_depth;
    uint32_t max_recursion_depth;
    uint32_t max_triangle_stack_depth;
    uint32_t max_instance_stack_depth;
    uint32_t payload_size;
    uint32_t attribute_size;
    uint32_t linked_kernel_count;
    uint32_t linked_intersection_count;
    uint32_t linked_callable_count;
    uint32_t linked_private_count;
    uint32_t linked_group_member_count;
    uint32_t dynamic_linking;                         /* 1 when compiled via MTL4PipelineStageDynamicLinkingDescriptor */
    uint32_t legacy_linking;                          /* 1 when compiled through MTLComputePipelineDescriptor fallback */
    uint32_t reserved0;
} MT8RTPipelineInfo;

/* Trace dispatch descriptor used by mt8_rt_cmd_trace.
 * `args` binds the acceleration structure (at the kernel's scene [[buffer(n)]]
 * slot), any intersection/visible function tables, and caller buffers. The
 * direct form dispatches threads_per_grid (or threadgroups when
 * MT8_RT_TRACE_FLAG_THREADGROUPS is set) with threads_per_threadgroup. The
 * indirect forms read the launch geometry from indirect_dispatch_address. */
typedef struct MT8RTTraceDesc {
    uint32_t struct_size;
    uint32_t flags;                           /* MT8_RT_TRACE_FLAG_* */
    MT8RTArgTable args;
    uint32_t threads_per_grid[3];
    uint32_t threads_per_threadgroup[3];
    uint64_t indirect_dispatch_address;       /* GPU address of MTLDispatchThreads/ThreadgroupsIndirectArguments */
} MT8RTTraceDesc;

/* Context capability / identity info. */
typedef struct MT8RTContextInfo {
    uint64_t device_registry_id;              /* MTLDevice.registryID */
    uint64_t recommended_max_working_set_size;
    uint64_t timestamp_frequency_hz;
    uint32_t supports_raytracing;
    uint32_t supports_raytracing_from_render;
    uint32_t supports_metal4;
    uint32_t owns_device;                     /* 1 when the context created the default device */
    uint32_t owns_queue;                      /* 1 when the context created its own MTL4CommandQueue */
    uint32_t owns_residency;                  /* 1 when the context created its own MTLResidencySet */
    uint32_t queue_is_attached;               /* 1 when the queue was borrowed from the host renderer */
    uint32_t residency_is_attached;           /* 1 when the context attached its residency set to the queue */
    char device_name[128];
    char label[64];
} MT8RTContextInfo;

/* Registry / lifecycle / activity statistics. */
typedef struct MT8RTStats {
    uint64_t live_total;
    uint64_t live_accels;
    uint64_t live_blas;
    uint64_t live_tlas;
    uint64_t live_accel_bytes;
    uint64_t live_libraries;
    uint64_t live_pipelines;
    uint64_t live_function_handles;
    uint64_t live_intersection_tables;
    uint64_t live_visible_tables;
    uint64_t live_argtables;
    uint64_t live_timestamp_pools;
    uint64_t live_fences;
    uint64_t live_commands;
    uint64_t retired_pending;
    uint64_t retired_finalized;
    uint64_t builds_encoded;
    uint64_t accel_recycle_count;
    uint64_t accel_recycle_bytes;
    uint64_t accel_recycled_uses;
    uint64_t refits_encoded;
    uint64_t copies_encoded;
    uint64_t copy_compacts_encoded;
    uint64_t compacted_size_queries_encoded;
    uint64_t traces_encoded;
    uint64_t direct_traces_encoded;
    uint64_t indirect_traces_encoded;
    uint64_t timestamps_written;
    uint64_t commits;
    uint64_t rejected_invalid_handles;
    uint64_t next_generation;
    /* P0 ASLEDGER: bytes of retired acceleration structures waiting for completion,
     * split by true acceleration kind and raw-vs-registered lifetime representation. */
    uint64_t retired_raw_blas_bytes;
    uint64_t retired_raw_tlas_bytes;
    uint64_t retired_reg_blas_bytes;
    uint64_t retired_reg_tlas_bytes;
} MT8RTStats;

/* ------------------------------------------------------------------------- */
/* Context, device/queue attachment, fences and completion tracking           */
/* ------------------------------------------------------------------------- */

/* Create a context. `desc == NULL` or all-NULL pointers create a standalone
 * context (system default device, own MTL4CommandQueue, own MTLResidencySet).
 * Passing a bridged id<MTLDevice> / id<MTL4CommandQueue> / id<MTLResidencySet>
 * attaches the context to host renderer objects (borrowed, must outlive ctx).
 * The context requires MTLGPUFamilyMetal4 and device.supportsRaytracing. */
int mt8_rt_context_create(MT8RTContext *out, const MT8RTContextDesc *desc,
                          char *err, size_t err_cap);
/* Standalone convenience: default device + own queue + own residency set. */
int mt8_rt_context_create_standalone(MT8RTContext *out, char *err, size_t err_cap);
/* Destroy the context and release every object still registered in it. Waits
 * for nothing; callers must have completed GPU work before destroying. */
void mt8_rt_context_destroy(MT8RTContext ctx);

int mt8_rt_context_query(MT8RTContext ctx, MT8RTContextInfo *out);
int mt8_rt_context_stats(MT8RTContext ctx, MT8RTStats *out);
/* Borrowed bridged pointers (not retained): (__bridge id<MTLDevice>), (__bridge id<MTL4CommandQueue>). */
void *mt8_rt_context_mtl_device(MT8RTContext ctx);
void *mt8_rt_context_mtl4_queue(MT8RTContext ctx);
/* Add/remove a caller-owned buffer (bridged id<MTLBuffer>) to/from the context's
 * MTLResidencySet and commit it. Metal 4 resources are untracked: caller-supplied
 * vertex / index / instance / scratch / ray / output buffers must be made resident
 * either through the host renderer's residency set or through these calls. */
int mt8_rt_context_add_resident_buffer(MT8RTContext ctx, void *mtl_buffer, char *err, size_t err_cap);
int mt8_rt_context_remove_resident_buffer(MT8RTContext ctx, void *mtl_buffer, char *err, size_t err_cap);
int mt8_rt_context_timestamp_frequency(MT8RTContext ctx, uint64_t *out_hz);
double mt8_rt_context_timestamp_period_ns(MT8RTContext ctx);
/* Last commit serial whose retire-event signal has completed on the GPU
 * (MTLSharedEvent.signaledValue of the internal retire event; 0 before any
 * submit/note_commit completed). Used by completion-safe retire layers. */
uint64_t mt8_rt_context_completed_serial(MT8RTContext ctx);

/* Fences wrap MTLSharedEvent. */
int mt8_rt_fence_create(MT8RTContext ctx, MT8RTFence *out, char *err, size_t err_cap);
void mt8_rt_fence_destroy(MT8RTFence fence);
int mt8_rt_fence_wait(MT8RTFence fence, uint64_t value, uint64_t timeout_ms);
uint64_t mt8_rt_fence_signaled_value(MT8RTFence fence);

/* Commit one already-ended MTL4CommandBuffer (bridged id<MTL4CommandBuffer>)
 * on the context queue with MTL4CommitOptions feedback, optional fence signal,
 * and internal retire-serial signal. Returns the serial (for
 * mt8_rt_context_commit_feedback / wait_serial), and the fence value if a fence
 * was passed. Increments MT8RTStats.commits. */
int mt8_rt_context_submit(MT8RTContext ctx, void *mtl4_command_buffer,
                          MT8RTFence fence, const char *label,
                          uint64_t *out_fence_value, uint64_t *out_serial,
                          char *err, size_t err_cap);
/* For caller-owned commits on the shared queue: call immediately after
 * [queue commit:...]; enqueues the internal retire-event signal and returns the
 * new serial. */
int mt8_rt_context_note_commit(MT8RTContext ctx, uint64_t *out_serial);

/* Flush pending residency set additions/removals when created with
 * MT8_RT_CONTEXT_DEFER_RESIDENCY_COMMITS. No-op when nothing is pending. */
int mt8_rt_context_commit_residency(MT8RTContext ctx_handle);
/* Query MTL4CommitFeedback for a serial returned by submit/note_commit.
 * Returns MT8_RT_OK with GPUStartTime/GPUEndTime (seconds, host clock), or
 * MT8_RT_NOT_READY while pending, or negative when the commit reported an error. */
int mt8_rt_context_commit_feedback(MT8RTContext ctx, uint64_t serial,
                                   double *out_gpu_start_s, double *out_gpu_end_s,
                                   char *err, size_t err_cap);
/* Wait until the internal retire event reaches `serial`, then finalize retired
 * objects. timeout_ms == 0 checks once without blocking. */
int mt8_rt_context_wait_serial(MT8RTContext ctx, uint64_t serial, uint64_t timeout_ms);
/* Non-blocking reap of retired objects whose commit serial has completed. */
int mt8_rt_context_reap(MT8RTContext ctx, uint64_t *out_reaped);
int mt8_rt_context_trim(MT8RTContext ctx, uint64_t *out_freed_bytes);

/* ------------------------------------------------------------------------- */
/* Shader libraries (MTL4Compiler source compile, AOT metallib, or wrapper)   */
/* ------------------------------------------------------------------------- */
int mt8_rt_library_from_source(MT8RTContext ctx, const char *msl, const char *label,
                               MT8RTLibrary *out, char *err, size_t err_cap);
int mt8_rt_library_from_file(MT8RTContext ctx, const char *metallib_path,
                             MT8RTLibrary *out, char *err, size_t err_cap);
/* Wrap an existing bridged id<MTLLibrary> (e.g. the host renderer's AOT library). */
int mt8_rt_library_wrap(MT8RTContext ctx, void *mtl_library, const char *label,
                        MT8RTLibrary *out, char *err, size_t err_cap);
void mt8_rt_library_destroy(MT8RTLibrary library);
uint32_t mt8_rt_library_function_count(MT8RTLibrary library);

/* ------------------------------------------------------------------------- */
/* BLAS / TLAS creation, sizing and queries                                   */
/* ------------------------------------------------------------------------- */

/* Query MTLDevice accelerationStructureSizesWithDescriptor: (BLAS via MTL4PrimitiveAccelerationStructureDescriptor,
 * TLAS via MTL4InstanceAccelerationStructureDescriptor or MTL4IndirectInstanceAccelerationStructureDescriptor). */
int mt8_rt_blas_sizes(MT8RTContext ctx, const MT8RTBLASDesc *desc, MT8RTBuildSizes *out,
                      char *err, size_t err_cap);
int mt8_rt_tlas_sizes(MT8RTContext ctx, const MT8RTLASDesc *desc, MT8RTBuildSizes *out,
                      char *err, size_t err_cap);

/* Allocate the native MTLAccelerationStructure with the queried size and add it
 * to the context residency set. The descriptor is retained inside the handle for
 * subsequent mt8_rt_cmd_build / mt8_rt_cmd_refit. */
int mt8_rt_blas_create(MT8RTContext ctx, const MT8RTBLASDesc *desc, uint32_t flags,
                       MT8RTAccel *out, char *err, size_t err_cap);
int mt8_rt_blas_create_cached(MT8RTContext ctx, const MT8RTBLASDesc *desc, uint64_t key, uint32_t flags,
                              MT8RTAccel *out, char *err, size_t err_cap);
int mt8_rt_blas_update(MT8RTAccel accel, const MT8RTBLASDesc *desc, uint64_t key, char *err, size_t err_cap);
void *mt8_rt_context_raw(MT8RTContext ctx);
int mt8_rt_blas_create_raw(void *ctx_raw, const MT8RTBLASDesc *desc, uint64_t key, MT8RTAccel *out, char *err, size_t err_cap);
int mt8_rt_accel_retire_raw(MT8RTAccel accel);
int mt8_rt_build_raw(void *mtl4_compute_encoder, MT8RTAccel accel, uint64_t scratch_address, uint64_t scratch_length, char *err, size_t err_cap);
uint64_t mt8_rt_accel_size_raw(MT8RTAccel accel);
uint64_t mt8_rt_accel_gpu_resource_id_raw(MT8RTAccel accel);
int mt8_rt_accel_sizes_used_raw(MT8RTAccel accel, MT8RTBuildSizes *out);
int mt8_rt_cmd_copy_raw(void *mtl4_compute_encoder, MT8RTAccel src, MT8RTAccel dst, int compact, char *err, size_t err_cap);
int mt8_rt_cmd_write_compacted_size_raw(void *mtl4_compute_encoder, MT8RTAccel accel, uint64_t dst_address, uint64_t dst_length, char *err, size_t err_cap);
/* Create a raw (unregistered, caller-owned) BLAS/TLAS destination of `compacted_size`
 * bytes for copyAndCompactAccelerationStructure targeting a raw source accel. */
int mt8_rt_accel_create_compact_raw(MT8RTAccel src, uint64_t compacted_size, MT8RTAccel *out, char *err, size_t err_cap);
/* Destroy a raw destination that was never submitted to the GPU (releases the residency
 * membership and the caller's retained handle immediately). */
void mt8_rt_accel_destroy_raw(MT8RTAccel accel);
int mt8_rt_build_fast(void *mtl4_compute_encoder, MT8RTAccel accel, uint64_t scratch_address,
                      uint64_t scratch_length, char *err, size_t err_cap);
int mt8_rt_tlas_create(MT8RTContext ctx, const MT8RTLASDesc *desc, uint32_t flags,
                       MT8RTAccel *out, char *err, size_t err_cap);
/* Allocate an uninitialized acceleration-structure destination of `size` bytes
 * (for copy / copy-and-compact targets; kind_hint is MT8_RT_ACCEL_KIND_BLAS/TLAS/0). */
int mt8_rt_accel_create_empty(MT8RTContext ctx, uint64_t size, uint32_t kind_hint,
                              const char *label, MT8RTAccel *out, char *err, size_t err_cap);

/* Immediate destroy: removes residency membership and releases. The caller must
 * guarantee no in-flight GPU work still references the structure. */
void mt8_rt_accel_destroy(MT8RTAccel accel);
/* Completion-safe retire: consumes the handle now, keeps the MTLAccelerationStructure
 * alive and resident until the last noted commit serial completes, then reaps. */
int mt8_rt_accel_retire(MT8RTAccel accel, uint64_t *out_retire_serial);

int mt8_rt_accel_kind(MT8RTAccel accel);                 /* MT8_RT_ACCEL_KIND_* (0 for invalid handle) */
uint64_t mt8_rt_accel_size(MT8RTAccel accel);            /* allocated bytes (MTLAccelerationStructure.size) */
uint64_t mt8_rt_accel_gpu_resource_id(MT8RTAccel accel); /* MTLResourceID._impl for argument tables / instance descriptors */
int mt8_rt_accel_sizes_used(MT8RTAccel accel, MT8RTBuildSizes *out);

/* Convenience bridge queries for host Metal handles. */
uint64_t mt8_rt_buffer_gpu_address(void *mtl_buffer);    /* bridged id<MTLBuffer>.gpuAddress (0 if NULL) */
uint32_t mt8_rt_instance_indirect_stride(void);          /* sizeof(MT8RTInstanceIndirect) == 72 */

/* Ownership / handle probes for higher-level integration layers. Return 1 when
 * `handle` is a live object of the right kind owned by `ctx`, else 0. */
int mt8_rt_accel_belongs_to(MT8RTAccel accel, MT8RTContext ctx);
int mt8_rt_pipeline_belongs_to(MT8RTPipeline pipeline, MT8RTContext ctx);
int mt8_rt_argtable_belongs_to(MT8RTArgTable table, MT8RTContext ctx);
int mt8_rt_argtable_buffer_capacity(MT8RTArgTable table);  /* max buffer bindings, 0 for invalid */
int mt8_rt_intersection_table_belongs_to(MT8RTIntersectionTable table, MT8RTContext ctx);
int mt8_rt_visible_table_belongs_to(MT8RTVisibleTable table, MT8RTContext ctx);
/* Trace kernel entry name recorded at pipeline creation ("" when unknown). */
int mt8_rt_pipeline_kernel_name(MT8RTPipeline pipeline, char *buf, size_t cap);

/* Fill one host-side indirect instance descriptor (Metal 4 TLAS layout).
 * transform_column_major_4x3 is 4 columns x 3 rows (xyz per column: col0 =
 * elements 0..2, col1 = 3..5, col2 = 6..8, col3/translation = 9..11); NULL
 * selects identity (elements 0, 4 and 8 = 1). desc == NULL writes identity with
 * mask 0xFF. A zero desc->mask is normalized to 0xFF. */
void mt8_rt_instance_indirect_init(MT8RTInstanceIndirect *out,
                                   const MT8RTInstanceIndirectDesc *desc);

/* ------------------------------------------------------------------------- */
/* Command recording (caller encoder / command buffer or subsystem command)   */
/* ------------------------------------------------------------------------- */

/* Create an RT-owned MTL4ComputeCommandEncoder on the caller's already-begun
 * MTL4CommandBuffer (bridged id<MTL4CommandBuffer>; beginCommandBufferWithAllocator:
 * must already have been called and endCommandBuffer not yet). The context adds
 * its residency set to the command buffer before opening the encoder.
 * mt8_rt_command_end() ends the encoder. */
int mt8_rt_command_begin(MT8RTContext ctx, void *mtl4_command_buffer, const char *label,
                         MT8RTCommand *out, char *err, size_t err_cap);
/* Wrap an open MTL4ComputeCommandEncoder (bridged id<MTL4ComputeCommandEncoder>)
 * that the host renderer owns. mt8_rt_command_end() does NOT end the caller's
 * encoder; the renderer remains responsible for ordering/ending it. */
int mt8_rt_command_attach_encoder(MT8RTContext ctx, void *mtl4_compute_encoder, const char *label,
                                  MT8RTCommand *out, char *err, size_t err_cap);
/* Finish recording. Ends the encoder opened by mt8_rt_command_begin; leaves an
 * attached caller encoder open. Releases and invalidates `cmd`. Returns
 * MT8_RT_OK or an error code. */
int mt8_rt_command_end(MT8RTCommand cmd, char *err, size_t err_cap);

/* Acceleration-structure commands (all take an open MT8RTCommand). Insert
 * barriers with mt8_rt_cmd_barrier between dependent AS operations and before
 * tracing: e.g. ACCELERATION->ACCELERATION after BLAS build, then
 * ACCELERATION->DISPATCH before the ray-trace dispatch. */

/* Build (or rebuild) the accel using the descriptor stored in its handle.
 * scratch_address/length identify the GPU scratch buffer (must be >=
 * MT8RTBuildSizes.build_scratch_size; address non-zero). */
int mt8_rt_cmd_build(MT8RTCommand cmd, MT8RTAccel accel,
                     uint64_t scratch_address, uint64_t scratch_length,
                     char *err, size_t err_cap);
/* Refit (update) using the stored descriptor; dst == NULL => in-place. */
int mt8_rt_cmd_refit(MT8RTCommand cmd, MT8RTAccel src, MT8RTAccel dst,
                     uint64_t scratch_address, uint64_t scratch_length,
                     uint32_t refit_options, char *err, size_t err_cap);
/* Refit with an updated BLAS descriptor (e.g. new vertex buffer GPU address for
 * double-buffered skinned meshes). `updated_desc` is only used for this encode. */
int mt8_rt_cmd_refit_with_desc(MT8RTCommand cmd, MT8RTAccel src, const MT8RTBLASDesc *updated_desc,
                               MT8RTAccel dst, uint64_t scratch_address, uint64_t scratch_length,
                               uint32_t refit_options, char *err, size_t err_cap);
/* Copy src -> dst (dst.size must be >= src.size; for a TLAS, primitive structures
 * remain referenced by resource ID and stay resident in the context). */
int mt8_rt_cmd_copy(MT8RTCommand cmd, MT8RTAccel src, MT8RTAccel dst,
                    char *err, size_t err_cap);
/* Encode writeCompactedAccelerationStructureSize:toBuffer: (writes a uint64
 * compacted byte size to the GPU buffer range at dst_buffer_address). */
int mt8_rt_cmd_write_compacted_size(MT8RTCommand cmd, MT8RTAccel accel,
                                    uint64_t dst_buffer_address, uint64_t dst_buffer_length,
                                    char *err, size_t err_cap);
/* Encode copyAndCompactAccelerationStructure:toAccelerationStructure:. */
int mt8_rt_cmd_copy_compact(MT8RTCommand cmd, MT8RTAccel src, MT8RTAccel dst,
                            char *err, size_t err_cap);
/* Intra-encoder barrier: work encoded after this command in the beforeStages
 * waits for prior work in this encoder in afterStages. */
int mt8_rt_cmd_barrier(MT8RTCommand cmd, uint32_t after_stage_mask, uint32_t before_stage_mask,
                       uint32_t visibility_options);
/* Precise/relaxed GPU timestamp write through MTL4CounterHeap. */
int mt8_rt_cmd_write_timestamp(MT8RTCommand cmd, MT8RTTimestampPool pool,
                               uint32_t index, uint32_t precise);

/* Trace rays: binds pipeline + argument table on the encoder and dispatches the
 * ray-generation compute kernel (direct, threadgroups, or GPU-driven indirect). */
int mt8_rt_cmd_trace(MT8RTCommand cmd, MT8RTPipeline pipeline, const MT8RTTraceDesc *desc,
                     char *err, size_t err_cap);
/* Convenience direct trace: dispatchThreads(grid) with threads_per_threadgroup. */
int mt8_rt_cmd_trace_rays(MT8RTCommand cmd, MT8RTPipeline pipeline, MT8RTArgTable args,
                          uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                          uint32_t tg_x, uint32_t tg_y, uint32_t tg_z,
                          char *err, size_t err_cap);

/* ------------------------------------------------------------------------- */
/* Ray-tracing pipelines, linked shader-group handles and function tables     */
/* ------------------------------------------------------------------------- */

/* Compile the ray-tracing pipeline with MTL4Compiler + MTL4ComputePipelineDescriptor
 * (+ MTL4StaticLinkingDescriptor, or dynamic linking descriptor when requested).
 * Static linking is the default; MT8_RT_PIPELINE_FLAG_LEGACY_LINKING selects the
 * MTLComputePipelineDescriptor + MTLLinkedFunctions fallback. */
int mt8_rt_pipeline_create(MT8RTContext ctx, const MT8RTPipelineDesc *desc,
                           MT8RTPipeline *out, char *err, size_t err_cap);
void mt8_rt_pipeline_destroy(MT8RTPipeline pipeline);
int mt8_rt_pipeline_info(MT8RTPipeline pipeline, MT8RTPipelineInfo *out);
/* Shader-group handle query: returns an opaque handle for a linked intersection
 * ([[intersection(...)]]) or callable ([[visible]]) function by name. */
int mt8_rt_pipeline_get_function_handle(MT8RTPipeline pipeline, const char *name,
                                        MT8RTFunctionHandle *out, char *err, size_t err_cap);
uint32_t mt8_rt_pipeline_linked_function_count(MT8RTPipeline pipeline);
/* Enumerate linked function metadata (name, MT8RTFunctionKind) by index. */
int mt8_rt_pipeline_linked_function_info(MT8RTPipeline pipeline, uint32_t index,
                                         char *name_out, size_t name_cap, uint32_t *kind_out);

void mt8_rt_function_handle_destroy(MT8RTFunctionHandle handle);
uint32_t mt8_rt_function_handle_kind(MT8RTFunctionHandle handle); /* MT8RTFunctionHandleKind */
int mt8_rt_function_handle_name(MT8RTFunctionHandle handle, char *buf, size_t cap);
uint64_t mt8_rt_function_handle_gpu_resource_id(MT8RTFunctionHandle handle);

/* Intersection function tables: populated with intersection handles or opaque
 * builtin triangle signatures, bound to the kernel's [[buffer(n)]] slot of type
 * `intersection_function_table<...>` through mt8_rt_argtable_set_intersection_table.
 * Tables are automatically made resident by the context. */
int mt8_rt_intersection_table_create(MT8RTPipeline pipeline, uint32_t function_count,
                                     MT8RTIntersectionTable *out, char *err, size_t err_cap);
int mt8_rt_intersection_table_set_function(MT8RTIntersectionTable table, uint32_t index,
                                           MT8RTFunctionHandle handle);
int mt8_rt_intersection_table_set_opaque_triangle_signature(MT8RTIntersectionTable table,
                                                            uint32_t index, uint32_t signature_mask);
/* Bind a bridged id<MTLBuffer> for intersection functions that read buffers. */
int mt8_rt_intersection_table_set_buffer(MT8RTIntersectionTable table, void *mtl_buffer,
                                         uint64_t offset, uint32_t buffer_index);
int mt8_rt_intersection_table_set_visible_table(MT8RTIntersectionTable table,
                                                MT8RTVisibleTable visible_table,
                                                uint32_t buffer_index);
void mt8_rt_intersection_table_destroy(MT8RTIntersectionTable table);
uint32_t mt8_rt_intersection_table_function_count(MT8RTIntersectionTable table);
uint64_t mt8_rt_intersection_table_gpu_resource_id(MT8RTIntersectionTable table);

/* Visible (callable) function tables for `visible_function_table<...>` kernel args. */
int mt8_rt_visible_table_create(MT8RTPipeline pipeline, uint32_t function_count,
                                MT8RTVisibleTable *out, char *err, size_t err_cap);
int mt8_rt_visible_table_set_function(MT8RTVisibleTable table, uint32_t index,
                                      MT8RTFunctionHandle handle);
/* Note: MTLVisibleFunctionTable only binds function handles; callable functions read
 * buffers through their own argument bindings / the enclosing intersection table. */
void mt8_rt_visible_table_destroy(MT8RTVisibleTable table);
uint32_t mt8_rt_visible_table_function_count(MT8RTVisibleTable table);
uint64_t mt8_rt_visible_table_gpu_resource_id(MT8RTVisibleTable table);

/* MTL4ArgumentTable wrapper. Bindings are by GPU address / resource ID (Metal
 * 4 model); the wrapper retains bound RT objects and tracks their residency. */
int mt8_rt_argtable_create(MT8RTContext ctx, uint32_t max_buffer_bindings,
                           uint32_t max_texture_bindings, uint32_t max_sampler_bindings,
                           MT8RTArgTable *out, char *err, size_t err_cap);
/* Wrap a bridged id<MTL4ArgumentTable> already owned by the host renderer
 * (setAccel/tables still validate + retain RT handles; the renderer's own
 * bindings on the same table remain visible to the encoder). */
int mt8_rt_argtable_wrap(MT8RTContext ctx, void *mtl4_argument_table, MT8RTArgTable *out,
                         char *err, size_t err_cap);
void mt8_rt_argtable_destroy(MT8RTArgTable table);
int mt8_rt_argtable_set_buffer_address(MT8RTArgTable table, uint32_t index, uint64_t gpu_address);
int mt8_rt_argtable_set_accel(MT8RTArgTable table, uint32_t index, MT8RTAccel accel);
int mt8_rt_argtable_set_intersection_table(MT8RTArgTable table, uint32_t index,
                                           MT8RTIntersectionTable function_table);
int mt8_rt_argtable_set_visible_table(MT8RTArgTable table, uint32_t index,
                                      MT8RTVisibleTable function_table);
int mt8_rt_argtable_set_resource_id(MT8RTArgTable table, uint32_t index, uint64_t resource_id);
int mt8_rt_argtable_set_texture_id(MT8RTArgTable table, uint32_t index, uint64_t texture_resource_id);
int mt8_rt_argtable_set_sampler_id(MT8RTArgTable table, uint32_t index, uint64_t sampler_resource_id);
/* Advanced: bind a visible function table as the buffer for an intersection
 * function table's buffer index (delegates to mt8_rt_intersection_table_set_visible_table). */

/* ------------------------------------------------------------------------- */
/* Timestamps (MTL4CounterHeap)                                               */
/* ------------------------------------------------------------------------- */
int mt8_rt_timestamp_pool_create(MT8RTContext ctx, uint32_t count, const char *label,
                                 MT8RTTimestampPool *out, char *err, size_t err_cap);
void mt8_rt_timestamp_pool_destroy(MT8RTTimestampPool pool);
uint32_t mt8_rt_timestamp_pool_count(MT8RTTimestampPool pool);
/* Resolve [first, first+count) raw GPU ticks on the CPU timeline after GPU
 * completion (tick * 1e9 / frequency = nanoseconds). */
int mt8_rt_timestamp_pool_resolve(MT8RTTimestampPool pool, uint32_t first, uint32_t count,
                                  uint64_t *out_ticks, char *err, size_t err_cap);

#ifdef __cplusplus
}
#endif

/*
 * ---------------------------------------------------------------------------
 * SUPPORTED vs DEFERRED / NOT EXPOSED BY THE METAL 4 SDK
 * ---------------------------------------------------------------------------
 * Verified by tests/native_rt_selftest.m on Apple M4 Pro (macOS 27.2, Xcode 27.2):
 *   - Context creation standalone (system device / own MTL4CommandQueue / own
 *     MTLResidencySet) and attached to a borrowed id<MTLDevice> +
 *     id<MTL4CommandQueue> + id<MTLResidencySet>; bridge accessors; context
 *     query + registry/activity stats; residency add/remove of caller buffers.
 *   - MTL4 BLAS: 2-geometry opaque triangle BLAS built from vertex GPU address /
 *     MTLAttributeFormatFloat3 / stride / uint32 index range, bounding-box
 *     procedural BLAS, 2-geometry non-opaque triangle BLAS with per-geometry
 *     intersectionFunctionTableOffset; size queries; build; uniform rejection of
 *     missing geometry arrays.
 *   - MTL4 TLAS: single-instance indirect instance buffer (MT8RTInstanceIndirect
 *     via mt8_rt_instance_indirect_init, resource-ID BLAS reference, userID, mask,
 *     culling/opaque options); GPU-driven indirect instance count
 *     (MTL4IndirectInstanceAccelerationStructureDescriptor, count 1 -> hit,
 *     count 0 -> miss); size queries.
 *   - BLAS + TLAS refit in place (option VERTEX_DATA), refit with updated BLAS
 *     descriptor (new vertex buffer GPU address), refit to destination;
 *     writeCompactedAccelerationStructureSize; copyAccelerationStructure;
 *     copyAndCompactAccelerationStructure; tracing against copied and compacted
 *     TLAS (BLAS objects remain live/resident in the context).
 *   - MTL4 ray-tracing pipelines: MTL4Compiler + source library + static-linking
 *     descriptor; dynamic-linking descriptor path with maxCallStackDepth; legacy
 *     MTLComputePipelineDescriptor + MTLLinkedFunctions fallback; wrapped
 *     id<MTLLibrary>; linked-function metadata enumeration; shader-group handle
 *     query for [[intersection(...)]] and [[visible]] functions + unknown-name
 *     rejection; intersection function tables (procedural box function, triangle
 *     accept/reject functions controlling traversal, opaque signature slot,
 *     wrong-kind handle rejection); visible/callable function table; MTL4Argument
 *     table create + wrap of a renderer-owned MTL4ArgumentTable; direct,
 *     threadgroups and GPU-driven indirect (threads + threadgroups) trace
 *     dispatch; attached caller-owned MTL4ComputeCommandEncoder and RT-owned
 *     encoder on a caller MTL4CommandBuffer; MTL4CounterHeap timestamps;
 *     MTL4CommitFeedback GPU times; MTLSharedEvent fence; completion-safe retire.
 *   - Validation: exact hit/miss type, primitive_id, geometry_id, instance_id,
 *     user_id, distance, triangle barycentrics, procedural bounding-box hit
 *     distance, callable results.
 *
 * Implemented pass-through / wrapper surface (not individually exercised by the
 * selftest, available for renderer integration):
 *   - Triangle geometry: uint16 index type, Float4/Half3/Half4 vertex formats,
 *     optional float4x3 transformation matrix buffer + row-major layout,
 *     opaque / forbid-duplicate-intersection flags, per-primitive data buffer.
 *     (The descriptor validation/size/refit paths accept these unchanged; the
 *     selftest covers Float3 + uint32 + no transform buffer.)
 *   - TLAS: instance descriptor stride > packed, row-major matrix layout,
 *     INDIRECT_MOTION + motion transform buffer/count fields (MTL4Instance/
 *     MTL4IndirectInstance motion pass-through; not covered by the selftest).
 *   - Pipeline: named function groups, private functions, support-binary-linking
 *     and indirect-command-buffer flags, explicit required threadgroup size.
 *   - Intersection table buffer slots / visible-function-table slots, raw
 *     resource-ID / texture-ID / sampler-ID argument-table setters, AOT
 *     metallib loading (mt8_rt_library_from_file).
 *
 * Deferred / not offered because the Metal 4 SDK has no matching operation:
 *   - "Indirect build" parameters: Metal has no indirect AS build command. The
 *     GPU-driven equivalent supported here is the indirect instance count buffer
 *     of the TLAS (instance_count_address) and indirect trace dispatch.
 *   - Acceleration-structure serialize / deserialize and AS<->buffer copies:
 *     Metal exposes only AS->AS copy, AS->AS copy-and-compact and the 64-bit
 *     compacted-size write to a buffer. (Pipeline archives via MTL4Archive are a
 *     separate pipeline-serialization feature, not AS persistence.)
 *   - Opacity micromaps: no Metal API; procedurally use [[intersection(...)]]
 *     functions and MTLIntersectionFunctionTable instead.
 *   - Curve geometry, motion-keyframe BLAS geometry (MTL4...MotionTriangle/
 *     BoundingBox/CurveGeometryDescriptor), multi-level instancing
 *     (max_levels<N> pipeline tags) and intersection-function-buffer bindings:
 *     deferred (not in this batch).
 *   - Heterogeneous triangle + bounding-box geometries inside one BLAS: rejected
 *     by the ABI (separate descriptors) because the installed macOS 27.2 AGX
 *     Metal 4 driver raises NSInvalidArgumentException converting such a mixed
 *     MTL4 descriptor array; use separate BLAS objects + one TLAS.
 */
