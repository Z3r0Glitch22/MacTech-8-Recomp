// MT8 native Metal 4 hardware ray tracing & acceleration-structure subsystem (V14A167 B6).
// Objective-C/ARC; pure C ABI declared in MT8NativeRT.h. No Vulkan/MoltenVK dependencies.
//
// Native path summary:
//   * MTL4PrimitiveAccelerationStructureDescriptor / MTL4InstanceAccelerationStructureDescriptor /
//     MTL4IndirectInstanceAccelerationStructureDescriptor + MTL4ComputeCommandEncoder
//     build / refit / copy / copyAndCompact / writeCompactedSize.
//   * MTL4Compiler + MTL4LibraryDescriptor (source compile) + MTL4ComputePipelineDescriptor +
//     MTL4StaticLinkingDescriptor / MTL4PipelineStageDynamicLinkingDescriptor -> MTLComputePipelineState.
//   * MTL4ArgumentTable resource-ID / GPU-address bindings; MTLIntersectionFunctionTable /
//     MTLVisibleFunctionTable; MTL4CommandBuffer / MTL4CommandQueue commit with MTL4CommitOptions
//     feedback; MTLSharedEvent fences; MTL4CounterHeap GPU timestamps; MTLResidencySet residency.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>

#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#import "MT8NativeRT.h"

/* ------------------------------------------------------------------------- */
/* Compile-time layout verification: host mirror vs Metal's instance struct.  */
/* ------------------------------------------------------------------------- */
_Static_assert(sizeof(MT8RTInstanceIndirect) == sizeof(MTLIndirectAccelerationStructureInstanceDescriptor),
               "MT8RTInstanceIndirect size must match MTLIndirectAccelerationStructureInstanceDescriptor");
_Static_assert(offsetof(MT8RTInstanceIndirect, options) == offsetof(MTLIndirectAccelerationStructureInstanceDescriptor, options),
               "MT8RTInstanceIndirect.options offset");
_Static_assert(offsetof(MT8RTInstanceIndirect, mask) == offsetof(MTLIndirectAccelerationStructureInstanceDescriptor, mask),
               "MT8RTInstanceIndirect.mask offset");
_Static_assert(offsetof(MT8RTInstanceIndirect, intersection_function_table_offset) ==
                   offsetof(MTLIndirectAccelerationStructureInstanceDescriptor, intersectionFunctionTableOffset),
               "MT8RTInstanceIndirect.intersection_function_table_offset offset");
_Static_assert(offsetof(MT8RTInstanceIndirect, user_id) == offsetof(MTLIndirectAccelerationStructureInstanceDescriptor, userID),
               "MT8RTInstanceIndirect.user_id offset");
_Static_assert(offsetof(MT8RTInstanceIndirect, acceleration_structure_id) ==
                   offsetof(MTLIndirectAccelerationStructureInstanceDescriptor, accelerationStructureID),
               "MT8RTInstanceIndirect.acceleration_structure_id offset");

/* ------------------------------------------------------------------------- */
/* Internal kinds / classes                                                   */
/* ------------------------------------------------------------------------- */
enum {
    MT8RT_KIND_NONE = 0,
    MT8RT_KIND_CTX = 1,
    MT8RT_KIND_LIBRARY = 2,
    MT8RT_KIND_ACCEL = 3,
    MT8RT_KIND_PIPELINE = 4,
    MT8RT_KIND_FUNCTION_HANDLE = 5,
    MT8RT_KIND_IFT = 6,
    MT8RT_KIND_VFT = 7,
    MT8RT_KIND_ARGTABLE = 8,
    MT8RT_KIND_TIMESTAMP = 9,
    MT8RT_KIND_FENCE = 10,
    MT8RT_KIND_COMMAND = 11,
};

@class MT8RTContextObj;
@class MT8RTAccelObj;

@interface MT8RTObject : NSObject
@property (nonatomic, weak) MT8RTContextObj *ctx;
@property (nonatomic) uint32_t kind;
@property (nonatomic) uint64_t generation;
@property (nonatomic) BOOL destroyed;
@end
@implementation MT8RTObject
@end

@interface MT8RTLibraryObj : MT8RTObject
@property (nonatomic, strong) id<MTLLibrary> library;
@property (nonatomic, copy) NSString *label;
@end
@implementation MT8RTLibraryObj
@end

@interface MT8RTAccelObj : MT8RTObject
@property (nonatomic, strong) id<MTLAccelerationStructure> metal;
@property (nonatomic) uint32_t accelKind;
@property (nonatomic) uint64_t allocatedSize;
@property (nonatomic) uint64_t asSize;
@property (nonatomic) uint64_t buildScratch;
@property (nonatomic) uint64_t refitScratch;
@property (nonatomic, strong) MTL4AccelerationStructureDescriptor *storedDescriptor;
@property (nonatomic, copy) NSString *label;
@property (nonatomic) BOOL raw;
@end
@implementation MT8RTAccelObj
@end

@interface MT8RTAccelRetireRecord : NSObject
@property (nonatomic, strong) MT8RTAccelObj *obj;
@property (nonatomic) uint64_t serial;
@end
@implementation MT8RTAccelRetireRecord
@end

@interface MT8RTLinkedFunction : NSObject
@property (nonatomic, copy) NSString *name;
@property (nonatomic) uint32_t kind;
@end
@implementation MT8RTLinkedFunction
@end

@interface MT8RTPipelineObj : MT8RTObject
@property (nonatomic, strong) id<MTLComputePipelineState> state;
@property (nonatomic, strong) id<MTLLibrary> library;
@property (nonatomic, strong) NSArray<MT8RTLinkedFunction *> *functions;
@property (nonatomic) MT8RTPipelineInfo info;
@property (nonatomic, copy) NSString *kernelName;
@property (nonatomic, copy) NSString *label;
@end
@implementation MT8RTPipelineObj
@end

@interface MT8RTFunctionHandleObj : MT8RTObject
@property (nonatomic, strong) id<MTLFunctionHandle> handle;
@property (nonatomic, strong) MT8RTPipelineObj *pipeline;
@property (nonatomic, copy) NSString *name;
@property (nonatomic) uint32_t handleKind;
@property (nonatomic) uint64_t gpuResourceID;
@end
@implementation MT8RTFunctionHandleObj
@end

@interface MT8RTIntersectionTableObj : MT8RTObject
@property (nonatomic, strong) id<MTLIntersectionFunctionTable> table;
@property (nonatomic) uint32_t functionCount;
@property (nonatomic, strong) NSMutableArray *retained;
@end
@implementation MT8RTIntersectionTableObj
@end

@interface MT8RTVisibleTableObj : MT8RTObject
@property (nonatomic, strong) id<MTLVisibleFunctionTable> table;
@property (nonatomic) uint32_t functionCount;
@property (nonatomic, strong) NSMutableArray *retained;
@end
@implementation MT8RTVisibleTableObj
@end

@interface MT8RTArgTableObj : MT8RTObject
@property (nonatomic, strong) id<MTL4ArgumentTable> table;
@property (nonatomic) uint32_t maxBuffers;
@property (nonatomic) uint32_t maxTextures;
@property (nonatomic) uint32_t maxSamplers;
@property (nonatomic, strong) NSMutableArray *retained;
@end
@implementation MT8RTArgTableObj
@end

@interface MT8RTTimestampPoolObj : MT8RTObject
@property (nonatomic, strong) id<MTL4CounterHeap> heap;
@property (nonatomic) uint32_t count;
@property (nonatomic, copy) NSString *label;
@end
@implementation MT8RTTimestampPoolObj
@end

@interface MT8RTFenceObj : MT8RTObject
@property (nonatomic, strong) id<MTLSharedEvent> event;
@property (nonatomic) uint64_t nextValue;
@end
@implementation MT8RTFenceObj
@end

@interface MT8RTCommandObj : MT8RTObject
@property (nonatomic, strong) id<MTL4ComputeCommandEncoder> encoder;
@property (nonatomic, strong) id<MTL4CommandBuffer> commandBuffer;
@property (nonatomic) BOOL ownsEncoder;
@property (nonatomic) BOOL ended;
@property (nonatomic, strong) NSMutableArray *keep;
- (void)keepObject:(id)object;
@end
@implementation MT8RTCommandObj
- (void)keepObject:(id)object {
    if (!object) return;
    @synchronized (self) {
        if (!self.keep) self.keep = [NSMutableArray new];
        if ([self.keep indexOfObjectIdenticalTo:object] == NSNotFound) [self.keep addObject:object];
    }
}
@end

@interface MT8RTBlasCacheEnt : NSObject
@property (nonatomic, strong) MTL4PrimitiveAccelerationStructureDescriptor *desc;
@property (nonatomic) uint64_t asSize, buildScratch, refitScratch;
@end
@implementation MT8RTBlasCacheEnt
@end

@interface MT8RTFeedbackRecord : NSObject
@property (nonatomic) uint64_t serial;
@property (nonatomic) double gpuStart;
@property (nonatomic) double gpuEnd;
@property (nonatomic) BOOL hasError;
@property (nonatomic, copy) NSString *message;
@end
@implementation MT8RTFeedbackRecord
@end

@interface MT8RTContextObj : MT8RTObject {
@public
    MT8RTStats _stats;
}
@property (nonatomic, strong) id<MTLDevice> device;
@property (nonatomic, strong) id<MTL4CommandQueue> queue;
@property (nonatomic, strong) id<MTLResidencySet> residency;
@property (nonatomic, strong) id<MTL4Compiler> compiler;
@property (nonatomic, strong) id<MTLSharedEvent> retireEvent;
@property (nonatomic, strong) NSMutableSet<MT8RTObject *> *owned;
@property (nonatomic, strong) NSMutableArray<MT8RTAccelRetireRecord *> *retired;
@property (nonatomic, strong) NSMutableDictionary<NSNumber *, MT8RTFeedbackRecord *> *feedback;
@property (nonatomic) uint64_t nextGeneration;
@property (nonatomic) uint64_t commitSerial;
@property (nonatomic) BOOL ownsDevice;
@property (nonatomic) BOOL ownsQueue;
@property (nonatomic) BOOL ownsResidency;
@property (nonatomic) BOOL attachedResidencyToQueue;
@property (nonatomic) BOOL deferResidency;
@property (nonatomic) BOOL residencyDirty;
@property (nonatomic, strong) NSMutableArray *accelRecycle;
@property (nonatomic, strong) NSMutableDictionary<NSNumber *, id> *blasDescCache;
@property (nonatomic, copy) NSString *label;
@end
@implementation MT8RTContextObj
@end

/* ------------------------------------------------------------------------- */
/* Global pointer-keyed registry (safe handle validation without touching the */
/* pointee; destroyed / wrong-kind handles are rejected and counted).         */
/* ------------------------------------------------------------------------- */
static NSMutableDictionary *gRTRegistry = nil;
static NSObject *gRTLock = nil;

static void rt_registry_init(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        gRTRegistry = [NSMutableDictionary new];
        gRTLock = [NSObject new];
    });
}

static int rt_fail(char *err, size_t cap, int code, const char *fmt, ...) {
    if (err && cap) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(err, cap, fmt ? fmt : "error", ap);
        va_end(ap);
    }
    return code;
}

static const char *rt_ns(NSString *s, const char *fallback) {
    const char *c = s.UTF8String;
    return c ? c : fallback;
}

static MT8RTObject *rt_lookup(void *handle, uint32_t kind) {
    if (!handle || !gRTLock) return nil;
    NSValue *key = [NSValue valueWithPointer:handle];
    @synchronized (gRTLock) {
        MT8RTObject *o = gRTRegistry[key];
        if (o && o.kind == kind && !o.destroyed && o.generation != 0) return o;
        if (o && o.ctx) o.ctx->_stats.rejected_invalid_handles++;
        return nil;
    }
}

static MT8RTContextObj *rt_ctx_from_handle(MT8RTContext handle, char *err, size_t cap, const char *who) {
    rt_registry_init();
    MT8RTObject *o = rt_lookup(handle, MT8RT_KIND_CTX);
    if (!o) {
        rt_fail(err, cap, MT8_RT_ERR_STATE, "%s: invalid MT8RTContext handle", who);
        return nil;
    }
    return (MT8RTContextObj *)o;
}

/* Cross-context validation: both objects must belong to the same context. */
static BOOL rt_same_ctx(MT8RTObject *a, MT8RTObject *b) {
    if (!a || !b) return NO;
    if (a.ctx != b.ctx) {
        MT8RTContextObj *c = a.ctx ?: b.ctx;
        if (c) {
            @synchronized (gRTLock) { c->_stats.rejected_invalid_handles++; }
        }
        return NO;
    }
    return YES;
}

static void rt_register(MT8RTContextObj *ctx, MT8RTObject *obj, uint32_t kind) {
    @synchronized (gRTLock) {
        if (ctx.nextGeneration == 0) ctx.nextGeneration = 1;
        obj.ctx = ctx;
        obj.kind = kind;
        obj.generation = ctx.nextGeneration++;
        obj.destroyed = NO;
        gRTRegistry[[NSValue valueWithPointer:(__bridge void *)obj]] = obj;
        [ctx.owned addObject:obj];
        MT8RTStats *st = &ctx->_stats;
        st->next_generation = ctx.nextGeneration;
        st->live_total++;
        switch (kind) {
            case MT8RT_KIND_LIBRARY: st->live_libraries++; break;
            case MT8RT_KIND_ACCEL: {
                st->live_accels++;
                MT8RTAccelObj *a = (MT8RTAccelObj *)obj;
                if (a.accelKind == MT8_RT_ACCEL_KIND_BLAS) st->live_blas++;
                else if (a.accelKind == MT8_RT_ACCEL_KIND_TLAS) st->live_tlas++;
                st->live_accel_bytes += a.allocatedSize;
                break;
            }
            case MT8RT_KIND_PIPELINE: st->live_pipelines++; break;
            case MT8RT_KIND_FUNCTION_HANDLE: st->live_function_handles++; break;
            case MT8RT_KIND_IFT: st->live_intersection_tables++; break;
            case MT8RT_KIND_VFT: st->live_visible_tables++; break;
            case MT8RT_KIND_ARGTABLE: st->live_argtables++; break;
            case MT8RT_KIND_TIMESTAMP: st->live_timestamp_pools++; break;
            case MT8RT_KIND_FENCE: st->live_fences++; break;
            case MT8RT_KIND_COMMAND: st->live_commands++; break;
            default: break;
        }
    }
}

static void rt_residency_add(MT8RTContextObj *ctx, id<MTLAllocation> a) {
    if (!ctx || !a || !ctx.residency) return;
    [ctx.residency addAllocation:a];
    if (ctx.deferResidency) { @synchronized (ctx) { ctx.residencyDirty = YES; } }
    else [ctx.residency commit];
}
static void rt_residency_remove(MT8RTContextObj *ctx, id<MTLAllocation> a) {
    if (!ctx || !a || !ctx.residency) return;
    [ctx.residency removeAllocation:a];
    if (ctx.deferResidency) { @synchronized (ctx) { ctx.residencyDirty = YES; } }
    else [ctx.residency commit];
}
static uint64_t *rt_retired_field(MT8RTStats *st, MT8RTAccelObj *a) {
    if (!st || !a) return NULL;
    if (a.raw) return (a.accelKind == MT8_RT_ACCEL_KIND_BLAS) ? &st->retired_raw_blas_bytes
                                                              : (a.accelKind == MT8_RT_ACCEL_KIND_TLAS ? &st->retired_raw_tlas_bytes : NULL);
    return (a.accelKind == MT8_RT_ACCEL_KIND_BLAS) ? &st->retired_reg_blas_bytes
                                                    : (a.accelKind == MT8_RT_ACCEL_KIND_TLAS ? &st->retired_reg_tlas_bytes : NULL);
}
static void rt_unregister(MT8RTObject *obj, BOOL removeResidency, BOOL deferredAccel) {
    if (!obj) return;
    MT8RTContextObj *ctx = obj.ctx;
    id<MTLAllocation> residencyAlloc = nil;
    @synchronized (gRTLock) {
        if (obj.destroyed || obj.generation == 0) return;
        uint32_t kind = obj.kind;
        if (kind == MT8RT_KIND_ACCEL) {
            MT8RTAccelObj *a = (MT8RTAccelObj *)obj;
            residencyAlloc = a.metal;
            if (!deferredAccel && ctx) {
                if (ctx->_stats.live_accel_bytes >= a.allocatedSize) ctx->_stats.live_accel_bytes -= a.allocatedSize;
                else ctx->_stats.live_accel_bytes = 0;
            }
        } else if (kind == MT8RT_KIND_IFT) {
            residencyAlloc = ((MT8RTIntersectionTableObj *)obj).table;
        } else if (kind == MT8RT_KIND_VFT) {
            residencyAlloc = ((MT8RTVisibleTableObj *)obj).table;
        } else if (kind == MT8RT_KIND_PIPELINE) {
            residencyAlloc = ((MT8RTPipelineObj *)obj).state;
        }
        obj.destroyed = YES;
        obj.generation = 0;
        [gRTRegistry removeObjectForKey:[NSValue valueWithPointer:(__bridge void *)obj]];
        if (ctx) {
            [ctx.owned removeObject:obj];
            MT8RTStats *st = &ctx->_stats;
            if (st->live_total) st->live_total--;
            switch (kind) {
                case MT8RT_KIND_LIBRARY: if (st->live_libraries) st->live_libraries--; break;
                case MT8RT_KIND_ACCEL: {
                    MT8RTAccelObj *a = (MT8RTAccelObj *)obj;
                    if (st->live_accels) st->live_accels--;
                    if (a.accelKind == MT8_RT_ACCEL_KIND_BLAS) { if (st->live_blas) st->live_blas--; }
                    else if (a.accelKind == MT8_RT_ACCEL_KIND_TLAS) { if (st->live_tlas) st->live_tlas--; }
                    if (deferredAccel) { uint64_t *rf = rt_retired_field(st, a); if (rf) *rf += a.allocatedSize; }
                    break;
                }
                case MT8RT_KIND_PIPELINE: if (st->live_pipelines) st->live_pipelines--; break;
                case MT8RT_KIND_FUNCTION_HANDLE: if (st->live_function_handles) st->live_function_handles--; break;
                case MT8RT_KIND_IFT: if (st->live_intersection_tables) st->live_intersection_tables--; break;
                case MT8RT_KIND_VFT: if (st->live_visible_tables) st->live_visible_tables--; break;
                case MT8RT_KIND_ARGTABLE: if (st->live_argtables) st->live_argtables--; break;
                case MT8RT_KIND_TIMESTAMP: if (st->live_timestamp_pools) st->live_timestamp_pools--; break;
                case MT8RT_KIND_FENCE: if (st->live_fences) st->live_fences--; break;
                case MT8RT_KIND_COMMAND: if (st->live_commands) st->live_commands--; break;
                default: break;
            }
            if (deferredAccel) st->retired_pending++;
        }
    }
    if (removeResidency && ctx && residencyAlloc) {
        rt_residency_remove(ctx, residencyAlloc);
    }
}

/* Number of retired accel objects whose commit serial has completed. */
static BOOL rt_recycle_put(MT8RTContextObj *ctx, id<MTLAccelerationStructure> m);
static uint64_t rt_reap(MT8RTContextObj *ctx) {
    if (!ctx) return 0;
    uint64_t signaled = 0;
    id<MTLSharedEvent> ev = ctx.retireEvent;
    if (ev) signaled = ev.signaledValue;
    NSMutableArray<MT8RTAccelRetireRecord *> *done = [NSMutableArray new];
    @synchronized (gRTLock) {
        if (ctx.retired.count == 0) return 0;
        NSMutableArray<MT8RTAccelRetireRecord *> *keep = [NSMutableArray new];
        for (MT8RTAccelRetireRecord *rec in ctx.retired) {
            if (rec.serial != 0 && rec.serial <= signaled) [done addObject:rec];
            else [keep addObject:rec];
        }
        if (done.count) {
            [ctx.retired removeAllObjects];
            [ctx.retired addObjectsFromArray:keep];
        }
    }
    if (done.count == 0) return 0;
    id<MTLResidencySet> rs = ctx.residency;
    BOOL removedAny = NO;
    for (MT8RTAccelRetireRecord *rec in done) {
        id<MTLAccelerationStructure> m = rec.obj.metal;
        BOOL keepResident = NO;
        if (m && ctx.accelRecycle) keepResident = rt_recycle_put(ctx, m);
        rec.obj.metal = nil;
        if (!keepResident && rs && m) { [rs removeAllocation:(id<MTLAllocation>)m]; removedAny = YES; }
        @synchronized (gRTLock) {
            if (ctx->_stats.live_accel_bytes >= rec.obj.allocatedSize) ctx->_stats.live_accel_bytes -= rec.obj.allocatedSize;
            else ctx->_stats.live_accel_bytes = 0;
            uint64_t *rf = rt_retired_field(&ctx->_stats, rec.obj);
            if (rf) { if (*rf >= rec.obj.allocatedSize) *rf -= rec.obj.allocatedSize; else *rf = 0; }
            if (ctx->_stats.retired_pending) ctx->_stats.retired_pending--;
            ctx->_stats.retired_finalized++;
        }
    }
    if (removedAny) {
        if (ctx.deferResidency) { @synchronized (ctx) { ctx.residencyDirty = YES; } }
        else [rs commit];
    }
    return done.count;
}

/* Lookup + destroy helper for handle-aggregate types. */
static void rt_destroy_handle(void *handle, uint32_t kind) {
    rt_registry_init();
    MT8RTObject *o = rt_lookup(handle, kind);
    if (!o) return;
    BOOL removeRes = (kind == MT8RT_KIND_ACCEL || kind == MT8RT_KIND_IFT || kind == MT8RT_KIND_VFT ||
                      kind == MT8RT_KIND_PIPELINE);
    rt_unregister(o, removeRes, NO);
    void *raw = handle;
    MT8RTObject *tmp = (__bridge_transfer MT8RTObject *)raw;
    (void)tmp;
}

/* ------------------------------------------------------------------------- */
/* Device / format / descriptor conversion helpers                            */
/* ------------------------------------------------------------------------- */
static MTL4BufferRange rt_range(uint64_t addr, uint64_t len) {
    MTL4BufferRange r;
    r.bufferAddress = (MTLGPUAddress)addr;
    r.length = (addr == 0) ? 0 : (len ? len : (uint64_t)-1);
    return r;
}

static MTLAttributeFormat rt_vertex_format(uint32_t fmt) {
    switch (fmt) {
        case MT8_RT_VERTEX_FLOAT4: return MTLAttributeFormatFloat4;
        case MT8_RT_VERTEX_HALF3: return MTLAttributeFormatHalf3;
        case MT8_RT_VERTEX_HALF4: return MTLAttributeFormatHalf4;
        case MT8_RT_VERTEX_FLOAT2: return MTLAttributeFormatFloat2;
        case MT8_RT_VERTEX_HALF2: return MTLAttributeFormatHalf2;
        case MT8_RT_VERTEX_USHORT2_NORM: return MTLAttributeFormatUShort2Normalized;
        case MT8_RT_VERTEX_USHORT4_NORM: return MTLAttributeFormatUShort4Normalized;
        case MT8_RT_VERTEX_SHORT2_NORM: return MTLAttributeFormatShort2Normalized;
        case MT8_RT_VERTEX_SHORT4_NORM: return MTLAttributeFormatShort4Normalized;
        case MT8_RT_VERTEX_FLOAT3:
        default: return MTLAttributeFormatFloat3;
    }
}

static MTLMatrixLayout rt_matrix_layout(uint32_t layout) {
    return layout == MT8_RT_MATRIX_ROW_MAJOR ? MTLMatrixLayoutRowMajor : MTLMatrixLayoutColumnMajor;
}

static MTLAccelerationStructureUsage rt_usage(uint32_t flags) {
    MTLAccelerationStructureUsage u = MTLAccelerationStructureUsageNone;
    if (flags & MT8_RT_ACCEL_USAGE_REFIT) u |= MTLAccelerationStructureUsageRefit;
    if (flags & MT8_RT_ACCEL_USAGE_PREFER_FAST_BUILD) u |= MTLAccelerationStructureUsagePreferFastBuild;
    if (flags & MT8_RT_ACCEL_USAGE_EXTENDED_LIMITS) u |= MTLAccelerationStructureUsageExtendedLimits;
    if (flags & MT8_RT_ACCEL_USAGE_PREFER_FAST_INTERSECTION) u |= MTLAccelerationStructureUsagePreferFastIntersection;
    if (flags & MT8_RT_ACCEL_USAGE_MINIMIZE_MEMORY) u |= MTLAccelerationStructureUsageMinimizeMemory;
    return u;
}

static void rt_apply_common_geometry(MTL4AccelerationStructureGeometryDescriptor *gd, uint32_t flags,
                                     uint32_t iftOffset, uint64_t pdataAddr, uint64_t pdataLen,
                                     uint32_t pdataStride, uint32_t pdataElem, const char *label) {
    gd.opaque = (flags & MT8_RT_GEOM_FLAG_OPAQUE) != 0;
    gd.allowDuplicateIntersectionFunctionInvocation = (flags & MT8_RT_GEOM_FLAG_FORBID_DUPLICATE_INTERSECTION) ? NO : YES;
    gd.intersectionFunctionTableOffset = (NSUInteger)iftOffset;
    gd.primitiveDataBuffer = rt_range(pdataAddr, pdataLen);
    gd.primitiveDataStride = (NSUInteger)pdataStride;
    gd.primitiveDataElementSize = (NSUInteger)pdataElem;
    if (label && *label) gd.label = @(label);
}

static MTL4PrimitiveAccelerationStructureDescriptor *rt_build_blas_descriptor(const MT8RTBLASDesc *desc,
                                                                               char *err, size_t err_cap) {
    if (!desc) {
        rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "BLAS descriptor is NULL");
        return nil;
    }
    if (desc->struct_size && desc->struct_size != sizeof(MT8RTBLASDesc)) {
        rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "BLAS descriptor struct_size mismatch (%u != %zu)",
                desc->struct_size, sizeof(MT8RTBLASDesc));
        return nil;
    }
    if (desc->geometry_count == 0 || desc->geometry_count > (1u << 20)) {
        rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "BLAS requires 1..1048576 geometry descriptors (got %u)", desc->geometry_count);
        return nil;
    }
    if ((desc->triangles != NULL) == (desc->bounding_boxes != NULL)) {
        rt_fail(err, err_cap, MT8_RT_ERR_INVALID,
                "BLAS descriptor needs exactly one homogeneous geometry array (triangles XOR bounding_boxes)");
        return nil;
    }
    MTL4PrimitiveAccelerationStructureDescriptor *pd = [MTL4PrimitiveAccelerationStructureDescriptor new];
    pd.usage = rt_usage(desc->flags);
    NSMutableArray<MTL4AccelerationStructureGeometryDescriptor *> *geos =
        [NSMutableArray arrayWithCapacity:desc->geometry_count];
    if (desc->triangles) {
        for (uint32_t i = 0; i < desc->geometry_count; i++) {
            const MT8RTTriangleGeometryDesc *g = &desc->triangles[i];
            if (g->struct_size && g->struct_size != sizeof(MT8RTTriangleGeometryDesc)) {
                rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "triangle geometry[%u] struct_size mismatch", i);
                return nil;
            }
            if (g->vertex_buffer_address == 0) {
                rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "triangle geometry[%u] has zero vertex buffer address", i);
                return nil;
            }
            if (g->triangle_count == 0) {
                rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "triangle geometry[%u] triangle_count is zero", i);
                return nil;
            }
            if (g->vertex_format > MT8_RT_VERTEX_SHORT4_NORM) {
                rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "triangle geometry[%u] unsupported vertex format %u", i, g->vertex_format);
                return nil;
            }
            if (g->index_type > MT8_RT_INDEX_UINT32) {
                rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "triangle geometry[%u] unsupported index type %u", i, g->index_type);
                return nil;
            }
            if (g->index_type != MT8_RT_INDEX_NONE && g->index_buffer_address == 0) {
                rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "triangle geometry[%u] selects indexed geometry but index buffer address is zero", i);
                return nil;
            }
            MTL4AccelerationStructureTriangleGeometryDescriptor *gd =
                [MTL4AccelerationStructureTriangleGeometryDescriptor new];
            gd.vertexBuffer = rt_range(g->vertex_buffer_address, g->vertex_buffer_length);
            gd.vertexFormat = rt_vertex_format(g->vertex_format);
            gd.vertexStride = (NSUInteger)g->vertex_stride;
            gd.indexBuffer = rt_range(g->index_buffer_address, g->index_buffer_length);
            gd.indexType = (g->index_type == MT8_RT_INDEX_UINT16) ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32;
            gd.triangleCount = (NSUInteger)g->triangle_count;
            gd.transformationMatrixBuffer = rt_range(g->transform_buffer_address, g->transform_buffer_length);
            gd.transformationMatrixLayout = (g->flags & MT8_RT_GEOM_FLAG_ROW_MAJOR_TRANSFORM)
                                                ? MTLMatrixLayoutRowMajor : MTLMatrixLayoutColumnMajor;
            rt_apply_common_geometry(gd, g->flags, g->intersection_function_table_offset,
                                     g->primitive_data_address, g->primitive_data_length,
                                     g->primitive_data_stride, g->primitive_data_element_size, g->label);
            [geos addObject:gd];
        }
    } else {
        for (uint32_t i = 0; i < desc->geometry_count; i++) {
            const MT8RTBoundingBoxGeometryDesc *g = &desc->bounding_boxes[i];
            if (g->struct_size && g->struct_size != sizeof(MT8RTBoundingBoxGeometryDesc)) {
                rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "bounding-box geometry[%u] struct_size mismatch", i);
                return nil;
            }
            if (g->bounding_box_buffer_address == 0) {
                rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "bounding-box geometry[%u] has zero buffer address", i);
                return nil;
            }
            if (g->bounding_box_count == 0) {
                rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "bounding-box geometry[%u] bounding_box_count is zero", i);
                return nil;
            }
            if (g->bounding_box_stride != 0 && (g->bounding_box_stride < 24 || (g->bounding_box_stride & 3u))) {
                rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "bounding-box geometry[%u] stride %u must be >= 24 and a multiple of 4", i, g->bounding_box_stride);
                return nil;
            }
            MTL4AccelerationStructureBoundingBoxGeometryDescriptor *gd =
                [MTL4AccelerationStructureBoundingBoxGeometryDescriptor new];
            gd.boundingBoxBuffer = rt_range(g->bounding_box_buffer_address, g->bounding_box_buffer_length);
            gd.boundingBoxStride = (NSUInteger)(g->bounding_box_stride ? g->bounding_box_stride : 24u);
            gd.boundingBoxCount = (NSUInteger)g->bounding_box_count;
            rt_apply_common_geometry(gd, g->flags, g->intersection_function_table_offset,
                                     g->primitive_data_address, g->primitive_data_length,
                                     g->primitive_data_stride, g->primitive_data_element_size, g->label);
            [geos addObject:gd];
        }
    }
    pd.geometryDescriptors = geos;
    return pd;
}

static MTL4AccelerationStructureDescriptor *rt_build_las_descriptor(const MT8RTLASDesc *desc,
                                                                   char *err, size_t err_cap) {
    if (!desc) {
        rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "TLAS descriptor is NULL");
        return nil;
    }
    if (desc->struct_size && desc->struct_size != sizeof(MT8RTLASDesc)) {
        rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "TLAS descriptor struct_size mismatch (%u != %zu)",
                desc->struct_size, sizeof(MT8RTLASDesc));
        return nil;
    }
    uint32_t itype = desc->instance_descriptor_type;
    if (itype != MT8_RT_INSTANCE_INDIRECT && itype != MT8_RT_INSTANCE_INDIRECT_MOTION && itype != MT8_RT_INSTANCE_DEFAULT) {
        rt_fail(err, err_cap, MT8_RT_ERR_UNSUPPORTED,
                "TLAS instance_descriptor_type %u is not supported on Metal 4 native builds "
                "(use MT8_RT_INSTANCE_INDIRECT=%d or MT8_RT_INSTANCE_INDIRECT_MOTION=%d with resource-ID instance descriptors)",
                itype, (int)MT8_RT_INSTANCE_INDIRECT, (int)MT8_RT_INSTANCE_INDIRECT_MOTION);
        return nil;
    }
    BOOL motion = (itype == MT8_RT_INSTANCE_INDIRECT_MOTION);
    MTLAccelerationStructureInstanceDescriptorType mtype =
        motion ? MTLAccelerationStructureInstanceDescriptorTypeIndirectMotion
               : MTLAccelerationStructureInstanceDescriptorTypeIndirect;
    if (desc->instance_descriptor_address == 0) {
        rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "TLAS instance_descriptor_address is zero");
        return nil;
    }
    if (desc->instance_count == 0) {
        rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "TLAS instance_count is zero (max instance count needed with GPU-driven count)");
        return nil;
    }
    if (motion && desc->motion_transform_address == 0 && desc->motion_transform_count_address == 0) {
        rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "TLAS INDIRECT_MOTION requires a motion transform buffer");
        return nil;
    }
    BOOL indirectCount = (desc->instance_count_address != 0);
    MTL4AccelerationStructureDescriptor *d = nil;
    if (indirectCount) {
        MTL4IndirectInstanceAccelerationStructureDescriptor *idsc = [MTL4IndirectInstanceAccelerationStructureDescriptor new];
        idsc.instanceDescriptorBuffer = rt_range(desc->instance_descriptor_address, desc->instance_descriptor_length);
        idsc.instanceDescriptorStride = (NSUInteger)desc->instance_descriptor_stride;
        idsc.maxInstanceCount = (NSUInteger)desc->instance_count;
        idsc.instanceCountBuffer = rt_range(desc->instance_count_address, 4);
        idsc.motionTransformBuffer = rt_range(desc->motion_transform_address, desc->motion_transform_length);
        idsc.maxMotionTransformCount = (NSUInteger)desc->motion_transform_count;
        idsc.motionTransformCountBuffer = rt_range(desc->motion_transform_count_address, 4);
        idsc.instanceTransformationMatrixLayout = rt_matrix_layout(desc->matrix_layout);
        idsc.motionTransformType = (desc->motion_transform_type == MT8_RT_MOTION_TRANSFORM_COMPONENT)
                                       ? MTLTransformTypeComponent : MTLTransformTypePackedFloat4x3;
        idsc.motionTransformStride = (NSUInteger)desc->motion_transform_stride;
        idsc.instanceDescriptorType = mtype;
        idsc.usage = rt_usage(desc->flags);
        d = idsc;
    } else {
        MTL4InstanceAccelerationStructureDescriptor *idsc = [MTL4InstanceAccelerationStructureDescriptor new];
        idsc.instanceDescriptorBuffer = rt_range(desc->instance_descriptor_address, desc->instance_descriptor_length);
        idsc.instanceDescriptorStride = (NSUInteger)desc->instance_descriptor_stride;
        idsc.instanceCount = (NSUInteger)desc->instance_count;
        idsc.motionTransformBuffer = rt_range(desc->motion_transform_address, desc->motion_transform_length);
        idsc.motionTransformCount = (NSUInteger)desc->motion_transform_count;
        idsc.instanceTransformationMatrixLayout = rt_matrix_layout(desc->matrix_layout);
        idsc.motionTransformType = (desc->motion_transform_type == MT8_RT_MOTION_TRANSFORM_COMPONENT)
                                       ? MTLTransformTypeComponent : MTLTransformTypePackedFloat4x3;
        idsc.motionTransformStride = (NSUInteger)desc->motion_transform_stride;
        idsc.instanceDescriptorType = mtype;
        idsc.usage = rt_usage(desc->flags);
        d = idsc;
    }
    return d;
}

static int rt_sizes_for_descriptor(id<MTLDevice> device, MTLAccelerationStructureDescriptor *d,
                                   MT8RTBuildSizes *out, char *err, size_t err_cap) {
    MTLAccelerationStructureSizes s = {0, 0, 0};
    @try {
        s = [device accelerationStructureSizesWithDescriptor:d];
    } @catch (NSException *ex) {
        return rt_fail(err, err_cap, MT8_RT_ERR_UNSUPPORTED, "accelerationStructureSizesWithDescriptor raised: %s",
                       rt_ns(ex.reason, "exception"));
    }
    if (s.accelerationStructureSize == 0) {
        return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "Metal returned a zero acceleration structure size for the descriptor");
    }
    if (out) {
        out->acceleration_structure_size = (uint64_t)s.accelerationStructureSize;
        out->build_scratch_size = (uint64_t)s.buildScratchBufferSize;
        out->refit_scratch_size = (uint64_t)s.refitScratchBufferSize;
    }
    return MT8_RT_OK;
}

/* ------------------------------------------------------------------------- */
/* Context, fences, completion                                                */
/* ------------------------------------------------------------------------- */
int mt8_rt_context_create(MT8RTContext *out, const MT8RTContextDesc *desc, char *err, size_t err_cap) {
    rt_registry_init();
    if (!out) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_context_create: out is NULL");
    *out = NULL;
    if (desc && desc->struct_size && desc->struct_size != sizeof(MT8RTContextDesc))
        return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "context descriptor struct_size mismatch (%u != %zu)",
                       desc->struct_size, sizeof(MT8RTContextDesc));
    @autoreleasepool {
        NSError *e = nil;
        id<MTLDevice> device = nil;
        BOOL ownsDevice = NO;
        if (desc && desc->device) {
            device = (__bridge id<MTLDevice>)desc->device;
        } else {
            device = MTLCreateSystemDefaultDevice();
            ownsDevice = YES;
        }
        if (!device)
            return rt_fail(err, err_cap, MT8_RT_ERR_UNSUPPORTED, "no Metal device available");
        if (![device supportsFamily:MTLGPUFamilyMetal4])
            return rt_fail(err, err_cap, MT8_RT_ERR_UNSUPPORTED,
                           "device '%s' does not support MTLGPUFamilyMetal4", rt_ns(device.name, "?"));
        if (!device.supportsRaytracing)
            return rt_fail(err, err_cap, MT8_RT_ERR_UNSUPPORTED,
                           "device '%s' does not support hardware ray tracing (supportsRaytracing=NO)", rt_ns(device.name, "?"));
        id<MTL4CommandQueue> queue = nil;
        BOOL ownsQueue = NO;
        if (desc && desc->queue) {
            queue = (__bridge id<MTL4CommandQueue>)desc->queue;
        } else {
            queue = [device newMTL4CommandQueue];
            ownsQueue = YES;
        }
        if (!queue)
            return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "MTL4CommandQueue unavailable on this device");
        id<MTLResidencySet> residency = nil;
        BOOL ownsResidency = NO;
        if (desc && desc->residency_set) {
            residency = (__bridge id<MTLResidencySet>)desc->residency_set;
        } else {
            residency = [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&e];
            ownsResidency = YES;
        }
        if (!residency)
            return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "residency set unavailable: %s", rt_ns(e.localizedDescription, "error"));
        id<MTL4Compiler> compiler = [device newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&e];
        if (!compiler)
            return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "MTL4Compiler unavailable: %s", rt_ns(e.localizedDescription, "error"));
        id<MTLSharedEvent> retireEvent = [device newSharedEvent];
        if (!retireEvent)
            return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "MTLSharedEvent unavailable");
        /* Attach the residency set to the queue whenever we own either side. If both the
         * queue and the residency set are borrowed from the host renderer, the renderer is
         * responsible for attaching the set (and mt8_rt_command_begin also calls
         * useResidencySet: on the open command buffer). */
        BOOL attachResidency = ownsResidency || ownsQueue;
        @try {
            if (attachResidency) [queue addResidencySet:residency];
            [residency commit];
        } @catch (NSException *ex) {
            return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "residency attach raised: %s", rt_ns(ex.reason, "exception"));
        }
        MT8RTContextObj *ctx = [MT8RTContextObj new];
        ctx.device = device;
        ctx.queue = queue;
        ctx.residency = residency;
        ctx.compiler = compiler;
        ctx.retireEvent = retireEvent;
        ctx.ownsDevice = ownsDevice;
        ctx.ownsQueue = ownsQueue;
        ctx.ownsResidency = ownsResidency;
        ctx.attachedResidencyToQueue = attachResidency;
        ctx.deferResidency = (desc && (desc->flags & MT8_RT_CONTEXT_DEFER_RESIDENCY_COMMITS)) ? YES : NO;
        ctx.residencyDirty = NO;
        ctx.owned = [NSMutableSet new];
        ctx.retired = [NSMutableArray new];
        ctx.accelRecycle = [NSMutableArray new];
        ctx.feedback = [NSMutableDictionary new];
        ctx.nextGeneration = 1;
        ctx.commitSerial = 0;
        ctx.label = (desc && desc->label) ? @(desc->label) : @"mt8-rt";
        ctx->_stats.next_generation = 1;
        @synchronized (gRTLock) {
            ctx.ctx = nil;
            ctx.kind = MT8RT_KIND_CTX;
            ctx.generation = 1;
            ctx.destroyed = NO;
            gRTRegistry[[NSValue valueWithPointer:(__bridge void *)ctx]] = ctx;
        }
        *out = (__bridge_retained void *)ctx;
        return MT8_RT_OK;
    }
}

int mt8_rt_context_create_standalone(MT8RTContext *out, char *err, size_t err_cap) {
    return mt8_rt_context_create(out, NULL, err, err_cap);
}

void mt8_rt_context_destroy(MT8RTContext handle) {
    rt_registry_init();
    MT8RTContextObj *ctx = (MT8RTContextObj *)rt_lookup(handle, MT8RT_KIND_CTX);
    if (!ctx) return;
    NSArray *live = nil;
    NSArray *retired = nil;
    @synchronized (gRTLock) {
        ctx.destroyed = YES;
        ctx.generation = 0;
        [gRTRegistry removeObjectForKey:[NSValue valueWithPointer:handle]];
        live = [ctx.owned allObjects];
        retired = [ctx.retired copy];
        for (MT8RTObject *o in live) {
            o.destroyed = YES;
            o.generation = 0;
            [gRTRegistry removeObjectForKey:[NSValue valueWithPointer:(__bridge void *)o]];
        }
        for (MT8RTAccelRetireRecord *rec in retired) {
            rec.obj.destroyed = YES;
            rec.obj.generation = 0;
            [gRTRegistry removeObjectForKey:[NSValue valueWithPointer:(__bridge void *)rec.obj]];
        }
        [ctx.owned removeAllObjects];
        @synchronized (ctx) { [ctx.accelRecycle removeAllObjects]; }
        [ctx.retired removeAllObjects];
    }
    if (ctx.attachedResidencyToQueue && ctx.queue && ctx.residency) {
        @try { [ctx.queue removeResidencySet:ctx.residency]; } @catch (NSException *ex) { (void)ex; }
    }
    live = nil;
    retired = nil;
    @synchronized (ctx) { [ctx.feedback removeAllObjects]; }
    ctx.queue = nil;
    ctx.residency = nil;
    ctx.device = nil;
    ctx.compiler = nil;
    ctx.retireEvent = nil;
    void *raw = handle;
    MT8RTContextObj *tmp = (__bridge_transfer MT8RTContextObj *)raw;
    (void)tmp;
}

int mt8_rt_context_query(MT8RTContext handle, MT8RTContextInfo *out) {
    rt_registry_init();
    if (!out) return MT8_RT_ERR_INVALID;
    MT8RTContextObj *ctx = rt_ctx_from_handle(handle, NULL, 0, "mt8_rt_context_query");
    if (!ctx) return MT8_RT_ERR_STATE;
    memset(out, 0, sizeof(*out));
    id<MTLDevice> d = ctx.device;
    out->device_registry_id = d.registryID;
    out->recommended_max_working_set_size = d.recommendedMaxWorkingSetSize;
    out->timestamp_frequency_hz = [d queryTimestampFrequency];
    out->supports_raytracing = d.supportsRaytracing ? 1u : 0u;
    out->supports_raytracing_from_render = d.supportsRaytracingFromRender ? 1u : 0u;
    out->supports_metal4 = [d supportsFamily:MTLGPUFamilyMetal4] ? 1u : 0u;
    out->owns_device = ctx.ownsDevice ? 1u : 0u;
    out->owns_queue = ctx.ownsQueue ? 1u : 0u;
    out->owns_residency = ctx.ownsResidency ? 1u : 0u;
    out->queue_is_attached = ctx.ownsQueue ? 0u : 1u;
    out->residency_is_attached = ctx.attachedResidencyToQueue ? 1u : 0u;
    snprintf(out->device_name, sizeof(out->device_name), "%s", rt_ns(d.name, "Metal device"));
    snprintf(out->label, sizeof(out->label), "%s", rt_ns(ctx.label, ""));
    return MT8_RT_OK;
}

int mt8_rt_context_stats(MT8RTContext handle, MT8RTStats *out) {
    rt_registry_init();
    if (!out) return MT8_RT_ERR_INVALID;
    MT8RTContextObj *ctx = rt_ctx_from_handle(handle, NULL, 0, "mt8_rt_context_stats");
    if (!ctx) return MT8_RT_ERR_STATE;
    @synchronized (gRTLock) {
        *out = ctx->_stats;
        out->next_generation = ctx.nextGeneration;
    }
    return MT8_RT_OK;
}

void *mt8_rt_context_mtl_device(MT8RTContext handle) {
    rt_registry_init();
    MT8RTContextObj *ctx = rt_ctx_from_handle(handle, NULL, 0, "mt8_rt_context_mtl_device");
    if (!ctx) return NULL;
    return (__bridge void *)ctx.device;
}

void *mt8_rt_context_mtl4_queue(MT8RTContext handle) {
    rt_registry_init();
    MT8RTContextObj *ctx = rt_ctx_from_handle(handle, NULL, 0, "mt8_rt_context_mtl4_queue");
    if (!ctx) return NULL;
    return (__bridge void *)ctx.queue;
}

int mt8_rt_context_add_resident_buffer(MT8RTContext ctx_handle, void *mtl_buffer, char *err, size_t err_cap) {
    rt_registry_init();
    if (!mtl_buffer) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mtl_buffer is NULL");
    MT8RTContextObj *ctx = rt_ctx_from_handle(ctx_handle, err, err_cap, "mt8_rt_context_add_resident_buffer");
    if (!ctx) return MT8_RT_ERR_STATE;
    @autoreleasepool {
        id obj = (__bridge id)mtl_buffer;
        if (![obj conformsToProtocol:@protocol(MTLAllocation)]) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "object is not an MTLAllocation");
        id<MTLResidencySet> rs = ctx.residency;
        if (!rs) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "context has no residency set");
        @try {
            [rs addAllocation:(id<MTLAllocation>)obj];
            [rs commit];
        } @catch (NSException *ex) {
            return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "residency add raised: %s", rt_ns(ex.reason, "exception"));
        }
        return MT8_RT_OK;
    }
}

int mt8_rt_context_remove_resident_buffer(MT8RTContext ctx_handle, void *mtl_buffer, char *err, size_t err_cap) {
    rt_registry_init();
    if (!mtl_buffer) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mtl_buffer is NULL");
    MT8RTContextObj *ctx = rt_ctx_from_handle(ctx_handle, err, err_cap, "mt8_rt_context_remove_resident_buffer");
    if (!ctx) return MT8_RT_ERR_STATE;
    @autoreleasepool {
        id obj = (__bridge id)mtl_buffer;
        if (![obj conformsToProtocol:@protocol(MTLAllocation)]) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "object is not an MTLAllocation");
        id<MTLResidencySet> rs = ctx.residency;
        if (!rs) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "context has no residency set");
        @try {
            [rs removeAllocation:(id<MTLAllocation>)obj];
            [rs commit];
        } @catch (NSException *ex) {
            return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "residency remove raised: %s", rt_ns(ex.reason, "exception"));
        }
        return MT8_RT_OK;
    }
}

int mt8_rt_context_timestamp_frequency(MT8RTContext handle, uint64_t *out_hz) {
    rt_registry_init();
    if (!out_hz) return MT8_RT_ERR_INVALID;
    MT8RTContextObj *ctx = rt_ctx_from_handle(handle, NULL, 0, "mt8_rt_context_timestamp_frequency");
    if (!ctx) return MT8_RT_ERR_STATE;
    uint64_t hz = [ctx.device queryTimestampFrequency];
    *out_hz = hz;
    return hz ? MT8_RT_OK : MT8_RT_ERR_UNSUPPORTED;
}

double mt8_rt_context_timestamp_period_ns(MT8RTContext handle) {
    uint64_t hz = 0;
    if (mt8_rt_context_timestamp_frequency(handle, &hz) != MT8_RT_OK || !hz) return 0.0;
    return 1000000000.0 / (double)hz;
}

uint64_t mt8_rt_context_completed_serial(MT8RTContext handle) {
    rt_registry_init();
    MT8RTContextObj *ctx = rt_ctx_from_handle(handle, NULL, 0, "mt8_rt_context_completed_serial");
    if (!ctx || !ctx.retireEvent) return 0;
    return ctx.retireEvent.signaledValue;
}

int mt8_rt_fence_create(MT8RTContext ctx_handle, MT8RTFence *out, char *err, size_t err_cap) {
    rt_registry_init();
    if (!out) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_fence_create: out is NULL");
    *out = NULL;
    MT8RTContextObj *ctx = rt_ctx_from_handle(ctx_handle, err, err_cap, "mt8_rt_fence_create");
    if (!ctx) return MT8_RT_ERR_STATE;
    @autoreleasepool {
        id<MTLSharedEvent> ev = [ctx.device newSharedEvent];
        if (!ev) return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "MTLSharedEvent unavailable");
        MT8RTFenceObj *f = [MT8RTFenceObj new];
        f.event = ev;
        f.nextValue = 0;
        rt_register(ctx, f, MT8RT_KIND_FENCE);
        *out = (__bridge_retained void *)f;
        return MT8_RT_OK;
    }
}

void mt8_rt_fence_destroy(MT8RTFence fence) {
    rt_destroy_handle(fence, MT8RT_KIND_FENCE);
}

int mt8_rt_fence_wait(MT8RTFence fence_handle, uint64_t value, uint64_t timeout_ms) {
    rt_registry_init();
    MT8RTFenceObj *f = (MT8RTFenceObj *)rt_lookup(fence_handle, MT8RT_KIND_FENCE);
    if (!f) return MT8_RT_ERR_STATE;
    BOOL ok = [f.event waitUntilSignaledValue:value timeoutMS:timeout_ms];
    if (ok) rt_reap(f.ctx);
    return ok ? MT8_RT_OK : MT8_RT_ERR_TIMEOUT;
}

uint64_t mt8_rt_fence_signaled_value(MT8RTFence fence_handle) {
    rt_registry_init();
    MT8RTFenceObj *f = (MT8RTFenceObj *)rt_lookup(fence_handle, MT8RT_KIND_FENCE);
    if (!f) return 0;
    return f.event.signaledValue;
}

int mt8_rt_context_submit(MT8RTContext ctx_handle, void *mtl4_command_buffer, MT8RTFence fence_handle,
                          const char *label, uint64_t *out_fence_value, uint64_t *out_serial,
                          char *err, size_t err_cap) {
    (void)label;
    rt_registry_init();
    MT8RTContextObj *ctx = rt_ctx_from_handle(ctx_handle, err, err_cap, "mt8_rt_context_submit");
    if (!ctx) return MT8_RT_ERR_STATE;
    if (!mtl4_command_buffer) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mtl4_command_buffer is NULL");
    MT8RTFenceObj *fence = nil;
    if (fence_handle) {
        fence = (MT8RTFenceObj *)rt_lookup(fence_handle, MT8RT_KIND_FENCE);
        if (!fence) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "invalid MT8RTFence handle");
        if (fence.ctx != ctx) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "fence belongs to a different RT context");
    }
    @autoreleasepool {
        id<MTL4CommandBuffer> cb = (__bridge id<MTL4CommandBuffer>)mtl4_command_buffer;
        uint64_t serial = 0;
        @synchronized (gRTLock) {
            serial = ++ctx.commitSerial;
            ctx->_stats.commits++;
            for (MT8RTAccelRetireRecord *rec in ctx.retired) {
                if (rec.serial == 0) rec.serial = serial;
            }
        }
        MT8RTContextObj *ctxKeep = ctx;
        MTL4CommitOptions *options = [MTL4CommitOptions new];
        [options addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
            MT8RTFeedbackRecord *rec = [MT8RTFeedbackRecord new];
            rec.serial = serial;
            rec.gpuStart = fb.GPUStartTime;
            rec.gpuEnd = fb.GPUEndTime;
            if (fb.error) {
                rec.hasError = YES;
                rec.message = fb.error.localizedDescription ?: @"commit feedback error";
            }
            @synchronized (ctxKeep) {
                ctxKeep.feedback[@(serial)] = rec;
                /* prune old completed records to keep the table bounded */
                if (ctxKeep.feedback.count > 256) {
                    NSMutableArray *stale = [NSMutableArray new];
                    for (NSNumber *k in ctxKeep.feedback) {
                        if (k.unsignedLongLongValue + 128 < serial) [stale addObject:k];
                    }
                    [ctxKeep.feedback removeObjectsForKeys:stale];
                }
            }
        }];
        id<MTL4CommandBuffer> buffers[] = { cb };
        @try {
            [ctx.queue commit:buffers count:1 options:options];
        } @catch (NSException *ex) {
            return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "queue commit raised: %s", rt_ns(ex.reason, "exception"));
        }
        if (fence) {
            uint64_t value = 0;
            @synchronized (fence) {
                value = ++fence.nextValue;
                [ctx.queue signalEvent:fence.event value:value];
            }
            if (out_fence_value) *out_fence_value = value;
        }
        [ctx.queue signalEvent:ctx.retireEvent value:serial];
        if (out_serial) *out_serial = serial;
        return MT8_RT_OK;
    }
}

int mt8_rt_context_note_commit(MT8RTContext ctx_handle, uint64_t *out_serial) {
    rt_registry_init();
    MT8RTContextObj *ctx = rt_ctx_from_handle(ctx_handle, NULL, 0, "mt8_rt_context_note_commit");
    if (!ctx) return MT8_RT_ERR_STATE;
    rt_reap(ctx);
    uint64_t serial = 0;
    @synchronized (gRTLock) {
        serial = ++ctx.commitSerial;
        ctx->_stats.commits++;
        /* Resources retired while recording the work covered by this commit are
         * bound to this serial (completion of this queue commit also implies all
         * earlier commits on the single queue completed). */
        for (MT8RTAccelRetireRecord *rec in ctx.retired) {
            if (rec.serial == 0) rec.serial = serial;
        }
    }
    [ctx.queue signalEvent:ctx.retireEvent value:serial];
    if (out_serial) *out_serial = serial;
    return MT8_RT_OK;
}

int mt8_rt_context_commit_residency(MT8RTContext ctx_handle) {
    rt_registry_init();
    MT8RTContextObj *ctx = rt_ctx_from_handle(ctx_handle, NULL, 0, "mt8_rt_context_commit_residency");
    if (!ctx) return MT8_RT_ERR_STATE;
    BOOL dirty = NO;
    @synchronized (ctx) {
        if (ctx.residencyDirty) { ctx.residencyDirty = NO; dirty = YES; }
    }
    id<MTLResidencySet> rs = ctx.residency;
    if (dirty && rs) {
        @try { [rs commit]; } @catch (NSException *ex) {
            (void)ex;
            @synchronized (ctx) { ctx.residencyDirty = YES; }
            return MT8_RT_ERR_METAL;
        }
    }
    return MT8_RT_OK;
}

int mt8_rt_context_commit_feedback(MT8RTContext ctx_handle, uint64_t serial,
                                   double *out_gpu_start_s, double *out_gpu_end_s,
                                   char *err, size_t err_cap) {
    rt_registry_init();
    MT8RTContextObj *ctx = rt_ctx_from_handle(ctx_handle, err, err_cap, "mt8_rt_context_commit_feedback");
    if (!ctx) return MT8_RT_ERR_STATE;
    MT8RTFeedbackRecord *rec = nil;
    uint64_t lastSerial = 0;
    @synchronized (ctx) {
        rec = ctx.feedback[@(serial)];
        lastSerial = ctx.commitSerial;
    }
    if (!rec) {
        if (serial > lastSerial) return rt_fail(err, err_cap, MT8_RT_ERR_NOT_FOUND, "unknown commit serial %llu", (unsigned long long)serial);
        return MT8_RT_NOT_READY;
    }
    if (rec.hasError) return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "commit feedback error: %s", rt_ns(rec.message, "error"));
    if (out_gpu_start_s) *out_gpu_start_s = rec.gpuStart;
    if (out_gpu_end_s) *out_gpu_end_s = rec.gpuEnd;
    return MT8_RT_OK;
}

int mt8_rt_context_wait_serial(MT8RTContext ctx_handle, uint64_t serial, uint64_t timeout_ms) {
    rt_registry_init();
    MT8RTContextObj *ctx = rt_ctx_from_handle(ctx_handle, NULL, 0, "mt8_rt_context_wait_serial");
    if (!ctx) return MT8_RT_ERR_STATE;
    if (serial == 0) { rt_reap(ctx); return MT8_RT_OK; }
    BOOL ok = [ctx.retireEvent waitUntilSignaledValue:serial timeoutMS:timeout_ms];
    rt_reap(ctx);
    return ok ? MT8_RT_OK : MT8_RT_ERR_TIMEOUT;
}

int mt8_rt_context_trim(MT8RTContext ctx_handle, uint64_t *out_freed_bytes) {
    rt_registry_init();
    if (out_freed_bytes) *out_freed_bytes = 0;
    MT8RTContextObj *ctx = rt_ctx_from_handle(ctx_handle, NULL, 0, "mt8_rt_context_trim");
    if (!ctx) return MT8_RT_ERR_STATE;
    rt_reap(ctx);
    NSMutableArray *drop = nil;
    uint64_t freed = 0;
    @synchronized (ctx) {
        if (ctx.accelRecycle.count) {
            drop = [NSMutableArray arrayWithCapacity:ctx.accelRecycle.count];
            for (id<MTLAccelerationStructure> m in ctx.accelRecycle) {
                if (m) { freed += (uint64_t)m.size; [drop addObject:m]; }
            }
            [ctx.accelRecycle removeAllObjects];
            @synchronized (gRTLock) {
                ctx->_stats.accel_recycle_count = 0;
                ctx->_stats.accel_recycle_bytes = 0;
            }
        }
        if (ctx.blasDescCache.count) [ctx.blasDescCache removeAllObjects];
    }
    if (drop.count && ctx.residency) {
        for (id m in drop) [ctx.residency removeAllocation:(id<MTLAllocation>)m];
        @try { [ctx.residency commit]; } @catch (NSException *ex) { (void)ex; }
    }
    if (out_freed_bytes) *out_freed_bytes = freed;
    return MT8_RT_OK;
}
int mt8_rt_context_reap(MT8RTContext ctx_handle, uint64_t *out_reaped) {
    rt_registry_init();
    MT8RTContextObj *ctx = rt_ctx_from_handle(ctx_handle, NULL, 0, "mt8_rt_context_reap");
    if (!ctx) return MT8_RT_ERR_STATE;
    uint64_t n = rt_reap(ctx);
    if (out_reaped) *out_reaped = n;
    return MT8_RT_OK;
}

/* ------------------------------------------------------------------------- */
/* Libraries                                                                  */
/* ------------------------------------------------------------------------- */
static int rt_wrap_library(MT8RTContextObj *ctx, id<MTLLibrary> lib, const char *label,
                           MT8RTLibrary *out, char *err, size_t err_cap) {
    MT8RTLibraryObj *l = [MT8RTLibraryObj new];
    l.library = lib;
    l.label = (label && *label) ? @(label) : @"library";
    rt_register(ctx, l, MT8RT_KIND_LIBRARY);
    *out = (__bridge_retained void *)l;
    return MT8_RT_OK;
}

int mt8_rt_library_from_source(MT8RTContext ctx_handle, const char *msl, const char *label,
                               MT8RTLibrary *out, char *err, size_t err_cap) {
    rt_registry_init();
    if (!msl || !out) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_library_from_source: msl/out is NULL");
    *out = NULL;
    MT8RTContextObj *ctx = rt_ctx_from_handle(ctx_handle, err, err_cap, "mt8_rt_library_from_source");
    if (!ctx) return MT8_RT_ERR_STATE;
    @autoreleasepool {
        NSString *src = [NSString stringWithUTF8String:msl];
        if (!src) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "MSL source is not valid UTF-8");
        MTL4LibraryDescriptor *ld = [MTL4LibraryDescriptor new];
        ld.source = src;
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeSafe;
        ld.options = opts;
        if (label && *label) ld.name = @(label);
        NSError *e = nil;
        id<MTLLibrary> lib = nil;
        @try {
            lib = [ctx.compiler newLibraryWithDescriptor:ld error:&e];
        } @catch (NSException *ex) {
            return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "MSL library compile raised: %s", rt_ns(ex.reason, "exception"));
        }
        if (!lib) return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "MSL compile failed: %s", rt_ns(e.localizedDescription, "error"));
        return rt_wrap_library(ctx, lib, label, out, err, err_cap);
    }
}

int mt8_rt_library_from_file(MT8RTContext ctx_handle, const char *metallib_path,
                             MT8RTLibrary *out, char *err, size_t err_cap) {
    rt_registry_init();
    if (!metallib_path || !*metallib_path || !out)
        return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_library_from_file: path/out is NULL");
    *out = NULL;
    MT8RTContextObj *ctx = rt_ctx_from_handle(ctx_handle, err, err_cap, "mt8_rt_library_from_file");
    if (!ctx) return MT8_RT_ERR_STATE;
    @autoreleasepool {
        NSError *e = nil;
        id<MTLLibrary> lib = [ctx.device newLibraryWithURL:[NSURL fileURLWithPath:@(metallib_path)] error:&e];
        if (!lib) return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "metallib load failed: %s", rt_ns(e.localizedDescription, "error"));
        return rt_wrap_library(ctx, lib, metallib_path, out, err, err_cap);
    }
}

int mt8_rt_library_wrap(MT8RTContext ctx_handle, void *mtl_library, const char *label,
                        MT8RTLibrary *out, char *err, size_t err_cap) {
    rt_registry_init();
    if (!mtl_library || !out) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_library_wrap: library/out is NULL");
    *out = NULL;
    MT8RTContextObj *ctx = rt_ctx_from_handle(ctx_handle, err, err_cap, "mt8_rt_library_wrap");
    if (!ctx) return MT8_RT_ERR_STATE;
    @autoreleasepool {
        id<MTLLibrary> lib = (__bridge id<MTLLibrary>)mtl_library;
        return rt_wrap_library(ctx, lib, label, out, err, err_cap);
    }
}

void mt8_rt_library_destroy(MT8RTLibrary library) {
    rt_destroy_handle(library, MT8RT_KIND_LIBRARY);
}

uint32_t mt8_rt_library_function_count(MT8RTLibrary library_handle) {
    rt_registry_init();
    MT8RTLibraryObj *l = (MT8RTLibraryObj *)rt_lookup(library_handle, MT8RT_KIND_LIBRARY);
    if (!l) return 0;
    return (uint32_t)l.library.functionNames.count;
}

/* ------------------------------------------------------------------------- */
/* Acceleration structures                                                    */
/* ------------------------------------------------------------------------- */
int mt8_rt_blas_sizes(MT8RTContext ctx_handle, const MT8RTBLASDesc *desc, MT8RTBuildSizes *out,
                      char *err, size_t err_cap) {
    rt_registry_init();
    MT8RTContextObj *ctx = rt_ctx_from_handle(ctx_handle, err, err_cap, "mt8_rt_blas_sizes");
    if (!ctx) return MT8_RT_ERR_STATE;
    @autoreleasepool {
        MTL4PrimitiveAccelerationStructureDescriptor *pd = rt_build_blas_descriptor(desc, err, err_cap);
        if (!pd) return MT8_RT_ERR_INVALID;
        return rt_sizes_for_descriptor(ctx.device, pd, out, err, err_cap);
    }
}

int mt8_rt_tlas_sizes(MT8RTContext ctx_handle, const MT8RTLASDesc *desc, MT8RTBuildSizes *out,
                      char *err, size_t err_cap) {
    rt_registry_init();
    MT8RTContextObj *ctx = rt_ctx_from_handle(ctx_handle, err, err_cap, "mt8_rt_tlas_sizes");
    if (!ctx) return MT8_RT_ERR_STATE;
    @autoreleasepool {
        MTL4AccelerationStructureDescriptor *ld = rt_build_las_descriptor(desc, err, err_cap);
        if (!ld) return MT8_RT_ERR_INVALID;
        return rt_sizes_for_descriptor(ctx.device, ld, out, err, err_cap);
    }
}

#define MT8_RT_RECYCLE_MAX_COUNT 64
#define MT8_RT_RECYCLE_MAX_BYTES (96ull * 1024ull * 1024ull)
static id<MTLAccelerationStructure> rt_recycle_take(MT8RTContextObj *ctx, uint64_t minSize) {
    id<MTLAccelerationStructure> as = nil;
    @synchronized (ctx) {
        NSUInteger best = NSNotFound; uint64_t bestSz = 0;
        NSUInteger rn = ctx.accelRecycle.count;
        /* P1a: do not hand a massively oversized recycled AS to a small request. Reusing a
         * 100 KiB object for a 1.5 KiB compact destination permanently pins the larger
         * allocation in a live token. Allow only small rounding slack. */
        uint64_t slack = 4096ull + (minSize >> 5);
        for (NSUInteger i = 0; i < rn; i++) {
            id<MTLAccelerationStructure> cand = ctx.accelRecycle[i];
            uint64_t csz = (uint64_t)cand.size;
            if (csz >= minSize && csz <= minSize + slack && (best == NSNotFound || csz < bestSz)) { best = i; bestSz = csz; }
        }
        if (best != NSNotFound) {
            as = ctx.accelRecycle[best];
            [ctx.accelRecycle removeObjectAtIndex:best];
            uint64_t bytes = (uint64_t)as.size;
            MT8RTStats *st = &ctx->_stats;
            if (st->accel_recycle_count) st->accel_recycle_count--;
            if (st->accel_recycle_bytes >= bytes) st->accel_recycle_bytes -= bytes; else st->accel_recycle_bytes = 0;
            st->accel_recycled_uses++;
        }
    }
    return as;
}
static BOOL rt_recycle_put(MT8RTContextObj *ctx, id<MTLAccelerationStructure> m) {
    if (!m) return NO;
    @synchronized (ctx) {
        if (!ctx.accelRecycle) return NO;
        if (ctx.accelRecycle.count >= MT8_RT_RECYCLE_MAX_COUNT) return NO;
        uint64_t bytes = (uint64_t)m.size;
        if (ctx->_stats.accel_recycle_bytes + bytes > MT8_RT_RECYCLE_MAX_BYTES) return NO;
        [ctx.accelRecycle addObject:m];
        ctx->_stats.accel_recycle_count++;
        ctx->_stats.accel_recycle_bytes += bytes;
        return YES;
    }
}
static int rt_create_accel_prepared(MT8RTContextObj *ctx, MTL4AccelerationStructureDescriptor *storedDesc,
                                    MT8RTBuildSizes sizes, uint32_t accelKind, const char *label, MT8RTAccel *out,
                                    char *err, size_t err_cap, BOOL raw) {
    @autoreleasepool {
        BOOL fromRecycle = NO;
        id<MTLAccelerationStructure> as = rt_recycle_take(ctx, sizes.acceleration_structure_size);
        if (as) fromRecycle = YES;
        if (!as) {
            @try {
                as = [ctx.device newAccelerationStructureWithSize:(NSUInteger)sizes.acceleration_structure_size];
            } @catch (NSException *ex) {
                return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "newAccelerationStructureWithSize raised: %s", rt_ns(ex.reason, "exception"));
            }
            if (!as) return rt_fail(err, err_cap, MT8_RT_ERR_METAL,
                                    "Metal could not allocate acceleration structure (%llu bytes)",
                                    (unsigned long long)sizes.acceleration_structure_size);
        }
        { static int lbl = -1; if (lbl < 0) { const char *v = getenv("MT8_RT_LABELS"); lbl = (v && *v) ? 1 : 0; } if (lbl && label && *label) as.label = @(label); }
        MT8RTAccelObj *a = [MT8RTAccelObj new];
        a.metal = as;
        a.accelKind = accelKind;
        a.allocatedSize = (uint64_t)as.size ? (uint64_t)as.size : sizes.acceleration_structure_size;
        a.asSize = sizes.acceleration_structure_size;
        a.buildScratch = sizes.build_scratch_size;
        a.refitScratch = sizes.refit_scratch_size;
        a.storedDescriptor = storedDesc;
        a.label = (label && *label) ? @(label) : @"";
        if (raw) {
            a.raw = YES;
            @synchronized (gRTLock) {
                if (ctx.nextGeneration == 0) ctx.nextGeneration = 1;
                a.ctx = ctx; a.kind = MT8RT_KIND_ACCEL; a.generation = ctx.nextGeneration++; a.destroyed = NO;
                MT8RTStats *st = &ctx->_stats;
                st->next_generation = ctx.nextGeneration;
                st->live_total++; st->live_accels++;
                if (a.accelKind == MT8_RT_ACCEL_KIND_BLAS) st->live_blas++;
                else if (a.accelKind == MT8_RT_ACCEL_KIND_TLAS) st->live_tlas++;
                st->live_accel_bytes += a.allocatedSize;
            }
        } else {
            rt_register(ctx, a, MT8RT_KIND_ACCEL);
        }
        if (!fromRecycle) rt_residency_add(ctx, (id<MTLAllocation>)as);
        *out = (__bridge_retained void *)a;
        return MT8_RT_OK;
    }
}

static int rt_create_accel(MT8RTContextObj *ctx, MTL4AccelerationStructureDescriptor *storedDesc,
                           uint32_t accelKind, const char *label, MT8RTAccel *out,
                           char *err, size_t err_cap) {
    MT8RTBuildSizes sizes = {0, 0, 0};
    int rc = rt_sizes_for_descriptor(ctx.device, storedDesc, &sizes, err, err_cap);
    if (rc != MT8_RT_OK) return rc;
    return rt_create_accel_prepared(ctx, storedDesc, sizes, accelKind, label, out, err, err_cap, NO);
}

static MT8RTBlasCacheEnt *rt_blas_cache_ent(MT8RTContextObj *ctx, const MT8RTBLASDesc *desc, uint64_t key, int *outRc, char *err, size_t err_cap) {
    MT8RTBlasCacheEnt *ent = nil;
    NSNumber *k = key ? @(key) : nil;
    if (k) { @synchronized (ctx) { ent = ctx.blasDescCache[k]; } }
    if (ent && ent.desc) { *outRc = MT8_RT_OK; return ent; }
    MTL4PrimitiveAccelerationStructureDescriptor *pd = rt_build_blas_descriptor(desc, err, err_cap);
    if (!pd) { *outRc = MT8_RT_ERR_INVALID; return nil; }
    MT8RTBuildSizes sizes = {0, 0, 0};
    int rc = rt_sizes_for_descriptor(ctx.device, pd, &sizes, err, err_cap);
    if (rc != MT8_RT_OK) { *outRc = rc; return nil; }
    ent = [MT8RTBlasCacheEnt new];
    ent.desc = pd; ent.asSize = sizes.acceleration_structure_size; ent.buildScratch = sizes.build_scratch_size; ent.refitScratch = sizes.refit_scratch_size;
    if (k) {
        @synchronized (ctx) {
            if (!ctx.blasDescCache) ctx.blasDescCache = [NSMutableDictionary new];
            if (ctx.blasDescCache.count >= 4096) [ctx.blasDescCache removeAllObjects];
            ctx.blasDescCache[k] = ent;
        }
    }
    *outRc = MT8_RT_OK;
    return ent;
}

int mt8_rt_blas_create_cached(MT8RTContext ctx_handle, const MT8RTBLASDesc *desc, uint64_t key, uint32_t flags,
                              MT8RTAccel *out, char *err, size_t err_cap) {
    rt_registry_init();
    if (!out) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_blas_create_cached: out is NULL");
    *out = NULL;
    if (flags != 0) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_blas_create_cached: flags must be 0");
    MT8RTContextObj *ctx = rt_ctx_from_handle(ctx_handle, err, err_cap, "mt8_rt_blas_create_cached");
    if (!ctx) return MT8_RT_ERR_STATE;
    @autoreleasepool {
        int rc = MT8_RT_OK;
        MT8RTBlasCacheEnt *ent = rt_blas_cache_ent(ctx, desc, key, &rc, err, err_cap);
        if (!ent) return rc;
        MT8RTBuildSizes sizes = { ent.asSize, ent.buildScratch, ent.refitScratch };
        const char *label = (desc && desc->label) ? desc->label : "blas";
        return rt_create_accel_prepared(ctx, ent.desc, sizes, MT8_RT_ACCEL_KIND_BLAS, label, out, err, err_cap, NO);
    }
}

int mt8_rt_blas_update(MT8RTAccel accel_handle, const MT8RTBLASDesc *desc, uint64_t key, char *err, size_t err_cap) {
    rt_registry_init();
    MT8RTAccelObj *a = (MT8RTAccelObj *)rt_lookup(accel_handle, MT8RT_KIND_ACCEL);
    if (!a) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "mt8_rt_blas_update: invalid MT8RTAccel handle");
    if (a.accelKind != MT8_RT_ACCEL_KIND_BLAS) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_blas_update: accel is not a BLAS");
    MT8RTContextObj *ctx = a.ctx;
    @autoreleasepool {
        int rc = MT8_RT_OK;
        MT8RTBlasCacheEnt *ent = rt_blas_cache_ent(ctx, desc, key, &rc, err, err_cap);
        if (!ent) return rc;
        MT8RTBuildSizes sizes = { ent.asSize, ent.buildScratch, ent.refitScratch };
        if (a.allocatedSize >= sizes.acceleration_structure_size && a.metal) {
            a.storedDescriptor = ent.desc;
            a.asSize = sizes.acceleration_structure_size;
            a.buildScratch = sizes.build_scratch_size;
            a.refitScratch = sizes.refit_scratch_size;
            return MT8_RT_OK;
        }
        id<MTLAccelerationStructure> as = rt_recycle_take(ctx, sizes.acceleration_structure_size);
        BOOL fromRecycle = (as != nil);
        if (!as) as = [ctx.device newAccelerationStructureWithSize:(NSUInteger)sizes.acceleration_structure_size];
        if (!as) return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "mt8_rt_blas_update: could not allocate acceleration structure");
        id<MTLAccelerationStructure> old = a.metal;
        if (old) rt_residency_remove(ctx, (id<MTLAllocation>)old);
        a.metal = as;
        a.allocatedSize = (uint64_t)as.size ? (uint64_t)as.size : sizes.acceleration_structure_size;
        a.asSize = sizes.acceleration_structure_size;
        a.buildScratch = sizes.build_scratch_size;
        a.refitScratch = sizes.refit_scratch_size;
        a.storedDescriptor = ent.desc;
        rt_residency_add(ctx, (id<MTLAllocation>)as);
        return MT8_RT_OK;
    }
}

int mt8_rt_build_fast(void *mtl4_compute_encoder, MT8RTAccel accel_handle, uint64_t scratch_address,
                      uint64_t scratch_length, char *err, size_t err_cap) {
    rt_registry_init();
    if (!mtl4_compute_encoder) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_build_fast: encoder is NULL");
    MT8RTAccelObj *a = (MT8RTAccelObj *)rt_lookup(accel_handle, MT8RT_KIND_ACCEL);
    if (!a) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "mt8_rt_build_fast: invalid MT8RTAccel handle");
    if (!a.storedDescriptor) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "mt8_rt_build_fast: accel has no stored descriptor");
    if (!scratch_address) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_build_fast: scratch_address is zero");
    @try {
        id<MTL4ComputeCommandEncoder> enc = (__bridge id<MTL4ComputeCommandEncoder>)mtl4_compute_encoder;
        [enc buildAccelerationStructure:a.metal descriptor:a.storedDescriptor
                          scratchBuffer:MTL4BufferRangeMake((MTLGPUAddress)scratch_address, scratch_length)];
    } @catch (NSException *ex) {
        return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "mt8_rt_build_fast raised: %s", rt_ns(ex.reason, "exception"));
    }
    @synchronized (gRTLock) { if (a.ctx) a.ctx->_stats.builds_encoded++; }
    return MT8_RT_OK;
}

void *mt8_rt_context_raw(MT8RTContext ctx_handle) {
    rt_registry_init();
    MT8RTContextObj *ctx = rt_ctx_from_handle(ctx_handle, NULL, 0, "mt8_rt_context_raw");
    return (__bridge void *)ctx;
}

int mt8_rt_blas_create_raw(void *ctx_raw, const MT8RTBLASDesc *desc, uint64_t key, MT8RTAccel *out, char *err, size_t err_cap) {
    rt_registry_init();
    if (!out) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_blas_create_raw: out is NULL");
    *out = NULL;
    if (!ctx_raw) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_blas_create_raw: ctx is NULL");
    MT8RTContextObj *ctx = (__bridge MT8RTContextObj *)ctx_raw;
    @autoreleasepool {
        int rc = MT8_RT_OK;
        MT8RTBlasCacheEnt *ent = rt_blas_cache_ent(ctx, desc, key, &rc, err, err_cap);
        if (!ent) return rc;
        MT8RTBuildSizes sizes = { ent.asSize, ent.buildScratch, ent.refitScratch };
        const char *label = (desc && desc->label) ? desc->label : "blas";
        return rt_create_accel_prepared(ctx, ent.desc, sizes, MT8_RT_ACCEL_KIND_BLAS, label, out, err, err_cap, YES);
    }
}

int mt8_rt_accel_retire_raw(MT8RTAccel accel_handle) {
    if (!accel_handle) return MT8_RT_ERR_INVALID;
    MT8RTAccelObj *a = (__bridge MT8RTAccelObj *)accel_handle;
    if (!a.raw || a.destroyed || a.kind != MT8RT_KIND_ACCEL) return MT8_RT_ERR_STATE;
    MT8RTContextObj *ctx = a.ctx;
    if (!ctx) return MT8_RT_ERR_STATE;
    /* Hold the native object until the next queue commit containing this frame's
     * work completes. Never reap on the previously-noted serial: prior frames may
     * still be in flight (MTL4 commit feedback is asynchronous). */
    a.destroyed = YES; a.generation = 0;
    @synchronized (gRTLock) {
        MT8RTStats *st = &ctx->_stats;
        if (st->live_total) st->live_total--;
        if (st->live_accels) st->live_accels--;
        if (a.accelKind == MT8_RT_ACCEL_KIND_BLAS) { if (st->live_blas) st->live_blas--; }
        else if (a.accelKind == MT8_RT_ACCEL_KIND_TLAS) { if (st->live_tlas) st->live_tlas--; }
        st->retired_pending++;
        uint64_t *rf = rt_retired_field(st, a);
        if (rf) *rf += a.allocatedSize;
    }
    MT8RTAccelRetireRecord *rec = [MT8RTAccelRetireRecord new];
    rec.obj = (__bridge_transfer MT8RTAccelObj *)accel_handle;
    rec.serial = 0; /* bound by mt8_rt_context_note_commit() after the next queue commit */
    @synchronized (gRTLock) { [ctx.retired addObject:rec]; }
    return MT8_RT_OK;
}

int mt8_rt_accel_create_compact_raw(MT8RTAccel src_handle, uint64_t compacted_size, MT8RTAccel *out,
                                    char *err, size_t err_cap) {
    if (!out) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_accel_create_compact_raw: out is NULL");
    *out = NULL;
    MT8RTAccelObj *src = (__bridge MT8RTAccelObj *)src_handle;
    if (!src || src.destroyed || !src.metal || !src.raw || src.kind != MT8RT_KIND_ACCEL)
        return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "mt8_rt_accel_create_compact_raw: invalid raw source accel");
    MT8RTContextObj *ctx = src.ctx;
    if (!ctx) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "mt8_rt_accel_create_compact_raw: source has no context");
    if (compacted_size == 0 || compacted_size > src.allocatedSize)
        return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_accel_create_compact_raw: invalid compacted size %llu (source %llu)",
                       (unsigned long long)compacted_size, (unsigned long long)src.allocatedSize);
    @autoreleasepool {
        id<MTLAccelerationStructure> as = nil;
        @try {
            as = [ctx.device newAccelerationStructureWithSize:(NSUInteger)compacted_size];
        } @catch (NSException *ex) {
            return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "newAccelerationStructureWithSize compact raised: %s", rt_ns(ex.reason, "exception"));
        }
        if (!as) return rt_fail(err, err_cap, MT8_RT_ERR_METAL,
                                "Metal could not allocate compacted acceleration structure (%llu bytes)",
                                (unsigned long long)compacted_size);
        MT8RTAccelObj *a = [MT8RTAccelObj new];
        a.metal = as;
        a.accelKind = src.accelKind;
        a.allocatedSize = (uint64_t)as.size ? (uint64_t)as.size : compacted_size;
        a.asSize = a.allocatedSize;
        a.buildScratch = src.buildScratch;
        a.refitScratch = src.refitScratch;
        a.storedDescriptor = nil;
        a.label = src.label ?: @"";
        a.raw = YES;
        @synchronized (gRTLock) {
            if (ctx.nextGeneration == 0) ctx.nextGeneration = 1;
            a.ctx = ctx; a.kind = MT8RT_KIND_ACCEL; a.generation = ctx.nextGeneration++; a.destroyed = NO;
            MT8RTStats *st = &ctx->_stats;
            st->next_generation = ctx.nextGeneration;
            st->live_total++; st->live_accels++;
            if (a.accelKind == MT8_RT_ACCEL_KIND_BLAS) st->live_blas++;
            else if (a.accelKind == MT8_RT_ACCEL_KIND_TLAS) st->live_tlas++;
            st->live_accel_bytes += a.allocatedSize;
        }
        rt_residency_add(ctx, (id<MTLAllocation>)as);
        *out = (__bridge_retained void *)a;
        return MT8_RT_OK;
    }
}

void mt8_rt_accel_destroy_raw(MT8RTAccel accel_handle) {
    if (!accel_handle) return;
    MT8RTAccelObj *a = (__bridge_transfer MT8RTAccelObj *)accel_handle;
    if (!a || !a.raw || a.destroyed) return;
    MT8RTContextObj *ctx = a.ctx;
    id<MTLAccelerationStructure> metal = a.metal;
    a.destroyed = YES; a.generation = 0; a.metal = nil;
    if (ctx) {
        if (metal) rt_residency_remove(ctx, (id<MTLAllocation>)metal);
        @synchronized (gRTLock) {
            MT8RTStats *st = &ctx->_stats;
            if (st->live_total) st->live_total--;
            if (st->live_accels) st->live_accels--;
            if (a.accelKind == MT8_RT_ACCEL_KIND_BLAS) { if (st->live_blas) st->live_blas--; }
            else if (a.accelKind == MT8_RT_ACCEL_KIND_TLAS) { if (st->live_tlas) st->live_tlas--; }
            if (st->live_accel_bytes >= a.allocatedSize) st->live_accel_bytes -= a.allocatedSize;
            else st->live_accel_bytes = 0;
        }
    }
}

int mt8_rt_build_raw(void *mtl4_compute_encoder, MT8RTAccel accel_handle, uint64_t scratch_address,
                     uint64_t scratch_length, char *err, size_t err_cap) {
    if (!mtl4_compute_encoder) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_build_raw: encoder is NULL");
    MT8RTAccelObj *a = (__bridge MT8RTAccelObj *)accel_handle;
    if (!a || a.destroyed || !a.metal || !a.storedDescriptor) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "mt8_rt_build_raw: invalid accel");
    if (!scratch_address) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_build_raw: scratch_address is zero");
    @try {
        id<MTL4ComputeCommandEncoder> enc = (__bridge id<MTL4ComputeCommandEncoder>)mtl4_compute_encoder;
        [enc buildAccelerationStructure:a.metal descriptor:a.storedDescriptor
                          scratchBuffer:MTL4BufferRangeMake((MTLGPUAddress)scratch_address, scratch_length)];
    } @catch (NSException *ex) {
        return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "mt8_rt_build_raw raised: %s", rt_ns(ex.reason, "exception"));
    }
    if (a.ctx) __atomic_fetch_add(&a.ctx->_stats.builds_encoded, 1, __ATOMIC_RELAXED);
    return MT8_RT_OK;
}

uint64_t mt8_rt_accel_size_raw(MT8RTAccel accel_handle) {
    MT8RTAccelObj *a = (__bridge MT8RTAccelObj *)accel_handle;
    if (!a || !a.metal) return a ? a.allocatedSize : 0;
    return (uint64_t)a.metal.size ? (uint64_t)a.metal.size : a.allocatedSize;
}

uint64_t mt8_rt_accel_gpu_resource_id_raw(MT8RTAccel accel_handle) {
    MT8RTAccelObj *a = (__bridge MT8RTAccelObj *)accel_handle;
    if (!a || !a.metal) return 0;
    MTLResourceID rid = a.metal.gpuResourceID;
    return rid._impl;
}

int mt8_rt_accel_sizes_used_raw(MT8RTAccel accel_handle, MT8RTBuildSizes *out) {
    if (!out) return MT8_RT_ERR_INVALID;
    MT8RTAccelObj *a = (__bridge MT8RTAccelObj *)accel_handle;
    if (!a) return MT8_RT_ERR_STATE;
    out->acceleration_structure_size = a.asSize;
    out->build_scratch_size = a.buildScratch;
    out->refit_scratch_size = a.refitScratch;
    return MT8_RT_OK;
}

int mt8_rt_cmd_write_compacted_size_raw(void *mtl4_compute_encoder, MT8RTAccel accel_handle, uint64_t dst_address, uint64_t dst_length, char *err, size_t err_cap) {
    if (!mtl4_compute_encoder) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_cmd_write_compacted_size_raw: encoder is NULL");
    MT8RTAccelObj *a = (__bridge MT8RTAccelObj *)accel_handle;
    if (!a || a.destroyed || !a.metal) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "mt8_rt_cmd_write_compacted_size_raw: invalid accel");
    if (!dst_address) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_cmd_write_compacted_size_raw: address is zero");
    if (dst_length < 8) dst_length = 8;
    @try {
        id<MTL4ComputeCommandEncoder> enc = (__bridge id<MTL4ComputeCommandEncoder>)mtl4_compute_encoder;
        [enc writeCompactedAccelerationStructureSize:a.metal
                                            toBuffer:MTL4BufferRangeMake((MTLGPUAddress)dst_address, (NSUInteger)dst_length)];
    } @catch (NSException *ex) {
        return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "writeCompactedAccelerationStructureSize raised: %s", rt_ns(ex.reason, "exception"));
    }
    if (a.ctx) { @synchronized (gRTLock) { a.ctx->_stats.compacted_size_queries_encoded++; } }
    return MT8_RT_OK;
}

int mt8_rt_cmd_copy_raw(void *mtl4_compute_encoder, MT8RTAccel src_handle, MT8RTAccel dst_handle, int compact, char *err, size_t err_cap) {
    if (!mtl4_compute_encoder) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_cmd_copy_raw: encoder is NULL");
    MT8RTAccelObj *src = (__bridge MT8RTAccelObj *)src_handle;
    MT8RTAccelObj *dst = (__bridge MT8RTAccelObj *)dst_handle;
    if (!src || !dst || !src.metal || !dst.metal) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "mt8_rt_cmd_copy_raw: invalid accel handle");
    if (src == dst) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_cmd_copy_raw: source and destination are the same object");
    if (!compact && dst.allocatedSize < src.allocatedSize)
        return rt_fail(err, err_cap, MT8_RT_ERR_LIMIT, "mt8_rt_cmd_copy_raw: destination smaller than source");
    @try {
        id<MTL4ComputeCommandEncoder> enc = (__bridge id<MTL4ComputeCommandEncoder>)mtl4_compute_encoder;
        if (compact) [enc copyAndCompactAccelerationStructure:src.metal toAccelerationStructure:dst.metal];
        else [enc copyAccelerationStructure:src.metal toAccelerationStructure:dst.metal];
    } @catch (NSException *ex) {
        return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "mt8_rt_cmd_copy_raw raised: %s", rt_ns(ex.reason, "exception"));
    }
    if (dst.ctx) {
        if (compact) __atomic_fetch_add(&dst.ctx->_stats.copy_compacts_encoded, 1, __ATOMIC_RELAXED);
        else __atomic_fetch_add(&dst.ctx->_stats.copies_encoded, 1, __ATOMIC_RELAXED);
    }
    return MT8_RT_OK;
}

int mt8_rt_blas_create(MT8RTContext ctx_handle, const MT8RTBLASDesc *desc, uint32_t flags,
                       MT8RTAccel *out, char *err, size_t err_cap) {
    rt_registry_init();
    if (!out) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_blas_create: out is NULL");
    *out = NULL;
    if (flags != 0) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_blas_create: flags must be 0 (reserved)");
    MT8RTContextObj *ctx = rt_ctx_from_handle(ctx_handle, err, err_cap, "mt8_rt_blas_create");
    if (!ctx) return MT8_RT_ERR_STATE;
    @autoreleasepool {
        MTL4PrimitiveAccelerationStructureDescriptor *pd = rt_build_blas_descriptor(desc, err, err_cap);
        if (!pd) return MT8_RT_ERR_INVALID;
        const char *label = (desc && desc->label) ? desc->label : "blas";
        return rt_create_accel(ctx, pd, MT8_RT_ACCEL_KIND_BLAS, label, out, err, err_cap);
    }
}

int mt8_rt_tlas_create(MT8RTContext ctx_handle, const MT8RTLASDesc *desc, uint32_t flags,
                       MT8RTAccel *out, char *err, size_t err_cap) {
    rt_registry_init();
    if (!out) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_tlas_create: out is NULL");
    *out = NULL;
    if (flags != 0) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_tlas_create: flags must be 0 (reserved)");
    MT8RTContextObj *ctx = rt_ctx_from_handle(ctx_handle, err, err_cap, "mt8_rt_tlas_create");
    if (!ctx) return MT8_RT_ERR_STATE;
    @autoreleasepool {
        MTL4AccelerationStructureDescriptor *ld = rt_build_las_descriptor(desc, err, err_cap);
        if (!ld) return MT8_RT_ERR_INVALID;
        const char *label = (desc && desc->label) ? desc->label : "tlas";
        return rt_create_accel(ctx, ld, MT8_RT_ACCEL_KIND_TLAS, label, out, err, err_cap);
    }
}

int mt8_rt_accel_create_empty(MT8RTContext ctx_handle, uint64_t size, uint32_t kind_hint,
                              const char *label, MT8RTAccel *out, char *err, size_t err_cap) {
    rt_registry_init();
    if (!out) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_accel_create_empty: out is NULL");
    *out = NULL;
    if (size == 0 || size > (uint64_t)NSUIntegerMax)
        return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "invalid acceleration structure size %llu", (unsigned long long)size);
    if (kind_hint > MT8_RT_ACCEL_KIND_TLAS)
        return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "kind_hint %u out of range", kind_hint);
    MT8RTContextObj *ctx = rt_ctx_from_handle(ctx_handle, err, err_cap, "mt8_rt_accel_create_empty");
    if (!ctx) return MT8_RT_ERR_STATE;
    @autoreleasepool {
        BOOL fromRecycle = NO;
        id<MTLAccelerationStructure> as = rt_recycle_take(ctx, size);
        if (as) fromRecycle = YES;
        if (!as) {
            @try {
                as = [ctx.device newAccelerationStructureWithSize:(NSUInteger)size];
            } @catch (NSException *ex) {
                return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "newAccelerationStructureWithSize raised: %s", rt_ns(ex.reason, "exception"));
            }
        }
        if (!as) return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "Metal could not allocate empty acceleration structure (%llu bytes)",
                                (unsigned long long)size);
        if (label && *label) as.label = @(label);
        MT8RTAccelObj *a = [MT8RTAccelObj new];
        a.metal = as;
        a.accelKind = kind_hint;
        a.allocatedSize = (uint64_t)as.size ? (uint64_t)as.size : size;
        a.asSize = a.allocatedSize;
        a.storedDescriptor = nil;
        a.label = (label && *label) ? @(label) : @"";
        rt_register(ctx, a, MT8RT_KIND_ACCEL);
        if (!fromRecycle) rt_residency_add(ctx, (id<MTLAllocation>)as);
        *out = (__bridge_retained void *)a;
        return MT8_RT_OK;
    }
}

void mt8_rt_accel_destroy(MT8RTAccel accel) {
    rt_destroy_handle(accel, MT8RT_KIND_ACCEL);
}

int mt8_rt_accel_retire(MT8RTAccel accel_handle, uint64_t *out_retire_serial) {
    rt_registry_init();
    if (out_retire_serial) *out_retire_serial = 0;
    MT8RTAccelObj *a = (MT8RTAccelObj *)rt_lookup(accel_handle, MT8RT_KIND_ACCEL);
    if (!a) return MT8_RT_ERR_STATE;
    MT8RTContextObj *ctx = a.ctx;
    rt_unregister(a, NO, YES);
    void *raw = accel_handle;
    MT8RTAccelObj *tmp = (__bridge_transfer MT8RTAccelObj *)raw;
    MT8RTAccelRetireRecord *rec = [MT8RTAccelRetireRecord new];
    rec.obj = tmp;
    rec.serial = 0; /* bound to the next committed batch; see note_commit */
    @synchronized (gRTLock) { [ctx.retired addObject:rec]; }
    if (out_retire_serial) *out_retire_serial = 0;
    return MT8_RT_OK;
}

int mt8_rt_accel_kind(MT8RTAccel accel_handle) {
    rt_registry_init();
    MT8RTAccelObj *a = (MT8RTAccelObj *)rt_lookup(accel_handle, MT8RT_KIND_ACCEL);
    return a ? (int)a.accelKind : 0;
}

uint64_t mt8_rt_accel_size(MT8RTAccel accel_handle) {
    rt_registry_init();
    MT8RTAccelObj *a = (MT8RTAccelObj *)rt_lookup(accel_handle, MT8RT_KIND_ACCEL);
    if (!a) return 0;
    return a.metal ? (uint64_t)a.metal.size : a.allocatedSize;
}

uint64_t mt8_rt_accel_gpu_resource_id(MT8RTAccel accel_handle) {
    rt_registry_init();
    MT8RTAccelObj *a = (MT8RTAccelObj *)rt_lookup(accel_handle, MT8RT_KIND_ACCEL);
    if (!a || !a.metal) return 0;
    MTLResourceID rid = a.metal.gpuResourceID;
    return rid._impl;
}

int mt8_rt_accel_sizes_used(MT8RTAccel accel_handle, MT8RTBuildSizes *out) {
    rt_registry_init();
    if (!out) return MT8_RT_ERR_INVALID;
    MT8RTAccelObj *a = (MT8RTAccelObj *)rt_lookup(accel_handle, MT8RT_KIND_ACCEL);
    if (!a) return MT8_RT_ERR_STATE;
    out->acceleration_structure_size = a.asSize;
    out->build_scratch_size = a.buildScratch;
    out->refit_scratch_size = a.refitScratch;
    return MT8_RT_OK;
}

int mt8_rt_accel_belongs_to(MT8RTAccel accel_handle, MT8RTContext ctx_handle) {
    rt_registry_init();
    MT8RTAccelObj *a = (MT8RTAccelObj *)rt_lookup(accel_handle, MT8RT_KIND_ACCEL);
    MT8RTContextObj *c = (MT8RTContextObj *)rt_lookup(ctx_handle, MT8RT_KIND_CTX);
    return (a && c && a.ctx == c) ? 1 : 0;
}

int mt8_rt_pipeline_belongs_to(MT8RTPipeline pipe_handle, MT8RTContext ctx_handle) {
    rt_registry_init();
    MT8RTPipelineObj *p = (MT8RTPipelineObj *)rt_lookup(pipe_handle, MT8RT_KIND_PIPELINE);
    MT8RTContextObj *c = (MT8RTContextObj *)rt_lookup(ctx_handle, MT8RT_KIND_CTX);
    return (p && c && p.ctx == c) ? 1 : 0;
}

int mt8_rt_argtable_belongs_to(MT8RTArgTable table_handle, MT8RTContext ctx_handle) {
    rt_registry_init();
    MT8RTArgTableObj *t = (MT8RTArgTableObj *)rt_lookup(table_handle, MT8RT_KIND_ARGTABLE);
    MT8RTContextObj *c = (MT8RTContextObj *)rt_lookup(ctx_handle, MT8RT_KIND_CTX);
    return (t && c && t.ctx == c) ? 1 : 0;
}

int mt8_rt_argtable_buffer_capacity(MT8RTArgTable table_handle) {
    rt_registry_init();
    MT8RTArgTableObj *t = (MT8RTArgTableObj *)rt_lookup(table_handle, MT8RT_KIND_ARGTABLE);
    return t ? (int)t.maxBuffers : 0;
}

int mt8_rt_intersection_table_belongs_to(MT8RTIntersectionTable table_handle, MT8RTContext ctx_handle) {
    rt_registry_init();
    MT8RTIntersectionTableObj *t = (MT8RTIntersectionTableObj *)rt_lookup(table_handle, MT8RT_KIND_IFT);
    MT8RTContextObj *c = (MT8RTContextObj *)rt_lookup(ctx_handle, MT8RT_KIND_CTX);
    return (t && c && t.ctx == c) ? 1 : 0;
}

int mt8_rt_visible_table_belongs_to(MT8RTVisibleTable table_handle, MT8RTContext ctx_handle) {
    rt_registry_init();
    MT8RTVisibleTableObj *t = (MT8RTVisibleTableObj *)rt_lookup(table_handle, MT8RT_KIND_VFT);
    MT8RTContextObj *c = (MT8RTContextObj *)rt_lookup(ctx_handle, MT8RT_KIND_CTX);
    return (t && c && t.ctx == c) ? 1 : 0;
}

int mt8_rt_pipeline_kernel_name(MT8RTPipeline pipe_handle, char *buf, size_t cap) {
    rt_registry_init();
    if (!buf || !cap) return MT8_RT_ERR_INVALID;
    buf[0] = 0;
    MT8RTPipelineObj *p = (MT8RTPipelineObj *)rt_lookup(pipe_handle, MT8RT_KIND_PIPELINE);
    if (!p) return MT8_RT_ERR_STATE;
    snprintf(buf, cap, "%s", rt_ns(p.kernelName, ""));
    return MT8_RT_OK;
}

uint64_t mt8_rt_buffer_gpu_address(void *mtl_buffer) {
    if (!mtl_buffer) return 0;
    @autoreleasepool {
        id obj = (__bridge id)mtl_buffer;
        if (![obj conformsToProtocol:@protocol(MTLBuffer)]) return 0;
        id<MTLBuffer> b = (id<MTLBuffer>)obj;
        return (uint64_t)b.gpuAddress;
    }
}

uint32_t mt8_rt_instance_indirect_stride(void) {
    return (uint32_t)sizeof(MT8RTInstanceIndirect);
}

void mt8_rt_instance_indirect_init(MT8RTInstanceIndirect *out, const MT8RTInstanceIndirectDesc *desc) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (desc && desc->transform_column_major_4x3) {
        memcpy(out->transform_column_major_4x3, desc->transform_column_major_4x3, 12 * sizeof(float));
    } else {
        /* Column-major 4x3: col0 = floats 0..2, col1 = 3..5, col2 = 6..8, col3 (translation) = 9..11. */
        out->transform_column_major_4x3[0] = 1.0f;
        out->transform_column_major_4x3[4] = 1.0f;
        out->transform_column_major_4x3[8] = 1.0f;
    }
    if (!desc) return;
    out->options = desc->options;
    out->mask = desc->mask ? desc->mask : 0xFFu;
    out->intersection_function_table_offset = desc->intersection_function_table_offset;
    out->user_id = desc->user_id;
    out->acceleration_structure_id = desc->acceleration_structure_id;
}

/* ------------------------------------------------------------------------- */
/* Command recording                                                          */
/* ------------------------------------------------------------------------- */
int mt8_rt_command_begin(MT8RTContext ctx_handle, void *mtl4_command_buffer, const char *label,
                         MT8RTCommand *out, char *err, size_t err_cap) {
    rt_registry_init();
    if (!out) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_command_begin: out is NULL");
    *out = NULL;
    if (!mtl4_command_buffer) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mtl4_command_buffer is NULL");
    MT8RTContextObj *ctx = rt_ctx_from_handle(ctx_handle, err, err_cap, "mt8_rt_command_begin");
    if (!ctx) return MT8_RT_ERR_STATE;
    @autoreleasepool {
        id<MTL4CommandBuffer> cb = (__bridge id<MTL4CommandBuffer>)mtl4_command_buffer;
        id<MTL4ComputeCommandEncoder> enc = nil;
        @try {
            if (ctx.residency) [cb useResidencySet:ctx.residency];
            enc = [cb computeCommandEncoder];
        } @catch (NSException *ex) {
            return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "computeCommandEncoder raised: %s", rt_ns(ex.reason, "exception"));
        }
        if (!enc) return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "MTL4ComputeCommandEncoder unavailable (is the command buffer begun?)");
        enc.label = (label && *label) ? @(label) : @"MT8 RT";
        MT8RTCommandObj *c = [MT8RTCommandObj new];
        c.encoder = enc;
        c.commandBuffer = cb;
        c.ownsEncoder = YES;
        c.ended = NO;
        c.keep = [NSMutableArray new];
        rt_register(ctx, c, MT8RT_KIND_COMMAND);
        *out = (__bridge_retained void *)c;
        return MT8_RT_OK;
    }
}

int mt8_rt_command_attach_encoder(MT8RTContext ctx_handle, void *mtl4_compute_encoder, const char *label,
                                  MT8RTCommand *out, char *err, size_t err_cap) {
    rt_registry_init();
    if (!out) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_command_attach_encoder: out is NULL");
    *out = NULL;
    if (!mtl4_compute_encoder) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mtl4_compute_encoder is NULL");
    MT8RTContextObj *ctx = rt_ctx_from_handle(ctx_handle, err, err_cap, "mt8_rt_command_attach_encoder");
    if (!ctx) return MT8_RT_ERR_STATE;
    @autoreleasepool {
        id<MTL4ComputeCommandEncoder> enc = (__bridge id<MTL4ComputeCommandEncoder>)mtl4_compute_encoder;
        if (label && *label) enc.label = @(label);
        MT8RTCommandObj *c = [MT8RTCommandObj new];
        c.encoder = enc;
        c.commandBuffer = nil;
        c.ownsEncoder = NO;
        c.ended = NO;
        c.keep = [NSMutableArray new];
        rt_register(ctx, c, MT8RT_KIND_COMMAND);
        *out = (__bridge_retained void *)c;
        return MT8_RT_OK;
    }
}

int mt8_rt_command_end(MT8RTCommand cmd_handle, char *err, size_t err_cap) {
    rt_registry_init();
    MT8RTCommandObj *c = (MT8RTCommandObj *)rt_lookup(cmd_handle, MT8RT_KIND_COMMAND);
    if (!c) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "mt8_rt_command_end: invalid or already-ended MT8RTCommand handle");
    if (c.ended) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "RT command already ended");
    c.ended = YES;
    if (c.ownsEncoder) {
        @try { [c.encoder endEncoding]; } @catch (NSException *ex) {
            (void)ex;
        }
    }
    @synchronized (c) { [c.keep removeAllObjects]; }
    rt_unregister(c, NO, NO);
    void *raw = cmd_handle;
    MT8RTCommandObj *tmp = (__bridge_transfer MT8RTCommandObj *)raw;
    (void)tmp;
    return MT8_RT_OK;
}

static MT8RTCommandObj *rt_cmd_open(MT8RTCommand cmd_handle, char *err, size_t err_cap, const char *who) {
    rt_registry_init();
    MT8RTCommandObj *c = (MT8RTCommandObj *)rt_lookup(cmd_handle, MT8RT_KIND_COMMAND);
    if (!c) {
        rt_fail(err, err_cap, MT8_RT_ERR_STATE, "%s: invalid or ended MT8RTCommand handle", who);
        return nil;
    }
    if (c.ended || !c.encoder) {
        rt_fail(err, err_cap, MT8_RT_ERR_STATE, "%s: RT command encoder already ended", who);
        return nil;
    }
    return c;
}

static MTLStages rt_stages(uint32_t mask) {
    MTLStages s = 0;
    if (mask & MT8_RT_STAGE_DISPATCH) s |= MTLStageDispatch;
    if (mask & MT8_RT_STAGE_BLIT) s |= MTLStageBlit;
    if (mask & MT8_RT_STAGE_ACCELERATION) s |= MTLStageAccelerationStructure;
    return s;
}

int mt8_rt_cmd_build(MT8RTCommand cmd_handle, MT8RTAccel accel_handle, uint64_t scratch_address,
                     uint64_t scratch_length, char *err, size_t err_cap) {
    MT8RTCommandObj *c = rt_cmd_open(cmd_handle, err, err_cap, "mt8_rt_cmd_build");
    if (!c) return MT8_RT_ERR_STATE;
    MT8RTAccelObj *a = (MT8RTAccelObj *)rt_lookup(accel_handle, MT8RT_KIND_ACCEL);
    if (!a) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "mt8_rt_cmd_build: invalid MT8RTAccel handle");
    if (!rt_same_ctx(c, a)) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "mt8_rt_cmd_build: accel belongs to a different RT context");
    if (!a.storedDescriptor) return rt_fail(err, err_cap, MT8_RT_ERR_STATE,
                                             "mt8_rt_cmd_build: accel handle has no stored descriptor (created empty)");
    if (scratch_address == 0) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_cmd_build: scratch_address is zero");
    @try {
        [c.encoder buildAccelerationStructure:a.metal descriptor:a.storedDescriptor
                                scratchBuffer:MTL4BufferRangeMake((MTLGPUAddress)scratch_address, scratch_length)];
    } @catch (NSException *ex) {
        return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "buildAccelerationStructure raised: %s", rt_ns(ex.reason, "exception"));
    }
    [c keepObject:a];
    @synchronized (gRTLock) { c.ctx->_stats.builds_encoded++; }
    return MT8_RT_OK;
}

int mt8_rt_cmd_refit(MT8RTCommand cmd_handle, MT8RTAccel src_handle, MT8RTAccel dst_handle,
                     uint64_t scratch_address, uint64_t scratch_length, uint32_t refit_options,
                     char *err, size_t err_cap) {
    MT8RTCommandObj *c = rt_cmd_open(cmd_handle, err, err_cap, "mt8_rt_cmd_refit");
    if (!c) return MT8_RT_ERR_STATE;
    MT8RTAccelObj *src = (MT8RTAccelObj *)rt_lookup(src_handle, MT8RT_KIND_ACCEL);
    if (!src) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "mt8_rt_cmd_refit: invalid source accel handle");
    if (!rt_same_ctx(c, src)) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "mt8_rt_cmd_refit: accel belongs to a different RT context");
    MT8RTAccelObj *dst = nil;
    if (dst_handle) {
        dst = (MT8RTAccelObj *)rt_lookup(dst_handle, MT8RT_KIND_ACCEL);
        if (!dst) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "mt8_rt_cmd_refit: invalid destination accel handle");
        if (!rt_same_ctx(c, dst)) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "mt8_rt_cmd_refit: destination belongs to a different RT context");
    }
    if (!src.storedDescriptor) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "mt8_rt_cmd_refit: source accel has no stored descriptor");
    if (src.accelKind != MT8_RT_ACCEL_KIND_TLAS &&
        !(src.storedDescriptor.usage & MTLAccelerationStructureUsageRefit)) {
        return rt_fail(err, err_cap, MT8_RT_ERR_STATE,
                       "mt8_rt_cmd_refit: accel was not created with MT8_RT_ACCEL_USAGE_REFIT usage");
    }
    MTLAccelerationStructureRefitOptions opts = 0;
    if (refit_options & MT8_RT_REFIT_OPTION_VERTEX_DATA) opts |= MTLAccelerationStructureRefitOptionVertexData;
    if (refit_options & MT8_RT_REFIT_OPTION_PER_PRIMITIVE_DATA) opts |= MTLAccelerationStructureRefitOptionPerPrimitiveData;
    MTL4BufferRange scratch = (scratch_address == 0)
                                  ? MTL4BufferRangeMake(0, 0)
                                  : MTL4BufferRangeMake((MTLGPUAddress)scratch_address, scratch_length);
    @try {
        [c.encoder refitAccelerationStructure:src.metal descriptor:src.storedDescriptor
                                  destination:(dst ? dst.metal : nil)
                                scratchBuffer:scratch options:opts];
    } @catch (NSException *ex) {
        return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "refitAccelerationStructure raised: %s", rt_ns(ex.reason, "exception"));
    }
    [c keepObject:src];
    if (dst) [c keepObject:dst];
    @synchronized (gRTLock) { c.ctx->_stats.refits_encoded++; }
    return MT8_RT_OK;
}

int mt8_rt_cmd_refit_with_desc(MT8RTCommand cmd_handle, MT8RTAccel src_handle, const MT8RTBLASDesc *updated_desc,
                               MT8RTAccel dst_handle, uint64_t scratch_address, uint64_t scratch_length,
                               uint32_t refit_options, char *err, size_t err_cap) {
    MT8RTCommandObj *c = rt_cmd_open(cmd_handle, err, err_cap, "mt8_rt_cmd_refit_with_desc");
    if (!c) return MT8_RT_ERR_STATE;
    MT8RTAccelObj *src = (MT8RTAccelObj *)rt_lookup(src_handle, MT8RT_KIND_ACCEL);
    if (!src) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "mt8_rt_cmd_refit_with_desc: invalid source accel handle");
    if (!rt_same_ctx(c, src)) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "mt8_rt_cmd_refit_with_desc: accel belongs to a different RT context");
    if (src.accelKind != MT8_RT_ACCEL_KIND_BLAS) return rt_fail(err, err_cap, MT8_RT_ERR_STATE,
                                                                 "mt8_rt_cmd_refit_with_desc: updated_desc is a BLAS descriptor; source must be a BLAS");
    MT8RTAccelObj *dst = nil;
    if (dst_handle) {
        dst = (MT8RTAccelObj *)rt_lookup(dst_handle, MT8RT_KIND_ACCEL);
        if (!dst) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "mt8_rt_cmd_refit_with_desc: invalid destination accel handle");
        if (!rt_same_ctx(c, dst)) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "mt8_rt_cmd_refit_with_desc: destination belongs to a different RT context");
    }
    if (!updated_desc) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "updated_desc is NULL");
    @autoreleasepool {
        MTL4PrimitiveAccelerationStructureDescriptor *pd = rt_build_blas_descriptor(updated_desc, err, err_cap);
        if (!pd) return MT8_RT_ERR_INVALID;
        MTLAccelerationStructureRefitOptions opts = 0;
        if (refit_options & MT8_RT_REFIT_OPTION_VERTEX_DATA) opts |= MTLAccelerationStructureRefitOptionVertexData;
        if (refit_options & MT8_RT_REFIT_OPTION_PER_PRIMITIVE_DATA) opts |= MTLAccelerationStructureRefitOptionPerPrimitiveData;
        MTL4BufferRange scratch = (scratch_address == 0)
                                      ? MTL4BufferRangeMake(0, 0)
                                      : MTL4BufferRangeMake((MTLGPUAddress)scratch_address, scratch_length);
        @try {
            [c.encoder refitAccelerationStructure:src.metal descriptor:pd
                                      destination:(dst ? dst.metal : nil)
                                    scratchBuffer:scratch options:opts];
        } @catch (NSException *ex) {
            return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "refitAccelerationStructure(desc) raised: %s", rt_ns(ex.reason, "exception"));
        }
        [c keepObject:src];
        if (dst) [c keepObject:dst];
        @synchronized (gRTLock) { c.ctx->_stats.refits_encoded++; }
        return MT8_RT_OK;
    }
}

int mt8_rt_cmd_copy(MT8RTCommand cmd_handle, MT8RTAccel src_handle, MT8RTAccel dst_handle, char *err, size_t err_cap) {
    MT8RTCommandObj *c = rt_cmd_open(cmd_handle, err, err_cap, "mt8_rt_cmd_copy");
    if (!c) return MT8_RT_ERR_STATE;
    MT8RTAccelObj *src = (MT8RTAccelObj *)rt_lookup(src_handle, MT8RT_KIND_ACCEL);
    MT8RTAccelObj *dst = (MT8RTAccelObj *)rt_lookup(dst_handle, MT8RT_KIND_ACCEL);
    if (!src || !dst) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "mt8_rt_cmd_copy: invalid source or destination accel handle");
    if (!rt_same_ctx(c, src) || !rt_same_ctx(c, dst)) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "mt8_rt_cmd_copy: accel belongs to a different RT context");
    if (src == dst) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_cmd_copy: source and destination are the same object");
    if (src.accelKind && dst.accelKind && src.accelKind != dst.accelKind)
        return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "mt8_rt_cmd_copy: source kind %u does not match destination kind %u", src.accelKind, dst.accelKind);
    if (dst.allocatedSize < src.allocatedSize)
        return rt_fail(err, err_cap, MT8_RT_ERR_LIMIT, "mt8_rt_cmd_copy: destination (%llu bytes) is smaller than source (%llu bytes)",
                       (unsigned long long)dst.allocatedSize, (unsigned long long)src.allocatedSize);
    @try {
        [c.encoder copyAccelerationStructure:src.metal toAccelerationStructure:dst.metal];
    } @catch (NSException *ex) {
        return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "copyAccelerationStructure raised: %s", rt_ns(ex.reason, "exception"));
    }
    [c keepObject:src];
    [c keepObject:dst];
    @synchronized (gRTLock) { c.ctx->_stats.copies_encoded++; }
    return MT8_RT_OK;
}

int mt8_rt_cmd_write_compacted_size(MT8RTCommand cmd_handle, MT8RTAccel accel_handle,
                                    uint64_t dst_buffer_address, uint64_t dst_buffer_length,
                                    char *err, size_t err_cap) {
    MT8RTCommandObj *c = rt_cmd_open(cmd_handle, err, err_cap, "mt8_rt_cmd_write_compacted_size");
    if (!c) return MT8_RT_ERR_STATE;
    MT8RTAccelObj *a = (MT8RTAccelObj *)rt_lookup(accel_handle, MT8RT_KIND_ACCEL);
    if (!a) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "mt8_rt_cmd_write_compacted_size: invalid accel handle");
    if (!rt_same_ctx(c, a)) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "mt8_rt_cmd_write_compacted_size: accel belongs to a different RT context");
    if (dst_buffer_address == 0) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "dst_buffer_address is zero");
    if (dst_buffer_length != 0 && dst_buffer_length != (uint64_t)-1 && dst_buffer_length < 8)
        return rt_fail(err, err_cap, MT8_RT_ERR_LIMIT, "compacted size destination requires at least 8 bytes (uint64)");
    @try {
        [c.encoder writeCompactedAccelerationStructureSize:a.metal
                                                 toBuffer:rt_range(dst_buffer_address, dst_buffer_length)];
    } @catch (NSException *ex) {
        return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "writeCompactedAccelerationStructureSize raised: %s", rt_ns(ex.reason, "exception"));
    }
    [c keepObject:a];
    @synchronized (gRTLock) { c.ctx->_stats.compacted_size_queries_encoded++; }
    return MT8_RT_OK;
}

int mt8_rt_cmd_copy_compact(MT8RTCommand cmd_handle, MT8RTAccel src_handle, MT8RTAccel dst_handle, char *err, size_t err_cap) {
    MT8RTCommandObj *c = rt_cmd_open(cmd_handle, err, err_cap, "mt8_rt_cmd_copy_compact");
    if (!c) return MT8_RT_ERR_STATE;
    MT8RTAccelObj *src = (MT8RTAccelObj *)rt_lookup(src_handle, MT8RT_KIND_ACCEL);
    MT8RTAccelObj *dst = (MT8RTAccelObj *)rt_lookup(dst_handle, MT8RT_KIND_ACCEL);
    if (!src || !dst) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "mt8_rt_cmd_copy_compact: invalid source or destination accel handle");
    if (!rt_same_ctx(c, src) || !rt_same_ctx(c, dst)) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "mt8_rt_cmd_copy_compact: accel belongs to a different RT context");
    if (src == dst) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_cmd_copy_compact: source and destination are the same object");
    if (src.accelKind && dst.accelKind && src.accelKind != dst.accelKind)
        return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "mt8_rt_cmd_copy_compact: source kind %u does not match destination kind %u", src.accelKind, dst.accelKind);
    @try {
        [c.encoder copyAndCompactAccelerationStructure:src.metal toAccelerationStructure:dst.metal];
    } @catch (NSException *ex) {
        return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "copyAndCompactAccelerationStructure raised: %s", rt_ns(ex.reason, "exception"));
    }
    [c keepObject:src];
    [c keepObject:dst];
    @synchronized (gRTLock) { c.ctx->_stats.copy_compacts_encoded++; }
    return MT8_RT_OK;
}

int mt8_rt_cmd_barrier(MT8RTCommand cmd_handle, uint32_t after_stage_mask, uint32_t before_stage_mask,
                       uint32_t visibility_options) {
    MT8RTCommandObj *c = rt_cmd_open(cmd_handle, NULL, 0, "mt8_rt_cmd_barrier");
    if (!c) return MT8_RT_ERR_STATE;
    MTLStages after = rt_stages(after_stage_mask);
    MTLStages before = rt_stages(before_stage_mask);
    if (!after || !before) return MT8_RT_ERR_INVALID;
    MTL4VisibilityOptions vis = MTL4VisibilityOptionNone;
    if (visibility_options & MT8_RT_VISIBILITY_DEVICE) vis |= MTL4VisibilityOptionDevice;
    if (visibility_options & MT8_RT_VISIBILITY_RESOURCE_ALIAS) vis |= MTL4VisibilityOptionResourceAlias;
    [c.encoder barrierAfterEncoderStages:after beforeEncoderStages:before visibilityOptions:vis];
    return MT8_RT_OK;
}

int mt8_rt_cmd_write_timestamp(MT8RTCommand cmd_handle, MT8RTTimestampPool pool_handle, uint32_t index, uint32_t precise) {
    MT8RTCommandObj *c = rt_cmd_open(cmd_handle, NULL, 0, "mt8_rt_cmd_write_timestamp");
    if (!c) return MT8_RT_ERR_STATE;
    MT8RTTimestampPoolObj *p = (MT8RTTimestampPoolObj *)rt_lookup(pool_handle, MT8RT_KIND_TIMESTAMP);
    if (!p) return MT8_RT_ERR_STATE;
    if (!rt_same_ctx(c, p)) return MT8_RT_ERR_STATE;
    if (index >= p.count) return MT8_RT_ERR_LIMIT;
    [c.encoder writeTimestampWithGranularity:(precise ? MTL4TimestampGranularityPrecise : MTL4TimestampGranularityRelaxed)
                                     intoHeap:p.heap atIndex:index];
    [c keepObject:p];
    @synchronized (gRTLock) { c.ctx->_stats.timestamps_written++; }
    return MT8_RT_OK;
}

int mt8_rt_cmd_trace(MT8RTCommand cmd_handle, MT8RTPipeline pipe_handle, const MT8RTTraceDesc *desc,
                     char *err, size_t err_cap) {
    MT8RTCommandObj *c = rt_cmd_open(cmd_handle, err, err_cap, "mt8_rt_cmd_trace");
    if (!c) return MT8_RT_ERR_STATE;
    if (!desc) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_cmd_trace: trace descriptor is NULL");
    if (desc->struct_size && desc->struct_size != sizeof(MT8RTTraceDesc))
        return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "trace descriptor struct_size mismatch");
    MT8RTPipelineObj *p = (MT8RTPipelineObj *)rt_lookup(pipe_handle, MT8RT_KIND_PIPELINE);
    if (!p) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "mt8_rt_cmd_trace: invalid MT8RTPipeline handle");
    MT8RTArgTableObj *t = (MT8RTArgTableObj *)rt_lookup(desc->args, MT8RT_KIND_ARGTABLE);
    if (!t) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "mt8_rt_cmd_trace: invalid MT8RTArgTable handle");
    if (!rt_same_ctx(c, p) || !rt_same_ctx(c, t))
        return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "mt8_rt_cmd_trace: pipeline/argtable belongs to a different RT context");
    uint32_t flags = desc->flags;
    if ((flags & MT8_RT_TRACE_FLAG_INDIRECT_THREADS) && (flags & MT8_RT_TRACE_FLAG_INDIRECT_THREADGROUPS))
        return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_cmd_trace: INDIRECT_THREADS and INDIRECT_THREADGROUPS are mutually exclusive");
    uint32_t gx = desc->threads_per_grid[0], gy = desc->threads_per_grid[1], gz = desc->threads_per_grid[2];
    uint32_t tx = desc->threads_per_threadgroup[0], ty = desc->threads_per_threadgroup[1], tz = desc->threads_per_threadgroup[2];
    BOOL indirect = NO;
    @try {
        [c.encoder setComputePipelineState:p.state];
        [c.encoder setArgumentTable:t.table];
        if (flags & MT8_RT_TRACE_FLAG_INDIRECT_THREADS) {
            uint64_t addr = desc->indirect_dispatch_address;
            if (!addr) { return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "indirect_dispatch_address is zero"); }
            if (addr & 3u) { return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "indirect_dispatch_address must be 4-byte aligned"); }
            [c.encoder dispatchThreadsWithIndirectBuffer:(MTLGPUAddress)addr];
            indirect = YES;
        } else if (flags & MT8_RT_TRACE_FLAG_INDIRECT_THREADGROUPS) {
            uint64_t addr = desc->indirect_dispatch_address;
            if (!addr) { return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "indirect_dispatch_address is zero"); }
            if (addr & 3u) { return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "indirect_dispatch_address must be 4-byte aligned"); }
            if (!tx || !ty || !tz) { return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "indirect threadgroups trace requires non-zero threads_per_threadgroup"); }
            [c.encoder dispatchThreadgroupsWithIndirectBuffer:(MTLGPUAddress)addr
                                      threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
            indirect = YES;
        } else if (flags & MT8_RT_TRACE_FLAG_THREADGROUPS) {
            if (!gx || !gy || !gz || !tx || !ty || !tz) { return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "threadgroups trace requires non-zero grid and threadgroup size"); }
            [c.encoder dispatchThreadgroups:MTLSizeMake(gx, gy, gz) threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
        } else {
            if (!gx || !gy || !gz || !tx || !ty || !tz) { return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "trace requires non-zero threads_per_grid and threads_per_threadgroup"); }
            [c.encoder dispatchThreads:MTLSizeMake(gx, gy, gz) threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
        }
    } @catch (NSException *ex) {
        return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "trace dispatch raised: %s", rt_ns(ex.reason, "exception"));
    }
    [c keepObject:p];
    [c keepObject:t];
    @synchronized (gRTLock) {
        MT8RTStats *st = &c.ctx->_stats;
        st->traces_encoded++;
        if (indirect) st->indirect_traces_encoded++;
        else st->direct_traces_encoded++;
    }
    return MT8_RT_OK;
}

int mt8_rt_cmd_trace_rays(MT8RTCommand cmd_handle, MT8RTPipeline pipe_handle, MT8RTArgTable args,
                          uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                          uint32_t tg_x, uint32_t tg_y, uint32_t tg_z,
                          char *err, size_t err_cap) {
    MT8RTTraceDesc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = (uint32_t)sizeof(d);
    d.flags = MT8_RT_TRACE_FLAG_NONE;
    d.args = args;
    d.threads_per_grid[0] = grid_x;
    d.threads_per_grid[1] = grid_y;
    d.threads_per_grid[2] = grid_z;
    d.threads_per_threadgroup[0] = tg_x;
    d.threads_per_threadgroup[1] = tg_y;
    d.threads_per_threadgroup[2] = tg_z;
    return mt8_rt_cmd_trace(cmd_handle, pipe_handle, &d, err, err_cap);
}

/* ------------------------------------------------------------------------- */
/* Pipelines and linked shader-group handles                                  */
/* ------------------------------------------------------------------------- */
static void rt_add_meta(NSMutableArray<MT8RTLinkedFunction *> *meta, NSString *name, uint32_t kind) {
    MT8RTLinkedFunction *lf = [MT8RTLinkedFunction new];
    lf.name = name;
    lf.kind = kind;
    [meta addObject:lf];
}

static MTL4LibraryFunctionDescriptor *rt_fd(id<MTLLibrary> lib, NSString *name) {
    MTL4LibraryFunctionDescriptor *fd = [MTL4LibraryFunctionDescriptor new];
    fd.name = name;
    fd.library = lib;
    return fd;
}

static id<MTLFunction> rt_make_intersection_function(id<MTLLibrary> lib, NSString *name, NSError **e) {
    MTLIntersectionFunctionDescriptor *d = [MTLIntersectionFunctionDescriptor new];
    d.name = name;
    @try {
        return [lib newIntersectionFunctionWithDescriptor:d error:e];
    } @catch (NSException *ex) {
        (void)ex;
        return nil;
    }
}

int mt8_rt_pipeline_create(MT8RTContext ctx_handle, const MT8RTPipelineDesc *desc,
                           MT8RTPipeline *out, char *err, size_t err_cap) {
    rt_registry_init();
    if (!out) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_pipeline_create: out is NULL");
    *out = NULL;
    if (!desc) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "pipeline descriptor is NULL");
    if (desc->struct_size && desc->struct_size != sizeof(MT8RTPipelineDesc))
        return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "pipeline descriptor struct_size mismatch");
    if (!desc->kernel_name || !*desc->kernel_name) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "pipeline kernel_name is empty");
    if (!desc->library) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "pipeline library handle is NULL");
    if (desc->intersection_function_count && !desc->intersection_function_names)
        return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "intersection_function_names is NULL with non-zero count");
    if (desc->callable_function_count && !desc->callable_function_names)
        return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "callable_function_names is NULL with non-zero count");
    if (desc->private_function_count && !desc->private_function_names)
        return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "private_function_names is NULL with non-zero count");
    if (desc->group_count && (!desc->group_names || !desc->group_function_names || !desc->group_function_counts))
        return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "pipeline group arrays are incomplete");
    MT8RTContextObj *ctx = rt_ctx_from_handle(ctx_handle, err, err_cap, "mt8_rt_pipeline_create");
    if (!ctx) return MT8_RT_ERR_STATE;
    MT8RTLibraryObj *libWrap = (MT8RTLibraryObj *)rt_lookup(desc->library, MT8RT_KIND_LIBRARY);
    if (!libWrap) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "invalid MT8RTLibrary handle");
    if (libWrap.ctx != ctx) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "library belongs to a different RT context");
    id<MTLLibrary> lib = libWrap.library;
    if (!lib) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "library wrapper has no MTLLibrary");

    @autoreleasepool {
        NSError *e = nil;
        NSMutableArray<MT8RTLinkedFunction *> *meta = [NSMutableArray new];
        NSString *kernelName = @(desc->kernel_name);
        rt_add_meta(meta, kernelName, MT8_RT_FN_KIND_KERNEL);

        /* Validate kernel presence and type up front for a precise diagnostic. */
        id<MTLFunction> probeKernel = [lib newFunctionWithName:kernelName];
        if (!probeKernel)
            return rt_fail(err, err_cap, MT8_RT_ERR_NOT_FOUND, "kernel function '%s' not found in library", desc->kernel_name);
        if (probeKernel.functionType != MTLFunctionTypeKernel)
            return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "function '%s' is not a compute kernel (MTLFunctionType=%lu)",
                           desc->kernel_name, (unsigned long)probeKernel.functionType);

        id<MTLComputePipelineState> state = nil;
        BOOL usedLegacy = NO;
        BOOL usedDynamic = NO;
        uint32_t flags = desc->flags;

        if (flags & MT8_RT_PIPELINE_FLAG_LEGACY_LINKING) {
            /* Compatibility fallback: MTLComputePipelineDescriptor + MTLLinkedFunctions. */
            usedLegacy = YES;
            MTLComputePipelineDescriptor *pd = [MTLComputePipelineDescriptor new];
            pd.computeFunction = probeKernel;
            if (desc->label && *desc->label) pd.label = @(desc->label);
            if (desc->max_total_threads_per_threadgroup) pd.maxTotalThreadsPerThreadgroup = desc->max_total_threads_per_threadgroup;
            if (desc->required_threads_per_threadgroup[0] || desc->required_threads_per_threadgroup[1] || desc->required_threads_per_threadgroup[2])
                pd.requiredThreadsPerThreadgroup = MTLSizeMake(desc->required_threads_per_threadgroup[0],
                                                                desc->required_threads_per_threadgroup[1],
                                                                desc->required_threads_per_threadgroup[2]);
            pd.threadGroupSizeIsMultipleOfThreadExecutionWidth = desc->threadgroup_size_is_multiple_of_execution_width ? YES : NO;
            pd.supportAddingBinaryFunctions = (flags & MT8_RT_PIPELINE_FLAG_SUPPORT_BINARY_LINKING) ? YES : NO;
            pd.maxCallStackDepth = desc->max_call_stack_depth ? desc->max_call_stack_depth : 1;
            MTLLinkedFunctions *lf = [MTLLinkedFunctions new];
            NSMutableArray<id<MTLFunction>> *pub = [NSMutableArray new];
            for (uint32_t i = 0; i < desc->intersection_function_count; i++) {
                const char *n = desc->intersection_function_names[i];
                if (!n || !*n) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "intersection function name[%u] is empty", i);
                id<MTLFunction> fn = rt_make_intersection_function(lib, @(n), &e);
                if (!fn) return rt_fail(err, err_cap, MT8_RT_ERR_NOT_FOUND, "intersection function '%s' not found: %s", n, rt_ns(e.localizedDescription, "error"));
                [pub addObject:fn];
                rt_add_meta(meta, @(n), MT8_RT_FN_KIND_INTERSECTION);
            }
            for (uint32_t i = 0; i < desc->callable_function_count; i++) {
                const char *n = desc->callable_function_names[i];
                if (!n || !*n) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "callable function name[%u] is empty", i);
                id<MTLFunction> fn = [lib newFunctionWithName:@(n)];
                if (!fn) return rt_fail(err, err_cap, MT8_RT_ERR_NOT_FOUND, "callable function '%s' not found in library", n);
                [pub addObject:fn];
                rt_add_meta(meta, @(n), MT8_RT_FN_KIND_CALLABLE);
            }
            NSMutableArray<id<MTLFunction>> *priv = [NSMutableArray new];
            for (uint32_t i = 0; i < desc->private_function_count; i++) {
                const char *n = desc->private_function_names[i];
                if (!n || !*n) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "private function name[%u] is empty", i);
                id<MTLFunction> fn = [lib newFunctionWithName:@(n)];
                if (!fn) return rt_fail(err, err_cap, MT8_RT_ERR_NOT_FOUND, "private function '%s' not found in library", n);
                [priv addObject:fn];
                rt_add_meta(meta, @(n), MT8_RT_FN_KIND_PRIVATE);
            }
            if (pub.count) lf.functions = pub;
            if (priv.count) lf.privateFunctions = priv;
            if (desc->group_count) {
                NSMutableDictionary<NSString *, NSArray<id<MTLFunction>> *> *groups = [NSMutableDictionary dictionary];
                for (uint32_t g = 0; g < desc->group_count; g++) {
                    const char *gn = desc->group_names[g];
                    if (!gn || !*gn) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "group name[%u] is empty", g);
                    uint32_t cnt = desc->group_function_counts[g];
                    if (cnt && !desc->group_function_names[g]) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "group '%s' function array is NULL", gn);
                    NSMutableArray<id<MTLFunction>> *arr = [NSMutableArray new];
                    for (uint32_t i = 0; i < cnt; i++) {
                        const char *n = desc->group_function_names[g][i];
                        if (!n || !*n) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "group '%s' function[%u] name is empty", gn, i);
                        id<MTLFunction> fn = [lib newFunctionWithName:@(n)];
                        if (!fn) fn = rt_make_intersection_function(lib, @(n), NULL);
                        if (!fn) return rt_fail(err, err_cap, MT8_RT_ERR_NOT_FOUND, "group '%s' function '%s' not found in library", gn, n);
                        [arr addObject:fn];
                        rt_add_meta(meta, @(n), MT8_RT_FN_KIND_GROUP);
                    }
                    groups[@(gn)] = arr;
                }
                lf.groups = groups;
            }
            pd.linkedFunctions = lf;
            @try {
                state = [ctx.device newComputePipelineStateWithDescriptor:pd options:MTLPipelineOptionNone reflection:nil error:&e];
            } @catch (NSException *ex) {
                return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "legacy compute pipeline creation raised: %s", rt_ns(ex.reason, "exception"));
            }
            if (!state) return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "ray-tracing pipeline (legacy linkedFunctions) failed: %s",
                                       rt_ns(e.localizedDescription, "error"));
        } else {
            /* Native Metal 4 path: MTL4Compiler + MTL4ComputePipelineDescriptor (+ static/dynamic linking). */
            NSMutableArray<MTL4FunctionDescriptor *> *publicFDs = [NSMutableArray new];
            NSMutableArray<MTL4FunctionDescriptor *> *privateFDs = [NSMutableArray new];
            NSMutableDictionary<NSString *, NSArray<MTL4FunctionDescriptor *> *> *groups = nil;
            for (uint32_t i = 0; i < desc->intersection_function_count; i++) {
                const char *n = desc->intersection_function_names[i];
                if (!n || !*n) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "intersection function name[%u] is empty", i);
                [publicFDs addObject:rt_fd(lib, @(n))];
                rt_add_meta(meta, @(n), MT8_RT_FN_KIND_INTERSECTION);
            }
            for (uint32_t i = 0; i < desc->callable_function_count; i++) {
                const char *n = desc->callable_function_names[i];
                if (!n || !*n) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "callable function name[%u] is empty", i);
                [publicFDs addObject:rt_fd(lib, @(n))];
                rt_add_meta(meta, @(n), MT8_RT_FN_KIND_CALLABLE);
            }
            for (uint32_t i = 0; i < desc->private_function_count; i++) {
                const char *n = desc->private_function_names[i];
                if (!n || !*n) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "private function name[%u] is empty", i);
                [privateFDs addObject:rt_fd(lib, @(n))];
                rt_add_meta(meta, @(n), MT8_RT_FN_KIND_PRIVATE);
            }
            if (desc->group_count) {
                groups = [NSMutableDictionary dictionary];
                for (uint32_t g = 0; g < desc->group_count; g++) {
                    const char *gn = desc->group_names[g];
                    if (!gn || !*gn) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "group name[%u] is empty", g);
                    uint32_t cnt = desc->group_function_counts[g];
                    if (cnt && !desc->group_function_names[g]) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "group '%s' function array is NULL", gn);
                    NSMutableArray<MTL4FunctionDescriptor *> *arr = [NSMutableArray new];
                    for (uint32_t i = 0; i < cnt; i++) {
                        const char *n = desc->group_function_names[g][i];
                        if (!n || !*n) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "group '%s' function[%u] name is empty", gn, i);
                        [arr addObject:rt_fd(lib, @(n))];
                        rt_add_meta(meta, @(n), MT8_RT_FN_KIND_GROUP);
                    }
                    groups[@(gn)] = arr;
                }
            }
            MTL4ComputePipelineDescriptor *pd = [MTL4ComputePipelineDescriptor new];
            pd.computeFunctionDescriptor = rt_fd(lib, kernelName);
            if (desc->label && *desc->label) pd.label = @(desc->label);
            if (desc->max_total_threads_per_threadgroup) pd.maxTotalThreadsPerThreadgroup = desc->max_total_threads_per_threadgroup;
            if (desc->required_threads_per_threadgroup[0] || desc->required_threads_per_threadgroup[1] || desc->required_threads_per_threadgroup[2])
                pd.requiredThreadsPerThreadgroup = MTLSizeMake(desc->required_threads_per_threadgroup[0],
                                                                desc->required_threads_per_threadgroup[1],
                                                                desc->required_threads_per_threadgroup[2]);
            pd.threadGroupSizeIsMultipleOfThreadExecutionWidth = desc->threadgroup_size_is_multiple_of_execution_width ? YES : NO;
            pd.supportBinaryLinking = (flags & MT8_RT_PIPELINE_FLAG_SUPPORT_BINARY_LINKING) ? YES : NO;
            if (flags & MT8_RT_PIPELINE_FLAG_SUPPORT_INDIRECT_COMMAND_BUFFERS)
                pd.supportIndirectCommandBuffers = MTL4IndirectCommandBufferSupportStateEnabled;
            if (publicFDs.count || privateFDs.count || groups.count) {
                MTL4StaticLinkingDescriptor *sl = [MTL4StaticLinkingDescriptor new];
                if (publicFDs.count) sl.functionDescriptors = publicFDs;
                if (privateFDs.count) sl.privateFunctionDescriptors = privateFDs;
                if (groups.count) sl.groups = groups;
                pd.staticLinkingDescriptor = sl;
            }
            MTL4CompilerTaskOptions *taskOptions = [MTL4CompilerTaskOptions new];
            BOOL wantDynamic = (desc->max_call_stack_depth > 0) || ((flags & MT8_RT_PIPELINE_FLAG_DYNAMIC_LINKING) != 0);
            @try {
                if (wantDynamic) {
                    usedDynamic = YES;
                    MTL4PipelineStageDynamicLinkingDescriptor *dl = [MTL4PipelineStageDynamicLinkingDescriptor new];
                    dl.maxCallStackDepth = desc->max_call_stack_depth ? desc->max_call_stack_depth : 16;
                    dl.preloadedLibraries = @[];
                    state = [ctx.compiler newComputePipelineStateWithDescriptor:pd
                                                       dynamicLinkingDescriptor:dl
                                                            compilerTaskOptions:taskOptions
                                                                          error:&e];
                } else {
                    state = [ctx.compiler newComputePipelineStateWithDescriptor:pd
                                                           compilerTaskOptions:taskOptions
                                                                         error:&e];
                }
            } @catch (NSException *ex) {
                return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "MTL4 compute pipeline creation raised: %s", rt_ns(ex.reason, "exception"));
            }
            if (!state) return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "MTL4 ray-tracing pipeline creation failed: %s",
                                       rt_ns(e.localizedDescription, "error"));
        }

        MT8RTPipelineObj *p = [MT8RTPipelineObj new];
        p.state = state;
        p.library = lib;
        p.functions = meta;
        p.kernelName = kernelName;
        p.label = (desc->label && *desc->label) ? @(desc->label) : kernelName;
        MT8RTPipelineInfo info;
        memset(&info, 0, sizeof(info));
        info.max_total_threads_per_threadgroup = (uint32_t)state.maxTotalThreadsPerThreadgroup;
        info.thread_execution_width = (uint32_t)state.threadExecutionWidth;
        MTLSize req = state.requiredThreadsPerThreadgroup;
        info.requires_threadgroup_size = (req.width || req.height || req.depth) ? 1u : 0u;
        info.required_threads_per_threadgroup[0] = (uint32_t)req.width;
        info.required_threads_per_threadgroup[1] = (uint32_t)req.height;
        info.required_threads_per_threadgroup[2] = (uint32_t)req.depth;
        info.max_call_stack_depth = desc->max_call_stack_depth;
        info.max_recursion_depth = desc->max_recursion_depth;
        info.max_triangle_stack_depth = desc->max_triangle_stack_depth;
        info.max_instance_stack_depth = desc->max_instance_stack_depth;
        info.payload_size = desc->payload_size;
        info.attribute_size = desc->attribute_size;
        for (MT8RTLinkedFunction *lf in meta) {
            switch (lf.kind) {
                case MT8_RT_FN_KIND_KERNEL: info.linked_kernel_count++; break;
                case MT8_RT_FN_KIND_INTERSECTION: info.linked_intersection_count++; break;
                case MT8_RT_FN_KIND_CALLABLE: info.linked_callable_count++; break;
                case MT8_RT_FN_KIND_PRIVATE: info.linked_private_count++; break;
                case MT8_RT_FN_KIND_GROUP: info.linked_group_member_count++; break;
                default: break;
            }
        }
        info.dynamic_linking = usedDynamic ? 1u : 0u;
        info.legacy_linking = usedLegacy ? 1u : 0u;
        p.info = info;
        rt_register(ctx, p, MT8RT_KIND_PIPELINE);
        rt_residency_add(ctx, (id<MTLAllocation>)state);
        *out = (__bridge_retained void *)p;
        return MT8_RT_OK;
    }
}

void mt8_rt_pipeline_destroy(MT8RTPipeline pipeline) {
    rt_destroy_handle(pipeline, MT8RT_KIND_PIPELINE);
}

int mt8_rt_pipeline_info(MT8RTPipeline pipe_handle, MT8RTPipelineInfo *out) {
    rt_registry_init();
    if (!out) return MT8_RT_ERR_INVALID;
    MT8RTPipelineObj *p = (MT8RTPipelineObj *)rt_lookup(pipe_handle, MT8RT_KIND_PIPELINE);
    if (!p) return MT8_RT_ERR_STATE;
    *out = p.info;
    return MT8_RT_OK;
}

int mt8_rt_pipeline_get_function_handle(MT8RTPipeline pipe_handle, const char *name,
                                        MT8RTFunctionHandle *out, char *err, size_t err_cap) {
    rt_registry_init();
    if (!out) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_pipeline_get_function_handle: out is NULL");
    *out = NULL;
    if (!name || !*name) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "function name is empty");
    MT8RTPipelineObj *p = (MT8RTPipelineObj *)rt_lookup(pipe_handle, MT8RT_KIND_PIPELINE);
    if (!p) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "invalid MT8RTPipeline handle");
    @autoreleasepool {
        NSString *fnName = @(name);
        id<MTLFunctionHandle> h = nil;
        @try {
            h = [p.state functionHandleWithName:fnName];
        } @catch (NSException *ex) {
            (void)ex;
            h = nil;
        }
        if (!h) {
            /* Fallback: build the MTLFunction and ask the pipeline for its handle. */
            uint32_t kind = 0;
            for (MT8RTLinkedFunction *lf in p.functions) {
                if ([lf.name isEqualToString:fnName]) { kind = lf.kind; break; }
            }
            id<MTLFunction> fn = nil;
            NSError *e = nil;
            if (kind == MT8_RT_FN_KIND_INTERSECTION) {
                fn = rt_make_intersection_function(p.library, fnName, &e);
            } else {
                fn = [p.library newFunctionWithName:fnName];
            }
            if (fn) {
                @try { h = [p.state functionHandleWithFunction:fn]; } @catch (NSException *ex) { (void)ex; h = nil; }
            }
        }
        if (!h) return rt_fail(err, err_cap, MT8_RT_ERR_NOT_FOUND,
                               "no linked shader-group handle named '%s' (only statically linked intersection/callable functions are exported by the pipeline)",
                               name);
        uint32_t hkind = MT8_RT_HANDLE_KIND_NONE;
        if (h.functionType == MTLFunctionTypeIntersection) hkind = MT8_RT_HANDLE_KIND_INTERSECTION;
        else if (h.functionType == MTLFunctionTypeVisible) hkind = MT8_RT_HANDLE_KIND_VISIBLE;
        if (hkind == MT8_RT_HANDLE_KIND_NONE)
            return rt_fail(err, err_cap, MT8_RT_ERR_UNSUPPORTED, "function '%s' handle type %lu is neither intersection nor visible",
                           name, (unsigned long)h.functionType);
        MT8RTFunctionHandleObj *o = [MT8RTFunctionHandleObj new];
        o.handle = h;
        o.pipeline = p;
        o.name = h.name ?: fnName;
        o.handleKind = hkind;
        o.gpuResourceID = h.gpuResourceID._impl;
        rt_register(p.ctx, o, MT8RT_KIND_FUNCTION_HANDLE);
        *out = (__bridge_retained void *)o;
        return MT8_RT_OK;
    }
}

uint32_t mt8_rt_pipeline_linked_function_count(MT8RTPipeline pipe_handle) {
    rt_registry_init();
    MT8RTPipelineObj *p = (MT8RTPipelineObj *)rt_lookup(pipe_handle, MT8RT_KIND_PIPELINE);
    return p ? (uint32_t)p.functions.count : 0;
}

int mt8_rt_pipeline_linked_function_info(MT8RTPipeline pipe_handle, uint32_t index,
                                         char *name_out, size_t name_cap, uint32_t *kind_out) {
    rt_registry_init();
    MT8RTPipelineObj *p = (MT8RTPipelineObj *)rt_lookup(pipe_handle, MT8RT_KIND_PIPELINE);
    if (!p) return MT8_RT_ERR_STATE;
    if (index >= p.functions.count) return MT8_RT_ERR_LIMIT;
    MT8RTLinkedFunction *lf = p.functions[index];
    if (name_out && name_cap) snprintf(name_out, name_cap, "%s", rt_ns(lf.name, ""));
    if (kind_out) *kind_out = lf.kind;
    return MT8_RT_OK;
}

void mt8_rt_function_handle_destroy(MT8RTFunctionHandle handle) {
    rt_destroy_handle(handle, MT8RT_KIND_FUNCTION_HANDLE);
}

uint32_t mt8_rt_function_handle_kind(MT8RTFunctionHandle handle) {
    rt_registry_init();
    MT8RTFunctionHandleObj *h = (MT8RTFunctionHandleObj *)rt_lookup(handle, MT8RT_KIND_FUNCTION_HANDLE);
    return h ? h.handleKind : MT8_RT_HANDLE_KIND_NONE;
}

int mt8_rt_function_handle_name(MT8RTFunctionHandle handle, char *buf, size_t cap) {
    rt_registry_init();
    if (!buf || !cap) return MT8_RT_ERR_INVALID;
    MT8RTFunctionHandleObj *h = (MT8RTFunctionHandleObj *)rt_lookup(handle, MT8RT_KIND_FUNCTION_HANDLE);
    if (!h) return MT8_RT_ERR_STATE;
    snprintf(buf, cap, "%s", rt_ns(h.name, ""));
    return MT8_RT_OK;
}

uint64_t mt8_rt_function_handle_gpu_resource_id(MT8RTFunctionHandle handle) {
    rt_registry_init();
    MT8RTFunctionHandleObj *h = (MT8RTFunctionHandleObj *)rt_lookup(handle, MT8RT_KIND_FUNCTION_HANDLE);
    return h ? h.gpuResourceID : 0;
}

/* ------------------------------------------------------------------------- */
/* Intersection / visible function tables                                     */
/* ------------------------------------------------------------------------- */
int mt8_rt_intersection_table_create(MT8RTPipeline pipe_handle, uint32_t function_count,
                                     MT8RTIntersectionTable *out, char *err, size_t err_cap) {
    rt_registry_init();
    if (!out) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_intersection_table_create: out is NULL");
    *out = NULL;
    if (function_count == 0 || function_count > (1u << 20))
        return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "intersection function table count %u out of range", function_count);
    MT8RTPipelineObj *p = (MT8RTPipelineObj *)rt_lookup(pipe_handle, MT8RT_KIND_PIPELINE);
    if (!p) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "invalid MT8RTPipeline handle");
    @autoreleasepool {
        MTLIntersectionFunctionTableDescriptor *d = [MTLIntersectionFunctionTableDescriptor new];
        d.functionCount = function_count;
        id<MTLIntersectionFunctionTable> t = nil;
        @try {
            t = [p.state newIntersectionFunctionTableWithDescriptor:d];
        } @catch (NSException *ex) {
            return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "newIntersectionFunctionTableWithDescriptor raised: %s", rt_ns(ex.reason, "exception"));
        }
        if (!t) return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "Metal returned no intersection function table");
        MT8RTIntersectionTableObj *o = [MT8RTIntersectionTableObj new];
        o.table = t;
        o.functionCount = function_count;
        o.retained = [NSMutableArray new];
        rt_register(p.ctx, o, MT8RT_KIND_IFT);
        rt_residency_add(p.ctx, (id<MTLAllocation>)t);
        *out = (__bridge_retained void *)o;
        return MT8_RT_OK;
    }
}

int mt8_rt_intersection_table_set_function(MT8RTIntersectionTable table_handle, uint32_t index, MT8RTFunctionHandle fh_handle) {
    rt_registry_init();
    MT8RTIntersectionTableObj *t = (MT8RTIntersectionTableObj *)rt_lookup(table_handle, MT8RT_KIND_IFT);
    MT8RTFunctionHandleObj *h = (MT8RTFunctionHandleObj *)rt_lookup(fh_handle, MT8RT_KIND_FUNCTION_HANDLE);
    if (!t) return MT8_RT_ERR_STATE;
    if (!h) return MT8_RT_ERR_STATE;
    if (t.ctx != h.ctx) return MT8_RT_ERR_STATE;
    if (index >= t.functionCount) return MT8_RT_ERR_LIMIT;
    if (h.handleKind != MT8_RT_HANDLE_KIND_INTERSECTION) return MT8_RT_ERR_STATE; /* callable handle in intersection slot */
    @try {
        [t.table setFunction:h.handle atIndex:index];
    } @catch (NSException *ex) {
        return MT8_RT_ERR_METAL;
    }
    @synchronized (t) {
        if ([t.retained indexOfObjectIdenticalTo:h] == NSNotFound) [t.retained addObject:h];
    }
    return MT8_RT_OK;
}

int mt8_rt_intersection_table_set_opaque_triangle_signature(MT8RTIntersectionTable table_handle,
                                                            uint32_t index, uint32_t signature_mask) {
    rt_registry_init();
    MT8RTIntersectionTableObj *t = (MT8RTIntersectionTableObj *)rt_lookup(table_handle, MT8RT_KIND_IFT);
    if (!t) return MT8_RT_ERR_STATE;
    if (index >= t.functionCount) return MT8_RT_ERR_LIMIT;
    @try {
        [t.table setOpaqueTriangleIntersectionFunctionWithSignature:(MTLIntersectionFunctionSignature)signature_mask
                                                            atIndex:index];
    } @catch (NSException *ex) {
        return MT8_RT_ERR_METAL;
    }
    return MT8_RT_OK;
}

int mt8_rt_intersection_table_set_buffer(MT8RTIntersectionTable table_handle, void *mtl_buffer,
                                         uint64_t offset, uint32_t buffer_index) {
    rt_registry_init();
    if (!mtl_buffer) return MT8_RT_ERR_INVALID;
    MT8RTIntersectionTableObj *t = (MT8RTIntersectionTableObj *)rt_lookup(table_handle, MT8RT_KIND_IFT);
    if (!t) return MT8_RT_ERR_STATE;
    @try {
        id<MTLBuffer> b = (__bridge id<MTLBuffer>)mtl_buffer;
        [t.table setBuffer:b offset:(NSUInteger)offset atIndex:(NSUInteger)buffer_index];
    } @catch (NSException *ex) {
        return MT8_RT_ERR_METAL;
    }
    return MT8_RT_OK;
}

int mt8_rt_intersection_table_set_visible_table(MT8RTIntersectionTable table_handle,
                                                MT8RTVisibleTable vft_handle, uint32_t buffer_index) {
    rt_registry_init();
    MT8RTIntersectionTableObj *t = (MT8RTIntersectionTableObj *)rt_lookup(table_handle, MT8RT_KIND_IFT);
    MT8RTVisibleTableObj *v = (MT8RTVisibleTableObj *)rt_lookup(vft_handle, MT8RT_KIND_VFT);
    if (!t || !v) return MT8_RT_ERR_STATE;
    if (t.ctx != v.ctx) return MT8_RT_ERR_STATE;
    @try {
        [t.table setVisibleFunctionTable:v.table atBufferIndex:(NSUInteger)buffer_index];
    } @catch (NSException *ex) {
        return MT8_RT_ERR_METAL;
    }
    @synchronized (t) {
        if ([t.retained indexOfObjectIdenticalTo:v] == NSNotFound) [t.retained addObject:v];
    }
    return MT8_RT_OK;
}

void mt8_rt_intersection_table_destroy(MT8RTIntersectionTable table) {
    rt_destroy_handle(table, MT8RT_KIND_IFT);
}

uint32_t mt8_rt_intersection_table_function_count(MT8RTIntersectionTable table_handle) {
    rt_registry_init();
    MT8RTIntersectionTableObj *t = (MT8RTIntersectionTableObj *)rt_lookup(table_handle, MT8RT_KIND_IFT);
    return t ? t.functionCount : 0;
}

uint64_t mt8_rt_intersection_table_gpu_resource_id(MT8RTIntersectionTable table_handle) {
    rt_registry_init();
    MT8RTIntersectionTableObj *t = (MT8RTIntersectionTableObj *)rt_lookup(table_handle, MT8RT_KIND_IFT);
    if (!t || !t.table) return 0;
    return t.table.gpuResourceID._impl;
}

int mt8_rt_visible_table_create(MT8RTPipeline pipe_handle, uint32_t function_count,
                                MT8RTVisibleTable *out, char *err, size_t err_cap) {
    rt_registry_init();
    if (!out) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_visible_table_create: out is NULL");
    *out = NULL;
    if (function_count == 0 || function_count > (1u << 20))
        return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "visible function table count %u out of range", function_count);
    MT8RTPipelineObj *p = (MT8RTPipelineObj *)rt_lookup(pipe_handle, MT8RT_KIND_PIPELINE);
    if (!p) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "invalid MT8RTPipeline handle");
    @autoreleasepool {
        MTLVisibleFunctionTableDescriptor *d = [MTLVisibleFunctionTableDescriptor new];
        d.functionCount = function_count;
        id<MTLVisibleFunctionTable> t = nil;
        @try {
            t = [p.state newVisibleFunctionTableWithDescriptor:d];
        } @catch (NSException *ex) {
            return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "newVisibleFunctionTableWithDescriptor raised: %s", rt_ns(ex.reason, "exception"));
        }
        if (!t) return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "Metal returned no visible function table");
        MT8RTVisibleTableObj *o = [MT8RTVisibleTableObj new];
        o.table = t;
        o.functionCount = function_count;
        o.retained = [NSMutableArray new];
        rt_register(p.ctx, o, MT8RT_KIND_VFT);
        rt_residency_add(p.ctx, (id<MTLAllocation>)t);
        *out = (__bridge_retained void *)o;
        return MT8_RT_OK;
    }
}

int mt8_rt_visible_table_set_function(MT8RTVisibleTable table_handle, uint32_t index, MT8RTFunctionHandle fh_handle) {
    rt_registry_init();
    MT8RTVisibleTableObj *t = (MT8RTVisibleTableObj *)rt_lookup(table_handle, MT8RT_KIND_VFT);
    MT8RTFunctionHandleObj *h = (MT8RTFunctionHandleObj *)rt_lookup(fh_handle, MT8RT_KIND_FUNCTION_HANDLE);
    if (!t || !h) return MT8_RT_ERR_STATE;
    if (t.ctx != h.ctx) return MT8_RT_ERR_STATE;
    if (index >= t.functionCount) return MT8_RT_ERR_LIMIT;
    if (h.handleKind != MT8_RT_HANDLE_KIND_VISIBLE) return MT8_RT_ERR_STATE; /* intersection handle in callable slot */
    @try {
        [t.table setFunction:h.handle atIndex:index];
    } @catch (NSException *ex) {
        return MT8_RT_ERR_METAL;
    }
    @synchronized (t) {
        if ([t.retained indexOfObjectIdenticalTo:h] == NSNotFound) [t.retained addObject:h];
    }
    return MT8_RT_OK;
}

void mt8_rt_visible_table_destroy(MT8RTVisibleTable table) {
    rt_destroy_handle(table, MT8RT_KIND_VFT);
}

uint32_t mt8_rt_visible_table_function_count(MT8RTVisibleTable table_handle) {
    rt_registry_init();
    MT8RTVisibleTableObj *t = (MT8RTVisibleTableObj *)rt_lookup(table_handle, MT8RT_KIND_VFT);
    return t ? t.functionCount : 0;
}

uint64_t mt8_rt_visible_table_gpu_resource_id(MT8RTVisibleTable table_handle) {
    rt_registry_init();
    MT8RTVisibleTableObj *t = (MT8RTVisibleTableObj *)rt_lookup(table_handle, MT8RT_KIND_VFT);
    if (!t || !t.table) return 0;
    return t.table.gpuResourceID._impl;
}

/* ------------------------------------------------------------------------- */
/* MTL4ArgumentTable wrapper                                                  */
/* ------------------------------------------------------------------------- */
int mt8_rt_argtable_create(MT8RTContext ctx_handle, uint32_t max_buffer_bindings,
                           uint32_t max_texture_bindings, uint32_t max_sampler_bindings,
                           MT8RTArgTable *out, char *err, size_t err_cap) {
    rt_registry_init();
    if (!out) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_argtable_create: out is NULL");
    *out = NULL;
    if (max_buffer_bindings == 0 || max_buffer_bindings > 31)
        return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "max_buffer_bindings must be 1..31 (got %u)", max_buffer_bindings);
    if (max_texture_bindings > 128) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "max_texture_bindings exceeds 128");
    if (max_sampler_bindings > 16) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "max_sampler_bindings exceeds 16");
    MT8RTContextObj *ctx = rt_ctx_from_handle(ctx_handle, err, err_cap, "mt8_rt_argtable_create");
    if (!ctx) return MT8_RT_ERR_STATE;
    @autoreleasepool {
        MTL4ArgumentTableDescriptor *d = [MTL4ArgumentTableDescriptor new];
        d.maxBufferBindCount = max_buffer_bindings;
        d.maxTextureBindCount = max_texture_bindings;
        d.maxSamplerStateBindCount = max_sampler_bindings;
        d.initializeBindings = YES;
        d.label = @"MT8 RT argument table";
        NSError *e = nil;
        id<MTL4ArgumentTable> t = nil;
        @try {
            t = [ctx.device newArgumentTableWithDescriptor:d error:&e];
        } @catch (NSException *ex) {
            return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "newArgumentTableWithDescriptor raised: %s", rt_ns(ex.reason, "exception"));
        }
        if (!t) return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "MTL4ArgumentTable unavailable: %s", rt_ns(e.localizedDescription, "error"));
        MT8RTArgTableObj *o = [MT8RTArgTableObj new];
        o.table = t;
        o.maxBuffers = max_buffer_bindings;
        o.maxTextures = max_texture_bindings;
        o.maxSamplers = max_sampler_bindings;
        o.retained = [NSMutableArray new];
        rt_register(ctx, o, MT8RT_KIND_ARGTABLE);
        *out = (__bridge_retained void *)o;
        return MT8_RT_OK;
    }
}

int mt8_rt_argtable_wrap(MT8RTContext ctx_handle, void *mtl4_argument_table, MT8RTArgTable *out,
                         char *err, size_t err_cap) {
    rt_registry_init();
    if (!out) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_argtable_wrap: out is NULL");
    *out = NULL;
    if (!mtl4_argument_table) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mtl4_argument_table is NULL");
    MT8RTContextObj *ctx = rt_ctx_from_handle(ctx_handle, err, err_cap, "mt8_rt_argtable_wrap");
    if (!ctx) return MT8_RT_ERR_STATE;
    @autoreleasepool {
        id<MTL4ArgumentTable> t = (__bridge id<MTL4ArgumentTable>)mtl4_argument_table;
        MT8RTArgTableObj *o = [MT8RTArgTableObj new];
        o.table = t;
        o.maxBuffers = 31;
        o.maxTextures = 128;
        o.maxSamplers = 16;
        o.retained = [NSMutableArray new];
        rt_register(ctx, o, MT8RT_KIND_ARGTABLE);
        *out = (__bridge_retained void *)o;
        return MT8_RT_OK;
    }
}

void mt8_rt_argtable_destroy(MT8RTArgTable table) {
    rt_destroy_handle(table, MT8RT_KIND_ARGTABLE);
}

static void rt_table_retain(MT8RTArgTableObj *t, id object) {
    if (!object) return;
    @synchronized (t) {
        if (!t.retained) t.retained = [NSMutableArray new];
        if ([t.retained indexOfObjectIdenticalTo:object] == NSNotFound) [t.retained addObject:object];
    }
}

int mt8_rt_argtable_set_buffer_address(MT8RTArgTable table_handle, uint32_t index, uint64_t gpu_address) {
    rt_registry_init();
    MT8RTArgTableObj *t = (MT8RTArgTableObj *)rt_lookup(table_handle, MT8RT_KIND_ARGTABLE);
    if (!t) return MT8_RT_ERR_STATE;
    if (index >= t.maxBuffers) return MT8_RT_ERR_LIMIT;
    @try {
        [t.table setAddress:(MTLGPUAddress)gpu_address atIndex:(NSUInteger)index];
    } @catch (NSException *ex) {
        return MT8_RT_ERR_METAL;
    }
    return MT8_RT_OK;
}

int mt8_rt_argtable_set_accel(MT8RTArgTable table_handle, uint32_t index, MT8RTAccel accel_handle) {
    rt_registry_init();
    MT8RTArgTableObj *t = (MT8RTArgTableObj *)rt_lookup(table_handle, MT8RT_KIND_ARGTABLE);
    MT8RTAccelObj *a = (MT8RTAccelObj *)rt_lookup(accel_handle, MT8RT_KIND_ACCEL);
    if (!t || !a) return MT8_RT_ERR_STATE;
    if (!rt_same_ctx(t, a)) return MT8_RT_ERR_STATE;
    if (index >= t.maxBuffers) return MT8_RT_ERR_LIMIT;
    @try {
        [t.table setResource:a.metal.gpuResourceID atBufferIndex:(NSUInteger)index];
    } @catch (NSException *ex) {
        return MT8_RT_ERR_METAL;
    }
    rt_table_retain(t, a);
    return MT8_RT_OK;
}

int mt8_rt_argtable_set_intersection_table(MT8RTArgTable table_handle, uint32_t index, MT8RTIntersectionTable ift_handle) {
    rt_registry_init();
    MT8RTArgTableObj *t = (MT8RTArgTableObj *)rt_lookup(table_handle, MT8RT_KIND_ARGTABLE);
    MT8RTIntersectionTableObj *f = (MT8RTIntersectionTableObj *)rt_lookup(ift_handle, MT8RT_KIND_IFT);
    if (!t || !f) return MT8_RT_ERR_STATE;
    if (!rt_same_ctx(t, f)) return MT8_RT_ERR_STATE;
    if (index >= t.maxBuffers) return MT8_RT_ERR_LIMIT;
    @try {
        [t.table setResource:f.table.gpuResourceID atBufferIndex:(NSUInteger)index];
    } @catch (NSException *ex) {
        return MT8_RT_ERR_METAL;
    }
    rt_table_retain(t, f);
    return MT8_RT_OK;
}

int mt8_rt_argtable_set_visible_table(MT8RTArgTable table_handle, uint32_t index, MT8RTVisibleTable vft_handle) {
    rt_registry_init();
    MT8RTArgTableObj *t = (MT8RTArgTableObj *)rt_lookup(table_handle, MT8RT_KIND_ARGTABLE);
    MT8RTVisibleTableObj *f = (MT8RTVisibleTableObj *)rt_lookup(vft_handle, MT8RT_KIND_VFT);
    if (!t || !f) return MT8_RT_ERR_STATE;
    if (!rt_same_ctx(t, f)) return MT8_RT_ERR_STATE;
    if (index >= t.maxBuffers) return MT8_RT_ERR_LIMIT;
    @try {
        [t.table setResource:f.table.gpuResourceID atBufferIndex:(NSUInteger)index];
    } @catch (NSException *ex) {
        return MT8_RT_ERR_METAL;
    }
    rt_table_retain(t, f);
    return MT8_RT_OK;
}

int mt8_rt_argtable_set_resource_id(MT8RTArgTable table_handle, uint32_t index, uint64_t resource_id) {
    rt_registry_init();
    MT8RTArgTableObj *t = (MT8RTArgTableObj *)rt_lookup(table_handle, MT8RT_KIND_ARGTABLE);
    if (!t) return MT8_RT_ERR_STATE;
    if (index >= t.maxBuffers) return MT8_RT_ERR_LIMIT;
    MTLResourceID rid;
    rid._impl = resource_id;
    @try {
        [t.table setResource:rid atBufferIndex:(NSUInteger)index];
    } @catch (NSException *ex) {
        return MT8_RT_ERR_METAL;
    }
    return MT8_RT_OK;
}

int mt8_rt_argtable_set_texture_id(MT8RTArgTable table_handle, uint32_t index, uint64_t texture_resource_id) {
    rt_registry_init();
    MT8RTArgTableObj *t = (MT8RTArgTableObj *)rt_lookup(table_handle, MT8RT_KIND_ARGTABLE);
    if (!t) return MT8_RT_ERR_STATE;
    if (index >= t.maxTextures) return MT8_RT_ERR_LIMIT;
    MTLResourceID rid;
    rid._impl = texture_resource_id;
    @try {
        [t.table setTexture:rid atIndex:(NSUInteger)index];
    } @catch (NSException *ex) {
        return MT8_RT_ERR_METAL;
    }
    return MT8_RT_OK;
}

int mt8_rt_argtable_set_sampler_id(MT8RTArgTable table_handle, uint32_t index, uint64_t sampler_resource_id) {
    rt_registry_init();
    MT8RTArgTableObj *t = (MT8RTArgTableObj *)rt_lookup(table_handle, MT8RT_KIND_ARGTABLE);
    if (!t) return MT8_RT_ERR_STATE;
    if (index >= t.maxSamplers) return MT8_RT_ERR_LIMIT;
    MTLResourceID rid;
    rid._impl = sampler_resource_id;
    @try {
        [t.table setSamplerState:rid atIndex:(NSUInteger)index];
    } @catch (NSException *ex) {
        return MT8_RT_ERR_METAL;
    }
    return MT8_RT_OK;
}

/* ------------------------------------------------------------------------- */
/* Timestamps (MTL4CounterHeap)                                               */
/* ------------------------------------------------------------------------- */
int mt8_rt_timestamp_pool_create(MT8RTContext ctx_handle, uint32_t count, const char *label,
                                 MT8RTTimestampPool *out, char *err, size_t err_cap) {
    rt_registry_init();
    if (!out) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "mt8_rt_timestamp_pool_create: out is NULL");
    *out = NULL;
    if (count == 0 || count > 65536) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "timestamp count %u out of range (1..65536)", count);
    MT8RTContextObj *ctx = rt_ctx_from_handle(ctx_handle, err, err_cap, "mt8_rt_timestamp_pool_create");
    if (!ctx) return MT8_RT_ERR_STATE;
    @autoreleasepool {
        MTL4CounterHeapDescriptor *d = [MTL4CounterHeapDescriptor new];
        d.type = MTL4CounterHeapTypeTimestamp;
        d.count = count;
        NSError *e = nil;
        id<MTL4CounterHeap> heap = nil;
        @try {
            heap = [ctx.device newCounterHeapWithDescriptor:d error:&e];
        } @catch (NSException *ex) {
            return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "newCounterHeapWithDescriptor raised: %s", rt_ns(ex.reason, "exception"));
        }
        if (!heap) return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "MTL4 timestamp counter heap unavailable: %s", rt_ns(e.localizedDescription, "error"));
        if (label && *label) heap.label = @(label);
        MT8RTTimestampPoolObj *p = [MT8RTTimestampPoolObj new];
        p.heap = heap;
        p.count = count;
        p.label = (label && *label) ? @(label) : @"timestamp";
        rt_register(ctx, p, MT8RT_KIND_TIMESTAMP);
        *out = (__bridge_retained void *)p;
        return MT8_RT_OK;
    }
}

void mt8_rt_timestamp_pool_destroy(MT8RTTimestampPool pool) {
    rt_destroy_handle(pool, MT8RT_KIND_TIMESTAMP);
}

uint32_t mt8_rt_timestamp_pool_count(MT8RTTimestampPool pool_handle) {
    rt_registry_init();
    MT8RTTimestampPoolObj *p = (MT8RTTimestampPoolObj *)rt_lookup(pool_handle, MT8RT_KIND_TIMESTAMP);
    return p ? p.count : 0;
}

int mt8_rt_timestamp_pool_resolve(MT8RTTimestampPool pool_handle, uint32_t first, uint32_t count,
                                  uint64_t *out_ticks, char *err, size_t err_cap) {
    rt_registry_init();
    if (!out_ticks) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "out_ticks is NULL");
    if (count == 0) return rt_fail(err, err_cap, MT8_RT_ERR_INVALID, "count is zero");
    MT8RTTimestampPoolObj *p = (MT8RTTimestampPoolObj *)rt_lookup(pool_handle, MT8RT_KIND_TIMESTAMP);
    if (!p) return rt_fail(err, err_cap, MT8_RT_ERR_STATE, "invalid MT8RTTimestampPool handle");
    if ((uint64_t)first + count > p.count) return rt_fail(err, err_cap, MT8_RT_ERR_LIMIT, "timestamp range out of bounds");
    @autoreleasepool {
        NSData *data = nil;
        @try {
            data = [p.heap resolveCounterRange:NSMakeRange(first, count)];
        } @catch (NSException *ex) {
            return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "resolveCounterRange raised: %s", rt_ns(ex.reason, "exception"));
        }
        if (!data || data.length < (NSUInteger)count * sizeof(MTL4TimestampHeapEntry))
            return rt_fail(err, err_cap, MT8_RT_ERR_METAL, "timestamp resolve returned no/undersized data");
        const MTL4TimestampHeapEntry *entries = (const MTL4TimestampHeapEntry *)data.bytes;
        for (uint32_t i = 0; i < count; i++) out_ticks[i] = entries[i].timestamp;
        return MT8_RT_OK;
    }
}
