// MT8 native engine ray-tracing bridge (V14A168 B6 engine integration).
// Objective-C/ARC implementing the C ABI in MT8NativeRTEngine.h. Pure Metal 4:
// no Vulkan/MoltenVK dependencies. Layered on the B6 core (MT8NativeRT.h/.m).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#import "MT8NativeRTEngine.h"
#include "../MT8NativeHubBatch.h"

/* ------------------------------------------------------------------------- */
/* Compile-time ABI checks                                                    */
/* ------------------------------------------------------------------------- */
_Static_assert(sizeof(MT8NRteSbtRegion) == sizeof(MT8HubSbtRegion),
               "MT8NRteSbtRegion must match MT8HubSbtRegion (24 bytes)");
_Static_assert(offsetof(MT8NRteSbtRegion, device_address) == offsetof(MT8HubSbtRegion, device_address) &&
                   offsetof(MT8NRteSbtRegion, stride) == offsetof(MT8HubSbtRegion, stride) &&
                   offsetof(MT8NRteSbtRegion, size) == offsetof(MT8HubSbtRegion, size),
               "MT8NRteSbtRegion field offsets must match MT8HubSbtRegion");
_Static_assert(sizeof(MT8NRteSbtRegions) == sizeof(((MT8HubTraceRays *)0)->regions),
               "MT8NRteSbtRegions must match the 4-entry regions array of MT8HubTraceRays");
_Static_assert(offsetof(MT8HubTraceRays, regions) == 0 && offsetof(MT8HubTraceRaysIndirect, regions) == 0,
               "MT8Hub trace payloads must start with the SBT regions array");
_Static_assert(sizeof(MT8NRteSbtRegionRecord) == 48, "MT8NRteSbtRegionRecord must be 48 bytes");
_Static_assert(offsetof(MT8NRteSbtMetadata, regions) == 56, "MT8NRteSbtMetadata.regions offset must be 56");
_Static_assert(offsetof(MT8NRteSbtMetadata, record_user_data) == 256, "MT8NRteSbtMetadata.record_user_data offset must be 256");
_Static_assert(sizeof(MT8NRteSbtMetadata) == 6528, "MT8NRteSbtMetadata must be 6528 bytes");
_Static_assert(MT8NRE_SBT_USERDATA_COUNT == 784, "MT8NRE_SBT_USERDATA_COUNT must be 784");
_Static_assert(MT8NRE_SBT_MAX_RAYGEN_RECORDS + MT8NRE_SBT_MAX_MISS_RECORDS + MT8NRE_SBT_MAX_HIT_RECORDS +
                       MT8NRE_SBT_MAX_CALLABLE_RECORDS == MT8NRE_SBT_USERDATA_COUNT,
               "SBT user-data region bases must agree with the metadata array size");

/* ------------------------------------------------------------------------- */
/* Internal kinds / classes                                                   */
/* ------------------------------------------------------------------------- */
enum {
    TE_KIND_NONE = 0,
    TE_KIND_CTX = 1,
    TE_KIND_TABLE = 2,
};

@class MT8NRteContextObj;

@interface MT8NRteBase : NSObject
@property (nonatomic, weak) MT8NRteContextObj *ctx;
@property (nonatomic) uint32_t kind;
@property (nonatomic) uint64_t generation;
@property (nonatomic) BOOL destroyed;
@end
@implementation MT8NRteBase
@end

@interface MT8NRteSbtSpan : NSObject
@property (nonatomic) uint32_t kind;
@property (nonatomic) uint32_t firstRecord;
@property (nonatomic) uint64_t deviceAddress;
@property (nonatomic) uint64_t stride;
@property (nonatomic) uint64_t size;
@end
@implementation MT8NRteSbtSpan
@end

@interface MT8NRteSbtTableObj : MT8NRteBase {
@public
    uint64_t _raygenUserData[MT8NRE_SBT_MAX_RAYGEN_RECORDS];
    uint64_t _missUserData[MT8NRE_SBT_MAX_MISS_RECORDS];
    uint64_t _hitUserData[MT8NRE_SBT_MAX_HIT_RECORDS];
    uint64_t _callableUserData[MT8NRE_SBT_MAX_CALLABLE_RECORDS];
    BOOL _raygenExplicit[MT8NRE_SBT_MAX_RAYGEN_RECORDS];
    BOOL _missSet[MT8NRE_SBT_MAX_MISS_RECORDS];
    BOOL _hitFuncSet[MT8NRE_SBT_MAX_HIT_RECORDS];
    BOOL _hitSigSet[MT8NRE_SBT_MAX_HIT_RECORDS];
    BOOL _callableSet[MT8NRE_SBT_MAX_CALLABLE_RECORDS];
}
@property (nonatomic) uint64_t pipelineToken;
@property (nonatomic) uint64_t pipelineGeneration;
@property (nonatomic) uint64_t sbtGeneration;
@property (nonatomic) uint32_t raygenCount;
@property (nonatomic) uint32_t missCount;
@property (nonatomic) uint32_t hitCount;
@property (nonatomic) uint32_t callableCount;
@property (nonatomic) uint32_t iftCount;
@property (nonatomic) uint32_t defaultHitSignature;
@property (nonatomic) MT8NRteBindingLayout layout;
@property (nonatomic) MT8RTIntersectionTable hitTable;
@property (nonatomic) MT8RTVisibleTable callableTable;
@property (nonatomic) MT8RTVisibleTable missTable;
@property (nonatomic, strong) id<MTLBuffer> metadataBuffer;
@property (nonatomic) uint32_t metadataSlot;
@property (nonatomic, copy) NSString *label;
@property (nonatomic, strong) NSMutableArray *raygenHitOverride;
@property (nonatomic, strong) NSMutableArray *raygenCallableOverride;
@property (nonatomic, strong) NSMutableArray *raygenMissOverride;
@property (nonatomic, strong) NSMutableArray<MT8NRteSbtSpan *> *spans;
@property (nonatomic) uint32_t raygenRecordsExplicit;
@property (nonatomic) uint32_t missFunctionsSet;
@property (nonatomic) uint32_t hitFunctionsSet;
@property (nonatomic) uint32_t hitSignaturesSet;
@property (nonatomic) uint32_t callableFunctionsSet;
@end
@implementation MT8NRteSbtTableObj
@end

@interface MT8NRtePipelineRecord : NSObject
@property (nonatomic) uint64_t token;
@property (nonatomic) uint64_t generation;
@property (nonatomic) uint64_t enginePipeline;
@property (nonatomic) uint32_t flags;
@property (nonatomic) MT8RTPipeline pipeline;
@property (nonatomic) MT8RTLibrary ownedLibrary;
@property (nonatomic) MT8NRtePipelineInfo info;
@property (nonatomic, weak) MT8NRteSbtTableObj *defaultTable;
@end
@implementation MT8NRtePipelineRecord
@end

@interface MT8NRteAccelRecord : NSObject
@property (nonatomic) uint64_t token;
@property (nonatomic) uint64_t generation;
@property (nonatomic) uint32_t kind;
@property (nonatomic) uint32_t flags;
@property (nonatomic) MT8RTAccel accel;
@property (nonatomic) uint64_t sizeBytes;
@property (nonatomic) uint64_t allocatedSizeBytes;
@property (nonatomic) uint64_t buildScratchBytes;
@property (nonatomic) uint64_t refitScratchBytes;
@property (nonatomic, copy) NSString *label;
@end
@implementation MT8NRteAccelRecord
@end

@interface MT8NRteAccelRetireEntry : NSObject
@property (nonatomic) uint64_t token;
@property (nonatomic) uint64_t generation;
@property (nonatomic) uint64_t serial;
@property (nonatomic) uint32_t kind;
@property (nonatomic) BOOL finalized;
@property (nonatomic, copy) NSString *label;
@end
@implementation MT8NRteAccelRetireEntry
@end

@interface MT8NRteContextObj : MT8NRteBase {
@public
    MT8NRteStats _stats;
}
@property (nonatomic) MT8RTContext rt;
@property (nonatomic) BOOL ownsRT;
@property (nonatomic, strong) NSMutableDictionary<NSNumber *, MT8NRtePipelineRecord *> *pipelines;
@property (nonatomic, strong) NSMutableSet<NSNumber *> *usedPipelineTokens;
@property (nonatomic, strong) NSMutableDictionary<NSNumber *, MT8NRteAccelRecord *> *accels;
@property (nonatomic, strong) NSMutableSet<NSNumber *> *usedAccelTokens;
@property (nonatomic, strong) NSMutableArray<MT8NRteAccelRetireEntry *> *retireEntries;
@property (nonatomic, strong) NSMutableSet<MT8NRteSbtTableObj *> *tables;
@property (nonatomic) uint64_t tableGeneration;
@property (nonatomic, copy) NSString *label;
@end
@implementation MT8NRteContextObj
@end

/* ------------------------------------------------------------------------- */
/* Global pointer-keyed registry (handle validation without dereferencing).   */
/* Lock order: never take gTERegLock while holding a context @synchronized.   */
/* ------------------------------------------------------------------------- */
static NSMutableDictionary *gTERegistry = nil;
static NSObject *gTERegLock = nil;

static void te_registry_init(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        gTERegistry = [NSMutableDictionary new];
        gTERegLock = [NSObject new];
    });
}

static int te_fail(char *err, size_t cap, int code, const char *fmt, ...) {
    if (err && cap) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(err, cap, fmt ? fmt : "error", ap);
        va_end(ap);
    }
    return code;
}

static const char *te_ns(NSString *s, const char *fallback) {
    const char *c = s.UTF8String;
    return c ? c : fallback;
}

static MT8NRteBase *te_lookup(void *handle, uint32_t kind) {
    if (!handle || !gTERegLock) return nil;
    NSValue *key = [NSValue valueWithPointer:handle];
    MT8NRteContextObj *rejCtx = nil;
    MT8NRteBase *found = nil;
    @synchronized (gTERegLock) {
        MT8NRteBase *o = gTERegistry[key];
        if (o && o.kind == kind && !o.destroyed && o.generation != 0) found = o;
        else if (o && o.kind == TE_KIND_CTX) rejCtx = (MT8NRteContextObj *)o;
        else if (o && o.ctx) rejCtx = o.ctx;
    }
    if (!found && rejCtx) {
        @synchronized (rejCtx) { rejCtx->_stats.rejected_invalid_handles++; }
    }
    return found;
}

static MT8NRteContextObj *te_ctx_from_handle(MT8NRteContext handle, char *err, size_t cap, const char *who) {
    te_registry_init();
    MT8NRteBase *o = te_lookup(handle, TE_KIND_CTX);
    if (!o) {
        te_fail(err, cap, MT8NRE_ERR_STATE, "%s: invalid MT8NRteContext handle", who);
        return nil;
    }
    return (MT8NRteContextObj *)o;
}

static MT8NRteSbtTableObj *te_table_from_handle(MT8NRteSbtTable handle, char *err, size_t cap, const char *who) {
    te_registry_init();
    if (!handle) {
        te_fail(err, cap, MT8NRE_ERR_INVALID, "%s: MT8NRteSbtTable handle is NULL", who);
        return nil;
    }
    MT8NRteBase *o = te_lookup(handle, TE_KIND_TABLE);
    if (!o) {
        te_fail(err, cap, MT8NRE_ERR_STATE, "%s: invalid or destroyed MT8NRteSbtTable handle", who);
        return nil;
    }
    return (MT8NRteSbtTableObj *)o;
}

static const char *te_region_name(uint32_t kind) {
    switch (kind) {
        case MT8NRE_SBT_REGION_RAYGEN: return "raygen";
        case MT8NRE_SBT_REGION_MISS: return "miss";
        case MT8NRE_SBT_REGION_HIT: return "hit";
        case MT8NRE_SBT_REGION_CALLABLE: return "callable";
        default: return "?";
    }
}

static uint32_t te_region_capacity(MT8NRteSbtTableObj *t, uint32_t kind) {
    switch (kind) {
        case MT8NRE_SBT_REGION_RAYGEN: return t.raygenCount;
        case MT8NRE_SBT_REGION_MISS: return t.missCount;
        case MT8NRE_SBT_REGION_HIT: return t.hitCount;
        case MT8NRE_SBT_REGION_CALLABLE: return t.callableCount;
        default: return 0;
    }
}

static uint64_t *te_user_data_array(MT8NRteSbtTableObj *t, uint32_t kind) {
    switch (kind) {
        case MT8NRE_SBT_REGION_RAYGEN: return t->_raygenUserData;
        case MT8NRE_SBT_REGION_MISS: return t->_missUserData;
        case MT8NRE_SBT_REGION_HIT: return t->_hitUserData;
        case MT8NRE_SBT_REGION_CALLABLE: return t->_callableUserData;
        default: return NULL;
    }
}

static void te_recompute_counts_locked(MT8NRteSbtTableObj *t) {
    uint32_t n = 0;
    for (uint32_t i = 0; i < MT8NRE_SBT_MAX_RAYGEN_RECORDS; i++) if (t->_raygenExplicit[i]) n++;
    t.raygenRecordsExplicit = n;
    n = 0;
    for (uint32_t i = 0; i < MT8NRE_SBT_MAX_MISS_RECORDS; i++) if (t->_missSet[i]) n++;
    t.missFunctionsSet = n;
    n = 0;
    for (uint32_t i = 0; i < MT8NRE_SBT_MAX_HIT_RECORDS; i++) if (t->_hitFuncSet[i]) n++;
    t.hitFunctionsSet = n;
    n = 0;
    for (uint32_t i = 0; i < MT8NRE_SBT_MAX_HIT_RECORDS; i++) if (t->_hitSigSet[i]) n++;
    t.hitSignaturesSet = n;
    n = 0;
    for (uint32_t i = 0; i < MT8NRE_SBT_MAX_CALLABLE_RECORDS; i++) if (t->_callableSet[i]) n++;
    t.callableFunctionsSet = n;
}

/* Finalize engine-side retire entries whose serial completed. Caller holds
 * @synchronized(ctx). Must not call te_lookup. */
static uint64_t te_reap_locked(MT8NRteContextObj *ctx) {
    uint64_t completed = mt8_rt_context_completed_serial(ctx.rt);
    uint64_t newly = 0;
    for (MT8NRteAccelRetireEntry *e in ctx.retireEntries) {
        if (!e.finalized && e.serial != 0 && e.serial <= completed) {
            e.finalized = YES;
            newly++;
        }
    }
    if (newly) {
        ctx->_stats.accels_finalized += newly;
        ctx->_stats.retired_pending = (ctx->_stats.retired_pending >= newly) ? (ctx->_stats.retired_pending - newly) : 0;
        ctx->_stats.retired_finalized += newly;
    }
    if (ctx.retireEntries.count > 512) {
        NSUInteger toRemove = ctx.retireEntries.count - 512;
        NSMutableIndexSet *idx = [NSMutableIndexSet indexSet];
        for (NSUInteger i = 0; i < ctx.retireEntries.count && toRemove > 0; i++) {
            if (ctx.retireEntries[i].finalized) { [idx addIndex:i]; toRemove--; }
        }
        if (idx.count) [ctx.retireEntries removeObjectsAtIndexes:idx];
    }
    return newly;
}

/* Reap both the B6 core (native AS residency removal/deallocation) and the
 * engine-side retire bookkeeping. */
static uint64_t te_reap(MT8NRteContextObj *ctx) {
    if (!ctx || !ctx.rt) return 0;
    mt8_rt_context_reap(ctx.rt, NULL);
    uint64_t newly = 0;
    @synchronized (ctx) { newly = te_reap_locked(ctx); }
    return newly;
}

/* ------------------------------------------------------------------------- */
/* Binding layout resolution                                                  */
/* ------------------------------------------------------------------------- */
static int te_resolve_layout(const MT8NRteBindingLayout *in, MT8NRteBindingLayout *out,
                             char *err, size_t err_cap) {
    MT8NRteBindingLayout l;
    memset(&l, 0, sizeof(l));
    if (in) {
        if (in->struct_size && in->struct_size != sizeof(MT8NRteBindingLayout))
            return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "binding layout struct_size mismatch (%u != %zu)",
                           in->struct_size, sizeof(MT8NRteBindingLayout));
        l = *in;
    }
    l.struct_size = (uint32_t)sizeof(MT8NRteBindingLayout);
    if (l.scene_buffer_index > 30)
        return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "layout.scene_buffer_index %u out of range (0..30)", l.scene_buffer_index);
    if (l.hit_table_buffer_index == 0) l.hit_table_buffer_index = 1;
    if (l.callable_table_buffer_index == 0) l.callable_table_buffer_index = 2;
    if (l.miss_table_buffer_index == 0) l.miss_table_buffer_index = 3;
    if (l.hit_table_buffer_index > 30)
        return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "layout.hit_table_buffer_index %u out of range (0..30)", l.hit_table_buffer_index);
    if (l.callable_table_buffer_index > 30)
        return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "layout.callable_table_buffer_index %u out of range (0..30)", l.callable_table_buffer_index);
    if (l.miss_table_buffer_index > 30)
        return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "layout.miss_table_buffer_index %u out of range (0..30)", l.miss_table_buffer_index);
    if (l.sbt_metadata_buffer_index > 30)
        return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "layout.sbt_metadata_buffer_index %u out of range (0 disables, 1..30 enabled)", l.sbt_metadata_buffer_index);
    const struct { uint32_t idx; const char *name; } slots[4] = {
        { l.scene_buffer_index, "scene_buffer_index" },
        { l.hit_table_buffer_index, "hit_table_buffer_index" },
        { l.callable_table_buffer_index, "callable_table_buffer_index" },
        { l.miss_table_buffer_index, "miss_table_buffer_index" },
    };
    for (int i = 0; i < 4; i++) {
        for (int j = i + 1; j < 4; j++) {
            if (slots[i].idx == slots[j].idx)
                return te_fail(err, err_cap, MT8NRE_ERR_INVALID,
                               "binding layout collision: %s and %s both use buffer index %u",
                               slots[i].name, slots[j].name, slots[i].idx);
        }
    }
    if (l.sbt_metadata_buffer_index != 0) {
        for (int i = 0; i < 4; i++) {
            if (slots[i].idx == l.sbt_metadata_buffer_index)
                return te_fail(err, err_cap, MT8NRE_ERR_INVALID,
                               "binding layout collision: sbt_metadata_buffer_index collides with %s at buffer index %u",
                               slots[i].name, slots[i].idx);
        }
    }
    *out = l;
    return MT8NRE_OK;
}

/* ------------------------------------------------------------------------- */
/* Context                                                                    */
/* ------------------------------------------------------------------------- */
int mt8nr_rtengine_context_create(MT8NRteContext *out, const MT8NRteContextDesc *desc,
                                  char *err, size_t err_cap) {
    te_registry_init();
    if (!out) return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "mt8nr_rtengine_context_create: out is NULL");
    *out = NULL;
    if (desc && desc->struct_size && desc->struct_size != sizeof(MT8NRteContextDesc))
        return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "context descriptor struct_size mismatch (%u != %zu)",
                       desc->struct_size, sizeof(MT8NRteContextDesc));
    @autoreleasepool {
        MT8RTContext rt = NULL;
        BOOL ownsRT = NO;
        if (desc && desc->rt_context) {
            MT8RTContextInfo ri;
            memset(&ri, 0, sizeof(ri));
            if (mt8_rt_context_query(desc->rt_context, &ri) != MT8_RT_OK)
                return te_fail(err, err_cap, MT8NRE_ERR_STATE, "desc->rt_context is not a valid MT8RTContext handle");
            rt = desc->rt_context;
            ownsRT = NO;
        } else {
            MT8RTContextDesc rd;
            memset(&rd, 0, sizeof(rd));
            rd.struct_size = (uint32_t)sizeof(rd);
            if (desc) {
                rd.device = desc->device;
                rd.queue = desc->queue;
                rd.residency_set = desc->residency_set;
                if (desc->device) rd.flags |= MT8_RT_CONTEXT_ATTACH_DEVICE;
                if (desc->queue) rd.flags |= MT8_RT_CONTEXT_ATTACH_QUEUE;
                if (desc->residency_set) rd.flags |= MT8_RT_CONTEXT_SHARED_RESIDENCY;
            }
            rd.label = (desc && desc->label && *desc->label) ? desc->label : "mt8-rtengine";
            int rc = mt8_rt_context_create(&rt, &rd, err, err_cap);
            if (rc != MT8_RT_OK) return rc;
            ownsRT = YES;
        }
        MT8NRteContextObj *ctx = [MT8NRteContextObj new];
        ctx.rt = rt;
        ctx.ownsRT = ownsRT;
        ctx.pipelines = [NSMutableDictionary new];
        ctx.usedPipelineTokens = [NSMutableSet new];
        ctx.accels = [NSMutableDictionary new];
        ctx.usedAccelTokens = [NSMutableSet new];
        ctx.retireEntries = [NSMutableArray new];
        ctx.tables = [NSMutableSet new];
        ctx.tableGeneration = 1;
        ctx.label = (desc && desc->label && *desc->label) ? @(desc->label) : @"mt8-rtengine";
        ctx->_stats.next_pipeline_generation = 1;
        ctx->_stats.next_accel_generation = 1;
        ctx->_stats.next_trace_sequence = 1;
        @synchronized (gTERegLock) {
            ctx.kind = TE_KIND_CTX;
            ctx.generation = 1;
            ctx.destroyed = NO;
            ctx.ctx = nil;
            gTERegistry[[NSValue valueWithPointer:(__bridge void *)ctx]] = ctx;
        }
        *out = (__bridge_retained void *)ctx;
        return MT8NRE_OK;
    }
}

int mt8nr_rtengine_context_create_standalone(MT8NRteContext *out, char *err, size_t err_cap) {
    return mt8nr_rtengine_context_create(out, NULL, err, err_cap);
}

static void te_table_remove_and_destroy(MT8NRteSbtTableObj *t) {
    if (!t) return;
    MT8NRteContextObj *ctx = t.ctx;
    @synchronized (gTERegLock) {
        if (t.destroyed) return;
        t.destroyed = YES;
        t.generation = 0;
        [gTERegistry removeObjectForKey:[NSValue valueWithPointer:(__bridge void *)t]];
    }
    if (ctx) {
        @synchronized (ctx) {
            [ctx.tables removeObject:t];
            MT8NRtePipelineRecord *prec = ctx.pipelines[@(t.pipelineToken)];
            if (prec && prec.defaultTable == t) prec.defaultTable = nil;
            ctx->_stats.sbt_tables_destroyed++;
            if (ctx->_stats.live_sbt_tables) ctx->_stats.live_sbt_tables--;
        }
    }
    if (t.hitTable) { mt8_rt_intersection_table_destroy(t.hitTable); t.hitTable = NULL; }
    if (t.callableTable) { mt8_rt_visible_table_destroy(t.callableTable); t.callableTable = NULL; }
    if (t.missTable) { mt8_rt_visible_table_destroy(t.missTable); t.missTable = NULL; }
    if (t.metadataBuffer) {
        if (ctx && ctx.rt) mt8_rt_context_remove_resident_buffer(ctx.rt, (__bridge void *)t.metadataBuffer, NULL, 0);
        t.metadataBuffer = nil;
    }
}

void mt8nr_rtengine_context_destroy(MT8NRteContext handle) {
    te_registry_init();
    if (!handle) return;
    MT8NRteContextObj *ctx = (MT8NRteContextObj *)te_lookup(handle, TE_KIND_CTX);
    if (!ctx) return;
    @autoreleasepool {
        @synchronized (gTERegLock) {
            ctx.destroyed = YES;
            ctx.generation = 0;
            [gTERegistry removeObjectForKey:[NSValue valueWithPointer:handle]];
        }
        /* 1. SBT tables (destroy native IFT/VFT + metadata buffers first). */
        NSArray<MT8NRteSbtTableObj *> *tables = nil;
        @synchronized (ctx) { tables = [ctx.tables allObjects]; }
        for (MT8NRteSbtTableObj *t in tables) te_table_remove_and_destroy(t);
        /* 2. Pipeline tokens (destroy owned libraries + native pipelines). */
        NSArray<MT8NRtePipelineRecord *> *pipes = nil;
        @synchronized (ctx) { pipes = [ctx.pipelines allValues]; [ctx.pipelines removeAllObjects]; }
        for (MT8NRtePipelineRecord *p in pipes) {
            if (p.ownedLibrary) { mt8_rt_library_destroy(p.ownedLibrary); p.ownedLibrary = NULL; }
            if (p.pipeline) { mt8_rt_pipeline_destroy(p.pipeline); p.pipeline = NULL; }
        }
        /* 3. Live acceleration-structure tokens: immediate destroy (context
         *    teardown assumes GPU idle; retire + wait for completion-safe use). */
        NSArray<MT8NRteAccelRecord *> *accs = nil;
        @synchronized (ctx) { accs = [ctx.accels allValues]; [ctx.accels removeAllObjects]; }
        for (MT8NRteAccelRecord *a in accs) {
            if (a.accel) { mt8_rt_accel_destroy(a.accel); a.accel = NULL; }
        }
        MT8RTContext rt = ctx.rt;
        BOOL owns = ctx.ownsRT;
        @synchronized (ctx) {
            [ctx.retireEntries removeAllObjects];
            [ctx.usedPipelineTokens removeAllObjects];
            [ctx.usedAccelTokens removeAllObjects];
            ctx.rt = NULL;
        }
        if (rt && owns) mt8_rt_context_destroy(rt);
        void *raw = handle;
        MT8NRteContextObj *tmp = (__bridge_transfer MT8NRteContextObj *)raw;
        (void)tmp;
    }
}

int mt8nr_rtengine_context_query(MT8NRteContext handle, MT8NRteContextInfo *out) {
    if (!out) return MT8NRE_ERR_INVALID;
    MT8NRteContextObj *ctx = te_ctx_from_handle(handle, NULL, 0, "mt8nr_rtengine_context_query");
    if (!ctx) return MT8NRE_ERR_STATE;
    MT8RTContextInfo ri;
    memset(&ri, 0, sizeof(ri));
    int rc = mt8_rt_context_query(ctx.rt, &ri);
    if (rc != MT8_RT_OK) return rc;
    memset(out, 0, sizeof(*out));
    out->device_registry_id = ri.device_registry_id;
    out->recommended_max_working_set_size = ri.recommended_max_working_set_size;
    out->timestamp_frequency_hz = ri.timestamp_frequency_hz;
    out->completed_serial = mt8_rt_context_completed_serial(ctx.rt);
    out->supports_raytracing = ri.supports_raytracing;
    out->supports_metal4 = ri.supports_metal4;
    out->owns_rt_context = ctx.ownsRT ? 1u : 0u;
    out->queue_is_attached = ri.queue_is_attached;
    out->residency_is_attached = ri.residency_is_attached;
    out->shared_residency_attached = ri.owns_residency ? 0u : 1u;
    @synchronized (ctx) {
        out->live_pipeline_tokens = (uint32_t)ctx.pipelines.count;
        out->live_accel_tokens = (uint32_t)ctx.accels.count;
        out->retired_pending = (uint32_t)ctx->_stats.retired_pending;
    }
    snprintf(out->device_name, sizeof(out->device_name), "%s", ri.device_name);
    snprintf(out->label, sizeof(out->label), "%s", te_ns(ctx.label, ""));
    return MT8NRE_OK;
}

int mt8nr_rtengine_context_stats(MT8NRteContext handle, MT8NRteStats *out) {
    if (!out) return MT8NRE_ERR_INVALID;
    MT8NRteContextObj *ctx = te_ctx_from_handle(handle, NULL, 0, "mt8nr_rtengine_context_stats");
    if (!ctx) return MT8NRE_ERR_STATE;
    @synchronized (ctx) { *out = ctx->_stats; }
    return MT8NRE_OK;
}

MT8RTContext mt8nr_rtengine_context_rt(MT8NRteContext handle) {
    MT8NRteContextObj *ctx = te_ctx_from_handle(handle, NULL, 0, "mt8nr_rtengine_context_rt");
    return ctx ? ctx.rt : NULL;
}

int mt8nr_rtengine_library_from_source(MT8NRteContext ctx, const char *msl, const char *label,
                                       MT8RTLibrary *out, char *err, size_t err_cap) {
    if (!ctx) return te_fail(err, err_cap, MT8NRE_ERR_STATE, "mt8nr_rtengine_library_from_source: invalid context");
    return mt8_rt_library_from_source(mt8nr_rtengine_context_rt(ctx), msl, label, out, err, err_cap);
}

int mt8nr_rtengine_library_from_file(MT8NRteContext ctx, const char *metallib_path,
                                     MT8RTLibrary *out, char *err, size_t err_cap) {
    if (!ctx) return te_fail(err, err_cap, MT8NRE_ERR_STATE, "mt8nr_rtengine_library_from_file: invalid context");
    return mt8_rt_library_from_file(mt8nr_rtengine_context_rt(ctx), metallib_path, out, err, err_cap);
}

int mt8nr_rtengine_library_wrap(MT8NRteContext ctx, void *mtl_library, const char *label,
                                MT8RTLibrary *out, char *err, size_t err_cap) {
    if (!ctx) return te_fail(err, err_cap, MT8NRE_ERR_STATE, "mt8nr_rtengine_library_wrap: invalid context");
    return mt8_rt_library_wrap(mt8nr_rtengine_context_rt(ctx), mtl_library, label, out, err, err_cap);
}

/* ------------------------------------------------------------------------- */
/* Engine RT pipeline tokens                                                  */
/* ------------------------------------------------------------------------- */
/* Build MT8NRtePipelineInfo from B6 pipeline info + optional engine descriptor. */
static void te_build_pipeline_info(MT8NRtePipelineInfo *info, uint64_t token, uint64_t generation,
                                   const MT8RTPipelineInfo *rti, const MT8NRteBindingLayout *layout,
                                   const MT8NRtePipelineDesc *desc, const char *kernelName,
                                   const char *label, uint64_t enginePipeline) {
    memset(info, 0, sizeof(*info));
    info->token = token;
    info->generation = generation;
    info->engine_pipeline = desc ? desc->engine_pipeline : enginePipeline;
    uint32_t flags = desc ? desc->flags : 0;
    if (rti->dynamic_linking) flags |= MT8NRE_PIPELINE_FLAG_DYNAMIC_LINKING;
    if (rti->legacy_linking) flags |= MT8NRE_PIPELINE_FLAG_LEGACY_LINKING;
    if (desc && desc->max_call_stack_depth > 0) flags |= MT8NRE_PIPELINE_FLAG_DYNAMIC_LINKING;
    if (!(flags & (MT8NRE_PIPELINE_FLAG_DYNAMIC_LINKING | MT8NRE_PIPELINE_FLAG_LEGACY_LINKING)))
        flags |= MT8NRE_PIPELINE_FLAG_STATIC_LINKING;
    info->flags = flags;
    info->dynamic_linking = rti->dynamic_linking;
    info->legacy_linking = rti->legacy_linking;
    info->linked_kernel_count = rti->linked_kernel_count;
    info->linked_intersection_count = rti->linked_intersection_count;
    info->linked_callable_count = rti->linked_callable_count;
    info->linked_private_count = rti->linked_private_count;
    info->linked_group_member_count = rti->linked_group_member_count;
    info->max_total_threads_per_threadgroup = rti->max_total_threads_per_threadgroup;
    info->thread_execution_width = rti->thread_execution_width;
    info->max_call_stack_depth = rti->max_call_stack_depth;
    info->requires_threadgroup_size = rti->requires_threadgroup_size;
    info->required_threads_per_threadgroup[0] = rti->required_threads_per_threadgroup[0];
    info->required_threads_per_threadgroup[1] = rti->required_threads_per_threadgroup[1];
    info->required_threads_per_threadgroup[2] = rti->required_threads_per_threadgroup[2];
    info->max_recursion_depth = rti->max_recursion_depth;
    info->max_triangle_stack_depth = rti->max_triangle_stack_depth;
    info->max_instance_stack_depth = rti->max_instance_stack_depth;
    info->payload_size = rti->payload_size;
    info->attribute_size = rti->attribute_size;
    if (desc) {
        info->shader_group_count = desc->shader_group_count;
        info->shader_group_handle_size = desc->shader_group_handle_size;
        info->shader_group_handle_alignment = desc->shader_group_handle_alignment;
        info->shader_group_base_alignment = desc->shader_group_base_alignment;
    }
    info->live = 1;
    info->live_sbt_tables = 0;
    info->layout = *layout;
    snprintf(info->kernel_name, sizeof(info->kernel_name), "%s", kernelName ? kernelName : "");
    snprintf(info->label, sizeof(info->label), "%s", label ? label : "");
}

static MT8NRtePipelineRecord *te_new_pipeline_record(MT8NRteContextObj *ctx, uint64_t token,
                                                     MT8RTPipeline pipe, MT8RTLibrary ownedLib,
                                                     const MT8NRteBindingLayout *layout,
                                                     const MT8NRtePipelineDesc *desc,
                                                     const char *label, int *out_rc,
                                                     char *err, size_t err_cap) {
    *out_rc = MT8NRE_OK;
    MT8RTPipelineInfo rti;
    memset(&rti, 0, sizeof(rti));
    int rc = mt8_rt_pipeline_info(pipe, &rti);
    if (rc != MT8_RT_OK) {
        *out_rc = te_fail(err, err_cap, MT8NRE_ERR_STATE, "new MT8RTPipeline handle failed info query (rc=%d)", rc);
        return nil;
    }
    char kname[128];
    kname[0] = 0;
    mt8_rt_pipeline_kernel_name(pipe, kname, sizeof(kname));
    const char *lbl = (label && *label) ? label : (kname[0] ? kname : "rt-pipeline");
    MT8NRtePipelineRecord *rec = [MT8NRtePipelineRecord new];
    rec.token = token;
    rec.enginePipeline = desc ? desc->engine_pipeline : 0;
    rec.pipeline = pipe;
    rec.ownedLibrary = ownedLib;
    uint64_t gen = 0;
    @synchronized (ctx) {
        if (ctx.pipelines[@(token)]) {
            *out_rc = te_fail(err, err_cap, MT8NRE_ERR_EXISTS, "pipeline token %llu is already registered", token);
            return nil;
        }
        BOOL reusedToken = [ctx.usedPipelineTokens containsObject:@(token)];
        gen = ctx->_stats.next_pipeline_generation++;
        rec.generation = gen;
        MT8NRtePipelineInfo built;
        te_build_pipeline_info(&built, token, gen, &rti, layout, desc, kname, lbl, rec.enginePipeline);
        rec.info = built;
        ctx.pipelines[@(token)] = rec;
        [ctx.usedPipelineTokens addObject:@(token)];
        ctx->_stats.live_pipeline_tokens++;
        if (reusedToken) ctx->_stats.pipeline_replacements++;
        if (desc) ctx->_stats.pipelines_registered++;
        else ctx->_stats.pipelines_registered_external++;
    }
    return rec;
}

int mt8nr_rtengine_create_pipeline(MT8NRteContext ctx_handle, uint64_t pipeline_token,
                                   const MT8NRtePipelineDesc *desc, MT8NRtePipelineInfo *out_info,
                                   char *err, size_t err_cap) {
    te_registry_init();
    if (out_info) memset(out_info, 0, sizeof(*out_info));
    if (!pipeline_token) return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "pipeline token must be non-zero");
    if (!desc) return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "pipeline descriptor is NULL");
    if (desc->struct_size && desc->struct_size != sizeof(MT8NRtePipelineDesc))
        return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "pipeline descriptor struct_size mismatch (%u != %zu)",
                       desc->struct_size, sizeof(MT8NRtePipelineDesc));
    if (!desc->kernel_name || !*desc->kernel_name)
        return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "pipeline descriptor kernel_name is empty");
    if (!desc->rt_library && !desc->mtl_library)
        return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "pipeline descriptor needs rt_library or mtl_library");
    uint32_t f = desc->flags;
    const uint32_t known = MT8NRE_PIPELINE_FLAG_STATIC_LINKING | MT8NRE_PIPELINE_FLAG_DYNAMIC_LINKING |
                           MT8NRE_PIPELINE_FLAG_SUPPORT_BINARY_LINKING |
                           MT8NRE_PIPELINE_FLAG_SUPPORT_INDIRECT_COMMAND_BUFFERS |
                           MT8NRE_PIPELINE_FLAG_LEGACY_LINKING;
    if (f & ~known) return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "pipeline descriptor has unknown flags 0x%x", f & ~known);
    BOOL stat = (f & MT8NRE_PIPELINE_FLAG_STATIC_LINKING) != 0;
    BOOL dyn = (f & MT8NRE_PIPELINE_FLAG_DYNAMIC_LINKING) != 0;
    BOOL leg = (f & MT8NRE_PIPELINE_FLAG_LEGACY_LINKING) != 0;
    if ((stat && dyn) || (stat && leg) || (dyn && leg))
        return te_fail(err, err_cap, MT8NRE_ERR_INVALID,
                       "conflicting pipeline linking flags: static=%d dynamic=%d legacy=%d (select one path)",
                       stat ? 1 : 0, dyn ? 1 : 0, leg ? 1 : 0);
    if (desc->intersection_function_count && !desc->intersection_function_names)
        return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "intersection_function_names is NULL with count %u", desc->intersection_function_count);
    if (desc->callable_function_count && !desc->callable_function_names)
        return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "callable_function_names is NULL with count %u", desc->callable_function_count);
    if (desc->private_function_count && !desc->private_function_names)
        return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "private_function_names is NULL with count %u", desc->private_function_count);
    if (desc->group_count && (!desc->group_names || !desc->group_function_names || !desc->group_function_counts))
        return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "pipeline group arrays are incomplete");
    MT8NRteBindingLayout layout;
    int lrc = te_resolve_layout(&desc->layout, &layout, err, err_cap);
    if (lrc != MT8NRE_OK) return lrc;
    MT8NRteContextObj *ctx = te_ctx_from_handle(ctx_handle, err, err_cap, "mt8nr_rtengine_create_pipeline");
    if (!ctx) return MT8NRE_ERR_STATE;
    @synchronized (ctx) {
        if (ctx.pipelines[@(pipeline_token)])
            return te_fail(err, err_cap, MT8NRE_ERR_EXISTS, "pipeline token %llu is already registered", pipeline_token);
    }
    @autoreleasepool {
        MT8RTLibrary rtLib = desc->rt_library;
        MT8RTLibrary ownedLib = NULL;
        if (!rtLib && desc->mtl_library) {
            int wrc = mt8_rt_library_wrap(ctx.rt, desc->mtl_library,
                                          (desc->label && *desc->label) ? desc->label : "engine-rt-mtl-library",
                                          &ownedLib, err, err_cap);
            if (wrc != MT8_RT_OK) return wrc;
            rtLib = ownedLib;
        }
        MT8RTPipelineDesc rd;
        memset(&rd, 0, sizeof(rd));
        rd.struct_size = (uint32_t)sizeof(rd);
        if (f & MT8NRE_PIPELINE_FLAG_SUPPORT_BINARY_LINKING) rd.flags |= MT8_RT_PIPELINE_FLAG_SUPPORT_BINARY_LINKING;
        if (f & MT8NRE_PIPELINE_FLAG_SUPPORT_INDIRECT_COMMAND_BUFFERS) rd.flags |= MT8_RT_PIPELINE_FLAG_SUPPORT_INDIRECT_COMMAND_BUFFERS;
        if (dyn) rd.flags |= MT8_RT_PIPELINE_FLAG_DYNAMIC_LINKING;
        if (leg) rd.flags |= MT8_RT_PIPELINE_FLAG_LEGACY_LINKING;
        rd.library = rtLib;
        rd.kernel_name = desc->kernel_name;
        rd.intersection_function_names = desc->intersection_function_names;
        rd.intersection_function_count = desc->intersection_function_count;
        rd.callable_function_names = desc->callable_function_names;
        rd.callable_function_count = desc->callable_function_count;
        rd.private_function_names = desc->private_function_names;
        rd.private_function_count = desc->private_function_count;
        rd.group_names = desc->group_names;
        rd.group_function_names = desc->group_function_names;
        rd.group_function_counts = desc->group_function_counts;
        rd.group_count = desc->group_count;
        rd.max_call_stack_depth = desc->max_call_stack_depth;
        rd.max_total_threads_per_threadgroup = desc->max_total_threads_per_threadgroup;
        rd.required_threads_per_threadgroup[0] = desc->required_threads_per_threadgroup[0];
        rd.required_threads_per_threadgroup[1] = desc->required_threads_per_threadgroup[1];
        rd.required_threads_per_threadgroup[2] = desc->required_threads_per_threadgroup[2];
        rd.threadgroup_size_is_multiple_of_execution_width = desc->threadgroup_size_is_multiple_of_execution_width;
        rd.max_recursion_depth = desc->max_recursion_depth;
        rd.max_triangle_stack_depth = desc->max_triangle_stack_depth;
        rd.max_instance_stack_depth = desc->max_instance_stack_depth;
        rd.payload_size = desc->payload_size;
        rd.attribute_size = desc->attribute_size;
        rd.label = (desc->label && *desc->label) ? desc->label : desc->kernel_name;
        MT8RTPipeline pipe = NULL;
        int rc = mt8_rt_pipeline_create(ctx.rt, &rd, &pipe, err, err_cap);
        if (rc != MT8_RT_OK) {
            if (ownedLib) mt8_rt_library_destroy(ownedLib);
            return rc;
        }
        int nrc = MT8NRE_OK;
        MT8NRtePipelineRecord *rec = te_new_pipeline_record(ctx, pipeline_token, pipe, ownedLib, &layout,
                                                            desc, rd.label, &nrc, err, err_cap);
        if (!rec) {
            if (ownedLib) mt8_rt_library_destroy(ownedLib);
            mt8_rt_pipeline_destroy(pipe);
            return nrc;
        }
        if (out_info) *out_info = rec.info;
        return MT8NRE_OK;
    }
}

int mt8nr_rtengine_register_pipeline(MT8NRteContext ctx_handle, uint64_t pipeline_token,
                                     MT8RTPipeline pipeline, const MT8NRteBindingLayout *layout,
                                     const char *label, MT8NRtePipelineInfo *out_info,
                                     char *err, size_t err_cap) {
    te_registry_init();
    if (out_info) memset(out_info, 0, sizeof(*out_info));
    if (!pipeline_token) return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "pipeline token must be non-zero");
    if (!pipeline) return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "MT8RTPipeline handle is NULL");
    MT8NRteBindingLayout resolved;
    int lrc = te_resolve_layout(layout, &resolved, err, err_cap);
    if (lrc != MT8NRE_OK) return lrc;
    MT8NRteContextObj *ctx = te_ctx_from_handle(ctx_handle, err, err_cap, "mt8nr_rtengine_register_pipeline");
    if (!ctx) return MT8NRE_ERR_STATE;
    if (!mt8_rt_pipeline_belongs_to(pipeline, ctx.rt))
        return te_fail(err, err_cap, MT8NRE_ERR_STATE, "MT8RTPipeline handle is invalid or belongs to a different RT context");
    @synchronized (ctx) {
        if (ctx.pipelines[@(pipeline_token)])
            return te_fail(err, err_cap, MT8NRE_ERR_EXISTS, "pipeline token %llu is already registered", pipeline_token);
        /* If the token was seen before this is a re-registration; count it. */
    }
    int nrc = MT8NRE_OK;
    MT8NRtePipelineRecord *rec = te_new_pipeline_record(ctx, pipeline_token, pipeline, NULL, &resolved,
                                                        NULL, label, &nrc, err, err_cap);
    if (!rec) return nrc;
    if (out_info) *out_info = rec.info;
    return MT8NRE_OK;
}

int mt8nr_rtengine_unregister_pipeline(MT8NRteContext ctx_handle, uint64_t pipeline_token,
                                       char *err, size_t err_cap) {
    te_registry_init();
    MT8NRteContextObj *ctx = te_ctx_from_handle(ctx_handle, err, err_cap, "mt8nr_rtengine_unregister_pipeline");
    if (!ctx) return MT8NRE_ERR_STATE;
    MT8NRtePipelineRecord *rec = nil;
    BOOL wasKnown = NO;
    @synchronized (ctx) {
        rec = ctx.pipelines[@(pipeline_token)];
        if (rec) {
            [ctx.pipelines removeObjectForKey:@(pipeline_token)];
            ctx->_stats.pipelines_unregistered++;
            if (ctx->_stats.live_pipeline_tokens) ctx->_stats.live_pipeline_tokens--;
        } else {
            wasKnown = [ctx.usedPipelineTokens containsObject:@(pipeline_token)];
        }
    }
    if (!rec) {
        if (wasKnown)
            return te_fail(err, err_cap, MT8NRE_ERR_NOT_FOUND, "pipeline token %llu was already unregistered", pipeline_token);
        return te_fail(err, err_cap, MT8NRE_ERR_NOT_FOUND, "pipeline token %llu is not registered", pipeline_token);
    }
    if (rec.ownedLibrary) { mt8_rt_library_destroy(rec.ownedLibrary); rec.ownedLibrary = NULL; }
    if (rec.pipeline) { mt8_rt_pipeline_destroy(rec.pipeline); rec.pipeline = NULL; }
    return MT8NRE_OK;
}

int mt8nr_rtengine_pipeline_info(MT8NRteContext ctx_handle, uint64_t pipeline_token,
                                 MT8NRtePipelineInfo *out) {
    if (!out) return MT8NRE_ERR_INVALID;
    MT8NRteContextObj *ctx = te_ctx_from_handle(ctx_handle, NULL, 0, "mt8nr_rtengine_pipeline_info");
    if (!ctx) return MT8NRE_ERR_STATE;
    @synchronized (ctx) {
        MT8NRtePipelineRecord *rec = ctx.pipelines[@(pipeline_token)];
        if (!rec) return MT8NRE_ERR_NOT_FOUND;
        *out = rec.info;
        out->live = 1;
        uint32_t n = 0;
        for (MT8NRteSbtTableObj *t in ctx.tables) {
            if (t.pipelineToken == pipeline_token && t.pipelineGeneration == rec.generation) n++;
        }
        out->live_sbt_tables = n;
    }
    return MT8NRE_OK;
}

int mt8nr_rtengine_pipeline_function_handle(MT8NRteContext ctx_handle, uint64_t pipeline_token,
                                            const char *name, MT8RTFunctionHandle *out,
                                            char *err, size_t err_cap) {
    te_registry_init();
    if (out) *out = NULL;
    if (!out) return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "mt8nr_rtengine_pipeline_function_handle: out is NULL");
    if (!name || !*name) return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "function name is empty");
    MT8NRteContextObj *ctx = te_ctx_from_handle(ctx_handle, err, err_cap, "mt8nr_rtengine_pipeline_function_handle");
    if (!ctx) return MT8NRE_ERR_STATE;
    @synchronized (ctx) {
        MT8NRtePipelineRecord *rec = ctx.pipelines[@(pipeline_token)];
        if (!rec) return te_fail(err, err_cap, MT8NRE_ERR_NOT_FOUND, "pipeline token %llu is not registered", pipeline_token);
        ctx->_stats.pipeline_handle_queries++;
        return mt8_rt_pipeline_get_function_handle(rec.pipeline, name, out, err, err_cap);
    }
}

int mt8nr_rtengine_pipeline_linked_function_count(MT8NRteContext ctx_handle, uint64_t pipeline_token) {
    te_registry_init();
    MT8NRteContextObj *ctx = te_ctx_from_handle(ctx_handle, NULL, 0, "mt8nr_rtengine_pipeline_linked_function_count");
    if (!ctx) return 0;
    @synchronized (ctx) {
        MT8NRtePipelineRecord *rec = ctx.pipelines[@(pipeline_token)];
        return rec ? (int)mt8_rt_pipeline_linked_function_count(rec.pipeline) : 0;
    }
}

int mt8nr_rtengine_pipeline_linked_function_info(MT8NRteContext ctx_handle, uint64_t pipeline_token,
                                                 uint32_t index, char *name_out, size_t name_cap,
                                                 uint32_t *kind_out) {
    te_registry_init();
    MT8NRteContextObj *ctx = te_ctx_from_handle(ctx_handle, NULL, 0, "mt8nr_rtengine_pipeline_linked_function_info");
    if (!ctx) return MT8NRE_ERR_STATE;
    @synchronized (ctx) {
        MT8NRtePipelineRecord *rec = ctx.pipelines[@(pipeline_token)];
        if (!rec) return MT8NRE_ERR_NOT_FOUND;
        return mt8_rt_pipeline_linked_function_info(rec.pipeline, index, name_out, name_cap, kind_out);
    }
}

/* ------------------------------------------------------------------------- */
/* Acceleration-structure tokens                                              */
/* ------------------------------------------------------------------------- */
static int te_retire_accel_record(MT8NRteContextObj *ctx, MT8NRteAccelRecord *rec,
                                  uint64_t *out_serial, char *err, size_t err_cap) {
    uint64_t serial = 0;
    int rc = mt8_rt_accel_retire(rec.accel, &serial);
    if (rc != MT8_RT_OK)
        return te_fail(err, err_cap, MT8NRE_ERR_STATE, "native retire failed for accel token %llu (rc=%d)",
                       rec.token, rc);
    rec.accel = NULL; /* consumed by retire */
    MT8NRteAccelRetireEntry *e = [MT8NRteAccelRetireEntry new];
    e.token = rec.token;
    e.generation = rec.generation;
    e.serial = serial;
    e.kind = rec.kind;
    e.label = rec.label;
    uint64_t completed = mt8_rt_context_completed_serial(ctx.rt);
    @synchronized (ctx) {
        if (serial == 0 || completed >= serial) {
            e.finalized = YES;
            ctx->_stats.accels_finalized++;
            ctx->_stats.retired_finalized++;
        } else {
            e.finalized = NO;
            ctx->_stats.retired_pending++;
        }
        [ctx.retireEntries addObject:e];
        ctx->_stats.accels_retired++;
        te_reap_locked(ctx);
    }
    if (out_serial) *out_serial = serial;
    return MT8NRE_OK;
}

int mt8nr_rtengine_register_accel(MT8NRteContext ctx_handle, uint64_t accel_token, MT8RTAccel accel,
                                  uint32_t flags, char *err, size_t err_cap) {
    te_registry_init();
    if (!accel_token) return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "accel token must be non-zero");
    if (!accel) return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "MT8RTAccel handle is NULL");
    if (flags & ~MT8NRE_ACCEL_REGISTER_REPLACE)
        return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "unknown accel registration flags 0x%x", flags & ~MT8NRE_ACCEL_REGISTER_REPLACE);
    MT8NRteContextObj *ctx = te_ctx_from_handle(ctx_handle, err, err_cap, "mt8nr_rtengine_register_accel");
    if (!ctx) return MT8NRE_ERR_STATE;
    if (!mt8_rt_accel_belongs_to(accel, ctx.rt))
        return te_fail(err, err_cap, MT8NRE_ERR_STATE, "MT8RTAccel handle is invalid or belongs to a different RT context");
    int kind = mt8_rt_accel_kind(accel);
    if (kind != MT8_RT_ACCEL_KIND_BLAS && kind != MT8_RT_ACCEL_KIND_TLAS)
        return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "MT8RTAccel handle has no BLAS/TLAS kind (kind=%d)", kind);
    uint64_t allocated = mt8_rt_accel_size(accel);
    MT8RTBuildSizes sizes;
    memset(&sizes, 0, sizeof(sizes));
    mt8_rt_accel_sizes_used(accel, &sizes);
    uint64_t rid = mt8_rt_accel_gpu_resource_id(accel);
    MT8NRteAccelRecord *old = nil;
    BOOL reusedToken = NO;
    @synchronized (ctx) {
        old = ctx.accels[@(accel_token)];
        if (old && !(flags & MT8NRE_ACCEL_REGISTER_REPLACE))
            return te_fail(err, err_cap, MT8NRE_ERR_EXISTS,
                           "accel token %llu is already registered (generation %llu); unregister it or pass MT8NRE_ACCEL_REGISTER_REPLACE",
                           accel_token, (unsigned long long)old.generation);
        reusedToken = (old != nil) || [ctx.usedAccelTokens containsObject:@(accel_token)];
    }
    if (old) {
        uint64_t retireSerial = 0;
        int rrc = te_retire_accel_record(ctx, old, &retireSerial, err, err_cap);
        if (rrc != MT8NRE_OK) return rrc;
        @synchronized (ctx) {
            if (ctx.accels[@(accel_token)] == old) [ctx.accels removeObjectForKey:@(accel_token)];
            ctx->_stats.accels_replaced++;
            if (ctx->_stats.live_accel_tokens) ctx->_stats.live_accel_tokens--;
        }
    }
    MT8NRteAccelRecord *rec = [MT8NRteAccelRecord new];
    rec.token = accel_token;
    rec.kind = (uint32_t)kind;
    rec.flags = flags;
    rec.accel = accel;
    rec.sizeBytes = sizes.acceleration_structure_size ? sizes.acceleration_structure_size : allocated;
    rec.allocatedSizeBytes = allocated;
    rec.buildScratchBytes = sizes.build_scratch_size;
    rec.refitScratchBytes = sizes.refit_scratch_size;
    rec.label = [NSString stringWithFormat:@"%@:%llu", kind == MT8_RT_ACCEL_KIND_TLAS ? @"tlas" : @"blas", (unsigned long long)rid];
    @synchronized (ctx) {
        if (ctx.accels[@(accel_token)])
            return te_fail(err, err_cap, MT8NRE_ERR_EXISTS, "accel token %llu is already registered", accel_token);
        rec.generation = ctx->_stats.next_accel_generation++;
        ctx.accels[@(accel_token)] = rec;
        [ctx.usedAccelTokens addObject:@(accel_token)];
        ctx->_stats.accels_registered++;
        ctx->_stats.live_accel_tokens++;
        if (reusedToken) ctx->_stats.accel_tokens_reused++;
    }
    return MT8NRE_OK;
}

int mt8nr_rtengine_unregister_accel(MT8NRteContext ctx_handle, uint64_t accel_token,
                                    uint64_t *out_retire_serial, char *err, size_t err_cap) {
    te_registry_init();
    if (out_retire_serial) *out_retire_serial = 0;
    MT8NRteContextObj *ctx = te_ctx_from_handle(ctx_handle, err, err_cap, "mt8nr_rtengine_unregister_accel");
    if (!ctx) return MT8NRE_ERR_STATE;
    MT8NRteAccelRecord *rec = nil;
    @synchronized (ctx) {
        rec = ctx.accels[@(accel_token)];
        if (!rec) return te_fail(err, err_cap, MT8NRE_ERR_NOT_FOUND, "accel token %llu is not registered", accel_token);
        [ctx.accels removeObjectForKey:@(accel_token)];
        if (ctx->_stats.live_accel_tokens) ctx->_stats.live_accel_tokens--;
    }
    int rc = te_retire_accel_record(ctx, rec, out_retire_serial, err, err_cap);
    if (rc != MT8NRE_OK) {
        /* Native retire failed: put the token back so the handle is not lost. */
        @synchronized (ctx) {
            ctx.accels[@(accel_token)] = rec;
            ctx->_stats.live_accel_tokens++;
        }
        return rc;
    }
    te_reap(ctx);
    return MT8NRE_OK;
}

int mt8nr_rtengine_accel_info(MT8NRteContext ctx_handle, uint64_t accel_token, MT8NRteAccelInfo *out) {
    if (!out) return MT8NRE_ERR_INVALID;
    MT8NRteContextObj *ctx = te_ctx_from_handle(ctx_handle, NULL, 0, "mt8nr_rtengine_accel_info");
    if (!ctx) return MT8NRE_ERR_STATE;
    MT8NRteAccelRecord *rec = nil;
    @synchronized (ctx) { rec = ctx.accels[@(accel_token)]; if (rec) { /* keep strong ref */ } }
    if (!rec) return MT8NRE_ERR_NOT_FOUND;
    memset(out, 0, sizeof(*out));
    out->token = rec.token;
    out->generation = rec.generation;
    out->gpu_resource_id = rec.accel ? mt8_rt_accel_gpu_resource_id(rec.accel) : 0;
    out->size_bytes = rec.sizeBytes;
    out->allocated_size_bytes = rec.allocatedSizeBytes;
    out->build_scratch_bytes = rec.buildScratchBytes;
    out->refit_scratch_bytes = rec.refitScratchBytes;
    out->kind = rec.kind;
    out->state = MT8NRE_RETIRE_STATE_LIVE;
    out->flags = rec.flags;
    snprintf(out->label, sizeof(out->label), "%s", te_ns(rec.label, ""));
    return MT8NRE_OK;
}

int mt8nr_rtengine_accel_generation_state(MT8NRteContext ctx_handle, uint64_t generation,
                                          MT8NRteAccelRetireInfo *out) {
    if (!out) return MT8NRE_ERR_INVALID;
    MT8NRteContextObj *ctx = te_ctx_from_handle(ctx_handle, NULL, 0, "mt8nr_rtengine_accel_generation_state");
    if (!ctx) return MT8NRE_ERR_STATE;
    memset(out, 0, sizeof(*out));
    out->state = MT8NRE_RETIRE_STATE_UNKNOWN;
    if (!generation) return MT8NRE_ERR_INVALID;
    @synchronized (ctx) {
        te_reap_locked(ctx);
        for (MT8NRteAccelRecord *rec in ctx.accels.allValues) {
            if (rec.generation == generation) {
                out->token = rec.token;
                out->generation = rec.generation;
                out->retire_serial = 0;
                out->kind = rec.kind;
                out->state = MT8NRE_RETIRE_STATE_LIVE;
                snprintf(out->label, sizeof(out->label), "%s", te_ns(rec.label, ""));
                return MT8NRE_OK;
            }
        }
        for (MT8NRteAccelRetireEntry *e in ctx.retireEntries) {
            if (e.generation == generation) {
                out->token = e.token;
                out->generation = e.generation;
                out->retire_serial = e.serial;
                out->kind = e.kind;
                out->state = e.finalized ? MT8NRE_RETIRE_STATE_FINALIZED : MT8NRE_RETIRE_STATE_PENDING;
                snprintf(out->label, sizeof(out->label), "%s", te_ns(e.label, ""));
                return MT8NRE_OK;
            }
        }
    }
    return MT8NRE_ERR_NOT_FOUND;
}

/* ------------------------------------------------------------------------- */
/* Completion / feedback                                                      */
/* ------------------------------------------------------------------------- */
int mt8nr_rtengine_note_commit(MT8NRteContext ctx_handle, uint64_t *out_serial,
                               char *err, size_t err_cap) {
    te_registry_init();
    if (out_serial) *out_serial = 0;
    MT8NRteContextObj *ctx = te_ctx_from_handle(ctx_handle, err, err_cap, "mt8nr_rtengine_note_commit");
    if (!ctx) return MT8NRE_ERR_STATE;
    uint64_t serial = 0;
    int rc = mt8_rt_context_note_commit(ctx.rt, &serial);
    if (rc != MT8_RT_OK) return te_fail(err, err_cap, rc, "note_commit failed (rc=%d)", rc);
    @synchronized (ctx) { ctx->_stats.commits_noted++; }
    te_reap(ctx);
    if (out_serial) *out_serial = serial;
    return MT8NRE_OK;
}

int mt8nr_rtengine_commit_feedback(MT8NRteContext ctx_handle, uint64_t serial,
                                   double *out_gpu_start_s, double *out_gpu_end_s,
                                   char *err, size_t err_cap) {
    te_registry_init();
    MT8NRteContextObj *ctx = te_ctx_from_handle(ctx_handle, err, err_cap, "mt8nr_rtengine_commit_feedback");
    if (!ctx) return MT8NRE_ERR_STATE;
    @synchronized (ctx) { ctx->_stats.feedback_queries++; }
    return mt8_rt_context_commit_feedback(ctx.rt, serial, out_gpu_start_s, out_gpu_end_s, err, err_cap);
}

int mt8nr_rtengine_wait_serial(MT8NRteContext ctx_handle, uint64_t serial, uint64_t timeout_ms,
                               char *err, size_t err_cap) {
    te_registry_init();
    MT8NRteContextObj *ctx = te_ctx_from_handle(ctx_handle, err, err_cap, "mt8nr_rtengine_wait_serial");
    if (!ctx) return MT8NRE_ERR_STATE;
    int rc = mt8_rt_context_wait_serial(ctx.rt, serial, timeout_ms);
    te_reap(ctx);
    if (rc == MT8_RT_ERR_TIMEOUT)
        return te_fail(err, err_cap, MT8NRE_ERR_TIMEOUT, "retire serial %llu did not complete within %llu ms",
                       (unsigned long long)serial, (unsigned long long)timeout_ms);
    return rc == MT8_RT_OK ? MT8NRE_OK : rc;
}

int mt8nr_rtengine_reap(MT8NRteContext ctx_handle, uint64_t *out_reaped, char *err, size_t err_cap) {
    te_registry_init();
    if (out_reaped) *out_reaped = 0;
    MT8NRteContextObj *ctx = te_ctx_from_handle(ctx_handle, err, err_cap, "mt8nr_rtengine_reap");
    if (!ctx) return MT8NRE_ERR_STATE;
    uint64_t newly = te_reap(ctx);
    if (out_reaped) *out_reaped = newly;
    return MT8NRE_OK;
}

uint64_t mt8nr_rtengine_completed_serial(MT8NRteContext handle) {
    MT8NRteContextObj *ctx = te_ctx_from_handle(handle, NULL, 0, "mt8nr_rtengine_completed_serial");
    return ctx ? mt8_rt_context_completed_serial(ctx.rt) : 0;
}

/* ------------------------------------------------------------------------- */
/* SBT tables                                                                 */
/* ------------------------------------------------------------------------- */
static void te_table_init_overrides(MT8NRteSbtTableObj *t) {
    t.raygenHitOverride = [NSMutableArray new];
    t.raygenCallableOverride = [NSMutableArray new];
    t.raygenMissOverride = [NSMutableArray new];
    for (uint32_t i = 0; i < t.raygenCount; i++) {
        [t.raygenHitOverride addObject:[NSNull null]];
        [t.raygenCallableOverride addObject:[NSNull null]];
        [t.raygenMissOverride addObject:[NSNull null]];
    }
}

int mt8nr_rtengine_sbt_table_create(MT8NRteContext ctx_handle, const MT8NRteSbtTableDesc *desc,
                                    MT8NRteSbtTable *out, char *err, size_t err_cap) {
    te_registry_init();
    if (out) *out = NULL;
    if (!out) return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "mt8nr_rtengine_sbt_table_create: out is NULL");
    if (!desc) return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "SBT table descriptor is NULL");
    if (desc->struct_size && desc->struct_size != sizeof(MT8NRteSbtTableDesc))
        return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "SBT table descriptor struct_size mismatch (%u != %zu)",
                       desc->struct_size, sizeof(MT8NRteSbtTableDesc));
    if (!desc->pipeline_token) return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "SBT table descriptor pipeline_token is 0");
    if (desc->flags & ~MT8NRE_SBT_FLAG_NO_DEFAULT)
        return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "unknown SBT table flags 0x%x", desc->flags & ~MT8NRE_SBT_FLAG_NO_DEFAULT);
    uint32_t raygenCount = desc->raygen_count ? desc->raygen_count : 1;
    if (raygenCount > MT8NRE_SBT_MAX_RAYGEN_RECORDS)
        return te_fail(err, err_cap, MT8NRE_ERR_LIMIT, "raygen_count %u exceeds %u", raygenCount, MT8NRE_SBT_MAX_RAYGEN_RECORDS);
    if (desc->miss_count > MT8NRE_SBT_MAX_MISS_RECORDS)
        return te_fail(err, err_cap, MT8NRE_ERR_LIMIT, "miss_count %u exceeds %u", desc->miss_count, MT8NRE_SBT_MAX_MISS_RECORDS);
    if (desc->hit_count > MT8NRE_SBT_MAX_HIT_RECORDS)
        return te_fail(err, err_cap, MT8NRE_ERR_LIMIT, "hit_count %u exceeds %u", desc->hit_count, MT8NRE_SBT_MAX_HIT_RECORDS);
    if (desc->callable_count > MT8NRE_SBT_MAX_CALLABLE_RECORDS)
        return te_fail(err, err_cap, MT8NRE_ERR_LIMIT, "callable_count %u exceeds %u", desc->callable_count, MT8NRE_SBT_MAX_CALLABLE_RECORDS);
    uint32_t iftCount = desc->hit_table_function_count ? desc->hit_table_function_count : desc->hit_count;
    if (iftCount > MT8NRE_SBT_MAX_HIT_RECORDS)
        return te_fail(err, err_cap, MT8NRE_ERR_LIMIT, "hit_table_function_count %u exceeds %u", iftCount, MT8NRE_SBT_MAX_HIT_RECORDS);
    if (iftCount < desc->hit_count)
        return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "hit_table_function_count %u must be >= hit_count %u", iftCount, desc->hit_count);
    uint32_t defaultSig = desc->default_hit_signature ? desc->default_hit_signature : MT8NRE_SBT_IF_SIGNATURE_DEFAULT;
    MT8NRteContextObj *ctx = te_ctx_from_handle(ctx_handle, err, err_cap, "mt8nr_rtengine_sbt_table_create");
    if (!ctx) return MT8NRE_ERR_STATE;
    MT8NRtePipelineRecord *prec = nil;
    @synchronized (ctx) { prec = ctx.pipelines[@(desc->pipeline_token)]; }
    if (!prec)
        return te_fail(err, err_cap, MT8NRE_ERR_NOT_FOUND,
                       "pipeline token %llu is not registered; create/register the RT pipeline before its SBT table",
                       desc->pipeline_token);
    if (desc->expected_pipeline_generation && desc->expected_pipeline_generation != prec.generation) {
        @synchronized (ctx) { ctx->_stats.stale_generation_rejects++; }
        return te_fail(err, err_cap, MT8NRE_ERR_STALE, "pipeline token %llu live generation %llu != expected %llu",
                       desc->pipeline_token, (unsigned long long)prec.generation,
                       (unsigned long long)desc->expected_pipeline_generation);
    }
    @autoreleasepool {
        MT8RTIntersectionTable hitTable = NULL;
        MT8RTVisibleTable callableTable = NULL, missTable = NULL;
        id<MTLBuffer> metaBuf = nil;
        BOOL metaResident = NO;
        int rc = MT8NRE_OK;
        MT8NRteSbtTableObj *t = nil;
        if (iftCount > 0) {
            rc = mt8_rt_intersection_table_create(prec.pipeline, iftCount, &hitTable, err, err_cap);
            if (rc != MT8_RT_OK) return rc;
            for (uint32_t i = 0; i < iftCount; i++) {
                rc = mt8_rt_intersection_table_set_opaque_triangle_signature(hitTable, i, defaultSig);
                if (rc != MT8_RT_OK) {
                    te_fail(err, err_cap, MT8NRE_ERR_METAL, "failed to initialize opaque-triangle signature at hit entry %u (rc=%d)", i, rc);
                    goto fail;
                }
            }
        }
        if (desc->callable_count > 0) {
            rc = mt8_rt_visible_table_create(prec.pipeline, desc->callable_count, &callableTable, err, err_cap);
            if (rc != MT8_RT_OK) goto fail;
        }
        if (desc->miss_count > 0) {
            rc = mt8_rt_visible_table_create(prec.pipeline, desc->miss_count, &missTable, err, err_cap);
            if (rc != MT8_RT_OK) goto fail;
        }
        {
            id<MTLDevice> dev = (__bridge id<MTLDevice>)mt8_rt_context_mtl_device(ctx.rt);
            NSUInteger metaLen = (NSUInteger)sizeof(MT8NRteSbtMetadata) * MT8NRE_SBT_METADATA_SLOTS;
            metaBuf = [dev newBufferWithLength:metaLen options:MTLResourceStorageModeShared];
            if (!metaBuf) {
                rc = te_fail(err, err_cap, MT8NRE_ERR_METAL, "Metal could not allocate SBT metadata buffer (%lu bytes)", (unsigned long)metaLen);
                goto fail;
            }
            metaBuf.label = @"MT8 engine SBT metadata ring";
            memset(metaBuf.contents, 0, metaLen);
            rc = mt8_rt_context_add_resident_buffer(ctx.rt, (__bridge void *)metaBuf, err, err_cap);
            if (rc != MT8_RT_OK) goto fail;
            metaResident = YES;
        }
        t = [MT8NRteSbtTableObj new];
        t.pipelineToken = desc->pipeline_token;
        t.pipelineGeneration = prec.generation;
        t.sbtGeneration = 1;
        t.raygenCount = raygenCount;
        t.missCount = desc->miss_count;
        t.hitCount = desc->hit_count;
        t.callableCount = desc->callable_count;
        t.iftCount = iftCount;
        t.defaultHitSignature = defaultSig;
        t.layout = prec.info.layout;
        t.hitTable = hitTable;
        t.callableTable = callableTable;
        t.missTable = missTable;
        t.metadataBuffer = metaBuf;
        t.metadataSlot = 0;
        t.label = (desc->label && *desc->label) ? @(desc->label)
                                                 : [NSString stringWithFormat:@"sbt:%llu", (unsigned long long)desc->pipeline_token];
        t.spans = [NSMutableArray new];
        te_table_init_overrides(t);
        te_recompute_counts_locked(t);
        hitTable = NULL; callableTable = NULL; missTable = NULL; metaBuf = nil;
        @synchronized (ctx) {
            t.ctx = ctx;
            t.kind = TE_KIND_TABLE;
            t.generation = ctx.tableGeneration++;
            t.destroyed = NO;
            [ctx.tables addObject:t];
            ctx->_stats.sbt_tables_created++;
            ctx->_stats.live_sbt_tables++;
            if (!(desc->flags & MT8NRE_SBT_FLAG_NO_DEFAULT)) prec.defaultTable = t;
        }
        @synchronized (gTERegLock) {
            gTERegistry[[NSValue valueWithPointer:(__bridge void *)t]] = t;
        }
        *out = (__bridge_retained void *)t;
        return MT8NRE_OK;
    fail:
        if (hitTable) mt8_rt_intersection_table_destroy(hitTable);
        if (callableTable) mt8_rt_visible_table_destroy(callableTable);
        if (missTable) mt8_rt_visible_table_destroy(missTable);
        if (metaBuf) {
            if (metaResident) mt8_rt_context_remove_resident_buffer(ctx.rt, (__bridge void *)metaBuf, NULL, 0);
            metaBuf = nil;
        }
        return rc;
    }
}

void mt8nr_rtengine_sbt_table_destroy(MT8NRteSbtTable handle) {
    te_registry_init();
    if (!handle) return;
    MT8NRteSbtTableObj *t = (MT8NRteSbtTableObj *)te_lookup(handle, TE_KIND_TABLE);
    if (!t) return;
    void *raw = handle;
    te_table_remove_and_destroy(t);
    MT8NRteSbtTableObj *tmp = (__bridge_transfer MT8NRteSbtTableObj *)raw;
    (void)tmp;
}

int mt8nr_rtengine_sbt_table_info(MT8NRteSbtTable handle, MT8NRteSbtTableInfo *out) {
    if (!out) return MT8NRE_ERR_INVALID;
    MT8NRteSbtTableObj *t = te_table_from_handle(handle, NULL, 0, "mt8nr_rtengine_sbt_table_info");
    if (!t) return MT8NRE_ERR_STATE;
    @synchronized (t) {
        memset(out, 0, sizeof(*out));
        out->pipeline_token = t.pipelineToken;
        out->pipeline_generation = t.pipelineGeneration;
        out->sbt_generation = t.sbtGeneration;
        out->metadata_buffer_gpu_address = t.metadataBuffer ? t.metadataBuffer.gpuAddress : 0;
        out->raygen_count = t.raygenCount;
        out->miss_count = t.missCount;
        out->hit_count = t.hitCount;
        out->callable_count = t.callableCount;
        out->hit_table_function_count = t.iftCount;
        out->default_hit_signature = t.defaultHitSignature;
        out->raygen_records_explicit = t.raygenRecordsExplicit;
        out->miss_functions_set = t.missFunctionsSet;
        out->hit_functions_set = t.hitFunctionsSet;
        out->hit_signatures_set = t.hitSignaturesSet;
        out->callable_functions_set = t.callableFunctionsSet;
        out->bound_region_count = (uint32_t)t.spans.count;
        out->live = 1;
        out->layout = t.layout;
        snprintf(out->label, sizeof(out->label), "%s", te_ns(t.label, ""));
    }
    return MT8NRE_OK;
}

MT8NRteSbtTable mt8nr_rtengine_sbt_default_table(MT8NRteContext ctx_handle, uint64_t pipeline_token) {
    MT8NRteContextObj *ctx = te_ctx_from_handle(ctx_handle, NULL, 0, "mt8nr_rtengine_sbt_default_table");
    if (!ctx) return NULL;
    MT8NRteSbtTableObj *t = nil;
    @synchronized (ctx) {
        MT8NRtePipelineRecord *rec = ctx.pipelines[@(pipeline_token)];
        if (rec) t = rec.defaultTable;
    }
    if (!t || t.destroyed || t.pipelineGeneration != [ctx.pipelines[@(pipeline_token)] generation]) return NULL;
    return (__bridge void *)t;
}

static MT8NRteSbtTableObj *te_table_from_borrowed(void *handle, const char *who) {
    (void)who;
    if (!handle) return nil;
    return (MT8NRteSbtTableObj *)te_lookup(handle, TE_KIND_TABLE);
}

MT8RTIntersectionTable mt8nr_rtengine_sbt_table_hit_table(MT8NRteSbtTable handle) {
    MT8NRteSbtTableObj *t = te_table_from_borrowed(handle, "hit_table");
    return t ? t.hitTable : NULL;
}

MT8RTVisibleTable mt8nr_rtengine_sbt_table_callable_table(MT8NRteSbtTable handle) {
    MT8NRteSbtTableObj *t = te_table_from_borrowed(handle, "callable_table");
    return t ? t.callableTable : NULL;
}

MT8RTVisibleTable mt8nr_rtengine_sbt_table_miss_table(MT8NRteSbtTable handle) {
    MT8NRteSbtTableObj *t = te_table_from_borrowed(handle, "miss_table");
    return t ? t.missTable : NULL;
}

void *mt8nr_rtengine_sbt_table_metadata_buffer(MT8NRteSbtTable handle) {
    MT8NRteSbtTableObj *t = te_table_from_borrowed(handle, "metadata_buffer");
    return (t && t.metadataBuffer) ? (__bridge void *)t.metadataBuffer : NULL;
}

static void te_note_record_update(MT8NRteSbtTableObj *t) {
    t.sbtGeneration++;
    if (t.ctx) @synchronized (t.ctx) { t.ctx->_stats.sbt_record_updates++; }
}

int mt8nr_rtengine_sbt_set_raygen_record(MT8NRteSbtTable handle, uint32_t index, uint64_t user_data,
                                         MT8RTIntersectionTable hit_table_override,
                                         MT8RTVisibleTable callable_table_override,
                                         MT8RTVisibleTable miss_table_override,
                                         char *err, size_t err_cap) {
    MT8NRteSbtTableObj *t = te_table_from_handle(handle, err, err_cap, "mt8nr_rtengine_sbt_set_raygen_record");
    if (!t) return MT8NRE_ERR_STATE;
    if (index >= t.raygenCount)
        return te_fail(err, err_cap, MT8NRE_ERR_LIMIT, "raygen record index %u out of range (raygen_count=%u)", index, t.raygenCount);
    MT8NRteContextObj *ctx = t.ctx;
    MT8RTContext rt = ctx ? ctx.rt : NULL;
    if (hit_table_override && !mt8_rt_intersection_table_belongs_to(hit_table_override, rt))
        return te_fail(err, err_cap, MT8NRE_ERR_STATE, "hit_table_override is not a valid MT8RTIntersectionTable for this RT context");
    if (callable_table_override && !mt8_rt_visible_table_belongs_to(callable_table_override, rt))
        return te_fail(err, err_cap, MT8NRE_ERR_STATE, "callable_table_override is not a valid MT8RTVisibleTable for this RT context");
    if (miss_table_override && !mt8_rt_visible_table_belongs_to(miss_table_override, rt))
        return te_fail(err, err_cap, MT8NRE_ERR_STATE, "miss_table_override is not a valid MT8RTVisibleTable for this RT context");
    @synchronized (t) {
        t->_raygenUserData[index] = user_data;
        t->_raygenExplicit[index] = YES;
        t.raygenHitOverride[index] = hit_table_override ? [NSValue valueWithPointer:hit_table_override] : [NSNull null];
        t.raygenCallableOverride[index] = callable_table_override ? [NSValue valueWithPointer:callable_table_override] : [NSNull null];
        t.raygenMissOverride[index] = miss_table_override ? [NSValue valueWithPointer:miss_table_override] : [NSNull null];
        te_recompute_counts_locked(t);
        te_note_record_update(t);
    }
    return MT8NRE_OK;
}

int mt8nr_rtengine_sbt_set_miss_function(MT8NRteSbtTable handle, uint32_t index,
                                         MT8RTFunctionHandle callable_handle, uint64_t user_data) {
    MT8NRteSbtTableObj *t = te_table_from_handle(handle, NULL, 0, "mt8nr_rtengine_sbt_set_miss_function");
    if (!t) return MT8NRE_ERR_STATE;
    if (!callable_handle) return MT8NRE_ERR_INVALID;
    if (index >= t.missCount) return MT8NRE_ERR_LIMIT;
    if (!t.missTable) return MT8NRE_ERR_STATE;
    uint32_t hk = mt8_rt_function_handle_kind(callable_handle);
    if (hk == MT8_RT_HANDLE_KIND_NONE) return MT8NRE_ERR_STATE;
    if (hk != MT8_RT_HANDLE_KIND_VISIBLE) return MT8NRE_ERR_STATE; /* intersection handle in miss slot */
    int rc = mt8_rt_visible_table_set_function(t.missTable, index, callable_handle);
    if (rc == MT8_RT_ERR_LIMIT) return MT8NRE_ERR_LIMIT;
    if (rc == MT8_RT_ERR_STATE) return MT8NRE_ERR_STATE;
    if (rc != MT8_RT_OK) return MT8NRE_ERR_METAL;
    @synchronized (t) {
        t->_missUserData[index] = user_data;
        t->_missSet[index] = YES;
        te_recompute_counts_locked(t);
        te_note_record_update(t);
    }
    return MT8NRE_OK;
}

int mt8nr_rtengine_sbt_set_hit_function(MT8NRteSbtTable handle, uint32_t index,
                                        MT8RTFunctionHandle intersection_handle, uint64_t user_data) {
    MT8NRteSbtTableObj *t = te_table_from_handle(handle, NULL, 0, "mt8nr_rtengine_sbt_set_hit_function");
    if (!t) return MT8NRE_ERR_STATE;
    if (!intersection_handle) return MT8NRE_ERR_INVALID;
    if (index >= t.hitCount) return MT8NRE_ERR_LIMIT;
    if (!t.hitTable) return MT8NRE_ERR_STATE;
    uint32_t hk = mt8_rt_function_handle_kind(intersection_handle);
    if (hk == MT8_RT_HANDLE_KIND_NONE) return MT8NRE_ERR_STATE;
    if (hk != MT8_RT_HANDLE_KIND_INTERSECTION) return MT8NRE_ERR_STATE; /* callable handle in hit slot */
    int rc = mt8_rt_intersection_table_set_function(t.hitTable, index, intersection_handle);
    if (rc == MT8_RT_ERR_LIMIT) return MT8NRE_ERR_LIMIT;
    if (rc == MT8_RT_ERR_STATE) return MT8NRE_ERR_STATE;
    if (rc != MT8_RT_OK) return MT8NRE_ERR_METAL;
    @synchronized (t) {
        t->_hitUserData[index] = user_data;
        t->_hitFuncSet[index] = YES;
        t->_hitSigSet[index] = NO;
        te_recompute_counts_locked(t);
        te_note_record_update(t);
    }
    return MT8NRE_OK;
}

int mt8nr_rtengine_sbt_set_hit_signature(MT8NRteSbtTable handle, uint32_t index,
                                         uint32_t signature_mask, uint64_t user_data) {
    MT8NRteSbtTableObj *t = te_table_from_handle(handle, NULL, 0, "mt8nr_rtengine_sbt_set_hit_signature");
    if (!t) return MT8NRE_ERR_STATE;
    if (index >= t.hitCount) return MT8NRE_ERR_LIMIT;
    if (!t.hitTable) return MT8NRE_ERR_STATE;
    int rc = mt8_rt_intersection_table_set_opaque_triangle_signature(t.hitTable, index, signature_mask);
    if (rc == MT8_RT_ERR_LIMIT) return MT8NRE_ERR_LIMIT;
    if (rc != MT8_RT_OK) return MT8NRE_ERR_METAL;
    @synchronized (t) {
        t->_hitUserData[index] = user_data;
        t->_hitFuncSet[index] = NO;
        t->_hitSigSet[index] = YES;
        te_recompute_counts_locked(t);
        te_note_record_update(t);
    }
    return MT8NRE_OK;
}

int mt8nr_rtengine_sbt_set_callable_function(MT8NRteSbtTable handle, uint32_t index,
                                             MT8RTFunctionHandle callable_handle, uint64_t user_data) {
    MT8NRteSbtTableObj *t = te_table_from_handle(handle, NULL, 0, "mt8nr_rtengine_sbt_set_callable_function");
    if (!t) return MT8NRE_ERR_STATE;
    if (!callable_handle) return MT8NRE_ERR_INVALID;
    if (index >= t.callableCount) return MT8NRE_ERR_LIMIT;
    if (!t.callableTable) return MT8NRE_ERR_STATE;
    uint32_t hk = mt8_rt_function_handle_kind(callable_handle);
    if (hk == MT8_RT_HANDLE_KIND_NONE) return MT8NRE_ERR_STATE;
    if (hk != MT8_RT_HANDLE_KIND_VISIBLE) return MT8NRE_ERR_STATE; /* intersection handle in callable slot */
    int rc = mt8_rt_visible_table_set_function(t.callableTable, index, callable_handle);
    if (rc == MT8_RT_ERR_LIMIT) return MT8NRE_ERR_LIMIT;
    if (rc == MT8_RT_ERR_STATE) return MT8NRE_ERR_STATE;
    if (rc != MT8_RT_OK) return MT8NRE_ERR_METAL;
    @synchronized (t) {
        t->_callableUserData[index] = user_data;
        t->_callableSet[index] = YES;
        te_recompute_counts_locked(t);
        te_note_record_update(t);
    }
    return MT8NRE_OK;
}

int mt8nr_rtengine_sbt_set_record_user_data(MT8NRteSbtTable handle, uint32_t region_kind,
                                            uint32_t index, uint64_t user_data) {
    MT8NRteSbtTableObj *t = te_table_from_handle(handle, NULL, 0, "mt8nr_rtengine_sbt_set_record_user_data");
    if (!t) return MT8NRE_ERR_STATE;
    if (region_kind >= MT8NRE_SBT_REGION_COUNT) return MT8NRE_ERR_INVALID;
    uint32_t cap = te_region_capacity(t, region_kind);
    if (index >= cap) return MT8NRE_ERR_LIMIT;
    @synchronized (t) {
        te_user_data_array(t, region_kind)[index] = user_data;
        te_note_record_update(t);
    }
    return MT8NRE_OK;
}

int mt8nr_rtengine_sbt_bind_device_region(MT8NRteSbtTable handle,
                                          const MT8NRteSbtDeviceRegion *region,
                                          char *err, size_t err_cap) {
    MT8NRteSbtTableObj *t = te_table_from_handle(handle, err, err_cap, "mt8nr_rtengine_sbt_bind_device_region");
    if (!t) return MT8NRE_ERR_STATE;
    if (!region) return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "SBT device region is NULL");
    if (region->struct_size && region->struct_size != sizeof(MT8NRteSbtDeviceRegion))
        return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "SBT device region struct_size mismatch (%u != %zu)",
                       region->struct_size, sizeof(MT8NRteSbtDeviceRegion));
    if (region->flags) return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "SBT device region flags must be 0");
    if (region->kind >= MT8NRE_SBT_REGION_COUNT)
        return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "SBT device region kind %u out of range (0..3)", region->kind);
    if (region->device_address == 0)
        return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "SBT device region (%s) device_address is 0", te_region_name(region->kind));
    if (region->device_address & 3u)
        return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "SBT device region (%s) device_address 0x%llx must be 4-byte aligned",
                       te_region_name(region->kind), (unsigned long long)region->device_address);
    if (region->stride == 0 || (region->stride & 7u) || region->stride > (1ull << 20))
        return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "SBT device region (%s) stride %llu must be a non-zero multiple of 8 and <= 1 MiB",
                       te_region_name(region->kind), (unsigned long long)region->stride);
    if (region->size == 0 || (region->size % region->stride) != 0)
        return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "SBT device region (%s) size %llu must be a non-zero multiple of stride %llu",
                       te_region_name(region->kind), (unsigned long long)region->size, (unsigned long long)region->stride);
    if (region->size > UINT64_MAX - region->device_address)
        return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "SBT device region (%s) address+size overflows", te_region_name(region->kind));
    uint64_t count = region->size / region->stride;
    uint32_t capacity = te_region_capacity(t, region->kind);
    if (region->first_record > capacity || count > (uint64_t)(capacity - region->first_record))
        return te_fail(err, err_cap, MT8NRE_ERR_LIMIT,
                       "SBT device region (%s) covers records [%u, %u+%llu) beyond table capacity %u",
                       te_region_name(region->kind), region->first_record, region->first_record,
                       (unsigned long long)count, capacity);
    uint64_t newEnd = region->device_address + region->size;
    @synchronized (t) {
        for (MT8NRteSbtSpan *s in t.spans) {
            if (s.kind != region->kind) continue;
            uint64_t sEnd = s.deviceAddress + s.size;
            if (region->device_address < sEnd && s.deviceAddress < newEnd)
                return te_fail(err, err_cap, MT8NRE_ERR_EXISTS,
                               "SBT device region (%s) [0x%llx, 0x%llx) overlaps existing span [0x%llx, 0x%llx)",
                               te_region_name(region->kind), (unsigned long long)region->device_address,
                               (unsigned long long)newEnd, (unsigned long long)s.deviceAddress, (unsigned long long)sEnd);
        }
        MT8NRteSbtSpan *sp = [MT8NRteSbtSpan new];
        sp.kind = region->kind;
        sp.firstRecord = region->first_record;
        sp.deviceAddress = region->device_address;
        sp.stride = region->stride;
        sp.size = region->size;
        [t.spans addObject:sp];
    }
    if (t.ctx) @synchronized (t.ctx) { t.ctx->_stats.sbt_device_regions_bound++; }
    return MT8NRE_OK;
}

int mt8nr_rtengine_sbt_unbind_device_region(MT8NRteSbtTable handle, uint32_t kind,
                                            uint64_t device_address, char *err, size_t err_cap) {
    MT8NRteSbtTableObj *t = te_table_from_handle(handle, err, err_cap, "mt8nr_rtengine_sbt_unbind_device_region");
    if (!t) return MT8NRE_ERR_STATE;
    if (kind >= MT8NRE_SBT_REGION_COUNT)
        return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "SBT region kind %u out of range (0..3)", kind);
    MT8NRteSbtSpan *found = nil;
    @synchronized (t) {
        for (MT8NRteSbtSpan *s in t.spans) {
            if (s.kind == kind && s.deviceAddress == device_address) { found = s; break; }
        }
        if (found) [t.spans removeObject:found];
    }
    if (!found)
        return te_fail(err, err_cap, MT8NRE_ERR_NOT_FOUND, "no bound SBT device span for %s at 0x%llx",
                       te_region_name(kind), (unsigned long long)device_address);
    if (t.ctx) @synchronized (t.ctx) { t.ctx->_stats.sbt_device_regions_unbound++; }
    return MT8NRE_OK;
}

/* ------------------------------------------------------------------------- */
/* SBT region resolution                                                      */
/* ------------------------------------------------------------------------- */
static int te_resolve_regions_internal(MT8NRteSbtTableObj *t, const MT8NRteSbtRegions *regions,
                                       uint32_t flags, MT8NRteSbtResolved *out,
                                       char *err, size_t err_cap) {
    MT8NRteContextObj *ctx = t.ctx;
    if (ctx) @synchronized (ctx) { ctx->_stats.sbt_resolve_calls++; }
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(MT8NRteSbtResolved);
    uint64_t sbtGen;
    uint32_t caps[4];
    uint32_t iftCount;
    @synchronized (t) {
        sbtGen = t.sbtGeneration;
        caps[0] = t.raygenCount;
        caps[1] = t.missCount;
        caps[2] = t.hitCount;
        caps[3] = t.callableCount;
        iftCount = t.iftCount;
    }
    out->pipeline_token = t.pipelineToken;
    out->pipeline_generation = t.pipelineGeneration;
    out->sbt_generation = sbtGen;
    out->raygen_index = 0;
    out->hit_table_entries = iftCount;
    out->callable_table_entries = caps[3];
    out->miss_table_entries = caps[1];
    static const uint32_t kModes[4] = {
        MT8NRE_SBT_MODE_KERNEL, MT8NRE_SBT_MODE_VISIBLE_TABLE,
        MT8NRE_SBT_MODE_INTERSECTION_TABLE, MT8NRE_SBT_MODE_VISIBLE_TABLE,
    };
    BOOL allZero = YES;
    if (regions) {
        for (int k = 0; k < 4; k++) {
            const MT8NRteSbtRegion *r = &regions->region[k];
            if (r->device_address || r->stride || r->size) allZero = NO;
        }
    }
    BOOL defaults = (regions == NULL) || allZero || ((flags & MT8NRE_TRACE_FLAG_USE_TABLE_DEFAULTS) != 0);
    if (defaults) {
        out->mode = MT8NRE_SBT_RESOLVE_TABLE_DEFAULTS;
        for (int k = 0; k < 4; k++) {
            MT8NRteSbtRegionResolution *r = &out->region[k];
            r->kind = (uint32_t)k;
            r->table_record_count = caps[k];
            r->active = caps[k] > 0 ? 1u : 0u;
            r->source = caps[k] > 0 ? MT8NRE_SBT_REGION_TABLE_DEFAULT : MT8NRE_SBT_REGION_NONE;
            r->mode = caps[k] > 0 ? kModes[k] : MT8NRE_SBT_MODE_NONE;
            r->base_record = 0;
            /* Raygen reports one dispatched record (index 0); other kinds report full capacity. */
            r->record_count = (k == MT8NRE_SBT_REGION_RAYGEN) ? (caps[k] > 0 ? 1u : 0u) : caps[k];
            if (regions && !allZero) {
                r->device_address = regions->region[k].device_address;
                r->stride = regions->region[k].stride;
                r->size = regions->region[k].size;
            }
        }
        out->raygen_index = 0;
        return MT8NRE_OK;
    }
    out->mode = MT8NRE_SBT_RESOLVE_EXPLICIT;
    for (int k = 0; k < 4; k++) {
        const MT8NRteSbtRegion rg = regions->region[k];
        MT8NRteSbtRegionResolution *r = &out->region[k];
        const char *rname = te_region_name((uint32_t)k);
        r->kind = (uint32_t)k;
        r->table_record_count = caps[k];
        r->device_address = rg.device_address;
        r->stride = rg.stride;
        r->size = rg.size;
        if (rg.device_address == 0 && rg.size == 0) {
            if (k == MT8NRE_SBT_REGION_RAYGEN) {
                if (ctx) @synchronized (ctx) { ctx->_stats.sbt_resolve_rejects++; }
                return te_fail(err, err_cap, MT8NRE_ERR_INVALID,
                               "raygen SBT region is empty (device_address=0, size=0) while other regions are non-empty; "
                               "pass all-zero regions or MT8NRE_TRACE_FLAG_USE_TABLE_DEFAULTS for table defaults");
            }
            r->active = 0;
            r->source = MT8NRE_SBT_REGION_NONE;
            r->mode = MT8NRE_SBT_MODE_NONE;
            continue;
        }
        int bad = 0;
        if (rg.device_address == 0) {
            bad = te_fail(err, err_cap, MT8NRE_ERR_INVALID, "region '%s' has size %llu but device_address is 0", rname, (unsigned long long)rg.size);
        } else if (rg.stride == 0) {
            bad = te_fail(err, err_cap, MT8NRE_ERR_INVALID, "region '%s' stride is 0 (device_address=0x%llx size=%llu)",
                          rname, (unsigned long long)rg.device_address, (unsigned long long)rg.size);
        } else if (rg.stride & 7u) {
            bad = te_fail(err, err_cap, MT8NRE_ERR_INVALID, "region '%s' stride %llu is not a multiple of 8", rname, (unsigned long long)rg.stride);
        } else if (rg.stride > (1ull << 20)) {
            bad = te_fail(err, err_cap, MT8NRE_ERR_INVALID, "region '%s' stride %llu exceeds 1 MiB", rname, (unsigned long long)rg.stride);
        } else if (rg.size == 0) {
            bad = te_fail(err, err_cap, MT8NRE_ERR_INVALID, "region '%s' has device_address 0x%llx but size 0", rname, (unsigned long long)rg.device_address);
        } else if ((rg.size % rg.stride) != 0) {
            bad = te_fail(err, err_cap, MT8NRE_ERR_INVALID, "region '%s' size %llu is not a multiple of stride %llu",
                          rname, (unsigned long long)rg.size, (unsigned long long)rg.stride);
        } else if (rg.size > UINT64_MAX - rg.device_address) {
            bad = te_fail(err, err_cap, MT8NRE_ERR_INVALID, "region '%s' address+size overflows", rname);
        }
        if (bad) {
            if (ctx) @synchronized (ctx) { ctx->_stats.sbt_resolve_rejects++; }
            return bad;
        }
        uint64_t count = rg.size / rg.stride;
        MT8NRteSbtSpan *found = nil;
        @synchronized (t) {
            for (MT8NRteSbtSpan *s in t.spans) {
                if (s.kind != (uint32_t)k) continue;
                if (rg.device_address >= s.deviceAddress &&
                    rg.device_address - s.deviceAddress <= s.size &&
                    rg.size <= s.size - (rg.device_address - s.deviceAddress)) {
                    found = s;
                    break;
                }
            }
        }
        if (!found) {
            if (ctx) @synchronized (ctx) { ctx->_stats.sbt_resolve_rejects++; }
            return te_fail(err, err_cap, MT8NRE_ERR_NOT_FOUND,
                           "region '%s' [0x%llx, +%llu) stride %llu is not mapped to a native SBT span bound on this table "
                           "(bind the engine SBT device_address span with mt8nr_rtengine_sbt_bind_device_region)",
                           rname, (unsigned long long)rg.device_address, (unsigned long long)rg.size,
                           (unsigned long long)rg.stride);
        }
        if (rg.stride != found.stride) {
            if (ctx) @synchronized (ctx) { ctx->_stats.sbt_resolve_rejects++; }
            return te_fail(err, err_cap, MT8NRE_ERR_INVALID,
                           "region '%s' stride %llu does not match bound span stride %llu at 0x%llx",
                           rname, (unsigned long long)rg.stride, (unsigned long long)found.stride,
                           (unsigned long long)found.deviceAddress);
        }
        uint64_t off = rg.device_address - found.deviceAddress;
        if (off % found.stride) {
            if (ctx) @synchronized (ctx) { ctx->_stats.sbt_resolve_rejects++; }
            return te_fail(err, err_cap, MT8NRE_ERR_INVALID,
                           "region '%s' device_address 0x%llx is not aligned to span base 0x%llx + N*stride(%llu)",
                           rname, (unsigned long long)rg.device_address, (unsigned long long)found.deviceAddress,
                           (unsigned long long)found.stride);
        }
        uint64_t base = (uint64_t)found.firstRecord + off / found.stride;
        if (base > 0xFFFFFFFFull) {
            if (ctx) @synchronized (ctx) { ctx->_stats.sbt_resolve_rejects++; }
            return te_fail(err, err_cap, MT8NRE_ERR_LIMIT, "region '%s' base record %llu overflows 32 bits", rname, (unsigned long long)base);
        }
        if (k == MT8NRE_SBT_REGION_RAYGEN) {
            if (base >= caps[0]) {
                if (ctx) @synchronized (ctx) { ctx->_stats.sbt_resolve_rejects++; }
                return te_fail(err, err_cap, MT8NRE_ERR_LIMIT,
                               "raygen region resolves to record %llu beyond raygen_count %u", (unsigned long long)base, caps[0]);
            }
            r->active = 1;
            r->source = MT8NRE_SBT_REGION_EXPLICIT;
            r->mode = MT8NRE_SBT_MODE_KERNEL;
            r->base_record = (uint32_t)base;
            r->record_count = 1; /* only the first raygen record is dispatched */
        } else {
            if (base > caps[k] || count > (uint64_t)(caps[k] - base)) {
                if (ctx) @synchronized (ctx) { ctx->_stats.sbt_resolve_rejects++; }
                return te_fail(err, err_cap, MT8NRE_ERR_LIMIT,
                               "region '%s' resolves to records [%llu, %llu) beyond table capacity %u",
                               rname, (unsigned long long)base, (unsigned long long)(base + count), caps[k]);
            }
            r->active = 1;
            r->source = MT8NRE_SBT_REGION_EXPLICIT;
            r->mode = kModes[k];
            r->base_record = (uint32_t)base;
            r->record_count = (uint32_t)count;
        }
    }
    out->raygen_index = out->region[MT8NRE_SBT_REGION_RAYGEN].base_record;
    return MT8NRE_OK;
}

int mt8nr_rtengine_sbt_resolve_regions(MT8NRteSbtTable handle, const MT8NRteSbtRegions *regions,
                                       uint32_t flags, MT8NRteSbtResolved *out,
                                       char *err, size_t err_cap) {
    if (!out) return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "mt8nr_rtengine_sbt_resolve_regions: out is NULL");
    MT8NRteSbtTableObj *t = te_table_from_handle(handle, err, err_cap, "mt8nr_rtengine_sbt_resolve_regions");
    if (!t) return MT8NRE_ERR_STATE;
    return te_resolve_regions_internal(t, regions, flags, out, err, err_cap);
}

/* ------------------------------------------------------------------------- */
/* Trace recording                                                            */
/* ------------------------------------------------------------------------- */
static int te_record_trace_internal(MT8NRteContextObj *ctx, void *encPtr,
                                    uint64_t pipeline_token, uint64_t tlas_token,
                                    const MT8NRteSbtRegions *regions,
                                    uint32_t width, uint32_t height, uint32_t depth,
                                    uint64_t indirect_addr, BOOL indirect, BOOL from_engine_call,
                                    uint32_t flags, const MT8NRteTraceOptions *opts,
                                    MT8NRteTraceResult *out_result, BOOL *out_result_valid,
                                    char *err, size_t err_cap) {
    if (out_result_valid) *out_result_valid = NO;
    if (out_result) {
        memset(out_result, 0, sizeof(*out_result));
        out_result->struct_size = (uint32_t)sizeof(MT8NRteTraceResult);
        out_result->metadata_slot = MT8NRE_SBT_METADATA_INVALID_SLOT;
    }
    if (!encPtr) return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "bridged_compute_encoder is NULL");
    if (!opts) return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "trace options are NULL (provide arg_table or bridged_argument_table)");
    if (opts->struct_size && opts->struct_size != sizeof(MT8NRteTraceOptions))
        return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "trace options struct_size mismatch (%u != %zu)",
                       opts->struct_size, sizeof(MT8NRteTraceOptions));
    if (opts->flags != 0) return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "trace options flags must be 0 (reserved)");
    if (!opts->arg_table && !opts->bridged_argument_table)
        return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "trace options must provide arg_table or bridged_argument_table for caller buffer bindings");
    if (opts->arg_table && opts->bridged_argument_table)
        return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "provide only one of arg_table or bridged_argument_table");
    const uint32_t known = MT8NRE_TRACE_FLAG_USE_TABLE_DEFAULTS | MT8NRE_TRACE_FLAG_INDIRECT_THREADS |
                           MT8NRE_TRACE_FLAG_INDIRECT_THREADGROUPS | MT8NRE_TRACE_FLAG_THREADGROUPS |
                           MT8NRE_TRACE_FLAG_KEEP_SCENE | MT8NRE_TRACE_FLAG_NO_SBT_BINDINGS |
                           MT8NRE_TRACE_FLAG_MISS_VISIBLE_TABLE | MT8NRE_TRACE_FLAG_BIND_METADATA;
    if (flags & ~known) return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "unknown trace flags 0x%x", flags & ~known);
    if ((flags & MT8NRE_TRACE_FLAG_INDIRECT_THREADS) && (flags & MT8NRE_TRACE_FLAG_INDIRECT_THREADGROUPS))
        return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "INDIRECT_THREADS and INDIRECT_THREADGROUPS are mutually exclusive");
    if ((flags & MT8NRE_TRACE_FLAG_BIND_METADATA) && (flags & MT8NRE_TRACE_FLAG_NO_SBT_BINDINGS))
        return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "BIND_METADATA and NO_SBT_BINDINGS are mutually exclusive");
    if ((flags & MT8NRE_TRACE_FLAG_KEEP_SCENE) && opts->expected_tlas_generation)
        return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "expected_tlas_generation cannot be combined with KEEP_SCENE");
    if (indirect) {
        if (!indirect_addr) return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "indirect_dispatch_address is zero");
        if (indirect_addr & 3u) return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "indirect_dispatch_address 0x%llx must be 4-byte aligned", (unsigned long long)indirect_addr);
    } else {
        if (flags & (MT8NRE_TRACE_FLAG_INDIRECT_THREADS | MT8NRE_TRACE_FLAG_INDIRECT_THREADGROUPS))
            return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "indirect dispatch flags require mt8nr_rtengine_record_trace_indirect_on_encoder");
        if (width == 0 || height == 0)
            return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "direct trace width/height must be non-zero (got %ux%ux%u)", width, height, depth);
        if (depth == 0) depth = 1;
    }

    /* Resolve explicit SBT table before taking the context lock (registry
     * lookups never nest inside context synchronization). */
    MT8NRteSbtTableObj *explicitTable = nil;
    if (opts->sbt_table) {
        explicitTable = (MT8NRteSbtTableObj *)te_lookup(opts->sbt_table, TE_KIND_TABLE);
        if (!explicitTable)
            return te_fail(err, err_cap, MT8NRE_ERR_STATE, "opts->sbt_table is not a valid MT8NRteSbtTable handle");
        if (explicitTable.ctx != ctx)
            return te_fail(err, err_cap, MT8NRE_ERR_STATE, "opts->sbt_table belongs to a different engine RT context");
    }

    MT8NRtePipelineRecord *prec = nil;
    MT8NRteAccelRecord *arec = nil;
    MT8NRteSbtTableObj *table = nil;
    BOOL keepScene = (flags & MT8NRE_TRACE_FLAG_KEEP_SCENE) != 0;
    @synchronized (ctx) {
        prec = ctx.pipelines[@(pipeline_token)];
        if (prec) table = explicitTable ? explicitTable : prec.defaultTable;
        if (!keepScene) arec = ctx.accels[@(tlas_token)];
    }
    if (!prec)
        return te_fail(err, err_cap, MT8NRE_ERR_NOT_FOUND, "pipeline token %llu is not registered (or was unregistered)", pipeline_token);
    if (opts->expected_pipeline_generation && opts->expected_pipeline_generation != prec.generation) {
        @synchronized (ctx) { ctx->_stats.stale_generation_rejects++; }
        return te_fail(err, err_cap, MT8NRE_ERR_STALE, "pipeline token %llu live generation %llu != expected %llu",
                       pipeline_token, (unsigned long long)prec.generation, (unsigned long long)opts->expected_pipeline_generation);
    }
    if (!keepScene) {
        if (!arec)
            return te_fail(err, err_cap, MT8NRE_ERR_NOT_FOUND,
                           "TLAS token %llu is not registered (or was unregistered); bind the TLAS token or use KEEP_SCENE",
                           tlas_token);
        if (arec.kind != MT8NRE_ACCEL_KIND_TLAS)
            return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "tlas token %llu refers to a BLAS token, not a TLAS", tlas_token);
        if (opts->expected_tlas_generation && opts->expected_tlas_generation != arec.generation) {
            @synchronized (ctx) { ctx->_stats.stale_generation_rejects++; }
            return te_fail(err, err_cap, MT8NRE_ERR_STALE, "TLAS token %llu live generation %llu != expected %llu",
                           tlas_token, (unsigned long long)arec.generation, (unsigned long long)opts->expected_tlas_generation);
        }
    }
    BOOL stateless = (table == nil);
    if (table) {
        if (table.destroyed) return te_fail(err, err_cap, MT8NRE_ERR_STATE, "SBT table handle was destroyed");
        if (table.ctx != ctx) return te_fail(err, err_cap, MT8NRE_ERR_STATE, "SBT table belongs to a different engine RT context");
        if (table.pipelineToken != pipeline_token)
            return te_fail(err, err_cap, MT8NRE_ERR_STATE, "SBT table was created for pipeline token %llu, not %llu",
                           (unsigned long long)table.pipelineToken, (unsigned long long)pipeline_token);
        if (table.pipelineGeneration != prec.generation) {
            @synchronized (ctx) { ctx->_stats.stale_generation_rejects++; }
            return te_fail(err, err_cap, MT8NRE_ERR_STALE,
                           "SBT table is bound to pipeline generation %llu but token %llu is live at generation %llu; recreate the table",
                           (unsigned long long)table.pipelineGeneration, (unsigned long long)pipeline_token,
                           (unsigned long long)prec.generation);
        }
        if (opts->expected_sbt_generation && opts->expected_sbt_generation != table.sbtGeneration) {
            @synchronized (ctx) { ctx->_stats.stale_generation_rejects++; }
            return te_fail(err, err_cap, MT8NRE_ERR_STALE, "SBT table live generation %llu != expected %llu",
                           (unsigned long long)table.sbtGeneration, (unsigned long long)opts->expected_sbt_generation);
        }
    } else {
        if (opts->expected_sbt_generation) {
            @synchronized (ctx) { ctx->_stats.stale_generation_rejects++; }
            return te_fail(err, err_cap, MT8NRE_ERR_STALE, "expected SBT generation %llu but pipeline token %llu has no SBT table",
                           (unsigned long long)opts->expected_sbt_generation, (unsigned long long)pipeline_token);
        }
        if (regions) {
            for (int k = 0; k < 4; k++) {
                const MT8NRteSbtRegion *r = &regions->region[k];
                if (r->device_address || r->stride || r->size)
                    return te_fail(err, err_cap, MT8NRE_ERR_NOT_FOUND,
                                   "SBT region '%s' is non-zero but pipeline token %llu has no native SBT table (opts->sbt_table is NULL); "
                                   "create a table with mt8nr_rtengine_sbt_table_create + bind_device_region, or pass empty regions for a stateless trace",
                                   te_region_name((uint32_t)k), (unsigned long long)pipeline_token);
            }
        }
        if (flags & (MT8NRE_TRACE_FLAG_BIND_METADATA | MT8NRE_TRACE_FLAG_MISS_VISIBLE_TABLE))
            return te_fail(err, err_cap, MT8NRE_ERR_INVALID,
                           "trace flag 0x%x requires a native SBT table (pipeline token has no default table and opts->sbt_table is NULL)",
                           flags & (MT8NRE_TRACE_FLAG_BIND_METADATA | MT8NRE_TRACE_FLAG_MISS_VISIBLE_TABLE));
    }

    MT8NRteSbtResolved resolved;
    memset(&resolved, 0, sizeof(resolved));
    resolved.struct_size = (uint32_t)sizeof(MT8NRteSbtResolved);
    uint32_t raygenIndex = 0;
    BOOL defaultsMode = NO;
    if (table) {
        int rrc = te_resolve_regions_internal(table, regions, flags, &resolved, err, err_cap);
        if (rrc != MT8NRE_OK) return rrc;
        raygenIndex = resolved.raygen_index;
        defaultsMode = (resolved.mode == MT8NRE_SBT_RESOLVE_TABLE_DEFAULTS);
    }

    MT8NRteBindingLayout layout = prec.info.layout;
    MT8RTArgTable argTable = opts->arg_table;
    MT8RTArgTable wrappedTable = NULL;
    BOOL useExternal = opts->arg_table != NULL;
    BOOL resultValid = NO;
    MT8RTCommand rcmd = NULL;
    int rc = MT8NRE_OK;
    uint32_t resultFlags = 0;
    if (stateless) resultFlags |= MT8NRE_TRACE_RESULT_STATELESS;
    if (defaultsMode) resultFlags |= MT8NRE_TRACE_RESULT_TABLE_DEFAULTS;
    if (indirect) resultFlags |= MT8NRE_TRACE_RESULT_INDIRECT;
    resultFlags |= useExternal ? MT8NRE_TRACE_RESULT_EXTERNAL_ARGTABLE : MT8NRE_TRACE_RESULT_WRAPPED_ARGTABLE;
    uint32_t metadataSlot = MT8NRE_SBT_METADATA_INVALID_SLOT;
    uint64_t metaGpuAddr = 0;
    BOOL boundMeta = NO;
    uint32_t tg[3] = { 0, 0, 0 };
    uint32_t grid[3] = { 0, 0, 0 };
    MT8RTIntersectionTable bindHit = NULL;
    MT8RTVisibleTable bindCallable = NULL;
    MT8RTVisibleTable bindMiss = NULL;

    if (argTable) {
        if (!mt8_rt_argtable_belongs_to(argTable, ctx.rt)) {
            return te_fail(err, err_cap, MT8NRE_ERR_STATE, "opts->arg_table is not a valid MT8RTArgTable belonging to this context");
        }
    } else {
        int wrc = mt8_rt_argtable_wrap(ctx.rt, opts->bridged_argument_table, &wrappedTable, err, err_cap);
        if (wrc != MT8_RT_OK) {
            return te_fail(err, err_cap, MT8NRE_ERR_STATE, "failed to wrap bridged_argument_table as MTL4ArgumentTable (rc=%d)", wrc);
        }
        argTable = wrappedTable;
    }

    /* Decide native table bindings (respecting the active raygen record's
     * table overrides and the NO_SBT_BINDINGS flag). */
    if (table && !(flags & MT8NRE_TRACE_FLAG_NO_SBT_BINDINGS)) {
        MT8RTIntersectionTable ovHit = NULL;
        MT8RTVisibleTable ovCall = NULL, ovMiss = NULL;
        NSInteger ridx = (NSInteger)raygenIndex;
        @synchronized (table) {
            if (ridx >= 0 && ridx < (NSInteger)table.raygenCount) {
                id v = table.raygenHitOverride[ridx];
                if ([v isKindOfClass:[NSValue class]]) ovHit = [(NSValue *)v pointerValue];
                v = table.raygenCallableOverride[ridx];
                if ([v isKindOfClass:[NSValue class]]) ovCall = [(NSValue *)v pointerValue];
                v = table.raygenMissOverride[ridx];
                if ([v isKindOfClass:[NSValue class]]) ovMiss = [(NSValue *)v pointerValue];
            }
            if (ovHit) bindHit = ovHit;
            else if (table.iftCount > 0) bindHit = table.hitTable;
            if (ovCall) bindCallable = ovCall;
            else if (table.callableCount > 0) bindCallable = table.callableTable;
            if (ovMiss) bindMiss = ovMiss;
            else if (table.missCount > 0 &&
                     ((flags & MT8NRE_TRACE_FLAG_MISS_VISIBLE_TABLE) || table.missFunctionsSet > 0 || table.missCount > 0))
                bindMiss = table.missTable;
        }
    }
    if (stateless || (flags & MT8NRE_TRACE_FLAG_NO_SBT_BINDINGS)) {
        bindHit = NULL;
        bindCallable = NULL;
        bindMiss = NULL;
    }

    /* Validate argument-table capacity for every slot this trace writes. */
    {
        int maxB = mt8_rt_argtable_buffer_capacity(argTable);
        if (!(flags & MT8NRE_TRACE_FLAG_KEEP_SCENE) && (int)layout.scene_buffer_index >= maxB) {
            rc = te_fail(err, err_cap, MT8NRE_ERR_LIMIT, "argument table capacity %d cannot hold scene buffer index %u", maxB, layout.scene_buffer_index);
            goto cleanup;
        }
        if (bindHit && (int)layout.hit_table_buffer_index >= maxB) {
            rc = te_fail(err, err_cap, MT8NRE_ERR_LIMIT, "argument table capacity %d cannot hold hit table buffer index %u", maxB, layout.hit_table_buffer_index);
            goto cleanup;
        }
        if (bindCallable && (int)layout.callable_table_buffer_index >= maxB) {
            rc = te_fail(err, err_cap, MT8NRE_ERR_LIMIT, "argument table capacity %d cannot hold callable table buffer index %u", maxB, layout.callable_table_buffer_index);
            goto cleanup;
        }
        if (bindMiss && (int)layout.miss_table_buffer_index >= maxB) {
            rc = te_fail(err, err_cap, MT8NRE_ERR_LIMIT, "argument table capacity %d cannot hold miss table buffer index %u", maxB, layout.miss_table_buffer_index);
            goto cleanup;
        }
        if (!stateless && (flags & MT8NRE_TRACE_FLAG_BIND_METADATA)) {
            if (layout.sbt_metadata_buffer_index == 0) {
                rc = te_fail(err, err_cap, MT8NRE_ERR_INVALID,
                             "MT8NRE_TRACE_FLAG_BIND_METADATA requires layout.sbt_metadata_buffer_index != 0 (metadata binding is disabled when 0)");
                goto cleanup;
            }
            if ((int)layout.sbt_metadata_buffer_index >= maxB) {
                rc = te_fail(err, err_cap, MT8NRE_ERR_LIMIT, "argument table capacity %d cannot hold metadata buffer index %u",
                             maxB, layout.sbt_metadata_buffer_index);
                goto cleanup;
            }
        }
    }

    /* Threadgroup size. */
    {
        uint32_t maxT = prec.info.max_total_threads_per_threadgroup ? prec.info.max_total_threads_per_threadgroup : 1;
        if (opts->threads_per_threadgroup[0] || opts->threads_per_threadgroup[1] || opts->threads_per_threadgroup[2]) {
            tg[0] = opts->threads_per_threadgroup[0];
            tg[1] = opts->threads_per_threadgroup[1];
            tg[2] = opts->threads_per_threadgroup[2];
        } else if (prec.info.requires_threadgroup_size) {
            tg[0] = prec.info.required_threads_per_threadgroup[0];
            tg[1] = prec.info.required_threads_per_threadgroup[1];
            tg[2] = prec.info.required_threads_per_threadgroup[2];
        } else {
            uint32_t tx = maxT < 64 ? maxT : 64;
            if (!tx) tx = 1;
            tg[0] = tx; tg[1] = 1; tg[2] = 1;
        }
        uint64_t prod = (uint64_t)tg[0] * (uint64_t)tg[1] * (uint64_t)tg[2];
        if (!tg[0] || !tg[1] || !tg[2] || prod > (uint64_t)maxT) {
            rc = te_fail(err, err_cap, MT8NRE_ERR_INVALID,
                         "threads_per_threadgroup %ux%ux%u is invalid or exceeds pipeline maxTotalThreadsPerThreadgroup %u",
                         tg[0], tg[1], tg[2], maxT);
            goto cleanup;
        }
        if (prec.info.requires_threadgroup_size &&
            (tg[0] != prec.info.required_threads_per_threadgroup[0] ||
             tg[1] != prec.info.required_threads_per_threadgroup[1] ||
             tg[2] != prec.info.required_threads_per_threadgroup[2])) {
            rc = te_fail(err, err_cap, MT8NRE_ERR_INVALID,
                         "pipeline requires threads_per_threadgroup %ux%ux%u (got %ux%ux%u)",
                         prec.info.required_threads_per_threadgroup[0], prec.info.required_threads_per_threadgroup[1],
                         prec.info.required_threads_per_threadgroup[2], tg[0], tg[1], tg[2]);
            goto cleanup;
        }
    }

    /* Bind slots. */
    if (!(flags & MT8NRE_TRACE_FLAG_KEEP_SCENE)) {
        rc = mt8_rt_argtable_set_accel(argTable, layout.scene_buffer_index, arec.accel);
        if (rc != MT8_RT_OK) {
            rc = te_fail(err, err_cap, MT8NRE_ERR_STATE, "failed to bind TLAS token %llu at scene buffer index %u (rc=%d)",
                         tlas_token, layout.scene_buffer_index, rc);
            goto cleanup;
        }
    }
    if (bindHit) {
        rc = mt8_rt_argtable_set_intersection_table(argTable, layout.hit_table_buffer_index, bindHit);
        if (rc != MT8_RT_OK) {
            rc = te_fail(err, err_cap, MT8NRE_ERR_STATE, "failed to bind intersection function table at buffer index %u (rc=%d)",
                         layout.hit_table_buffer_index, rc);
            goto cleanup;
        }
        resultFlags |= MT8NRE_TRACE_RESULT_HIT_TABLE_BOUND;
    }
    if (bindCallable) {
        rc = mt8_rt_argtable_set_visible_table(argTable, layout.callable_table_buffer_index, bindCallable);
        if (rc != MT8_RT_OK) {
            rc = te_fail(err, err_cap, MT8NRE_ERR_STATE, "failed to bind callable visible function table at buffer index %u (rc=%d)",
                         layout.callable_table_buffer_index, rc);
            goto cleanup;
        }
        resultFlags |= MT8NRE_TRACE_RESULT_CALLABLE_TABLE_BOUND;
    }
    if (bindMiss) {
        rc = mt8_rt_argtable_set_visible_table(argTable, layout.miss_table_buffer_index, bindMiss);
        if (rc != MT8_RT_OK) {
            rc = te_fail(err, err_cap, MT8NRE_ERR_STATE, "failed to bind miss visible function table at buffer index %u (rc=%d)",
                         layout.miss_table_buffer_index, rc);
            goto cleanup;
        }
        resultFlags |= MT8NRE_TRACE_RESULT_MISS_TABLE_BOUND;
    }
    if (table && (flags & MT8NRE_TRACE_FLAG_BIND_METADATA)) {
        MT8NRteSbtMetadata meta;
        memset(&meta, 0, sizeof(meta));
        uint32_t slot = 0;
        @synchronized (table) {
            slot = table.metadataSlot % MT8NRE_SBT_METADATA_SLOTS;
            table.metadataSlot = (slot + 1) % MT8NRE_SBT_METADATA_SLOTS;
            meta.magic = MT8NRE_SBT_METADATA_MAGIC;
            meta.version = MT8NRE_SBT_METADATA_VERSION;
            meta.pipeline_generation = (uint32_t)(prec.generation & 0xFFFFFFFFull);
            meta.sbt_generation = (uint32_t)(table.sbtGeneration & 0xFFFFFFFFull);
            meta.raygen_index = raygenIndex;
            meta.raygen_user_data = (raygenIndex < table.raygenCount) ? table->_raygenUserData[raygenIndex] : 0;
            meta.pipeline_token = pipeline_token;
            for (int k = 0; k < 4; k++) {
                meta.regions[k].device_address = resolved.region[k].device_address;
                meta.regions[k].stride = resolved.region[k].stride;
                meta.regions[k].size = resolved.region[k].size;
                meta.regions[k].base_record = resolved.region[k].base_record;
                meta.regions[k].record_count = resolved.region[k].record_count;
                meta.regions[k].mode = resolved.region[k].mode;
                meta.regions[k].source = resolved.region[k].source;
            }
            memcpy(&meta.record_user_data[MT8NRE_SBT_USERDATA_RAYGEN_BASE], table->_raygenUserData,
                   sizeof(uint64_t) * table.raygenCount);
            memcpy(&meta.record_user_data[MT8NRE_SBT_USERDATA_MISS_BASE], table->_missUserData,
                   sizeof(uint64_t) * table.missCount);
            memcpy(&meta.record_user_data[MT8NRE_SBT_USERDATA_HIT_BASE], table->_hitUserData,
                   sizeof(uint64_t) * table.hitCount);
            memcpy(&meta.record_user_data[MT8NRE_SBT_USERDATA_CALLABLE_BASE], table->_callableUserData,
                   sizeof(uint64_t) * table.callableCount);
        }
        id<MTLBuffer> mb = table.metadataBuffer;
        if (!mb) {
            rc = te_fail(err, err_cap, MT8NRE_ERR_STATE, "SBT table has no metadata buffer");
            goto cleanup;
        }
        NSUInteger offset = (NSUInteger)slot * sizeof(MT8NRteSbtMetadata);
        memcpy((uint8_t *)mb.contents + offset, &meta, sizeof(meta));
        metaGpuAddr = mb.gpuAddress + (uint64_t)offset;
        rc = mt8_rt_argtable_set_buffer_address(argTable, layout.sbt_metadata_buffer_index, metaGpuAddr);
        if (rc != MT8_RT_OK) {
            rc = te_fail(err, err_cap, MT8NRE_ERR_STATE, "failed to bind SBT metadata buffer at index %u (rc=%d)",
                         layout.sbt_metadata_buffer_index, rc);
            goto cleanup;
        }
        metadataSlot = slot;
        boundMeta = YES;
        resultFlags |= MT8NRE_TRACE_RESULT_METADATA_BOUND;
    }

    /* Bind the native table entries into the metadata-bearing counts. */
    if (boundMeta) {
        /* The metadata record was written before the bind; update the entry
         * counts stored in the metadata record (requires the bound tables). */
        MT8NRteSbtMetadata *m = (MT8NRteSbtMetadata *)((uint8_t *)table.metadataBuffer.contents +
                                                       (NSUInteger)metadataSlot * sizeof(MT8NRteSbtMetadata));
        m->hit_table_entries = bindHit ? mt8_rt_intersection_table_function_count(bindHit) : 0;
        m->callable_table_entries = bindCallable ? mt8_rt_visible_table_function_count(bindCallable) : 0;
        m->miss_table_entries = bindMiss ? mt8_rt_visible_table_function_count(bindMiss) : 0;
    }

    /* Attach the caller's encoder (never ended here) and encode the trace. */
    rc = mt8_rt_command_attach_encoder(ctx.rt, encPtr, "rtengine-trace", &rcmd, err, err_cap);
    if (rc != MT8_RT_OK) goto cleanup;
    {
        MT8RTTraceDesc td;
        memset(&td, 0, sizeof(td));
        td.struct_size = (uint32_t)sizeof(td);
        td.args = argTable;
        td.threads_per_threadgroup[0] = tg[0];
        td.threads_per_threadgroup[1] = tg[1];
        td.threads_per_threadgroup[2] = tg[2];
        if (indirect) {
            if (flags & MT8NRE_TRACE_FLAG_INDIRECT_THREADGROUPS) td.flags |= MT8_RT_TRACE_FLAG_INDIRECT_THREADGROUPS;
            else td.flags |= MT8_RT_TRACE_FLAG_INDIRECT_THREADS;
            td.indirect_dispatch_address = indirect_addr;
        } else {
            if (flags & MT8NRE_TRACE_FLAG_THREADGROUPS) td.flags |= MT8_RT_TRACE_FLAG_THREADGROUPS;
            td.threads_per_grid[0] = width;
            td.threads_per_grid[1] = height;
            td.threads_per_grid[2] = depth;
            grid[0] = width; grid[1] = height; grid[2] = depth;
        }
        rc = mt8_rt_cmd_trace(rcmd, prec.pipeline, &td, err, err_cap);
        if (rc != MT8_RT_OK) goto cleanup;
    }
    rc = mt8_rt_command_end(rcmd, err, err_cap);
    rcmd = NULL;
    if (rc != MT8_RT_OK) goto cleanup;

    /* Success: publish result + stats. */
    if (out_result) {
        out_result->flags = resultFlags;
        out_result->pipeline_token = pipeline_token;
        out_result->pipeline_generation = prec.generation;
        out_result->tlas_token = keepScene ? 0 : tlas_token;
        out_result->tlas_generation = keepScene ? 0 : arec.generation;
        out_result->sbt_generation = stateless ? 0 : resolved.sbt_generation;
        out_result->raygen_index = raygenIndex;
        out_result->hit_table_entries = bindHit ? mt8_rt_intersection_table_function_count(bindHit) : 0;
        out_result->callable_table_entries = bindCallable ? mt8_rt_visible_table_function_count(bindCallable) : 0;
        out_result->miss_table_entries = bindMiss ? mt8_rt_visible_table_function_count(bindMiss) : 0;
        out_result->metadata_slot = metadataSlot;
        out_result->metadata_bound = boundMeta ? 1u : 0u;
        out_result->metadata_gpu_address = metaGpuAddr;
        out_result->grid[0] = grid[0]; out_result->grid[1] = grid[1]; out_result->grid[2] = grid[2];
        out_result->threads_per_threadgroup[0] = tg[0];
        out_result->threads_per_threadgroup[1] = tg[1];
        out_result->threads_per_threadgroup[2] = tg[2];
        out_result->indirect = indirect ? 1u : 0u;
        out_result->resolved = resolved;
    }
    @synchronized (ctx) {
        uint64_t seq = ctx->_stats.next_trace_sequence++;
        if (out_result) out_result->trace_sequence = seq;
        ctx->_stats.traces_recorded++;
        if (indirect) ctx->_stats.traces_indirect++; else ctx->_stats.traces_direct++;
        if (from_engine_call) ctx->_stats.traces_engine_call++;
        if (stateless) ctx->_stats.trace_stateless++;
        else if (defaultsMode) ctx->_stats.trace_region_defaults_used++;
        else ctx->_stats.trace_region_explicit_used++;
        if (boundMeta) ctx->_stats.trace_metadata_writes++;
        if (useExternal) ctx->_stats.trace_external_argtables++; else ctx->_stats.trace_argtable_wraps++;
    }
    resultValid = YES;
    if (out_result_valid) *out_result_valid = resultValid;
cleanup:
    if (wrappedTable) { mt8_rt_argtable_destroy(wrappedTable); wrappedTable = NULL; }
    if (rcmd) { mt8_rt_command_end(rcmd, NULL, 0); rcmd = NULL; }
    return rc;
}

int mt8nr_rtengine_record_trace_on_encoder(MT8NRteContext ctx_handle, void *bridged_compute_encoder,
                                           uint64_t pipeline_token, uint64_t tlas_token,
                                           const MT8NRteSbtRegions *regions,
                                           uint32_t width, uint32_t height, uint32_t depth,
                                           uint32_t flags, const MT8NRteTraceOptions *opts,
                                           MT8NRteTraceResult *out_result,
                                           char *err, size_t err_cap) {
    te_registry_init();
    if (out_result) {
        memset(out_result, 0, sizeof(*out_result));
        out_result->struct_size = (uint32_t)sizeof(MT8NRteTraceResult);
        out_result->metadata_slot = MT8NRE_SBT_METADATA_INVALID_SLOT;
    }
    MT8NRteContextObj *ctx = te_ctx_from_handle(ctx_handle, err, err_cap, "mt8nr_rtengine_record_trace_on_encoder");
    if (!ctx) return MT8NRE_ERR_STATE;
    return te_record_trace_internal(ctx, bridged_compute_encoder, pipeline_token, tlas_token, regions,
                                    width, height, depth, 0, NO, NO, flags, opts, out_result, NULL, err, err_cap);
}

int mt8nr_rtengine_record_trace_indirect_on_encoder(MT8NRteContext ctx_handle,
                                                    void *bridged_compute_encoder,
                                                    uint64_t pipeline_token, uint64_t tlas_token,
                                                    const MT8NRteSbtRegions *regions,
                                                    uint64_t indirect_dispatch_address,
                                                    uint32_t flags, const MT8NRteTraceOptions *opts,
                                                    MT8NRteTraceResult *out_result,
                                                    char *err, size_t err_cap) {
    te_registry_init();
    if (out_result) {
        memset(out_result, 0, sizeof(*out_result));
        out_result->struct_size = (uint32_t)sizeof(MT8NRteTraceResult);
        out_result->metadata_slot = MT8NRE_SBT_METADATA_INVALID_SLOT;
    }
    MT8NRteContextObj *ctx = te_ctx_from_handle(ctx_handle, err, err_cap, "mt8nr_rtengine_record_trace_indirect_on_encoder");
    if (!ctx) return MT8NRE_ERR_STATE;
    return te_record_trace_internal(ctx, bridged_compute_encoder, pipeline_token, tlas_token, regions,
                                    0, 0, 0, indirect_dispatch_address, YES, NO, flags, opts,
                                    out_result, NULL, err, err_cap);
}

int mt8nr_rtengine_record_engine_trace_on_encoder(MT8NRteContext ctx_handle,
                                                  void *bridged_compute_encoder,
                                                  const MT8NRteEngineTraceCall *call,
                                                  MT8NRteTraceWillRecordFn will_record_cb, void *will_user,
                                                  MT8NRteTraceDidRecordFn did_record_cb, void *did_user,
                                                  MT8NRteTraceResult *out_result,
                                                  char *err, size_t err_cap) {
    te_registry_init();
    if (out_result) {
        memset(out_result, 0, sizeof(*out_result));
        out_result->struct_size = (uint32_t)sizeof(MT8NRteTraceResult);
        out_result->metadata_slot = MT8NRE_SBT_METADATA_INVALID_SLOT;
    }
    MT8NRteContextObj *ctx = te_ctx_from_handle(ctx_handle, err, err_cap, "mt8nr_rtengine_record_engine_trace_on_encoder");
    if (!ctx) return MT8NRE_ERR_STATE;
    if (!call) return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "engine trace call is NULL");
    if (call->struct_size && call->struct_size != sizeof(MT8NRteEngineTraceCall))
        return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "engine trace call struct_size mismatch (%u != %zu)",
                       call->struct_size, sizeof(MT8NRteEngineTraceCall));
    if (call->op != MT8NRE_ENGINE_TRACE_DIRECT && call->op != MT8NRE_ENGINE_TRACE_INDIRECT)
        return te_fail(err, err_cap, MT8NRE_ERR_INVALID, "engine trace call op %u must be DIRECT (1) or INDIRECT (2)", call->op);
    if (call->op == MT8NRE_ENGINE_TRACE_DIRECT &&
        (call->flags & (MT8NRE_TRACE_FLAG_INDIRECT_THREADS | MT8NRE_TRACE_FLAG_INDIRECT_THREADGROUPS)))
        return te_fail(err, err_cap, MT8NRE_ERR_INVALID,
                       "direct engine trace call carries indirect dispatch flags; set op=MT8NRE_ENGINE_TRACE_INDIRECT or op=MT8NRE_ENGINE_TRACE_DIRECT for MT8_HUB_OP_TRACE_RAYS");
    if (will_record_cb && will_record_cb(will_user, call) != 0) {
        @synchronized (ctx) { ctx->_stats.traces_aborted_by_callback++; }
        return te_fail(err, err_cap, MT8NRE_ERR_ABORTED,
                       "engine trace declined by will_record callback (op=%u pipeline_token=%llu)",
                       call->op, (unsigned long long)call->pipeline_token);
    }
    MT8NRteTraceOptions o;
    memset(&o, 0, sizeof(o));
    o.struct_size = (uint32_t)sizeof(o);
    o.sbt_table = call->sbt_table;
    o.arg_table = call->arg_table;
    o.bridged_argument_table = call->bridged_argument_table;
    o.threads_per_threadgroup[0] = call->threads_per_threadgroup[0];
    o.threads_per_threadgroup[1] = call->threads_per_threadgroup[1];
    o.threads_per_threadgroup[2] = call->threads_per_threadgroup[2];
    o.expected_pipeline_generation = call->expected_pipeline_generation;
    o.expected_tlas_generation = call->expected_tlas_generation;
    o.expected_sbt_generation = call->expected_sbt_generation;
    MT8NRteTraceResult local;
    memset(&local, 0, sizeof(local));
    local.struct_size = (uint32_t)sizeof(local);
    local.metadata_slot = MT8NRE_SBT_METADATA_INVALID_SLOT;
    MT8NRteTraceResult *dst = out_result ? out_result : &local;
    BOOL resultValid = NO;
    int rc;
    if (call->op == MT8NRE_ENGINE_TRACE_DIRECT) {
        rc = te_record_trace_internal(ctx, bridged_compute_encoder, call->pipeline_token, call->tlas_token,
                                      &call->regions, call->width, call->height, call->depth, 0, NO, YES,
                                      call->flags, &o, dst, &resultValid, err, err_cap);
    } else {
        uint32_t f = call->flags;
        if (!(f & (MT8NRE_TRACE_FLAG_INDIRECT_THREADS | MT8NRE_TRACE_FLAG_INDIRECT_THREADGROUPS)))
            f |= MT8NRE_TRACE_FLAG_INDIRECT_THREADS;
        rc = te_record_trace_internal(ctx, bridged_compute_encoder, call->pipeline_token, call->tlas_token,
                                      &call->regions, 0, 0, 0, call->indirect_dispatch_address, YES, YES,
                                      f, &o, dst, &resultValid, err, err_cap);
    }
    if (did_record_cb) did_record_cb(did_user, call, resultValid ? dst : NULL, rc);
    return rc;
}
