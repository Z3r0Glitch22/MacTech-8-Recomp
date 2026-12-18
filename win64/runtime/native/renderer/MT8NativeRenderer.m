// MT8 Full Native Integration Mandate (V14A167) — independent native Metal 4 renderer.
// Objective-C ARC backend implementing the MT8NativeRenderer.h C ABI directly on Metal 4.
// No MoltenVK/Vulkan types, objects or linkage.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <MetalFX/MTL4FXSpatialScaler.h>
#import <QuartzCore/CAMetalLayer.h>
#include <CommonCrypto/CommonDigest.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>

#import "MT8NativeRenderer.h"
#import "../MT8NativeMetal4.h"

static void nr_err(char *err, size_t cap, const char *fmt, ...) {
    if (!err || !cap) return;
    va_list ap; va_start(ap, fmt); vsnprintf(err, cap, fmt, ap); va_end(ap);
}

@class MT8NROCtx;

typedef enum MT8NRKind {
    NRK_NONE = 0, NRK_MEMORY, NRK_BUFFER, NRK_IMAGE, NRK_IMAGE_VIEW, NRK_SAMPLER,
    NRK_SHADER_LIBRARY, NRK_SHADER_MODULE, NRK_PIPELINE, NRK_DESCRIPTOR_LAYOUT,
    NRK_PIPELINE_LAYOUT, NRK_DESCRIPTOR_POOL, NRK_DESCRIPTOR_SET, NRK_COMMAND_POOL,
    NRK_COMMAND, NRK_FENCE, NRK_SEMAPHORE, NRK_TIMESTAMP_POOL, NRK_RENDER_TARGET,
    NRK_SURFACE, NRK_SWAPCHAIN, NRK_METALFX
} MT8NRKind;

@interface MT8NROBase : NSObject
@property (nonatomic, weak) MT8NROCtx *ctx;
@property (nonatomic) uint64_t generation;
@property (nonatomic) uint32_t kind;
@property (nonatomic) int inflight;
@property (nonatomic) int childRefs;
@property (nonatomic) BOOL destroyed;
@property (nonatomic) BOOL resident;
@property (nonatomic) uint64_t registeredBytes;
@property (nonatomic, strong) id<MTLAllocation> residencyAllocation;
@property (nonatomic, weak) MT8NROBase *parentResource;
@property (nonatomic, copy) NSString *registryLabel;
- (void)releaseOwnedRefs:(NSMutableArray *)more;
@end
@implementation MT8NROBase
- (void)releaseOwnedRefs:(NSMutableArray *)more { (void)more; }
@end

@interface MT8NROCtx : NSObject
@property (nonatomic, strong) id<MTLDevice> device;
@property (nonatomic, strong) id<MTL4CommandQueue> queue;
@property (nonatomic, strong) id<MTLResidencySet> residency;
@property (nonatomic, strong) id<MTL4Compiler> compiler;
@property (nonatomic, strong) NSMutableDictionary *registry;
@property (nonatomic, strong) NSMutableDictionary *liveByKind;
@property (nonatomic, strong) NSMutableDictionary *bytesByKind;
@property (nonatomic, strong) NSMutableArray *retireList;
@property (nonatomic) uint64_t nextGeneration;
@property (nonatomic) uint64_t destroyPending, retiredTotal, rejected, bindUpdates, committedCommands;
@property (nonatomic, strong) NSString *aotDir;
@property (nonatomic, strong) NSDictionary *aotTargets; // spirv_sha256 -> target dictionary
@property (nonatomic, strong) NSMutableDictionary *librariesByPath;
@property (nonatomic) uint32_t aotTargetsCount, aotPipelinesCount, aotLoadedCount;
@property (nonatomic) uint64_t timestampFrequency;
@property (nonatomic, strong) id<MTLSharedEvent> idleEvent;
@property (nonatomic) uint64_t idleValue;
@end

@implementation MT8NROCtx
- (instancetype)init {
    self = [super init];
    if (self) {
        _registry = [NSMutableDictionary new];
        _liveByKind = [NSMutableDictionary new];
        _bytesByKind = [NSMutableDictionary new];
        _retireList = [NSMutableArray new];
        _librariesByPath = [NSMutableDictionary new];
        _nextGeneration = 1;
    }
    return self;
}
@end

static uint64_t nr_register(MT8NROCtx *ctx, MT8NROBase *obj, uint32_t kind, uint64_t bytes, NSString *label) {
    @synchronized (ctx) {
        uint64_t gen = ctx.nextGeneration++;
        obj.ctx = ctx; obj.generation = gen; obj.kind = kind; obj.registeredBytes = bytes;
        obj.registryLabel = label ?: @"";
        ctx.registry[@(gen)] = obj;
        NSNumber *k = @(kind);
        ctx.liveByKind[k] = @([ctx.liveByKind[k] unsignedLongLongValue] + 1);
        ctx.bytesByKind[k] = @([ctx.bytesByKind[k] unsignedLongLongValue] + bytes);
        return gen;
    }
}
@interface MT8NROCtx (Retire)
- (void)finalizeRetire:(MT8NROBase *)obj;
@end
static void nr_note_destroy(MT8NROCtx *ctx, MT8NROBase *obj) {
    if (!obj) return;
    BOOL finalize = NO;
    @synchronized (ctx) {
        if (obj.destroyed || !obj.generation) { ctx.rejected++; return; }
        obj.destroyed = YES;
        ctx.destroyPending++;
        if (obj.inflight == 0 && obj.childRefs == 0) finalize = YES;
    }
    if (finalize) [ctx finalizeRetire:obj];
}
@implementation MT8NROCtx (Retire)
- (void)finalizeRetire:(MT8NROBase *)obj {
    if (!obj) return;
    MT8NROBase *keep = obj;
    NSMutableArray *more = [NSMutableArray array];
    id<MTLAllocation> alloc = nil;
    BOOL removeRes = NO;
    @synchronized (self) {
        if (!keep.generation) return;
        if (keep.destroyed && (keep.inflight > 0 || keep.childRefs > 0)) return;
        [keep releaseOwnedRefs:more];
        if (keep.parentResource) {
            MT8NROBase *p = keep.parentResource;
            if (p.childRefs > 0) p.childRefs--;
            keep.parentResource = nil;
            if (p.destroyed && p.inflight == 0 && p.childRefs == 0 && p.generation) [more addObject:p];
        }
        if (keep.resident) { removeRes = YES; alloc = keep.residencyAllocation; keep.resident = NO; }
        [self.registry removeObjectForKey:@(keep.generation)];
        NSNumber *k = @(keep.kind);
        uint64_t live = [self.liveByKind[k] unsignedLongLongValue];
        if (live) self.liveByKind[k] = @(live - 1);
        uint64_t bytes = [self.bytesByKind[k] unsignedLongLongValue];
        self.bytesByKind[k] = @(bytes >= keep.registeredBytes ? bytes - keep.registeredBytes : 0);
        keep.generation = 0; keep.kind = NRK_NONE;
        self.retiredTotal++;
        if (self.destroyPending) self.destroyPending--;
    }
    if (removeRes && alloc) {
        [self.residency removeAllocation:alloc];
        [self.residency commit];
    }
    for (MT8NROBase *r in more) {
        if (!r.generation) continue;
        if (r.inflight > 0 || r.childRefs > 0) { r.destroyed = YES; continue; }
        [self finalizeRetire:r];
    }
}
@end

static void nr_retain_inflight(MT8NROCtx *ctx, id object) {
    @synchronized (ctx) {
        if ([object isKindOfClass:[MT8NROBase class]]) ((MT8NROBase *)object).inflight++;
    }
}
static void nr_release_inflight(MT8NROCtx *ctx, NSArray *objects) {
    NSMutableArray *fin = [NSMutableArray array];
    @synchronized (ctx) {
        for (id o in objects) {
            if (![o isKindOfClass:[MT8NROBase class]]) continue;
            MT8NROBase *r = (MT8NROBase *)o;
            if (r.inflight > 0) r.inflight--;
            if (r.destroyed && r.inflight == 0 && r.childRefs == 0 && r.generation) [fin addObject:r];
        }
    }
    for (MT8NROBase *r in fin) [ctx finalizeRetire:r];
}
static BOOL nr_valid(MT8NROCtx *ctx, MT8NROBase *obj, uint32_t kind) {
    if (!obj) return NO;
    BOOL ok = NO;
    @synchronized (ctx) {
        ok = (obj.generation != 0 && obj.kind == kind && !obj.destroyed && obj.ctx == ctx);
        if (!ok) ctx.rejected++;
    }
    return ok;
}
static void nr_add_child(MT8NROCtx *ctx, MT8NROBase *parent, MT8NROBase *child) {
    if (!parent || !child) return;
    @synchronized (ctx) {
        if (child.parentResource) return;
        parent.childRefs++;
        child.parentResource = parent;
    }
}
static void nr_add_owned(MT8NROCtx *ctx, MT8NROBase *owner, MT8NROBase *child, NSMutableArray *list) {
    @synchronized (ctx) {
        if ([list indexOfObjectIdenticalTo:child] != NSNotFound) return;
        [list addObject:child];
        child.childRefs++;
    }
}
static MTLPixelFormat nr_pixel_format(uint32_t fmt) {
    switch (fmt) {
        case MT8NR_FMT_R8_UNORM: return MTLPixelFormatR8Unorm;
        case MT8NR_FMT_R8_UINT: return MTLPixelFormatR8Uint;
        case MT8NR_FMT_R16_UINT: return MTLPixelFormatR16Uint;
        case MT8NR_FMT_R16G16_UINT: return MTLPixelFormatRG16Uint;
        case MT8NR_FMT_R32_UINT: return MTLPixelFormatR32Uint;
        case MT8NR_FMT_R32_SFLOAT: return MTLPixelFormatR32Float;
        case MT8NR_FMT_R16G16_SFLOAT: return MTLPixelFormatRG16Float;
        case MT8NR_FMT_R16G16B16A16_SFLOAT: return MTLPixelFormatRGBA16Float;
        case MT8NR_FMT_R32G32_SFLOAT: return MTLPixelFormatRG32Float;
        case MT8NR_FMT_R32G32B32A32_SFLOAT: return MTLPixelFormatRGBA32Float;
        case MT8NR_FMT_R8G8B8A8_UNORM: return MTLPixelFormatRGBA8Unorm;
        case MT8NR_FMT_B8G8R8A8_UNORM: return MTLPixelFormatBGRA8Unorm;
        case MT8NR_FMT_R8G8_UNORM: return MTLPixelFormatRG8Unorm;
        case MT8NR_FMT_R16_UNORM: return MTLPixelFormatR16Unorm;
        case MT8NR_FMT_R16_SFLOAT: return MTLPixelFormatR16Float;
        case MT8NR_FMT_DEPTH32_SFLOAT: return MTLPixelFormatDepth32Float;
        case MT8NR_FMT_DEPTH32_SFLOAT_STENCIL8: return MTLPixelFormatDepth32Float_Stencil8;
        case MT8NR_FMT_BC7_RGBA_UNORM: return MTLPixelFormatBC7_RGBAUnorm;
        default: return MTLPixelFormatInvalid;
    }
}
static MTLSamplerMinMagFilter nr_minmag(uint32_t f) { return f ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest; }
static MTLSamplerMipFilter nr_mip(uint32_t f) { return f == 2 ? MTLSamplerMipFilterLinear : (f == 1 ? MTLSamplerMipFilterNearest : MTLSamplerMipFilterNotMipmapped); }
static MTLSamplerAddressMode nr_addr(uint32_t m) {
    switch (m) { case 1: return MTLSamplerAddressModeMirrorRepeat; case 2: return MTLSamplerAddressModeClampToEdge;
        case 3: return MTLSamplerAddressModeClampToZero; default: return MTLSamplerAddressModeRepeat; }
}
static uint64_t nr_texel_bytes(MTLTextureDescriptor *d) {
    NSUInteger bpr = 0, bpi = 0, total = 0;
    if ([d respondsToSelector:@selector(storageMode)]) {
        // approximate live byte accounting from pixel format and dimensions
        NSUInteger px = (NSUInteger)d.width * (NSUInteger)d.height * (NSUInteger)d.depth;
        NSUInteger bpp = 4;
        switch (d.pixelFormat) {
            case MTLPixelFormatR8Unorm: case MTLPixelFormatR8Uint: bpp = 1; break;
            case MTLPixelFormatR16Uint: case MTLPixelFormatR16Float: case MTLPixelFormatR16Unorm: case MTLPixelFormatRG8Unorm: bpp = 2; break;
            case MTLPixelFormatRGBA16Float: case MTLPixelFormatRG16Uint: case MTLPixelFormatRG32Float: case MTLPixelFormatDepth32Float: bpp = 8; break;
            case MTLPixelFormatRGBA32Float: bpp = 16; break;
            default: bpp = 4; break;
        }
        total = px * bpp * (d.mipmapLevelCount ? d.mipmapLevelCount : 1) * (d.arrayLength ? d.arrayLength : 1);
        (void)bpr; (void)bpi;
    }
    return (uint64_t)total;
}

/* ---------------- context ---------------- */
int mt8nr_context_create(MT8NRContext *out, char *name, size_t name_cap,
                         uint64_t *working_set, uint32_t *metal4, char *err, size_t err_cap) {
    if (!out) { nr_err(err, err_cap, "null out"); return MT8NR_ERR_INVALID; }
    *out = NULL;
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) { nr_err(err, err_cap, "no Metal device"); return MT8NR_ERR_DEVICE; }
        BOOL m4 = [device supportsFamily:MTLGPUFamilyMetal4];
        id<MTL4CommandQueue> queue = m4 ? [device newMTL4CommandQueue] : nil;
        if (!queue) { nr_err(err, err_cap, "MTL4CommandQueue unavailable"); return MT8NR_ERR_UNSUPPORTED; }
        NSError *e = nil;
        id<MTLResidencySet> residency = [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&e];
        if (!residency) { nr_err(err, err_cap, "residency set: %s", e.localizedDescription.UTF8String ?: "error"); return MT8NR_ERR_DEVICE; }
        [queue addResidencySet:residency];
        [residency commit];
        id<MTLSharedEvent> idleEvent = [device newSharedEvent];
        if (!idleEvent) { nr_err(err, err_cap, "idle shared event unavailable"); return MT8NR_ERR_DEVICE; }
        MT8NROCtx *ctx = [MT8NROCtx new];
        ctx.device = device; ctx.queue = queue; ctx.residency = residency; ctx.idleEvent = idleEvent; ctx.idleValue = 0;
        ctx.timestampFrequency = [device respondsToSelector:@selector(queryTimestampFrequency)] ? [device queryTimestampFrequency] : 0;
        if (name && name_cap) snprintf(name, name_cap, "%s", device.name.UTF8String ?: "Metal device");
        if (working_set) *working_set = device.recommendedMaxWorkingSetSize;
        if (metal4) *metal4 = m4 ? 1u : 0u;
        *out = (__bridge_retained void *)ctx;
        return MT8NR_OK;
    }
}
void mt8nr_context_destroy(MT8NRContext handle) {
    if (!handle) return;
    @autoreleasepool {
        MT8NROCtx *ctx = (__bridge_transfer MT8NROCtx *)handle;
        @synchronized (ctx) {
            [ctx.queue removeResidencySet:ctx.residency];
            [ctx.residency commit];
        }
        ctx.queue = nil; ctx.residency = nil; ctx.device = nil; ctx.compiler = nil;
    }
}
void *mt8nr_context_device(MT8NRContext handle) {
    return handle ? (__bridge void *)((__bridge MT8NROCtx *)handle).device : NULL;
}
void *mt8nr_context_queue(MT8NRContext handle) {
    return handle ? (__bridge void *)((__bridge MT8NROCtx *)handle).queue : NULL;
}
void *mt8nr_context_residency(MT8NRContext handle) {
    return handle ? (__bridge void *)((__bridge MT8NROCtx *)handle).residency : NULL;
}
uint64_t mt8nr_context_timestamp_frequency(MT8NRContext handle) {
    return handle ? ((__bridge MT8NROCtx *)handle).timestampFrequency : 0;
}
double mt8nr_context_timestamp_period_ns(MT8NRContext handle) {
    uint64_t hz = mt8nr_context_timestamp_frequency(handle);
    return hz ? 1000000000.0 / (double)hz : 0.0;
}
uint64_t mt8nr_sparse_page_size(MT8NRContext handle) {
    if (!handle) return 0;
    MT8NROCtx *ctx = (__bridge MT8NROCtx *)handle;
    return [ctx.device sparseTileSizeInBytesForSparsePageSize:MTLSparsePageSize64];
}
int mt8nr_context_registry_stats(MT8NRContext handle, MT8NRRegistryStats *out) {
    if (!handle || !out) return MT8NR_ERR_INVALID;
    MT8NROCtx *ctx = (__bridge MT8NROCtx *)handle;
    @synchronized (ctx) {
        memset(out, 0, sizeof *out);
        uint64_t total = 0;
        for (NSNumber *k in ctx.liveByKind) total += [ctx.liveByKind[k] unsignedLongLongValue];
        out->live_total = total;
        #define NR_LIVE(field, k) out->field = [ctx.liveByKind[@(k)] unsignedLongLongValue]
        NR_LIVE(live_memories, NRK_MEMORY); NR_LIVE(live_buffers, NRK_BUFFER); NR_LIVE(live_images, NRK_IMAGE);
        NR_LIVE(live_image_views, NRK_IMAGE_VIEW); NR_LIVE(live_samplers, NRK_SAMPLER);
        NR_LIVE(live_shader_libraries, NRK_SHADER_LIBRARY); NR_LIVE(live_shader_modules, NRK_SHADER_MODULE);
        NR_LIVE(live_pipelines, NRK_PIPELINE); NR_LIVE(live_descriptor_layouts, NRK_DESCRIPTOR_LAYOUT);
        NR_LIVE(live_pipeline_layouts, NRK_PIPELINE_LAYOUT); NR_LIVE(live_descriptor_pools, NRK_DESCRIPTOR_POOL);
        NR_LIVE(live_descriptor_sets, NRK_DESCRIPTOR_SET); NR_LIVE(live_command_pools, NRK_COMMAND_POOL);
        NR_LIVE(live_commands, NRK_COMMAND); NR_LIVE(live_fences, NRK_FENCE);
        NR_LIVE(live_semaphores, NRK_SEMAPHORE); NR_LIVE(live_timestamp_pools, NRK_TIMESTAMP_POOL);
        NR_LIVE(live_render_targets, NRK_RENDER_TARGET); NR_LIVE(live_surfaces, NRK_SURFACE);
        NR_LIVE(live_swapchains, NRK_SWAPCHAIN); NR_LIVE(live_metalfx, NRK_METALFX);
        #undef NR_LIVE
        out->destroy_pending = ctx.destroyPending; out->retired_total = ctx.retiredTotal;
        out->rejected_invalid_handles = ctx.rejected; out->bind_updates = ctx.bindUpdates;
        out->committed_commands = ctx.committedCommands; out->next_generation = ctx.nextGeneration;
        out->memory_bytes_live = [ctx.bytesByKind[@(NRK_MEMORY)] unsignedLongLongValue];
        out->buffer_bytes_live = [ctx.bytesByKind[@(NRK_BUFFER)] unsignedLongLongValue];
        out->image_bytes_live = [ctx.bytesByKind[@(NRK_IMAGE)] unsignedLongLongValue];
        out->timestamp_frequency_hz = ctx.timestampFrequency;
    }
    return MT8NR_OK;
}
uint64_t mt8nr_resource_generation(void *handle) {
    return (handle && [(__bridge id)handle isKindOfClass:[MT8NROBase class]]) ? ((__bridge MT8NROBase *)handle).generation : 0;
}
uint32_t mt8nr_resource_kind(void *handle) {
    return (handle && [(__bridge id)handle isKindOfClass:[MT8NROBase class]]) ? ((__bridge MT8NROBase *)handle).kind : 0;
}

/* ---------------- AOT manifest ---------------- */
int mt8nr_context_set_aot_path(MT8NRContext handle, const char *aot_dir, char *err, size_t err_cap) {
    if (!handle || !aot_dir) { nr_err(err, err_cap, "invalid aot path"); return MT8NR_ERR_INVALID; }
    MT8NROCtx *ctx = (__bridge MT8NROCtx *)handle;
    @autoreleasepool {
        NSString *dir = [NSString stringWithUTF8String:aot_dir];
        ctx.aotDir = dir;
        NSData *data = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"native_pipeline_manifest.json"]];
        if (!data) { nr_err(err, err_cap, "native_pipeline_manifest.json not found in %s", aot_dir); return MT8NR_ERR_INVALID; }
        NSError *e = nil;
        id root = [NSJSONSerialization JSONObjectWithData:data options:0 error:&e];
        if (![root isKindOfClass:[NSDictionary class]] || ![root[@"targets"] isKindOfClass:[NSArray class]]) {
            nr_err(err, err_cap, "manifest parse failed: %s", e.localizedDescription.UTF8String ?: "bad schema"); return MT8NR_ERR_INVALID;
        }
        NSMutableDictionary *targets = [NSMutableDictionary new];
        for (NSDictionary *t in root[@"targets"]) {
            NSString *sha = t[@"spirv_sha256"];
            if ([sha isKindOfClass:[NSString class]] && sha.length) targets[sha] = t;
        }
        ctx.aotTargets = targets;
        ctx.aotTargetsCount = (uint32_t)targets.count;
        NSNumber *obs = root[@"observed_pipelines"];
        ctx.aotPipelinesCount = [obs isKindOfClass:[NSNumber class]] ? [obs unsignedIntValue] : (uint32_t)targets.count;
        return MT8NR_OK;
    }
}
int mt8nr_context_aot_stats(MT8NRContext handle, uint32_t *targets, uint32_t *pipelines,
                            uint32_t *loaded_metallibs, char *err, size_t err_cap) {
    if (!handle) { nr_err(err, err_cap, "null ctx"); return MT8NR_ERR_INVALID; }
    MT8NROCtx *ctx = (__bridge MT8NROCtx *)handle;
    if (targets) *targets = ctx.aotTargetsCount;
    if (pipelines) *pipelines = ctx.aotPipelinesCount;
    if (loaded_metallibs) *loaded_metallibs = ctx.aotLoadedCount;
    return MT8NR_OK;
}

/* ---------------- memory ---------------- */
@interface MT8NROMemory : MT8NROBase
@property (nonatomic, strong) id<MTLHeap> heap;
@property (nonatomic) uint64_t size, used;
@property (nonatomic) uint32_t placement; // 0 normal, 1 placement sparse
@end
@implementation MT8NROMemory
@end
int mt8nr_memory_create(MT8NRContext handle, uint64_t size, uint32_t placement,
                        const char *label, MT8NRMemory *out, char *err, size_t err_cap) {
    if (!handle || !out || !size) { nr_err(err, err_cap, "invalid memory create"); return MT8NR_ERR_INVALID; }
    *out = NULL;
    MT8NROCtx *ctx = (__bridge MT8NROCtx *)handle;
    @autoreleasepool {
        MTLHeapDescriptor *d = [MTLHeapDescriptor new];
        d.size = (NSUInteger)size;
        d.storageMode = MTLStorageModePrivate;
        d.type = MTLHeapTypePlacement;
        id<MTLHeap> heap = [ctx.device newHeapWithDescriptor:d];
        if (!heap) { nr_err(err, err_cap, "MTLHeap allocation failed"); return MT8NR_ERR_OOM; }
        if (label && *label) heap.label = @(label);
        MT8NROMemory *m = [MT8NROMemory new];
        m.heap = heap; m.size = size; m.placement = placement;
        nr_register(ctx, m, NRK_MEMORY, size, label ? @(label) : @"memory");
        *out = (__bridge_retained void *)m;
        return MT8NR_OK;
    }
}
void mt8nr_memory_destroy(MT8NRMemory handle) {
    if (!handle) return;
    @autoreleasepool { MT8NROMemory *m = (__bridge_transfer MT8NROMemory *)handle; nr_note_destroy(m.ctx, m); }
}
uint64_t mt8nr_memory_size(MT8NRMemory handle) { return handle ? ((__bridge MT8NROMemory *)handle).size : 0; }
uint64_t mt8nr_memory_used(MT8NRMemory handle) { return handle ? ((__bridge MT8NROMemory *)handle).used : 0; }

/* ---------------- buffer ---------------- */
@interface MT8NROBuffer : MT8NROBase
@property (nonatomic) MT8NRBufferDesc desc;
@property (nonatomic, strong) NSData *labelData;
@property (nonatomic, strong) id<MTLBuffer> mtl;
@property (nonatomic, strong) id<MTLHeap> placementHeap;
@property (nonatomic) uint64_t offsetInMemory;
@property (nonatomic) BOOL bound;
@property (nonatomic) BOOL mapped;
@property (nonatomic, weak) MT8NROMemory *memory;
@end
@implementation MT8NROBuffer
- (void)releaseOwnedRefs:(NSMutableArray *)more { (void)more; }
@end
static MTLResourceOptions nr_buffer_options(uint32_t storage) {
    return storage == MT8NR_STORAGE_SHARED ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate;
}
int mt8nr_buffer_plan(MT8NRContext handle, const MT8NRBufferDesc *desc, MT8NRMemoryRequirements *out) {
    if (!handle || !desc || !out) return MT8NR_ERR_INVALID;
    memset(out, 0, sizeof *out);
    out->alignment = 256;
    out->memory_type_bits = (desc->usage & MT8NR_BUF_DEVICE_ADDRESS) ? 3u : 1u;
    if (desc->flags & 1u) {
        uint64_t page = mt8nr_sparse_page_size(handle);
        if (!page) return MT8NR_ERR_UNSUPPORTED;
        out->size = (desc->size + page - 1) & ~(page - 1);
        out->alignment = page; out->sparse_page_size = (uint32_t)page; out->memory_type_bits = 2;
    } else out->size = desc->size;
    return MT8NR_OK;
}
int mt8nr_buffer_create(MT8NRContext handle, const MT8NRBufferDesc *desc,
                        MT8NRBuffer *out, char *err, size_t err_cap) {
    if (!handle || !desc || !desc->size || !out) { nr_err(err, err_cap, "invalid buffer create"); return MT8NR_ERR_INVALID; }
    *out = NULL;
    MT8NROCtx *ctx = (__bridge MT8NROCtx *)handle;
    MT8NROBuffer *b = [MT8NROBuffer new];
    MT8NRBufferDesc dd = *desc;
    dd.label = NULL;
    b.desc = dd;
    b.labelData = desc->label ? [NSData dataWithBytes:desc->label length:strlen(desc->label) + 1] : nil;
    if (desc->flags & 1u) {
        id<MTLBuffer> mtl = [ctx.device newBufferWithLength:(NSUInteger)desc->size
                                                   options:nr_buffer_options(desc->storage)
                                   placementSparsePageSize:MTLSparsePageSize64];
        if (!mtl) { nr_err(err, err_cap, "placement sparse buffer allocation failed"); return MT8NR_ERR_OOM; }
        b.mtl = mtl; b.bound = YES; b.resident = YES; b.residencyAllocation = mtl;
        @synchronized (ctx) { [ctx.residency addAllocation:mtl]; [ctx.residency commit]; }
    }
    nr_register(ctx, b, NRK_BUFFER, desc->size, desc->label ? @(desc->label) : @"buffer");
    *out = (__bridge_retained void *)b;
    return MT8NR_OK;
}
int mt8nr_buffer_bind_memory(MT8NRBuffer handle, MT8NRMemory mem_handle, uint64_t offset,
                             char *err, size_t err_cap) {
    if (!handle || !mem_handle) { nr_err(err, err_cap, "invalid buffer bind"); return MT8NR_ERR_INVALID; }
    MT8NROBuffer *b = (__bridge MT8NROBuffer *)handle;
    MT8NROMemory *m = (__bridge MT8NROMemory *)mem_handle;
    MT8NROCtx *ctx = b.ctx;
    if (!nr_valid(ctx, b, NRK_BUFFER) || !nr_valid(ctx, m, NRK_MEMORY)) return MT8NR_ERR_REGISTRY;
    if (b.bound) { nr_err(err, err_cap, "buffer already bound"); return MT8NR_ERR_INVALID; }
    if (m.placement == 0) { nr_err(err, err_cap, "memory is not placement-capable"); return MT8NR_ERR_INVALID; }
    @autoreleasepool {
        MTLResourceOptions opts = nr_buffer_options(b.desc.storage);
        NSUInteger need = [ctx.device heapBufferSizeAndAlignWithLength:(NSUInteger)b.desc.size options:opts].size;
        NSUInteger align = [ctx.device heapBufferSizeAndAlignWithLength:(NSUInteger)b.desc.size options:opts].align;
        if (align < 1) align = 1;
        uint64_t off = offset;
        if (off == 0) off = (m.used + align - 1) & ~(uint64_t)(align - 1);
        if ((off % align) || off + need > m.size) { nr_err(err, err_cap, "buffer placement out of range/alignment"); return MT8NR_ERR_INVALID; }
        id<MTLBuffer> mtl = [m.heap newBufferWithLength:(NSUInteger)b.desc.size options:opts offset:(NSUInteger)off];
        if (!mtl) { nr_err(err, err_cap, "heap buffer allocation failed"); return MT8NR_ERR_OOM; }
        b.mtl = mtl; b.bound = YES; b.offsetInMemory = off; b.memory = m;
        b.resident = YES; b.residencyAllocation = mtl;
        @synchronized (ctx) { m.used += need; if (m.used > m.size) m.used = m.size; [ctx.residency addAllocation:mtl]; [ctx.residency commit]; }
        nr_add_child(ctx, m, b);
        return MT8NR_OK;
    }
}
int mt8nr_buffer_create_bound(MT8NRContext handle, uint64_t size, uint32_t usage, uint32_t storage,
                              const void *initial_bytes, const char *label,
                              MT8NRBuffer *out, char *err, size_t err_cap) {
    MT8NRBufferDesc d = {size, usage, storage, 0, 0, label};
    int rc = mt8nr_buffer_create(handle, &d, out, err, err_cap);
    if (rc != MT8NR_OK) return rc;
    MT8NROCtx *ctx = (__bridge MT8NROCtx *)handle;
    MT8NROBuffer *b = (__bridge MT8NROBuffer *)*out;
    @autoreleasepool {
        MTLResourceOptions opts = nr_buffer_options(storage);
        id<MTLBuffer> mtl = [ctx.device newBufferWithLength:(NSUInteger)size options:opts];
        if (!mtl) { mt8nr_buffer_destroy(*out); *out = NULL; nr_err(err, err_cap, "Metal buffer allocation failed"); return MT8NR_ERR_OOM; }
        if (initial_bytes && storage == MT8NR_STORAGE_SHARED) memcpy(mtl.contents, initial_bytes, (size_t)size);
        if (label && *label) mtl.label = @(label);
        b.mtl = mtl; b.bound = YES; b.resident = YES; b.residencyAllocation = mtl;
        @synchronized (ctx) { [ctx.residency addAllocation:mtl]; [ctx.residency commit]; }
        return MT8NR_OK;
    }
}
void mt8nr_buffer_destroy(MT8NRBuffer handle) {
    if (!handle) return;
    @autoreleasepool { MT8NROBuffer *b = (__bridge_transfer MT8NROBuffer *)handle; nr_note_destroy(b.ctx, b); }
}
uint64_t mt8nr_buffer_size(MT8NRBuffer handle) { return handle ? ((__bridge MT8NROBuffer *)handle).desc.size : 0; }
uint64_t mt8nr_buffer_device_address(MT8NRBuffer handle) {
    if (!handle) return 0;
    MT8NROBuffer *b = (__bridge MT8NROBuffer *)handle;
    return b.mtl ? b.mtl.gpuAddress : 0;
}
void *mt8nr_buffer_map(MT8NRBuffer handle, uint64_t offset, uint64_t size) {
    if (!handle) return NULL;
    MT8NROBuffer *b = (__bridge MT8NROBuffer *)handle;
    if (!b.mtl || b.desc.storage != MT8NR_STORAGE_SHARED || offset > b.desc.size || size > b.desc.size - offset) return NULL;
    b.mapped = YES;
    return (uint8_t *)b.mtl.contents + offset;
}
void mt8nr_buffer_unmap(MT8NRBuffer handle) {
    if (!handle) return;
    ((__bridge MT8NROBuffer *)handle).mapped = NO;
}
int mt8nr_queue_bind_sparse(MT8NRContext handle, uint32_t bind_count, const MT8NRSparseBind *binds,
                            char *err, size_t err_cap) {
    if (!handle || !binds || !bind_count) { nr_err(err, err_cap, "invalid sparse bind"); return MT8NR_ERR_INVALID; }
    MT8NROCtx *ctx = (__bridge MT8NROCtx *)handle;
    uint64_t page = mt8nr_sparse_page_size(handle);
    if (!page) { nr_err(err, err_cap, "sparse page size unavailable"); return MT8NR_ERR_UNSUPPORTED; }
    MTL4UpdateSparseBufferMappingOperation *ops = calloc(bind_count, sizeof *ops);
    if (!ops) return MT8NR_ERR_OOM;
    for (uint32_t i = 0; i < bind_count; i++) {
        MT8NROBuffer *b = (__bridge MT8NROBuffer *)binds[i].buffer;
        MT8NROMemory *m = (__bridge MT8NROMemory *)binds[i].memory;
        if (!nr_valid(ctx, b, NRK_BUFFER) || !nr_valid(ctx, m, NRK_MEMORY) || !b.mtl || !m.heap) { free(ops); nr_err(err, err_cap, "invalid sparse resource"); return MT8NR_ERR_REGISTRY; }
        if ((binds[i].offset % page) || (binds[i].memory_offset % page) || (binds[i].size % page)) { free(ops); nr_err(err, err_cap, "sparse bind not page aligned"); return MT8NR_ERR_INVALID; }
        ops[i].mode = MTLSparseTextureMappingModeMap;
        ops[i].bufferRange = NSMakeRange((NSUInteger)(binds[i].offset / page), (NSUInteger)(binds[i].size / page));
        ops[i].heapOffset = (NSUInteger)(binds[i].memory_offset / page);
    }
    for (uint32_t i = 0; i < bind_count; i++) {
        MT8NROBuffer *b = (__bridge MT8NROBuffer *)binds[i].buffer;
        MT8NROMemory *m = (__bridge MT8NROMemory *)binds[i].memory;
        [ctx.queue updateBufferMappings:b.mtl heap:m.heap operations:&ops[i] count:1];
    }
    free(ops);
    return MT8NR_OK;
}

/* ---------------- image / view / sampler ---------------- */
@class MT8NROImage;
@interface MT8NROImageView : MT8NROBase
@property (nonatomic, strong) id<MTLTexture> mtlTexture;
@property (nonatomic, weak) MT8NROImage *imageRef;
@property (nonatomic) uint32_t format, width, height, depth, mips, layers;
@end
@implementation MT8NROImageView
@end
// Forward declaration workaround: define MT8NROImage before its view property use.
@interface MT8NROImage : MT8NROBase
@property (nonatomic) MT8NRImageDesc desc;
@property (nonatomic, strong) NSData *labelData;
@property (nonatomic, strong) id<MTLTexture> mtl;
@property (nonatomic) uint64_t offsetInMemory;
@property (nonatomic) BOOL bound;
@property (nonatomic, weak) MT8NROMemory *memory;
@property (nonatomic, strong) NSMutableArray *cachedViews;
// Swapchain acquisition support.
@property (nonatomic, strong) id<CAMetalDrawable> drawable;
@property (nonatomic) BOOL swapchainOwned;
@end
@implementation MT8NROImage
- (void)releaseOwnedRefs:(NSMutableArray *)more {
    for (MT8NROBase *v in self.cachedViews) if (v.generation) [more addObject:v];
    [self.cachedViews removeAllObjects];
}
@end

static MTLTextureDescriptor *nr_texture_descriptor(const MT8NRImageDesc *desc) {
    MTLTextureDescriptor *d = [[MTLTextureDescriptor alloc] init];
    d.textureType = desc->depth > 1 ? MTLTextureType3D : (desc->array_layers > 1 ? MTLTextureType2DArray : MTLTextureType2D);
    d.pixelFormat = nr_pixel_format(desc->format);
    d.width = desc->width ? desc->width : 1;
    d.height = desc->height ? desc->height : 1;
    d.depth = desc->depth ? desc->depth : 1;
    d.mipmapLevelCount = desc->mip_levels ? desc->mip_levels : 1;
    d.arrayLength = desc->array_layers ? desc->array_layers : 1;
    d.sampleCount = 1;
    d.storageMode = desc->storage == MT8NR_STORAGE_SHARED ? MTLStorageModeShared : MTLStorageModePrivate;
    MTLTextureUsage u = MTLTextureUsageUnknown;
    if (desc->usage & MT8NR_IMG_SAMPLED) u |= MTLTextureUsageShaderRead;
    if (desc->usage & MT8NR_IMG_STORAGE) u |= MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead;
    if (desc->usage & MT8NR_IMG_COLOR_ATTACHMENT) u |= MTLTextureUsageRenderTarget;
    if (desc->usage & MT8NR_IMG_DEPTH_ATTACHMENT) u |= MTLTextureUsageRenderTarget;
    d.usage = u;
    return d;
}
int mt8nr_image_plan(MT8NRContext handle, const MT8NRImageDesc *desc, MT8NRMemoryRequirements *out) {
    if (!handle || !desc || !out) return MT8NR_ERR_INVALID;
    MT8NROCtx *ctx = (__bridge MT8NROCtx *)handle;
    MTLTextureDescriptor *d = nr_texture_descriptor(desc);
    MTLSizeAndAlign sa = [ctx.device heapTextureSizeAndAlignWithDescriptor:d];
    memset(out, 0, sizeof *out);
    if (desc->sparse) { out->sparse_page_size = (uint32_t)mt8nr_sparse_page_size(handle); out->size = sa.size; out->alignment = sa.align; out->memory_type_bits = 2; return MT8NR_OK; }
    out->size = sa.size; out->alignment = sa.align; out->memory_type_bits = 1;
    return MT8NR_OK;
}
int mt8nr_image_create(MT8NRContext handle, const MT8NRImageDesc *desc,
                       MT8NRImage *out, char *err, size_t err_cap) {
    if (!handle || !desc || !desc->width || !desc->height || !out) { nr_err(err, err_cap, "invalid image create"); return MT8NR_ERR_INVALID; }
    *out = NULL;
    MT8NROCtx *ctx = (__bridge MT8NROCtx *)handle;
    if (nr_pixel_format(desc->format) == MTLPixelFormatInvalid) { nr_err(err, err_cap, "unsupported format %u", desc->format); return MT8NR_ERR_UNSUPPORTED; }
    if (desc->sparse) { nr_err(err, err_cap, "sparse image creation not enabled in this batch"); return MT8NR_ERR_UNSUPPORTED; }
    MT8NROImage *img = [MT8NROImage new];
    MT8NRImageDesc idesc = *desc;
    idesc.mip_levels = desc->mip_levels ? desc->mip_levels : 1;
    idesc.array_layers = desc->array_layers ? desc->array_layers : 1;
    idesc.depth = desc->depth ? desc->depth : 1;
    idesc.label = NULL;
    img.desc = idesc;
    img.labelData = desc->label ? [NSData dataWithBytes:desc->label length:strlen(desc->label) + 1] : nil;
    img.cachedViews = [NSMutableArray new];
    nr_register(ctx, img, NRK_IMAGE, 0, desc->label ? @(desc->label) : @"image");
    *out = (__bridge_retained void *)img;
    return MT8NR_OK;
}
int mt8nr_image_bind_memory(MT8NRImage handle, MT8NRMemory mem_handle, uint64_t offset,
                            char *err, size_t err_cap) {
    if (!handle || !mem_handle) { nr_err(err, err_cap, "invalid image bind"); return MT8NR_ERR_INVALID; }
    MT8NROImage *img = (__bridge MT8NROImage *)handle;
    MT8NROMemory *m = (__bridge MT8NROMemory *)mem_handle;
    MT8NROCtx *ctx = img.ctx;
    if (!nr_valid(ctx, img, NRK_IMAGE) || !nr_valid(ctx, m, NRK_MEMORY)) return MT8NR_ERR_REGISTRY;
    if (img.bound) { nr_err(err, err_cap, "image already bound"); return MT8NR_ERR_INVALID; }
    @autoreleasepool {
        MT8NRImageDesc idesc = img.desc;
        MTLTextureDescriptor *d = nr_texture_descriptor(&idesc);
        MTLSizeAndAlign sa = [ctx.device heapTextureSizeAndAlignWithDescriptor:d];
        uint64_t off = offset;
        if (off == 0) off = (m.used + (sa.align ? sa.align - 1 : 0)) & ~(uint64_t)(sa.align ? sa.align - 1 : 0);
        if ((sa.align && (off % sa.align)) || off + sa.size > m.size) { nr_err(err, err_cap, "image placement out of range"); return MT8NR_ERR_INVALID; }
        id<MTLTexture> mtl = [m.heap newTextureWithDescriptor:d offset:(NSUInteger)off];
        if (!mtl) { nr_err(err, err_cap, "heap texture allocation failed"); return MT8NR_ERR_OOM; }
        if (img.labelData) mtl.label = @((const char *)img.labelData.bytes);
        img.mtl = mtl; img.bound = YES; img.offsetInMemory = off; img.memory = m;
        img.resident = YES; img.residencyAllocation = mtl; img.registeredBytes = nr_texel_bytes(d);
        @synchronized (ctx) {
            m.used += sa.size; [ctx.residency addAllocation:mtl]; [ctx.residency commit];
            NSNumber *k = @(NRK_IMAGE);
            ctx.bytesByKind[k] = @([ctx.bytesByKind[k] unsignedLongLongValue] + img.registeredBytes);
        }
        nr_add_child(ctx, m, img);
        return MT8NR_OK;
    }
}
int mt8nr_image_create_bound(MT8NRContext handle, const MT8NRImageDesc *desc,
                             MT8NRImage *out, char *err, size_t err_cap) {
    int rc = mt8nr_image_create(handle, desc, out, err, err_cap);
    if (rc != MT8NR_OK) return rc;
    MT8NROCtx *ctx = (__bridge MT8NROCtx *)handle;
    MT8NROImage *img = (__bridge MT8NROImage *)*out;
    @autoreleasepool {
        MTLTextureDescriptor *d = nr_texture_descriptor(desc);
        id<MTLTexture> mtl = [ctx.device newTextureWithDescriptor:d];
        if (!mtl) { mt8nr_image_destroy(*out); *out = NULL; nr_err(err, err_cap, "Metal texture allocation failed"); return MT8NR_ERR_OOM; }
        if (desc->label && desc->label[0]) mtl.label = @(desc->label);
        img.mtl = mtl; img.bound = YES; img.resident = YES; img.residencyAllocation = mtl; img.registeredBytes = nr_texel_bytes(d);
        @synchronized (ctx) {
            [ctx.residency addAllocation:mtl]; [ctx.residency commit];
            NSNumber *k = @(NRK_IMAGE);
            ctx.bytesByKind[k] = @([ctx.bytesByKind[k] unsignedLongLongValue] + img.registeredBytes);
        }
        return MT8NR_OK;
    }
}
void mt8nr_image_destroy(MT8NRImage handle) {
    if (!handle) return;
    @autoreleasepool { MT8NROImage *img = (__bridge_transfer MT8NROImage *)handle; nr_note_destroy(img.ctx, img); }
}
int mt8nr_image_view_create(const MT8NRImageViewDesc *desc, MT8NRImageView *out, char *err, size_t err_cap) {
    if (!desc || !desc->image || !out) { nr_err(err, err_cap, "invalid image view"); return MT8NR_ERR_INVALID; }
    *out = NULL;
    MT8NROImage *img = (__bridge MT8NROImage *)desc->image;
    MT8NROCtx *ctx = img.ctx;
    if (!ctx || !img.mtl) { nr_err(err, err_cap, "image not bound"); return MT8NR_ERR_INVALID; }
    uint32_t mip_count = desc->mip_count ? desc->mip_count : 1;
    uint32_t layer_count = desc->layer_count ? desc->layer_count : 1;
    uint32_t fmt = desc->format ? desc->format : img.desc.format;
    MT8NROImageView *v = [MT8NROImageView new];
    @autoreleasepool {
        id<MTLTexture> view = img.mtl;
        if (desc->first_mip || mip_count != img.desc.mip_levels || desc->first_layer || layer_count != img.desc.array_layers || fmt != img.desc.format) {
            MTLPixelFormat pf = nr_pixel_format(fmt);
            if (pf == MTLPixelFormatInvalid) { nr_err(err, err_cap, "unsupported view format"); return MT8NR_ERR_UNSUPPORTED; }
            view = [img.mtl newTextureViewWithPixelFormat:pf textureType:(img.desc.array_layers > 1 ? MTLTextureType2DArray : MTLTextureType2D)
                                                   levels:NSMakeRange(desc->first_mip, mip_count)
                                                   slices:NSMakeRange(desc->first_layer, layer_count)];
            if (!view) { nr_err(err, err_cap, "texture view creation failed"); return MT8NR_ERR_DEVICE; }
        }
        v.mtlTexture = view; v.imageRef = img; v.format = fmt;
        v.width = img.desc.width; v.height = img.desc.height; v.depth = img.desc.depth;
        v.mips = mip_count; v.layers = layer_count;
        nr_register(ctx, v, NRK_IMAGE_VIEW, 0, desc->label ? @(desc->label) : @"image-view");
        nr_add_child(ctx, img, v);
        *out = (__bridge_retained void *)v;
        return MT8NR_OK;
    }
}
void mt8nr_image_view_destroy(MT8NRImageView handle) {
    if (!handle) return;
    @autoreleasepool { MT8NROImageView *v = (__bridge_transfer MT8NROImageView *)handle; nr_note_destroy(v.ctx, v); }
}
MT8NRImageView mt8nr_image_native_view(MT8NRImage handle) {
    if (!handle) return NULL;
    MT8NROImage *img = (__bridge MT8NROImage *)handle;
    if (!img.mtl) return NULL;
    @synchronized (img) {
        if (img.cachedViews.count) return (__bridge void *)img.cachedViews[0];
        MT8NROImageView *v = [MT8NROImageView new];
        v.mtlTexture = img.mtl; v.imageRef = img; v.format = img.desc.format;
        v.width = img.desc.width; v.height = img.desc.height; v.depth = img.desc.depth;
        v.mips = img.desc.mip_levels; v.layers = img.desc.array_layers;
        nr_register(img.ctx, v, NRK_IMAGE_VIEW, 0, @"native-image-view");
        nr_add_child(img.ctx, img, v);
        [img.cachedViews addObject:v];
        return (__bridge void *)v;
    }
}

@interface MT8NROSampler : MT8NROBase
@property (nonatomic, strong) id<MTLSamplerState> state;
@end
@implementation MT8NROSampler
@end
int mt8nr_sampler_create(MT8NRContext handle, const MT8NRSamplerDesc *desc,
                         MT8NRSampler *out, char *err, size_t err_cap) {
    if (!handle || !desc || !out) { nr_err(err, err_cap, "invalid sampler"); return MT8NR_ERR_INVALID; }
    *out = NULL;
    MT8NROCtx *ctx = (__bridge MT8NROCtx *)handle;
    @autoreleasepool {
        MTLSamplerDescriptor *d = [MTLSamplerDescriptor new];
        d.minFilter = nr_minmag(desc->min_filter); d.magFilter = nr_minmag(desc->mag_filter); d.mipFilter = nr_mip(desc->mip_filter);
        d.sAddressMode = nr_addr(desc->address_u); d.tAddressMode = nr_addr(desc->address_v); d.rAddressMode = nr_addr(desc->address_w);
        d.maxAnisotropy = desc->max_anisotropy ? desc->max_anisotropy : 1;
        d.lodMinClamp = desc->min_lod; d.lodMaxClamp = desc->max_lod > desc->min_lod ? desc->max_lod : desc->min_lod; d.lodBias = desc->lod_bias;
        if (desc->compare_enable) { d.compareFunction = (MTLCompareFunction)desc->compare_func; d.supportArgumentBuffers = YES; }
        id<MTLSamplerState> st = [ctx.device newSamplerStateWithDescriptor:d];
        if (!st) { nr_err(err, err_cap, "sampler creation failed"); return MT8NR_ERR_DEVICE; }
        MT8NROSampler *s = [MT8NROSampler new]; s.state = st;
        nr_register(ctx, s, NRK_SAMPLER, 0, desc->label ? @(desc->label) : @"sampler");
        *out = (__bridge_retained void *)s;
        return MT8NR_OK;
    }
}
void mt8nr_sampler_destroy(MT8NRSampler handle) {
    if (!handle) return;
    @autoreleasepool { MT8NROSampler *s = (__bridge_transfer MT8NROSampler *)handle; nr_note_destroy(s.ctx, s); }
}

/* ---------------- shaders, AOT, descriptors, pipelines ---------------- */
@interface MT8NROShaderLibrary : MT8NROBase
@property (nonatomic, strong) id<MTLLibrary> library;
@property (nonatomic, strong) NSString *path;
@end
@implementation MT8NROShaderLibrary
@end
@interface MT8NROShaderModule : MT8NROBase
@property (nonatomic, strong) MT8NROShaderLibrary *libraryRef;
@property (nonatomic, copy) NSString *entryName;
@property (nonatomic) uint32_t moduleKind; // 1 compute-capable generic
@property (nonatomic, copy) NSString *spirvSHA;
@end
@implementation MT8NROShaderModule
@end
static id<MTLLibrary> nr_get_library(MT8NROCtx *ctx, NSString *path, NSError **ep) {
    @synchronized (ctx) {
        id<MTLLibrary> lib = ctx.librariesByPath[path];
        if (lib) return lib;
        NSError *e = nil;
        lib = [ctx.device newLibraryWithURL:[NSURL fileURLWithPath:path] error:&e];
        if (!lib) { if (ep) *ep = e; return nil; }
        ctx.librariesByPath[path] = lib;
        ctx.aotLoadedCount++;
        return lib;
    }
}
int mt8nr_shader_library_from_msl(MT8NRContext handle, const char *msl, const char *label,
                                  MT8NRShaderLibrary *out, char *err, size_t err_cap) {
    if (!handle || !msl || !out) { nr_err(err, err_cap, "invalid MSL library args"); return MT8NR_ERR_INVALID; }
    *out = NULL;
    MT8NROCtx *ctx = (__bridge MT8NROCtx *)handle;
    @autoreleasepool {
        NSError *e = nil;
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeSafe;
        id<MTLLibrary> lib = [ctx.device newLibraryWithSource:[NSString stringWithUTF8String:msl] options:opts error:&e];
        if (!lib) { nr_err(err, err_cap, "MSL compile: %s", e.localizedDescription.UTF8String ?: "error"); return MT8NR_ERR_SHADER; }
        MT8NROShaderLibrary *l = [MT8NROShaderLibrary new]; l.library = lib; l.path = label ? @(label) : @"msl-source";
        nr_register(ctx, l, NRK_SHADER_LIBRARY, 0, l.path);
        *out = (__bridge_retained void *)l;
        return MT8NR_OK;
    }
}
int mt8nr_shader_library_from_metallib(MT8NRContext handle, const char *path, const char *entry_name,
                                       MT8NRShaderLibrary *out, char *err, size_t err_cap) {
    (void)entry_name;
    if (!handle || !path || !*path || !out) { nr_err(err, err_cap, "invalid metallib args"); return MT8NR_ERR_INVALID; }
    *out = NULL;
    MT8NROCtx *ctx = (__bridge MT8NROCtx *)handle;
    @autoreleasepool {
        NSError *e = nil;
        id<MTLLibrary> lib = nr_get_library(ctx, @(path), &e);
        if (!lib) { nr_err(err, err_cap, "metallib load: %s", e.localizedDescription.UTF8String ?: "error"); return MT8NR_ERR_SHADER; }
        MT8NROShaderLibrary *l = [MT8NROShaderLibrary new]; l.library = lib; l.path = @(path);
        nr_register(ctx, l, NRK_SHADER_LIBRARY, 0, l.path);
        *out = (__bridge_retained void *)l;
        return MT8NR_OK;
    }
}
void mt8nr_shader_library_destroy(MT8NRShaderLibrary handle) {
    if (!handle) return;
    @autoreleasepool { MT8NROShaderLibrary *l = (__bridge_transfer MT8NROShaderLibrary *)handle; nr_note_destroy(l.ctx, l); }
}
int mt8nr_shader_module_create_from_library(MT8NRShaderLibrary library_handle, const char *entry_name,
                                            const char *label, MT8NRShaderModule *out,
                                            char *err, size_t err_cap) {
    if (!library_handle || !entry_name || !*entry_name || !out) { nr_err(err, err_cap, "invalid shader module args"); return MT8NR_ERR_INVALID; }
    *out = NULL;
    MT8NROShaderLibrary *lib = (__bridge MT8NROShaderLibrary *)library_handle;
    MT8NROCtx *ctx = lib.ctx;
    if (!nr_valid(ctx, lib, NRK_SHADER_LIBRARY)) return MT8NR_ERR_REGISTRY;
    @autoreleasepool {
        id<MTLFunction> fn = [lib.library newFunctionWithName:@(entry_name)];
        if (!fn) { nr_err(err, err_cap, "function %s not found", entry_name); return MT8NR_ERR_SHADER; }
        MT8NROShaderModule *m = [MT8NROShaderModule new];
        m.libraryRef = lib; m.entryName = @(entry_name); m.moduleKind = 1;
        nr_register(ctx, m, NRK_SHADER_MODULE, 0, label ? @(label) : @(entry_name));
        *out = (__bridge_retained void *)m;
        return MT8NR_OK;
    }
}
int mt8nr_shader_module_create_from_msl(MT8NRContext handle, const char *msl, const char *entry_name,
                                        const char *label, MT8NRShaderModule *out,
                                        char *err, size_t err_cap) {
    if (!handle || !msl || !entry_name || !*entry_name || !out) { nr_err(err, err_cap, "invalid MSL module args"); return MT8NR_ERR_INVALID; }
    *out = NULL;
    MT8NROCtx *ctx = (__bridge MT8NROCtx *)handle;
    @autoreleasepool {
        NSError *e = nil;
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeSafe;
        id<MTLLibrary> lib = [ctx.device newLibraryWithSource:[NSString stringWithUTF8String:msl] options:opts error:&e];
        if (!lib) { nr_err(err, err_cap, "MSL compile: %s", e.localizedDescription.UTF8String ?: "error"); return MT8NR_ERR_SHADER; }
        id<MTLFunction> fn = [lib newFunctionWithName:@(entry_name)];
        if (!fn) { nr_err(err, err_cap, "function %s not found", entry_name); return MT8NR_ERR_SHADER; }
        MT8NROShaderLibrary *lw = [MT8NROShaderLibrary new];
        lw.library = lib; lw.path = label ? @(label) : @"msl-source";
        MT8NROShaderModule *m = [MT8NROShaderModule new];
        m.libraryRef = lw; m.entryName = @(entry_name); m.moduleKind = 1;
        nr_register(ctx, m, NRK_SHADER_MODULE, 0, label ? @(label) : @(entry_name));
        *out = (__bridge_retained void *)m;
        return MT8NR_OK;
    }
}
static NSString *nr_sha256_hex(const void *bytes, size_t len) {
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(bytes, (CC_LONG)len, digest);
    char hex[CC_SHA256_DIGEST_LENGTH * 2 + 1];
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) snprintf(hex + 2 * i, 3, "%02x", digest[i]);
    return @(hex);
}
int mt8nr_shader_module_create_from_spirv(MT8NRContext handle, const void *words, size_t byte_size,
                                          const char *entry_point, const char *label,
                                          MT8NRShaderModule *out, char *err, size_t err_cap) {
    (void)entry_point;
    if (!handle || !words || !byte_size || !out) { nr_err(err, err_cap, "invalid SPIR-V module args"); return MT8NR_ERR_INVALID; }
    *out = NULL;
    MT8NROCtx *ctx = (__bridge MT8NROCtx *)handle;
    @autoreleasepool {
        NSString *sha = nr_sha256_hex(words, byte_size);
        NSDictionary *target = ctx.aotTargets[sha];
        if (!target) { nr_err(err, err_cap, "SPIR-V %s not in AOT manifest", sha.UTF8String); return MT8NR_ERR_UNSUPPORTED; }
        NSString *metallib = target[@"metallib"], *entry = target[@"msl_entry"];
        if (![metallib isKindOfClass:[NSString class]] || ![entry isKindOfClass:[NSString class]]) { nr_err(err, err_cap, "malformed AOT target"); return MT8NR_ERR_INVALID; }
        NSString *path = [ctx.aotDir stringByAppendingPathComponent:metallib];
        NSError *e = nil;
        id<MTLLibrary> lib = nr_get_library(ctx, path, &e);
        if (!lib) { nr_err(err, err_cap, "AOT metallib load: %s", e.localizedDescription.UTF8String ?: "error"); return MT8NR_ERR_SHADER; }
        if (![lib newFunctionWithName:entry]) { nr_err(err, err_cap, "AOT entry %s not found", entry.UTF8String); return MT8NR_ERR_SHADER; }
        MT8NROShaderLibrary *lw = [MT8NROShaderLibrary new]; lw.library = lib; lw.path = path;
        MT8NROShaderModule *m = [MT8NROShaderModule new];
        m.libraryRef = lw; m.entryName = entry; m.moduleKind = 1; m.spirvSHA = sha;
        nr_register(ctx, m, NRK_SHADER_MODULE, 0, label ? @(label) : entry);
        *out = (__bridge_retained void *)m;
        return MT8NR_OK;
    }
}
void mt8nr_shader_module_destroy(MT8NRShaderModule handle) {
    if (!handle) return;
    @autoreleasepool { MT8NROShaderModule *m = (__bridge_transfer MT8NROShaderModule *)handle; nr_note_destroy(m.ctx, m); }
}
uint32_t mt8nr_shader_module_kind(MT8NRShaderModule handle) { return handle ? ((__bridge MT8NROShaderModule *)handle).moduleKind : 0; }

@interface MT8NRODescriptorLayout : MT8NROBase
@property (nonatomic, strong) NSArray *bindings; // NSData-wrapped MT8NRDescriptorBinding
@property (nonatomic) uint32_t maxBufferSlot, maxTextureSlot, maxSamplerSlot;
@property (nonatomic) uint32_t dynamicCount;
@property (nonatomic) BOOL argumentMode;
@end
@implementation MT8NRODescriptorLayout
@end
@interface MT8NROPipelineLayout : MT8NROBase
@property (nonatomic, strong) NSArray *setLayouts;
@property (nonatomic, strong) NSArray *pushRanges;
@end
@implementation MT8NROPipelineLayout
@end
static int nr_descriptor_layout_create_common(MT8NRContext handle, const MT8NRDescriptorBinding *bindings,
                                              uint32_t binding_count, const char *label, BOOL argumentMode,
                                              MT8NRDescriptorLayout *out, char *err, size_t err_cap) {
    if (!handle || !bindings || !binding_count || !out) { nr_err(err, err_cap, "invalid descriptor layout"); return MT8NR_ERR_INVALID; }
    *out = NULL;
    MT8NROCtx *ctx = (__bridge MT8NROCtx *)handle;
    NSMutableArray *arr = [NSMutableArray arrayWithCapacity:binding_count];
    uint32_t maxB = 0, maxT = 0, maxS = 0, dynCount = 0;
    for (uint32_t i = 0; i < binding_count; i++) {
        [arr addObject:[NSData dataWithBytes:&bindings[i] length:sizeof(MT8NRDescriptorBinding)]];
        if (bindings[i]._pad & 1u) dynCount += bindings[i].count ? bindings[i].count : 1u;
        if (bindings[i].type == MT8NR_DESC_UNIFORM_BUFFER || bindings[i].type == MT8NR_DESC_STORAGE_BUFFER) {
            uint32_t top = bindings[i].buffer_index + (bindings[i].count ? bindings[i].count : 1);
            if (top > maxB) maxB = top;
        } else if (bindings[i].type == MT8NR_DESC_SAMPLER) {
            uint32_t top = bindings[i].sampler_index + (bindings[i].count ? bindings[i].count : 1);
            if (top > maxS) maxS = top;
        } else {
            uint32_t top = bindings[i].texture_index + (bindings[i].count ? bindings[i].count : 1);
            if (top > maxT) maxT = top;
        }
    }
    MT8NRODescriptorLayout *l = [MT8NRODescriptorLayout new];
    l.bindings = arr; l.maxBufferSlot = maxB; l.maxTextureSlot = maxT; l.maxSamplerSlot = maxS;
    l.dynamicCount = dynCount; l.argumentMode = argumentMode;
    nr_register(ctx, l, NRK_DESCRIPTOR_LAYOUT, 0, label ? @(label) : @"desc-layout");
    *out = (__bridge_retained void *)l;
    return MT8NR_OK;
}
int mt8nr_descriptor_layout_create(MT8NRContext handle, const MT8NRDescriptorBinding *bindings,
                                   uint32_t binding_count, const char *label,
                                   MT8NRDescriptorLayout *out, char *err, size_t err_cap) {
    return nr_descriptor_layout_create_common(handle, bindings, binding_count, label, NO, out, err, err_cap);
}
int mt8nr_descriptor_layout_create_argument(MT8NRContext handle, const MT8NRDescriptorBinding *bindings,
                                            uint32_t binding_count, const char *label,
                                            MT8NRDescriptorLayout *out, char *err, size_t err_cap) {
    return nr_descriptor_layout_create_common(handle, bindings, binding_count, label, YES, out, err, err_cap);
}
void mt8nr_descriptor_layout_destroy(MT8NRDescriptorLayout handle) {
    if (!handle) return;
    @autoreleasepool { MT8NRODescriptorLayout *l = (__bridge_transfer MT8NRODescriptorLayout *)handle; nr_note_destroy(l.ctx, l); }
}
int mt8nr_pipeline_layout_create(MT8NRContext handle, const MT8NRDescriptorLayout *sets,
                                 uint32_t set_count, const MT8NRPushConstantRange *ranges,
                                 uint32_t range_count, const char *label,
                                 MT8NRPipelineLayout *out, char *err, size_t err_cap) {
    if (!handle || (set_count && !sets) || (range_count && !ranges) || !out) { nr_err(err, err_cap, "invalid pipeline layout"); return MT8NR_ERR_INVALID; }
    *out = NULL;
    MT8NROCtx *ctx = (__bridge MT8NROCtx *)handle;
    NSMutableArray *setArr = [NSMutableArray arrayWithCapacity:set_count];
    for (uint32_t i = 0; i < set_count; i++) {
        MT8NRODescriptorLayout *l = (__bridge MT8NRODescriptorLayout *)sets[i];
        if (!nr_valid(ctx, l, NRK_DESCRIPTOR_LAYOUT)) { nr_err(err, err_cap, "invalid set layout"); return MT8NR_ERR_REGISTRY; }
        [setArr addObject:l];
    }
    NSMutableArray *rangeArr = [NSMutableArray arrayWithCapacity:range_count];
    for (uint32_t i = 0; i < range_count; i++) [rangeArr addObject:[NSData dataWithBytes:&ranges[i] length:sizeof(MT8NRPushConstantRange)]];
    MT8NROPipelineLayout *pl = [MT8NROPipelineLayout new]; pl.setLayouts = setArr; pl.pushRanges = rangeArr;
    nr_register(ctx, pl, NRK_PIPELINE_LAYOUT, 0, label ? @(label) : @"pipeline-layout");
    *out = (__bridge_retained void *)pl;
    return MT8NR_OK;
}
void mt8nr_pipeline_layout_destroy(MT8NRPipelineLayout handle) {
    if (!handle) return;
    @autoreleasepool { MT8NROPipelineLayout *l = (__bridge_transfer MT8NROPipelineLayout *)handle; nr_note_destroy(l.ctx, l); }
}

@interface MT8NRODescriptorPool : MT8NROBase
@property (nonatomic) uint32_t maxSets, maxBindings;
@property (nonatomic, strong) NSMutableArray *sets;
@end
@implementation MT8NRODescriptorPool
- (void)releaseOwnedRefs:(NSMutableArray *)more {
    for (MT8NROBase *s in self.sets) if (s.generation && !s.destroyed) { [more addObject:s]; }
    [self.sets removeAllObjects];
}
@end
@interface MT8NRODescriptorSet : MT8NROBase
@property (nonatomic, strong) MT8NRODescriptorLayout *layout;
@property (nonatomic, strong) MT8NRODescriptorPool *pool;
@property (nonatomic, strong) NSMutableDictionary *values; // @(binding) -> NSMutableDictionary @(array_index) -> NSData(write)
@property (nonatomic) BOOL freed;
@end
@implementation MT8NRODescriptorSet
@end
int mt8nr_descriptor_pool_create(MT8NRContext handle, uint32_t max_sets, uint32_t max_bindings,
                                 const char *label, MT8NRDescriptorPool *out,
                                 char *err, size_t err_cap) {
    if (!handle || !max_sets || !out) { nr_err(err, err_cap, "invalid descriptor pool"); return MT8NR_ERR_INVALID; }
    *out = NULL;
    MT8NROCtx *ctx = (__bridge MT8NROCtx *)handle;
    MT8NRODescriptorPool *p = [MT8NRODescriptorPool new];
    p.maxSets = max_sets; p.maxBindings = max_bindings ? max_bindings : 16384; p.sets = [NSMutableArray new];
    nr_register(ctx, p, NRK_DESCRIPTOR_POOL, 0, label ? @(label) : @"desc-pool");
    *out = (__bridge_retained void *)p;
    return MT8NR_OK;
}
void mt8nr_descriptor_pool_destroy(MT8NRDescriptorPool handle) {
    if (!handle) return;
    @autoreleasepool { MT8NRODescriptorPool *p = (__bridge_transfer MT8NRODescriptorPool *)handle; nr_note_destroy(p.ctx, p); }
}
int mt8nr_descriptor_pool_reset(MT8NRDescriptorPool handle) {
    if (!handle) return MT8NR_ERR_INVALID;
    MT8NRODescriptorPool *p = (__bridge MT8NRODescriptorPool *)handle;
    if (!nr_valid(p.ctx, p, NRK_DESCRIPTOR_POOL)) return MT8NR_ERR_REGISTRY;
    for (MT8NRODescriptorSet *s in p.sets) {
        if (s.generation && !s.destroyed) { s.freed = YES; nr_note_destroy(p.ctx, s); }
    }
    [p.sets removeAllObjects];
    return MT8NR_OK;
}
int mt8nr_descriptor_set_allocate(MT8NRDescriptorPool pool_handle, MT8NRDescriptorLayout layout_handle,
                                  MT8NRDescriptorSet *out, char *err, size_t err_cap) {
    if (!pool_handle || !layout_handle || !out) { nr_err(err, err_cap, "invalid set allocate"); return MT8NR_ERR_INVALID; }
    *out = NULL;
    MT8NRODescriptorPool *pool = (__bridge MT8NRODescriptorPool *)pool_handle;
    MT8NRODescriptorLayout *layout = (__bridge MT8NRODescriptorLayout *)layout_handle;
    MT8NROCtx *ctx = pool.ctx;
    if (!nr_valid(ctx, pool, NRK_DESCRIPTOR_POOL) || !nr_valid(ctx, layout, NRK_DESCRIPTOR_LAYOUT)) return MT8NR_ERR_REGISTRY;
    if (pool.sets.count >= pool.maxSets) { nr_err(err, err_cap, "descriptor pool exhausted"); return MT8NR_ERR_OOM; }
    MT8NRODescriptorSet *s = [MT8NRODescriptorSet new];
    s.layout = layout; s.pool = pool; s.values = [NSMutableDictionary new];
    nr_register(ctx, s, NRK_DESCRIPTOR_SET, 0, @"desc-set");
    @synchronized (ctx) { [pool.sets addObject:s]; }
    *out = (__bridge_retained void *)s;
    return MT8NR_OK;
}
int mt8nr_descriptor_set_free(MT8NRDescriptorSet handle) {
    if (!handle) return MT8NR_ERR_INVALID;
    MT8NRODescriptorSet *s = (__bridge_transfer MT8NRODescriptorSet *)handle;
    if (!s || !nr_valid(s.ctx, s, NRK_DESCRIPTOR_SET)) return MT8NR_ERR_REGISTRY;
    s.freed = YES; nr_note_destroy(s.ctx, s);
    return MT8NR_OK;
}
static NSArray *nr_layout_bindings(MT8NRODescriptorLayout *layout) { return layout.bindings; }
int mt8nr_descriptor_set_write(MT8NRDescriptorSet set_handle, const MT8NRDescriptorWrite *w) {
    if (!set_handle || !w) return MT8NR_ERR_INVALID;
    MT8NRODescriptorSet *set = (__bridge MT8NRODescriptorSet *)set_handle;
    MT8NROCtx *ctx = set.ctx;
    if (!nr_valid(ctx, set, NRK_DESCRIPTOR_SET)) return MT8NR_ERR_REGISTRY;
    if (set.freed) return MT8NR_ERR_INVALID;
    // Validate resource handles according to type.
    if (w->type == MT8NR_DESC_UNIFORM_BUFFER || w->type == MT8NR_DESC_STORAGE_BUFFER) {
        if (!nr_valid(ctx, (__bridge MT8NROBase *)w->buffer, NRK_BUFFER)) return MT8NR_ERR_REGISTRY;
    } else if (w->type == MT8NR_DESC_SAMPLED_IMAGE || w->type == MT8NR_DESC_STORAGE_IMAGE || w->type == MT8NR_DESC_INPUT_ATTACHMENT) {
        if (w->image_view && !nr_valid(ctx, (__bridge MT8NROBase *)w->image_view, NRK_IMAGE_VIEW)) return MT8NR_ERR_REGISTRY;
        if (!w->image_view && !nr_valid(ctx, (__bridge MT8NROBase *)w->image, NRK_IMAGE)) return MT8NR_ERR_REGISTRY;
    } else if (w->type == MT8NR_DESC_SAMPLER) {
        if (!nr_valid(ctx, (__bridge MT8NROBase *)w->sampler, NRK_SAMPLER)) return MT8NR_ERR_REGISTRY;
    } else if (w->type == MT8NR_DESC_COMBINED_IMAGE_SAMPLER) {
        if (!nr_valid(ctx, (__bridge MT8NROBase *)w->sampler, NRK_SAMPLER)) return MT8NR_ERR_REGISTRY;
        if (w->image_view && !nr_valid(ctx, (__bridge MT8NROBase *)w->image_view, NRK_IMAGE_VIEW)) return MT8NR_ERR_REGISTRY;
        if (!w->image_view && !nr_valid(ctx, (__bridge MT8NROBase *)w->image, NRK_IMAGE)) return MT8NR_ERR_REGISTRY;
    }
    @synchronized (set) {
        NSNumber *bk = @(w->binding);
        NSMutableDictionary *arr = set.values[bk];
        if (!arr) { arr = [NSMutableDictionary new]; set.values[bk] = arr; }
        arr[@(w->array_index)] = [NSData dataWithBytes:w length:sizeof *w];
        ctx.bindUpdates++;
    }
    return MT8NR_OK;
}
int mt8nr_descriptor_set_copy(MT8NRDescriptorSet dst_handle, MT8NRDescriptorSet src_handle) {
    if (!dst_handle || !src_handle) return MT8NR_ERR_INVALID;
    MT8NRODescriptorSet *dst = (__bridge MT8NRODescriptorSet *)dst_handle;
    MT8NRODescriptorSet *src = (__bridge MT8NRODescriptorSet *)src_handle;
    if (!nr_valid(dst.ctx, dst, NRK_DESCRIPTOR_SET) || !nr_valid(dst.ctx, src, NRK_DESCRIPTOR_SET)) return MT8NR_ERR_REGISTRY;
    @synchronized (dst) {
        dst.values = [NSMutableDictionary new];
        @synchronized (src) {
            for (NSNumber *bk in src.values) {
                NSMutableDictionary *a = [NSMutableDictionary new];
                for (NSNumber *ik in src.values[bk]) a[ik] = [src.values[bk][ik] copy];
                dst.values[bk] = a;
            }
        }
    }
    return MT8NR_OK;
}

@interface MT8NROPipeline : MT8NROBase
@property (nonatomic, strong) MT8NROPipelineLayout *layoutRef;
@property (nonatomic) uint32_t pipelineKind; // 1 compute, 2 graphics
@property (nonatomic, strong) id<MTLComputePipelineState> computeState;
@property (nonatomic, strong) id<MTLRenderPipelineState> renderState;
@property (nonatomic, strong) id<MTLFunction> computeFunction;
@property (nonatomic, strong) id<MTLFunction> vertexFunction;
@property (nonatomic, strong) id<MTLFunction> fragmentFunction;
@property (nonatomic, strong) NSMutableDictionary *argEncoders;
@property (nonatomic, strong) id<MTLDepthStencilState> depthState;
@property (nonatomic) MTLCullMode cullMode;
@property (nonatomic) MTLTriangleFillMode fillMode;
@property (nonatomic) uint32_t pushSize;
@property (nonatomic) uint32_t tgx, tgy, tgz;
@end
@implementation MT8NROPipeline
@end
static id<MTLFunction> nr_module_function(MT8NROShaderModule *m, const char *entry) {
    NSString *name = entry && *entry ? @(entry) : m.entryName;
    return [m.libraryRef.library newFunctionWithName:name];
}
int mt8nr_compute_pipeline_create(MT8NRContext handle, MT8NRPipelineLayout layout_handle,
                                  MT8NRShaderModule module_handle, const char *entry_name,
                                  const char *label, MT8NRPipeline *out,
                                  char *err, size_t err_cap) {
    if (!handle || !layout_handle || !module_handle || !out) { nr_err(err, err_cap, "invalid compute pipeline args"); return MT8NR_ERR_INVALID; }
    *out = NULL;
    MT8NROCtx *ctx = (__bridge MT8NROCtx *)handle;
    MT8NROPipelineLayout *layout = (__bridge MT8NROPipelineLayout *)layout_handle;
    MT8NROShaderModule *module = (__bridge MT8NROShaderModule *)module_handle;
    if (!nr_valid(ctx, layout, NRK_PIPELINE_LAYOUT) || !nr_valid(ctx, module, NRK_SHADER_MODULE)) return MT8NR_ERR_REGISTRY;
    @autoreleasepool {
        id<MTLFunction> fn = nr_module_function(module, entry_name);
        if (!fn) { nr_err(err, err_cap, "compute function missing"); return MT8NR_ERR_SHADER; }
        NSError *e = nil;
        id<MTLComputePipelineState> st = [ctx.device newComputePipelineStateWithFunction:fn error:&e];
        if (!st) { nr_err(err, err_cap, "compute pipeline: %s", e.localizedDescription.UTF8String ?: "error"); return MT8NR_ERR_PIPELINE; }
        MT8NROPipeline *p = [MT8NROPipeline new]; p.layoutRef = layout; p.pipelineKind = 1; p.computeState = st;
        p.computeFunction = fn; p.argEncoders = [NSMutableDictionary new];
        nr_register(ctx, p, NRK_PIPELINE, 0, label ? @(label) : @"compute-pipeline");
        *out = (__bridge_retained void *)p;
        return MT8NR_OK;
    }
}
static MTLCompareFunction nr_compare(uint8_t v) {
    switch (v) { case 1: return MTLCompareFunctionNever; case 2: return MTLCompareFunctionLess; case 3: return MTLCompareFunctionEqual;
        case 4: return MTLCompareFunctionLessEqual; case 5: return MTLCompareFunctionGreater; case 6: return MTLCompareFunctionNotEqual;
        case 7: return MTLCompareFunctionGreaterEqual; default: return MTLCompareFunctionAlways; }
}
int mt8nr_graphics_pipeline_create(MT8NRContext handle, MT8NRPipelineLayout layout_handle,
                                   MT8NRShaderModule vertex_module, const char *vertex_entry,
                                   MT8NRShaderModule fragment_module, const char *fragment_entry,
                                   const MT8NRGraphicsPipelineDesc *desc,
                                   MT8NRPipeline *out, char *err, size_t err_cap) {
    if (!handle || !layout_handle || !vertex_module || !fragment_module || !desc || !out) { nr_err(err, err_cap, "invalid graphics pipeline args"); return MT8NR_ERR_INVALID; }
    *out = NULL;
    MT8NROCtx *ctx = (__bridge MT8NROCtx *)handle;
    MT8NROPipelineLayout *layout = (__bridge MT8NROPipelineLayout *)layout_handle;
    MT8NROShaderModule *vm = (__bridge MT8NROShaderModule *)vertex_module;
    MT8NROShaderModule *fm = (__bridge MT8NROShaderModule *)fragment_module;
    if (!nr_valid(ctx, layout, NRK_PIPELINE_LAYOUT) || !nr_valid(ctx, vm, NRK_SHADER_MODULE) || !nr_valid(ctx, fm, NRK_SHADER_MODULE)) return MT8NR_ERR_REGISTRY;
    @autoreleasepool {
        id<MTLFunction> vf = nr_module_function(vm, vertex_entry);
        id<MTLFunction> ff = nr_module_function(fm, fragment_entry);
        if (!vf || !ff) { nr_err(err, err_cap, "graphics shader function missing"); return MT8NR_ERR_SHADER; }
        MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = vf; d.fragmentFunction = ff; d.rasterSampleCount = 1;
        uint32_t cc = desc->color_count ? desc->color_count : 1;
        if (cc > 8) cc = 8;
        for (uint32_t i = 0; i < cc; i++) {
            MTLRenderPipelineColorAttachmentDescriptor *c = d.colorAttachments[i];
            c.pixelFormat = nr_pixel_format(desc->color_formats[i]);
            c.writeMask = (desc->write_r ? MTLColorWriteMaskRed : 0) | (desc->write_g ? MTLColorWriteMaskGreen : 0) |
                          (desc->write_b ? MTLColorWriteMaskBlue : 0) | (desc->write_a ? MTLColorWriteMaskAlpha : 0);
            if (!desc->write_r && !desc->write_g && !desc->write_b && !desc->write_a) c.writeMask = MTLColorWriteMaskAll;
            if (desc->blend_enable[i]) {
                c.blendingEnabled = YES;
                c.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha; c.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
                c.rgbBlendOperation = MTLBlendOperationAdd;
                c.sourceAlphaBlendFactor = MTLBlendFactorOne; c.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
                c.alphaBlendOperation = MTLBlendOperationAdd;
            }
        }
        if (desc->depth_format) d.depthAttachmentPixelFormat = nr_pixel_format(desc->depth_format);
        if (desc->stencil_format) d.stencilAttachmentPixelFormat = nr_pixel_format(desc->stencil_format);
        NSError *e = nil;
        id<MTLRenderPipelineState> st = [ctx.device newRenderPipelineStateWithDescriptor:d error:&e];
        if (!st) { nr_err(err, err_cap, "graphics pipeline: %s", e.localizedDescription.UTF8String ?: "error"); return MT8NR_ERR_PIPELINE; }
        MT8NROPipeline *p = [MT8NROPipeline new];
        p.layoutRef = layout; p.pipelineKind = 2; p.renderState = st;
        p.vertexFunction = vf; p.fragmentFunction = ff; p.argEncoders = [NSMutableDictionary new];
        p.cullMode = desc->cull_mode == 1 ? MTLCullModeFront : (desc->cull_mode == 2 ? MTLCullModeBack : MTLCullModeNone);
        p.fillMode = desc->triangle_fill == 1 ? MTLTriangleFillModeLines : MTLTriangleFillModeFill;
        if (desc->depth_format || desc->stencil_format) {
            MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
            dd.depthCompareFunction = desc->depth_test ? nr_compare(desc->depth_compare) : MTLCompareFunctionAlways;
            dd.depthWriteEnabled = desc->depth_write ? YES : NO;
            p.depthState = [ctx.device newDepthStencilStateWithDescriptor:dd];
        }
        nr_register(ctx, p, NRK_PIPELINE, 0, desc->label ? @(desc->label) : @"graphics-pipeline");
        *out = (__bridge_retained void *)p;
        return MT8NR_OK;
    }
}
void mt8nr_pipeline_destroy(MT8NRPipeline handle) {
    if (!handle) return;
    @autoreleasepool { MT8NROPipeline *p = (__bridge_transfer MT8NROPipeline *)handle; nr_note_destroy(p.ctx, p); }
}
uint32_t mt8nr_pipeline_kind(MT8NRPipeline handle) { return handle ? ((__bridge MT8NROPipeline *)handle).pipelineKind : 0; }


/* ---------------- B3/B4/B5 sync, commands, render targets, timestamps ---------------- */
@interface MT8NROFence : MT8NROBase
@property (nonatomic, strong) id<MTLSharedEvent> event;
@property (nonatomic) uint64_t nextValue, lastValue;
@property (nonatomic) BOOL hasSignal;
@end
@implementation MT8NROFence
@end
@interface MT8NROSemaphore : MT8NROBase
@property (nonatomic, strong) id<MTLSharedEvent> event;
@property (nonatomic) uint64_t nextValue, lastSignaled;
@end
@implementation MT8NROSemaphore
@end

@interface MT8NROTimestampPool : MT8NROBase
@property (nonatomic, strong) id<MTL4CounterHeap> heap;
@property (nonatomic) uint32_t count;
@property (nonatomic, strong) NSMutableData *written, *available;
@property (nonatomic, weak) MT8NROFence *lastFence;
@property (nonatomic) uint64_t lastFenceValue;
@property (nonatomic) BOOL hasFence;
@end
@implementation MT8NROTimestampPool
@end

@interface MT8NROTargetAttachment : NSObject
@property (nonatomic, strong) MT8NROImageView *view;
@property (nonatomic) uint32_t loadOp, storeOp;
@property (nonatomic) float clearR, clearG, clearB, clearA;
@end
@implementation MT8NROTargetAttachment
@end

@interface MT8NRORenderTarget : MT8NROBase
@property (nonatomic, strong) NSMutableArray *colorAttachments; // MT8NROTargetAttachment
@property (nonatomic, strong) MT8NROTargetAttachment *depthAttachment;
@property (nonatomic) float depthClear;
@property (nonatomic) uint32_t stencilLoadOp, stencilStoreOp;
@property (nonatomic) uint32_t width, height, layers;
@end
@implementation MT8NRORenderTarget
- (void)releaseOwnedRefs:(NSMutableArray *)more {
    (void)more;
    // Attachment views are caller-owned registry objects; only release our strong holds.
    [self.colorAttachments removeAllObjects];
    self.depthAttachment = nil;
}
@end

@interface MT8NROCommandPool : MT8NROBase
@property (nonatomic, strong) NSMutableArray *commands;
@end
@implementation MT8NROCommandPool
- (void)releaseOwnedRefs:(NSMutableArray *)more {
    for (MT8NROBase *c in self.commands) if (c.generation) [more addObject:c];
    [self.commands removeAllObjects];
}
@end

@interface MT8NROCommand : MT8NROBase
@property (nonatomic, strong) id<MTL4CommandAllocator> allocator;
@property (nonatomic, strong) id<MTL4CommandBuffer> buffer;
@property (nonatomic, weak) MT8NROCommandPool *pool;
@property (nonatomic) BOOL begun, ended, committed, feedbackDone;
@property (nonatomic, strong) NSCondition *condition;
@property (nonatomic, strong) NSError *feedbackError;
@property (nonatomic) double gpuStart, gpuEnd;
@property (nonatomic, strong) NSMutableArray *tracked;
@property (nonatomic, strong) NSMutableArray *tempAllocations;
@property (nonatomic, strong) NSMutableArray *timestampPools;
@property (nonatomic, strong) id<MTL4ArgumentTable> argTable;
@property (nonatomic, strong) id<MTLBuffer> pushBuffer;
@property (nonatomic) uint64_t pushCursor, pushBase;
@property (nonatomic, strong) id<MTL4RenderCommandEncoder> renderEnc;
@property (nonatomic, strong) id<MTL4ComputeCommandEncoder> computeEnc;
@property (nonatomic, strong) MT8NRORenderTarget *renderTarget;
@property (nonatomic, strong) MT8NROPipeline *pipeline;
@property (nonatomic) BOOL pipelineApplied;
@property (nonatomic, strong) NSMutableDictionary *boundSets;
@property (nonatomic, strong) NSMutableDictionary *vertexBuffers;
@property (nonatomic, strong) MT8NROBuffer *indexBuffer;
@property (nonatomic) uint64_t indexOffset;
@property (nonatomic) uint32_t indexType;
@property (nonatomic) MTLViewport viewport;
@property (nonatomic) MTLScissorRect scissor;
@property (nonatomic) BOOL viewportSet, scissorSet;
@property (nonatomic) float depthBiasConst, depthBiasClamp, depthBiasSlope;
@property (nonatomic) uint32_t stencilRef;
- (instancetype)initCommand;
- (void)trackObject:(MT8NROBase *)obj;
- (void)completeWithFeedback:(id<MTL4CommitFeedback>)feedback;
@end
@implementation MT8NROCommand
- (instancetype)initCommand {
    self = [super init];
    if (self) {
        _condition = [NSCondition new];
        _tracked = [NSMutableArray new];
        _tempAllocations = [NSMutableArray new];
        _timestampPools = [NSMutableArray new];
        _boundSets = [NSMutableDictionary new];
        _vertexBuffers = [NSMutableDictionary new];
    }
    return self;
}
- (void)trackObject:(MT8NROBase *)obj {
    if (!obj) return;
    BOOL added = NO;
    @synchronized (self) {
        if ([self.tracked indexOfObjectIdenticalTo:obj] == NSNotFound) { [self.tracked addObject:obj]; added = YES; }
    }
    if (added) nr_retain_inflight(self.ctx, obj);
}
- (void)completeWithFeedback:(id<MTL4CommitFeedback>)feedback {
    NSArray *objs = nil;
    NSArray *temps = nil;
    @synchronized (self) { objs = [self.tracked copy]; [self.tracked removeAllObjects];
                           temps = [self.tempAllocations copy]; [self.tempAllocations removeAllObjects]; }
    if (temps.count && self.ctx) {
        @synchronized (self.ctx) {
            for (id<MTLAllocation> a in temps) [self.ctx.residency removeAllocation:a];
            [self.ctx.residency commit];
        }
    }
    if (self.ctx) nr_release_inflight(self.ctx, objs);
    [self.condition lock];
    self.feedbackDone = YES;
    self.feedbackError = feedback.error;
    self.gpuStart = feedback.GPUStartTime;
    self.gpuEnd = feedback.GPUEndTime;
    [self.condition broadcast];
    [self.condition unlock];
}
@end

static int nr_allocator_and_buffer(MT8NROCtx *ctx, id<MTL4CommandAllocator> *outAlloc, id<MTL4CommandBuffer> *outBuf) {
    id<MTL4CommandAllocator> a = [ctx.device newCommandAllocator];
    id<MTL4CommandBuffer> b = [ctx.device newCommandBuffer];
    if (!a || !b) return MT8NR_ERR_DEVICE;
    if (outAlloc) *outAlloc = a;
    if (outBuf) *outBuf = b;
    return MT8NR_OK;
}

int mt8nr_fence_create(MT8NRContext handle, MT8NRFence *out, char *err, size_t err_cap) {
    if (!handle || !out) { nr_err(err, err_cap, "invalid fence args"); return MT8NR_ERR_INVALID; }
    *out = NULL;
    MT8NROCtx *ctx = (__bridge MT8NROCtx *)handle;
    @autoreleasepool {
        id<MTLSharedEvent> ev = [ctx.device newSharedEvent];
        if (!ev) { nr_err(err, err_cap, "shared event unavailable"); return MT8NR_ERR_DEVICE; }
        MT8NROFence *f = [MT8NROFence new]; f.event = ev;
        nr_register(ctx, f, NRK_FENCE, 0, @"fence");
        *out = (__bridge_retained void *)f;
        return MT8NR_OK;
    }
}
void mt8nr_fence_destroy(MT8NRFence handle) {
    if (!handle) return;
    @autoreleasepool { MT8NROFence *f = (__bridge_transfer MT8NROFence *)handle; nr_note_destroy(f.ctx, f); }
}
int mt8nr_fence_reset(MT8NRFence handle) {
    if (!handle) return MT8NR_ERR_INVALID;
    MT8NROFence *f = (__bridge MT8NROFence *)handle;
    if (!nr_valid(f.ctx, f, NRK_FENCE)) return MT8NR_ERR_REGISTRY;
    @synchronized (f) { f.hasSignal = NO; }
    return MT8NR_OK;
}
int mt8nr_fence_status(MT8NRFence handle, uint32_t *signaled) {
    if (!handle || !signaled) return MT8NR_ERR_INVALID;
    MT8NROFence *f = (__bridge MT8NROFence *)handle;
    if (!nr_valid(f.ctx, f, NRK_FENCE)) return MT8NR_ERR_REGISTRY;
    uint32_t s = 0;
    @synchronized (f) { s = (f.hasSignal && f.event.signaledValue >= f.lastValue) ? 1u : 0u; }
    *signaled = s;
    return MT8NR_OK;
}
int mt8nr_fence_wait(MT8NRFence fence_handle, uint64_t timeout_ms) {
    if (!fence_handle) return MT8NR_ERR_INVALID;
    MT8NROFence *f = (__bridge MT8NROFence *)fence_handle;
    if (!nr_valid(f.ctx, f, NRK_FENCE)) return MT8NR_ERR_REGISTRY;
    uint64_t value = 0; BOOL has = NO;
    @synchronized (f) { value = f.lastValue; has = f.hasSignal; }
    if (!has) return MT8NR_OK;
    uint64_t ms = timeout_ms > 600000 ? 600000 : timeout_ms;
    BOOL ok = [f.event waitUntilSignaledValue:value timeoutMS:ms];
    return ok ? MT8NR_OK : MT8NR_TIMEOUT;
}
int mt8nr_semaphore_create(MT8NRContext handle, MT8NRSemaphore *out, char *err, size_t err_cap) {
    if (!handle || !out) { nr_err(err, err_cap, "invalid semaphore args"); return MT8NR_ERR_INVALID; }
    *out = NULL;
    MT8NROCtx *ctx = (__bridge MT8NROCtx *)handle;
    @autoreleasepool {
        id<MTLSharedEvent> ev = [ctx.device newSharedEvent];
        if (!ev) { nr_err(err, err_cap, "shared event unavailable"); return MT8NR_ERR_DEVICE; }
        MT8NROSemaphore *s = [MT8NROSemaphore new]; s.event = ev;
        nr_register(ctx, s, NRK_SEMAPHORE, 0, @"semaphore");
        *out = (__bridge_retained void *)s;
        return MT8NR_OK;
    }
}
void mt8nr_semaphore_destroy(MT8NRSemaphore handle) {
    if (!handle) return;
    @autoreleasepool { MT8NROSemaphore *s = (__bridge_transfer MT8NROSemaphore *)handle; nr_note_destroy(s.ctx, s); }
}

int mt8nr_timestamp_pool_create(MT8NRContext handle, uint32_t count, const char *label,
                                MT8NRTimestampPool *out, char *err, size_t err_cap) {
    if (!handle || !out || count == 0 || count > 65536) { nr_err(err, err_cap, "invalid timestamp pool args"); return MT8NR_ERR_INVALID; }
    *out = NULL;
    MT8NROCtx *ctx = (__bridge MT8NROCtx *)handle;
    @autoreleasepool {
        MTL4CounterHeapDescriptor *d = [MTL4CounterHeapDescriptor new];
        d.type = MTL4CounterHeapTypeTimestamp; d.count = count;
        NSError *e = nil;
        id<MTL4CounterHeap> heap = [ctx.device newCounterHeapWithDescriptor:d error:&e];
        if (!heap) { nr_err(err, err_cap, "timestamp heap unavailable: %s", e.localizedDescription.UTF8String ?: "error"); return MT8NR_ERR_DEVICE; }
        if (label && *label) heap.label = @(label);
        MT8NROTimestampPool *p = [MT8NROTimestampPool new];
        p.heap = heap; p.count = count;
        p.written = [NSMutableData dataWithLength:(count + 7u) / 8u];
        p.available = [NSMutableData dataWithLength:(count + 7u) / 8u];
        nr_register(ctx, p, NRK_TIMESTAMP_POOL, (uint64_t)count * 8ull, label ? @(label) : @"timestamp-pool");
        *out = (__bridge_retained void *)p;
        return MT8NR_OK;
    }
}
void mt8nr_timestamp_pool_destroy(MT8NRTimestampPool handle) {
    if (!handle) return;
    @autoreleasepool { MT8NROTimestampPool *p = (__bridge_transfer MT8NROTimestampPool *)handle; nr_note_destroy(p.ctx, p); }
}
uint32_t mt8nr_timestamp_pool_count(MT8NRTimestampPool handle) { return handle ? ((__bridge MT8NROTimestampPool *)handle).count : 0; }
int mt8nr_timestamp_pool_reset(MT8NRTimestampPool handle, uint32_t first, uint32_t count) {
    if (!handle) return MT8NR_ERR_INVALID;
    MT8NROTimestampPool *p = (__bridge MT8NROTimestampPool *)handle;
    if (!nr_valid(p.ctx, p, NRK_TIMESTAMP_POOL)) return MT8NR_ERR_REGISTRY;
    if (first >= p.count || count == 0) return MT8NR_OK;
    uint64_t end = (uint64_t)first + count; if (end > p.count) end = p.count;
    uint8_t *w = (uint8_t *)p.written.mutableBytes, *a = (uint8_t *)p.available.mutableBytes;
    for (uint64_t i = first; i < end; i++) {
        w[i >> 3] &= (uint8_t)~(1u << (i & 7));
        a[i >> 3] &= (uint8_t)~(1u << (i & 7));
    }
    return MT8NR_OK;
}
static BOOL nr_ts_bit(NSMutableData *d, uint32_t idx) {
    uint8_t *b = (uint8_t *)d.mutableBytes;
    return (b[idx >> 3] >> (idx & 7)) & 1u;
}
static void nr_ts_set(NSMutableData *d, uint32_t idx, BOOL v) {
    uint8_t *b = (uint8_t *)d.mutableBytes;
    if (v) b[idx >> 3] |= (uint8_t)(1u << (idx & 7));
    else b[idx >> 3] &= (uint8_t)~(1u << (idx & 7));
}

int mt8nr_command_pool_create(MT8NRContext handle, const char *label, MT8NRCommandPool *out,
                              char *err, size_t err_cap) {
    if (!handle || !out) { nr_err(err, err_cap, "invalid command pool args"); return MT8NR_ERR_INVALID; }
    *out = NULL;
    MT8NROCtx *ctx = (__bridge MT8NROCtx *)handle;
    MT8NROCommandPool *p = [MT8NROCommandPool new];
    p.commands = [NSMutableArray new];
    nr_register(ctx, p, NRK_COMMAND_POOL, 0, label ? @(label) : @"command-pool");
    *out = (__bridge_retained void *)p;
    return MT8NR_OK;
}
void mt8nr_command_pool_destroy(MT8NRCommandPool handle) {
    if (!handle) return;
    @autoreleasepool { MT8NROCommandPool *p = (__bridge_transfer MT8NROCommandPool *)handle; nr_note_destroy(p.ctx, p); }
}
int mt8nr_command_pool_reset(MT8NRCommandPool handle) {
    if (!handle) return MT8NR_ERR_INVALID;
    MT8NROCommandPool *p = (__bridge MT8NROCommandPool *)handle;
    if (!nr_valid(p.ctx, p, NRK_COMMAND_POOL)) return MT8NR_ERR_REGISTRY;
    NSArray *cmds = nil;
    @synchronized (p) { cmds = [p.commands copy]; [p.commands removeAllObjects]; }
    for (MT8NROCommand *c in cmds) {
        if (!c.generation || c.destroyed) continue;
        @synchronized (c) {
            if (c.committed && !c.feedbackDone) continue; // keep registry entry until GPU retires it
        }
        nr_note_destroy(p.ctx, c);
    }
    return MT8NR_OK;
}
int mt8nr_command_allocate(MT8NRCommandPool pool_handle, MT8NRCommand *out, char *err, size_t err_cap) {
    if (!pool_handle || !out) { nr_err(err, err_cap, "invalid command allocate"); return MT8NR_ERR_INVALID; }
    *out = NULL;
    MT8NROCommandPool *pool = (__bridge MT8NROCommandPool *)pool_handle;
    MT8NROCtx *ctx = pool.ctx;
    if (!nr_valid(ctx, pool, NRK_COMMAND_POOL)) return MT8NR_ERR_REGISTRY;
    @autoreleasepool {
        id<MTL4CommandAllocator> alloc = nil; id<MTL4CommandBuffer> buf = nil;
        int rc = nr_allocator_and_buffer(ctx, &alloc, &buf);
        if (rc != MT8NR_OK) { nr_err(err, err_cap, "command allocator/buffer unavailable"); return rc; }
        MT8NROCommand *cmd = [[MT8NROCommand alloc] initCommand];
        cmd.allocator = alloc; cmd.buffer = buf; cmd.pool = pool;
        nr_register(ctx, cmd, NRK_COMMAND, 0, @"command");
        @synchronized (pool) { [pool.commands addObject:cmd]; }
        *out = (__bridge_retained void *)cmd;
        return MT8NR_OK;
    }
}
int mt8nr_command_begin(MT8NRCommand cmd_handle, char *err, size_t err_cap) {
    if (!cmd_handle) { nr_err(err, err_cap, "null command"); return MT8NR_ERR_INVALID; }
    MT8NROCommand *cmd = (__bridge MT8NROCommand *)cmd_handle;
    MT8NROCtx *ctx = cmd.ctx;
    if (!nr_valid(ctx, cmd, NRK_COMMAND)) return MT8NR_ERR_REGISTRY;
    if (cmd.begun && !cmd.committed) return MT8NR_ERR_INVALID;
    @autoreleasepool {
        if (cmd.committed) {
            // Recycle a completed command: reset allocator and allocate a fresh command buffer.
            if (!cmd.feedbackDone) { nr_err(err, err_cap, "command still in flight"); return MT8NR_ERR_INVALID; }
            cmd.buffer = [ctx.device newCommandBuffer];
            if (!cmd.buffer) { nr_err(err, err_cap, "command buffer unavailable"); return MT8NR_ERR_DEVICE; }
            @synchronized (cmd) {
                cmd.committed = NO; cmd.feedbackDone = NO; cmd.feedbackError = nil;
                cmd.gpuStart = 0; cmd.gpuEnd = 0;
                [cmd.boundSets removeAllObjects]; [cmd.vertexBuffers removeAllObjects];
                [cmd.tempAllocations removeAllObjects];
                cmd.indexBuffer = nil; cmd.indexOffset = 0; cmd.indexType = 0;
            }
            cmd.pipeline = nil; cmd.renderTarget = nil; cmd.viewportSet = NO; cmd.scissorSet = NO;
            cmd.pushBuffer = nil; cmd.pushCursor = 0; cmd.pushBase = 0;
            cmd.depthBiasConst = cmd.depthBiasClamp = cmd.depthBiasSlope = 0; cmd.stencilRef = 0;
        }
        @synchronized (cmd) { [cmd.timestampPools removeAllObjects]; }
        [cmd.allocator reset];
        [cmd.buffer beginCommandBufferWithAllocator:cmd.allocator];
        [cmd.buffer useResidencySet:ctx.residency];
        cmd.begun = YES; cmd.ended = NO;
        return MT8NR_OK;
    }
}
static void nr_close_encoders(MT8NROCommand *cmd) {
    if (cmd.renderEnc) { [cmd.renderEnc endEncoding]; cmd.renderEnc = nil; cmd.renderTarget = nil; cmd.pipelineApplied = NO; }
    if (cmd.computeEnc) { [cmd.computeEnc endEncoding]; cmd.computeEnc = nil; }
}
int mt8nr_command_end(MT8NRCommand cmd_handle, char *err, size_t err_cap) {
    if (!cmd_handle) { nr_err(err, err_cap, "null command"); return MT8NR_ERR_INVALID; }
    MT8NROCommand *cmd = (__bridge MT8NROCommand *)cmd_handle;
    if (!nr_valid(cmd.ctx, cmd, NRK_COMMAND)) return MT8NR_ERR_REGISTRY;
    if (!cmd.begun || cmd.committed) { nr_err(err, err_cap, "command not open"); return MT8NR_ERR_INVALID; }
    @autoreleasepool { nr_close_encoders(cmd); cmd.ended = YES; }
    return MT8NR_OK;
}
int mt8nr_command_reset(MT8NRCommand cmd_handle, char *err, size_t err_cap) {
    if (!cmd_handle) { nr_err(err, err_cap, "null command"); return MT8NR_ERR_INVALID; }
    MT8NROCommand *cmd = (__bridge MT8NROCommand *)cmd_handle;
    if (!nr_valid(cmd.ctx, cmd, NRK_COMMAND)) return MT8NR_ERR_REGISTRY;
    if (cmd.committed && !cmd.feedbackDone) { nr_err(err, err_cap, "command in flight"); return MT8NR_ERR_INVALID; }
    @autoreleasepool {
        nr_close_encoders(cmd);
        cmd.begun = NO; cmd.ended = NO;
        if (cmd.committed) { cmd.committed = NO; cmd.feedbackDone = NO; cmd.feedbackError = nil; cmd.gpuStart = cmd.gpuEnd = 0; }
        return MT8NR_OK;
    }
}
void mt8nr_command_destroy(MT8NRCommand handle) {
    if (!handle) return;
    @autoreleasepool {
        MT8NROCommand *cmd = (__bridge_transfer MT8NROCommand *)handle;
        BOOL inflight = NO;
        @synchronized (cmd) { inflight = cmd.committed && !cmd.feedbackDone; }
        if (inflight) {
            // Retire the registry entry now; the feedback block owns a strong reference to the
            // GPU objects until the GPU completes the command buffer.
            nr_note_destroy(cmd.ctx, cmd);
            return;
        }
        nr_close_encoders(cmd);
        cmd.allocator = nil; cmd.buffer = nil;
        nr_note_destroy(cmd.ctx, cmd);
    }
}

int mt8nr_queue_submit(MT8NRContext handle, MT8NRCommand cmd_handle, MT8NRFence fence_handle,
                       uint64_t *out_fence_value, char *err, size_t err_cap) {
    if (!handle || !cmd_handle) { nr_err(err, err_cap, "invalid submit args"); return MT8NR_ERR_INVALID; }
    MT8NROCtx *ctx = (__bridge MT8NROCtx *)handle;
    MT8NROCommand *cmd = (__bridge MT8NROCommand *)cmd_handle;
    if (!nr_valid(ctx, cmd, NRK_COMMAND)) return MT8NR_ERR_REGISTRY;
    if (!cmd.begun || cmd.committed) { nr_err(err, err_cap, "command not open or already committed"); return MT8NR_ERR_INVALID; }
    MT8NROFence *fence = nil;
    if (fence_handle) {
        fence = (__bridge MT8NROFence *)fence_handle;
        if (!nr_valid(ctx, fence, NRK_FENCE)) return MT8NR_ERR_REGISTRY;
    }
    @autoreleasepool {
        nr_close_encoders(cmd);
        [cmd.buffer endCommandBuffer];
        cmd.ended = YES; cmd.committed = YES;
        MTL4CommitOptions *options = [MTL4CommitOptions new];
        MT8NROCommand *keep = cmd;
        [options addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
            [keep completeWithFeedback:feedback];
        }];
        id<MTL4CommandBuffer> buffers[] = { cmd.buffer };
        [ctx.queue commit:buffers count:1 options:options];
        @synchronized (ctx) {
            ctx.committedCommands++;
            ctx.idleValue++;
            [ctx.queue signalEvent:ctx.idleEvent value:ctx.idleValue];
        }
        if (fence) {
            uint64_t value;
            @synchronized (fence) {
                value = ++fence.nextValue;
                fence.lastValue = value; fence.hasSignal = YES;
                [ctx.queue signalEvent:fence.event value:value];
            }
            if (out_fence_value) *out_fence_value = value;
            NSArray *pools = nil;
            @synchronized (cmd) { pools = [cmd.timestampPools copy]; }
            for (MT8NROTimestampPool *pool in pools) {
                pool.lastFence = fence; pool.lastFenceValue = value; pool.hasFence = YES;
            }
        }
        return MT8NR_OK;
    }
}
int mt8nr_queue_submit_batch(MT8NRContext handle, const MT8NRCommand *cmds, uint32_t cmd_count,
                             const MT8NRSemaphore *wait_sems, const uint64_t *wait_values,
                             uint32_t wait_count, const MT8NRSemaphore *signal_sems,
                             const uint64_t *signal_values, uint32_t signal_count,
                             MT8NRFence fence_handle, uint64_t *out_fence_value,
                             char *err, size_t err_cap) {
    if (!handle || (cmd_count && !cmds)) { nr_err(err, err_cap, "invalid batch submit"); return MT8NR_ERR_INVALID; }
    MT8NROCtx *ctx = (__bridge MT8NROCtx *)handle;
    MT8NROFence *fence = nil;
    if (fence_handle) { fence = (__bridge MT8NROFence *)fence_handle; if (!nr_valid(ctx, fence, NRK_FENCE)) return MT8NR_ERR_REGISTRY; }
    if (wait_count && (!wait_sems || !wait_values)) return MT8NR_ERR_INVALID;
    if (signal_count && (!signal_sems || !signal_values)) return MT8NR_ERR_INVALID;
    @autoreleasepool {
        for (uint32_t i = 0; i < wait_count; i++) {
            MT8NROSemaphore *sem = (__bridge MT8NROSemaphore *)wait_sems[i];
            if (!nr_valid(ctx, sem, NRK_SEMAPHORE)) return MT8NR_ERR_REGISTRY;
            [ctx.queue waitForEvent:sem.event value:wait_values[i]];
        }
        NSMutableArray *pools = [NSMutableArray array];
        for (uint32_t i = 0; i < cmd_count; i++) {
            MT8NROCommand *cmd = (__bridge MT8NROCommand *)cmds[i];
            if (!nr_valid(ctx, cmd, NRK_COMMAND) || !cmd.begun || cmd.committed) { nr_err(err, err_cap, "batch command invalid/not open"); return MT8NR_ERR_INVALID; }
            nr_close_encoders(cmd);
            [cmd.buffer endCommandBuffer];
            cmd.ended = YES; cmd.committed = YES;
            @synchronized (cmd) { [pools addObjectsFromArray:cmd.timestampPools]; }
            MTL4CommitOptions *options = [MTL4CommitOptions new];
            MT8NROCommand *keep = cmd;
            [options addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
                [keep completeWithFeedback:feedback];
            }];
            id<MTL4CommandBuffer> buffer = cmd.buffer;
            [ctx.queue commit:&buffer count:1 options:options];
        }
        for (uint32_t i = 0; i < signal_count; i++) {
            MT8NROSemaphore *sem = (__bridge MT8NROSemaphore *)signal_sems[i];
            if (!nr_valid(ctx, sem, NRK_SEMAPHORE)) return MT8NR_ERR_REGISTRY;
            uint64_t value;
            @synchronized (sem) { value = ++sem.nextValue; sem.lastSignaled = value; [ctx.queue signalEvent:sem.event value:value]; }
            (void)signal_values;
        }
        @synchronized (ctx) {
            ctx.committedCommands += cmd_count;
            ctx.idleValue++;
            [ctx.queue signalEvent:ctx.idleEvent value:ctx.idleValue];
        }
        if (fence) {
            uint64_t value;
            @synchronized (fence) {
                value = ++fence.nextValue; fence.lastValue = value; fence.hasSignal = YES;
                [ctx.queue signalEvent:fence.event value:value];
            }
            if (out_fence_value) *out_fence_value = value;
            for (MT8NROTimestampPool *pool in pools) {
                pool.lastFence = fence; pool.lastFenceValue = value; pool.hasFence = YES;
            }
        }
        return MT8NR_OK;
    }
}
int mt8nr_queue_wait_idle(MT8NRContext handle, uint64_t timeout_ms) {
    if (!handle) return MT8NR_ERR_INVALID;
    MT8NROCtx *ctx = (__bridge MT8NROCtx *)handle;
    uint64_t value;
    @synchronized (ctx) { value = ctx.idleValue; }
    if (!value) return MT8NR_OK;
    uint64_t ms = timeout_ms > 600000 ? 600000 : timeout_ms;
    BOOL ok = [ctx.idleEvent waitUntilSignaledValue:value timeoutMS:ms];
    return ok ? MT8NR_OK : MT8NR_TIMEOUT;
}
int mt8nr_command_wait_feedback(MT8NRCommand cmd_handle, uint64_t timeout_ms) {
    if (!cmd_handle) return MT8NR_ERR_INVALID;
    MT8NROCommand *cmd = (__bridge MT8NROCommand *)cmd_handle;
    NSDate *deadline = [NSDate dateWithTimeIntervalSinceNow:(double)timeout_ms / 1000.0];
    [cmd.condition lock];
    while (!cmd.feedbackDone) {
        if (![cmd.condition waitUntilDate:deadline]) { [cmd.condition unlock]; return MT8NR_TIMEOUT; }
    }
    NSError *e = cmd.feedbackError;
    [cmd.condition unlock];
    return e ? MT8NR_ERR_DEVICE : MT8NR_OK;
}
int mt8nr_command_gpu_times(MT8NRCommand cmd_handle, double *out_start_s, double *out_end_s) {
    if (!cmd_handle) return MT8NR_ERR_INVALID;
    MT8NROCommand *cmd = (__bridge MT8NROCommand *)cmd_handle;
    @synchronized (cmd.condition) {
        if (!cmd.feedbackDone) return MT8NR_NOT_READY;
        if (out_start_s) *out_start_s = cmd.gpuStart;
        if (out_end_s) *out_end_s = cmd.gpuEnd;
    }
    return MT8NR_OK;
}

/* ---------------- render targets & command recording ---------------- */
int mt8nr_render_target_create(MT8NRContext handle, const MT8NRRenderTargetDesc *desc,
                               MT8NRRenderTarget *out, char *err, size_t err_cap) {
    if (!handle || !desc || !out || desc->color_count > 8) { nr_err(err, err_cap, "invalid render target args"); return MT8NR_ERR_INVALID; }
    if (!desc->color_count && !desc->depth) { nr_err(err, err_cap, "render target needs attachments"); return MT8NR_ERR_INVALID; }
    *out = NULL;
    MT8NROCtx *ctx = (__bridge MT8NROCtx *)handle;
    MT8NRORenderTarget *rt = [MT8NRORenderTarget new];
    rt.colorAttachments = [NSMutableArray new];
    uint32_t w = desc->width, h = desc->height;
    for (uint32_t i = 0; i < desc->color_count; i++) {
        MT8NROImageView *v = (__bridge MT8NROImageView *)desc->colors[i].view;
        if (!nr_valid(ctx, v, NRK_IMAGE_VIEW)) { nr_err(err, err_cap, "invalid color view"); return MT8NR_ERR_REGISTRY; }
        MT8NROTargetAttachment *a = [MT8NROTargetAttachment new];
        a.view = v; a.loadOp = desc->colors[i].load_op; a.storeOp = desc->colors[i].store_op;
        a.clearR = desc->colors[i].clear_color[0]; a.clearG = desc->colors[i].clear_color[1];
        a.clearB = desc->colors[i].clear_color[2]; a.clearA = desc->colors[i].clear_color[3];
        [rt.colorAttachments addObject:a];
        if (!w) w = v.width; if (!h) h = v.height;
    }
    if (desc->depth) {
        MT8NROImageView *dv = (__bridge MT8NROImageView *)desc->depth;
        if (!nr_valid(ctx, dv, NRK_IMAGE_VIEW)) { nr_err(err, err_cap, "invalid depth view"); return MT8NR_ERR_REGISTRY; }
        MT8NROTargetAttachment *a = [MT8NROTargetAttachment new];
        a.view = dv; a.loadOp = desc->depth_load_op; a.storeOp = desc->depth_store_op;
        rt.depthAttachment = a; rt.depthClear = desc->depth_clear;
        rt.stencilLoadOp = desc->stencil_load_op; rt.stencilStoreOp = desc->stencil_store_op;
        if (!w) w = dv.width; if (!h) h = dv.height;
    }
    rt.width = w ? w : 1; rt.height = h ? h : 1; rt.layers = desc->layers ? desc->layers : 1;
    nr_register(ctx, rt, NRK_RENDER_TARGET, 0, desc->label ? @(desc->label) : @"render-target");
    *out = (__bridge_retained void *)rt;
    return MT8NR_OK;
}
void mt8nr_render_target_destroy(MT8NRRenderTarget handle) {
    if (!handle) return;
    @autoreleasepool { MT8NRORenderTarget *rt = (__bridge_transfer MT8NRORenderTarget *)handle; nr_note_destroy(rt.ctx, rt); }
}

static id<MTL4ArgumentTable> nr_ensure_argtable(MT8NROCommand *cmd) {
    if (cmd.argTable) return cmd.argTable;
    MT8NROCtx *ctx = cmd.ctx;
    @autoreleasepool {
        MTL4ArgumentTableDescriptor *d = [MTL4ArgumentTableDescriptor new];
        d.maxBufferBindCount = 31; d.maxTextureBindCount = 128; d.maxSamplerStateBindCount = 16;
        d.initializeBindings = YES; d.supportAttributeStrides = YES;
        NSError *e = nil;
        cmd.argTable = [ctx.device newArgumentTableWithDescriptor:d error:&e];
    }
    return cmd.argTable;
}
static void nr_apply_pipeline_render(MT8NROCommand *cmd) {
    MT8NROPipeline *p = cmd.pipeline;
    if (!p || p.pipelineKind != 2 || !cmd.renderEnc) return;
    [cmd.renderEnc setRenderPipelineState:p.renderState];
    [cmd.renderEnc setCullMode:p.cullMode];
    [cmd.renderEnc setTriangleFillMode:p.fillMode];
    if (p.depthState) [cmd.renderEnc setDepthStencilState:p.depthState];
    cmd.pipelineApplied = YES;
}
static void nr_apply_push_ranges(MT8NROCommand *cmd) {
    MT8NROPipeline *p = cmd.pipeline;
    if (!p || !p.layoutRef.pushRanges.count || !cmd.pushBuffer) return;
    id<MTL4ArgumentTable> table = nr_ensure_argtable(cmd);
    if (!table) return;
    for (NSData *d in p.layoutRef.pushRanges) {
        MT8NRPushConstantRange r; [d getBytes:&r length:sizeof r];
        [table setAddress:cmd.pushBase atIndex:r.msl_buffer_index];
    }
}
static id<MTLArgumentEncoder> nr_pipeline_arg_encoder(MT8NROPipeline *pipe, NSUInteger bufferIndex) {
    if (!pipe) return nil;
    NSNumber *key = @(bufferIndex);
    id cached = pipe.argEncoders[key];
    if (cached) return (id<MTLArgumentEncoder>)cached;
    id<MTLArgumentEncoder> enc = nil;
    if (pipe.pipelineKind == 1 && pipe.computeFunction)
        enc = [pipe.computeFunction newArgumentEncoderWithBufferIndex:bufferIndex];
    else if (pipe.pipelineKind == 2) {
        if (pipe.fragmentFunction) enc = [pipe.fragmentFunction newArgumentEncoderWithBufferIndex:bufferIndex];
        if (!enc && pipe.vertexFunction) enc = [pipe.vertexFunction newArgumentEncoderWithBufferIndex:bufferIndex];
    }
    if (enc) pipe.argEncoders[key] = enc;
    return enc;
}
static int nr_bind_argument_set(MT8NROCommand *cmd, uint32_t setIndex, MT8NRODescriptorSet *set,
                                uint32_t dynCount, const uint32_t *dynOffsets) {
    MT8NROCtx *ctx = cmd.ctx;
    if (!nr_valid(ctx, set, NRK_DESCRIPTOR_SET) || set.freed) return MT8NR_ERR_REGISTRY;
    [cmd trackObject:set];
    if (!cmd.pipeline) return MT8NR_ERR_INVALID;
    id<MTLArgumentEncoder> encoder = nr_pipeline_arg_encoder(cmd.pipeline, setIndex);
    if (!encoder) return MT8NR_ERR_UNSUPPORTED;
    NSUInteger encodedLen = encoder.encodedLength;
    if (!encodedLen) return MT8NR_ERR_UNSUPPORTED;
    id<MTLBuffer> argBuf = [ctx.device newBufferWithLength:encodedLen options:MTLResourceStorageModeShared];
    if (!argBuf) return MT8NR_ERR_OOM;
    [encoder setArgumentBuffer:argBuf offset:0];
    NSDictionary *writesSnapshot = nil;
    @synchronized (set) { writesSnapshot = [set.values copy]; }
    uint32_t dynUsed = 0;
    MT8NRODescriptorLayout *layout = set.layout;
    for (NSData *ld in layout.bindings) {
        MT8NRDescriptorBinding b; [ld getBytes:&b length:sizeof b];
        NSMutableDictionary *arr = writesSnapshot[@(b.binding)];
        if (!arr) continue;
        for (NSNumber *ik in arr) {
            uint32_t idx = [ik unsignedIntValue];
            NSData *wd = arr[ik];
            MT8NRDescriptorWrite w; [wd getBytes:&w length:sizeof w];
            if (w.type == MT8NR_DESC_UNIFORM_BUFFER || w.type == MT8NR_DESC_STORAGE_BUFFER) {
                MT8NROBuffer *buf = (__bridge MT8NROBuffer *)w.buffer;
                if (!buf || !buf.mtl || !nr_valid(ctx, buf, NRK_BUFFER)) return MT8NR_ERR_REGISTRY;
                [cmd trackObject:buf];
                uint64_t off = w.offset;
                if ((b._pad & 1u) && dynUsed < dynCount) off += dynOffsets[dynUsed++];
                [encoder setBuffer:buf.mtl offset:(NSUInteger)off atIndex:(NSUInteger)(b.buffer_index + idx)];
            } else if (w.type == MT8NR_DESC_SAMPLED_IMAGE || w.type == MT8NR_DESC_STORAGE_IMAGE ||
                       w.type == MT8NR_DESC_INPUT_ATTACHMENT) {
                id<MTLTexture> tex = nil;
                if (w.image_view) {
                    MT8NROImageView *v = (__bridge MT8NROImageView *)w.image_view;
                    if (!nr_valid(ctx, v, NRK_IMAGE_VIEW)) return MT8NR_ERR_REGISTRY;
                    [cmd trackObject:v]; tex = v.mtlTexture;
                } else if (w.image) {
                    MT8NROImage *img = (__bridge MT8NROImage *)w.image;
                    if (!nr_valid(ctx, img, NRK_IMAGE)) return MT8NR_ERR_REGISTRY;
                    [cmd trackObject:img]; tex = img.mtl;
                }
                if (!tex) return MT8NR_ERR_INVALID;
                [encoder setTexture:tex atIndex:(NSUInteger)(b.texture_index + idx)];
            } else if (w.type == MT8NR_DESC_SAMPLER) {
                MT8NROSampler *s = (__bridge MT8NROSampler *)w.sampler;
                if (!s || !nr_valid(ctx, s, NRK_SAMPLER)) return MT8NR_ERR_REGISTRY;
                [cmd trackObject:s];
                [encoder setSamplerState:s.state atIndex:(NSUInteger)(b.sampler_index + idx)];
            } else if (w.type == MT8NR_DESC_COMBINED_IMAGE_SAMPLER) {
                id<MTLTexture> tex = nil;
                if (w.image_view) {
                    MT8NROImageView *v = (__bridge MT8NROImageView *)w.image_view;
                    if (!nr_valid(ctx, v, NRK_IMAGE_VIEW)) return MT8NR_ERR_REGISTRY;
                    [cmd trackObject:v]; tex = v.mtlTexture;
                } else if (w.image) {
                    MT8NROImage *img = (__bridge MT8NROImage *)w.image;
                    if (!nr_valid(ctx, img, NRK_IMAGE)) return MT8NR_ERR_REGISTRY;
                    [cmd trackObject:img]; tex = img.mtl;
                }
                MT8NROSampler *s = (__bridge MT8NROSampler *)w.sampler;
                if (!tex || !s || !nr_valid(ctx, s, NRK_SAMPLER)) return MT8NR_ERR_REGISTRY;
                [cmd trackObject:s];
                [encoder setTexture:tex atIndex:(NSUInteger)(b.texture_index + idx)];
                [encoder setSamplerState:s.state atIndex:(NSUInteger)(b.sampler_index + idx)];
            } else {
                return MT8NR_ERR_UNSUPPORTED;
            }
        }
    }
    id<MTL4ArgumentTable> table = nr_ensure_argtable(cmd);
    if (!table) return MT8NR_ERR_DEVICE;
    [table setAddress:argBuf.gpuAddress atIndex:setIndex];
    @synchronized (ctx) { [ctx.residency addAllocation:argBuf]; [ctx.residency commit]; }
    @synchronized (cmd) { [cmd.tempAllocations addObject:argBuf]; }
    return MT8NR_OK;
}
static int nr_apply_descriptor_set(MT8NROCommand *cmd, MT8NRODescriptorSet *set,
                                   uint32_t dynCount, const uint32_t *dynOffsets) {
    if (!set) return MT8NR_ERR_INVALID;
    MT8NROCtx *ctx = cmd.ctx;
    if (!nr_valid(ctx, set, NRK_DESCRIPTOR_SET) || set.freed) return MT8NR_ERR_REGISTRY;
    [cmd trackObject:set];
    id<MTL4ArgumentTable> table = nr_ensure_argtable(cmd);
    if (!table) return MT8NR_ERR_DEVICE;
    NSDictionary *writesSnapshot = nil;
    @synchronized (set) { writesSnapshot = [set.values copy]; }
    uint32_t dynUsed = 0;
    MT8NRODescriptorLayout *layout = set.layout;
    for (NSData *ld in layout.bindings) {
        MT8NRDescriptorBinding b; [ld getBytes:&b length:sizeof b];
        NSMutableDictionary *arr = writesSnapshot[@(b.binding)];
        if (!arr) continue;
        for (NSNumber *ik in arr) {
            uint32_t idx = [ik unsignedIntValue];
            NSData *wd = arr[ik];
            MT8NRDescriptorWrite w; [wd getBytes:&w length:sizeof w];
            uint32_t slotOff = idx;
            if (w.type == MT8NR_DESC_UNIFORM_BUFFER || w.type == MT8NR_DESC_STORAGE_BUFFER) {
                MT8NROBuffer *buf = (__bridge MT8NROBuffer *)w.buffer;
                if (!buf || !buf.mtl) return MT8NR_ERR_INVALID;
                [cmd trackObject:buf];
                uint64_t off = w.offset;
                if ((b._pad & 1u) && dynUsed < dynCount) off += dynOffsets[dynUsed++];
                [table setAddress:buf.mtl.gpuAddress + off atIndex:b.buffer_index + slotOff];
            } else if (w.type == MT8NR_DESC_SAMPLED_IMAGE || w.type == MT8NR_DESC_STORAGE_IMAGE || w.type == MT8NR_DESC_INPUT_ATTACHMENT) {
                id<MTLTexture> tex = nil;
                if (w.image_view) {
                    MT8NROImageView *v = (__bridge MT8NROImageView *)w.image_view;
                    if (!nr_valid(ctx, v, NRK_IMAGE_VIEW)) return MT8NR_ERR_REGISTRY;
                    [cmd trackObject:v]; tex = v.mtlTexture;
                } else if (w.image) {
                    MT8NROImage *img = (__bridge MT8NROImage *)w.image;
                    if (!nr_valid(ctx, img, NRK_IMAGE)) return MT8NR_ERR_REGISTRY;
                    [cmd trackObject:img]; tex = img.mtl;
                }
                if (!tex) return MT8NR_ERR_INVALID;
                [table setTexture:tex.gpuResourceID atIndex:b.texture_index + slotOff];
            } else if (w.type == MT8NR_DESC_SAMPLER) {
                MT8NROSampler *s = (__bridge MT8NROSampler *)w.sampler;
                if (!s || !nr_valid(ctx, s, NRK_SAMPLER)) return MT8NR_ERR_REGISTRY;
                [cmd trackObject:s];
                [table setSamplerState:s.state.gpuResourceID atIndex:b.sampler_index + slotOff];
            } else if (w.type == MT8NR_DESC_COMBINED_IMAGE_SAMPLER) {
                id<MTLTexture> tex = nil;
                if (w.image_view) {
                    MT8NROImageView *v = (__bridge MT8NROImageView *)w.image_view;
                    if (!nr_valid(ctx, v, NRK_IMAGE_VIEW)) return MT8NR_ERR_REGISTRY;
                    [cmd trackObject:v]; tex = v.mtlTexture;
                } else if (w.image) {
                    MT8NROImage *img = (__bridge MT8NROImage *)w.image;
                    if (!nr_valid(ctx, img, NRK_IMAGE)) return MT8NR_ERR_REGISTRY;
                    [cmd trackObject:img]; tex = img.mtl;
                }
                MT8NROSampler *s = (__bridge MT8NROSampler *)w.sampler;
                if (!tex || !s || !nr_valid(ctx, s, NRK_SAMPLER)) return MT8NR_ERR_REGISTRY;
                [cmd trackObject:s];
                [table setTexture:tex.gpuResourceID atIndex:b.texture_index + slotOff];
                [table setSamplerState:s.state.gpuResourceID atIndex:b.sampler_index + slotOff];
            } else {
                return MT8NR_ERR_UNSUPPORTED;
            }
        }
    }
    return MT8NR_OK;
}

int mt8nr_cmd_begin_render_pass(MT8NRCommand cmd_handle, MT8NRRenderTarget target_handle, char *err, size_t err_cap) {
    if (!cmd_handle || !target_handle) { nr_err(err, err_cap, "invalid begin render pass"); return MT8NR_ERR_INVALID; }
    MT8NROCommand *cmd = (__bridge MT8NROCommand *)cmd_handle;
    MT8NROCtx *ctx = cmd.ctx;
    if (!nr_valid(ctx, cmd, NRK_COMMAND) || !cmd.begun || cmd.committed) { nr_err(err, err_cap, "command not open"); return MT8NR_ERR_INVALID; }
    MT8NRORenderTarget *rt = (__bridge MT8NRORenderTarget *)target_handle;
    if (!nr_valid(ctx, rt, NRK_RENDER_TARGET)) return MT8NR_ERR_REGISTRY;
    @autoreleasepool {
        nr_close_encoders(cmd);
        MTL4RenderPassDescriptor *pass = [MTL4RenderPassDescriptor new];
        for (uint32_t i = 0; i < rt.colorAttachments.count; i++) {
            MT8NROTargetAttachment *a = rt.colorAttachments[i];
            MTLRenderPassColorAttachmentDescriptor *att = pass.colorAttachments[i];
            att.texture = a.view.mtlTexture;
            att.loadAction = a.loadOp == 1 ? MTLLoadActionClear : (a.loadOp == 2 ? MTLLoadActionDontCare : MTLLoadActionLoad);
            att.storeAction = a.storeOp == 1 ? MTLStoreActionDontCare : MTLStoreActionStore;
            if (a.loadOp == 1) att.clearColor = MTLClearColorMake(a.clearR, a.clearG, a.clearB, a.clearA);
        }
        if (rt.depthAttachment) {
            MTLRenderPassDepthAttachmentDescriptor *da = pass.depthAttachment;
            da.texture = rt.depthAttachment.view.mtlTexture;
            da.loadAction = rt.depthAttachment.loadOp == 1 ? MTLLoadActionClear : (rt.depthAttachment.loadOp == 2 ? MTLLoadActionDontCare : MTLLoadActionLoad);
            da.storeAction = rt.depthAttachment.storeOp == 1 ? MTLStoreActionDontCare : MTLStoreActionStore;
            if (rt.depthAttachment.loadOp == 1) da.clearDepth = rt.depthClear;
            if (rt.depthAttachment.view.format == MT8NR_FMT_DEPTH32_SFLOAT_STENCIL8) {
                MTLRenderPassStencilAttachmentDescriptor *sa = pass.stencilAttachment;
                sa.texture = rt.depthAttachment.view.mtlTexture;
                sa.loadAction = rt.stencilLoadOp == 1 ? MTLLoadActionClear : (rt.stencilLoadOp == 2 ? MTLLoadActionDontCare : MTLLoadActionLoad);
                sa.storeAction = rt.stencilStoreOp == 1 ? MTLStoreActionDontCare : MTLStoreActionStore;
                if (rt.stencilLoadOp == 1) sa.clearStencil = 0;
            }
        }
        pass.renderTargetWidth = rt.width; pass.renderTargetHeight = rt.height;
        pass.defaultRasterSampleCount = 1;
        pass.renderTargetArrayLength = rt.layers > 1 ? rt.layers - 1 : 0;
        id<MTL4RenderCommandEncoder> enc = [cmd.buffer renderCommandEncoderWithDescriptor:pass];
        if (!enc) { nr_err(err, err_cap, "render encoder unavailable"); return MT8NR_ERR_DEVICE; }
        [enc barrierAfterQueueStages:(MTLStageVertex | MTLStageFragment | MTLStageDispatch | MTLStageBlit)
                         beforeStages:(MTLStageVertex | MTLStageFragment | MTLStageDispatch | MTLStageBlit)
                    visibilityOptions:MTL4VisibilityOptionDevice];
        id<MTL4ArgumentTable> table = nr_ensure_argtable(cmd);
        if (table) [enc setArgumentTable:table atStages:MTLRenderStageVertex | MTLRenderStageFragment];
        cmd.renderEnc = enc; cmd.renderTarget = rt; cmd.pipelineApplied = NO;
        [cmd trackObject:rt];
        if (cmd.viewportSet) [enc setViewport:cmd.viewport];
        else [enc setViewport:(MTLViewport){0, 0, (double)rt.width, (double)rt.height, 0, 1}];
        if (cmd.scissorSet) [enc setScissorRect:cmd.scissor];
        else [enc setScissorRect:(MTLScissorRect){0, 0, rt.width, rt.height}];
        if (cmd.pipeline && cmd.pipeline.pipelineKind == 2) nr_apply_pipeline_render(cmd);
        return MT8NR_OK;
    }
}
int mt8nr_cmd_end_render_pass(MT8NRCommand cmd_handle) {
    if (!cmd_handle) return MT8NR_ERR_INVALID;
    MT8NROCommand *cmd = (__bridge MT8NROCommand *)cmd_handle;
    if (!nr_valid(cmd.ctx, cmd, NRK_COMMAND)) return MT8NR_ERR_REGISTRY;
    if (cmd.renderEnc) { [cmd.renderEnc endEncoding]; cmd.renderEnc = nil; cmd.renderTarget = nil; cmd.pipelineApplied = NO; }
    return MT8NR_OK;
}
int mt8nr_cmd_bind_pipeline(MT8NRCommand cmd_handle, MT8NRPipeline pipe_handle) {
    if (!cmd_handle || !pipe_handle) return MT8NR_ERR_INVALID;
    MT8NROCommand *cmd = (__bridge MT8NROCommand *)cmd_handle;
    MT8NROCtx *ctx = cmd.ctx;
    if (!nr_valid(ctx, cmd, NRK_COMMAND) || !cmd.begun || cmd.committed) return MT8NR_ERR_INVALID;
    MT8NROPipeline *p = (__bridge MT8NROPipeline *)pipe_handle;
    if (!nr_valid(ctx, p, NRK_PIPELINE)) return MT8NR_ERR_REGISTRY;
    [cmd trackObject:p];
    if (p.pipelineKind == 1) {
        nr_close_encoders(cmd);
    } else {
        cmd.pipeline = p; cmd.pipelineApplied = NO;
        if (cmd.computeEnc) { [cmd.computeEnc endEncoding]; cmd.computeEnc = nil; }
        if (cmd.renderEnc) nr_apply_pipeline_render(cmd);
    }
    cmd.pipeline = p;
    nr_apply_push_ranges(cmd);
    return MT8NR_OK;
}
int mt8nr_cmd_bind_descriptor_set(MT8NRCommand cmd_handle, uint32_t set_index, MT8NRDescriptorSet set_handle,
                                  uint32_t dynamic_offset_count, const uint32_t *dynamic_offsets) {
    if (!cmd_handle || !set_handle) return MT8NR_ERR_INVALID;
    MT8NROCommand *cmd = (__bridge MT8NROCommand *)cmd_handle;
    if (!nr_valid(cmd.ctx, cmd, NRK_COMMAND) || !cmd.begun || cmd.committed) return MT8NR_ERR_INVALID;
    if (dynamic_offset_count && !dynamic_offsets) return MT8NR_ERR_INVALID;
    MT8NRODescriptorSet *set = (__bridge MT8NRODescriptorSet *)set_handle;
    if (!nr_valid(cmd.ctx, set, NRK_DESCRIPTOR_SET)) return MT8NR_ERR_REGISTRY;
    int rc = set.layout.argumentMode
        ? nr_bind_argument_set(cmd, set_index, set, dynamic_offset_count, dynamic_offsets)
        : nr_apply_descriptor_set(cmd, set, dynamic_offset_count, dynamic_offsets);
    if (rc != MT8NR_OK) return rc;
    @synchronized (cmd) { cmd.boundSets[@(set_index)] = set; }
    return MT8NR_OK;
}
int mt8nr_cmd_push_constants(MT8NRCommand cmd_handle, uint32_t stages, uint32_t offset, uint32_t size, const void *data) {
    if (!cmd_handle || !data || !size) return MT8NR_ERR_INVALID;
    if ((uint64_t)offset + size > 4096) return MT8NR_ERR_INVALID;
    MT8NROCommand *cmd = (__bridge MT8NROCommand *)cmd_handle;
    if (!nr_valid(cmd.ctx, cmd, NRK_COMMAND) || !cmd.begun || cmd.committed) return MT8NR_ERR_INVALID;
    // Each push-constant update gets its own slice of a shared GPU buffer so later
    // updates never overwrite constants already referenced by earlier draws/dispatches.
    uint64_t slice = ((uint64_t)offset + size + 255ull) & ~255ull;
    if (slice < 256) slice = 256;
    if (slice > 65536) return MT8NR_ERR_INVALID;
    if (!cmd.pushBuffer || cmd.pushCursor + slice > 65536) {
        id<MTLBuffer> old = cmd.pushBuffer;
        cmd.pushBuffer = [cmd.ctx.device newBufferWithLength:65536 options:MTLResourceStorageModeShared];
        cmd.pushCursor = 0;
        if (!cmd.pushBuffer) return MT8NR_ERR_OOM;
        @synchronized (cmd.ctx) {
            if (old) [cmd.ctx.residency removeAllocation:old];
            [cmd.ctx.residency addAllocation:cmd.pushBuffer];
            [cmd.ctx.residency commit];
        }
    }
    uint64_t base = cmd.pushCursor;
    memcpy((uint8_t *)cmd.pushBuffer.contents + base + offset, data, size);
    cmd.pushBase = cmd.pushBuffer.gpuAddress + base;
    cmd.pushCursor += slice;
    (void)stages;
    nr_apply_push_ranges(cmd);
    return MT8NR_OK;
}
int mt8nr_cmd_set_viewport(MT8NRCommand cmd_handle, float x, float y, float w, float h, float min_depth, float max_depth) {
    if (!cmd_handle) return MT8NR_ERR_INVALID;
    MT8NROCommand *cmd = (__bridge MT8NROCommand *)cmd_handle;
    if (!nr_valid(cmd.ctx, cmd, NRK_COMMAND)) return MT8NR_ERR_REGISTRY;
    cmd.viewport = (MTLViewport){x, y, w, h, min_depth, max_depth}; cmd.viewportSet = YES;
    if (cmd.renderEnc) [cmd.renderEnc setViewport:cmd.viewport];
    return MT8NR_OK;
}
int mt8nr_cmd_set_scissor(MT8NRCommand cmd_handle, int32_t x, int32_t y, uint32_t w, uint32_t h) {
    if (!cmd_handle) return MT8NR_ERR_INVALID;
    MT8NROCommand *cmd = (__bridge MT8NROCommand *)cmd_handle;
    if (!nr_valid(cmd.ctx, cmd, NRK_COMMAND)) return MT8NR_ERR_REGISTRY;
    cmd.scissor = (MTLScissorRect){(NSUInteger)(x < 0 ? 0 : x), (NSUInteger)(y < 0 ? 0 : y), w, h}; cmd.scissorSet = YES;
    if (cmd.renderEnc) [cmd.renderEnc setScissorRect:cmd.scissor];
    return MT8NR_OK;
}
int mt8nr_cmd_set_depth_bias(MT8NRCommand cmd_handle, float constant_factor, float clamp, float slope_factor) {
    if (!cmd_handle) return MT8NR_ERR_INVALID;
    MT8NROCommand *cmd = (__bridge MT8NROCommand *)cmd_handle;
    if (!nr_valid(cmd.ctx, cmd, NRK_COMMAND)) return MT8NR_ERR_REGISTRY;
    cmd.depthBiasConst = constant_factor; cmd.depthBiasClamp = clamp; cmd.depthBiasSlope = slope_factor;
    if (cmd.renderEnc) [cmd.renderEnc setDepthBias:constant_factor slopeScale:slope_factor clamp:clamp];
    return MT8NR_OK;
}
int mt8nr_cmd_set_line_width(MT8NRCommand cmd_handle, float width) {
    (void)width;
    if (!cmd_handle) return MT8NR_ERR_INVALID;
    MT8NROCommand *cmd = (__bridge MT8NROCommand *)cmd_handle;
    if (!nr_valid(cmd.ctx, cmd, NRK_COMMAND)) return MT8NR_ERR_REGISTRY;
    return MT8NR_OK;
}
int mt8nr_cmd_set_stencil_reference(MT8NRCommand cmd_handle, uint32_t ref) {
    if (!cmd_handle) return MT8NR_ERR_INVALID;
    MT8NROCommand *cmd = (__bridge MT8NROCommand *)cmd_handle;
    if (!nr_valid(cmd.ctx, cmd, NRK_COMMAND)) return MT8NR_ERR_REGISTRY;
    cmd.stencilRef = ref;
    if (cmd.renderEnc) [cmd.renderEnc setStencilReferenceValue:ref];
    return MT8NR_OK;
}
int mt8nr_cmd_bind_vertex_buffer(MT8NRCommand cmd_handle, uint32_t binding, MT8NRBuffer buffer_handle,
                                 uint64_t offset, uint32_t stride) {
    if (!cmd_handle || !buffer_handle) return MT8NR_ERR_INVALID;
    MT8NROCommand *cmd = (__bridge MT8NROCommand *)cmd_handle;
    MT8NROCtx *ctx = cmd.ctx;
    if (!nr_valid(ctx, cmd, NRK_COMMAND) || !cmd.begun || cmd.committed) return MT8NR_ERR_INVALID;
    MT8NROBuffer *buf = (__bridge MT8NROBuffer *)buffer_handle;
    if (!nr_valid(ctx, buf, NRK_BUFFER) || !buf.mtl) return MT8NR_ERR_REGISTRY;
    if (offset > buf.desc.size) return MT8NR_ERR_INVALID;
    [cmd trackObject:buf];
    id<MTL4ArgumentTable> table = nr_ensure_argtable(cmd);
    if (!table) return MT8NR_ERR_DEVICE;
    if (stride) [table setAddress:buf.mtl.gpuAddress + offset attributeStride:stride atIndex:binding];
    else [table setAddress:buf.mtl.gpuAddress + offset atIndex:binding];
    @synchronized (cmd) { cmd.vertexBuffers[@(binding)] = @[buf, @(offset), @(stride)]; }
    return MT8NR_OK;
}
int mt8nr_cmd_bind_index_buffer(MT8NRCommand cmd_handle, MT8NRBuffer buffer_handle, uint64_t offset, uint32_t index_type) {
    if (!cmd_handle || !buffer_handle) return MT8NR_ERR_INVALID;
    MT8NROCommand *cmd = (__bridge MT8NROCommand *)cmd_handle;
    MT8NROCtx *ctx = cmd.ctx;
    if (!nr_valid(ctx, cmd, NRK_COMMAND) || !cmd.begun || cmd.committed) return MT8NR_ERR_INVALID;
    MT8NROBuffer *buf = (__bridge MT8NROBuffer *)buffer_handle;
    if (!nr_valid(ctx, buf, NRK_BUFFER) || !buf.mtl) return MT8NR_ERR_REGISTRY;
    if (offset > buf.desc.size) return MT8NR_ERR_INVALID;
    [cmd trackObject:buf];
    cmd.indexBuffer = buf; cmd.indexOffset = offset; cmd.indexType = index_type;
    return MT8NR_OK;
}
int mt8nr_cmd_draw(MT8NRCommand cmd_handle, uint32_t vertex_count, uint32_t instance_count,
                   uint32_t first_vertex, uint32_t first_instance) {
    if (!cmd_handle) return MT8NR_ERR_INVALID;
    MT8NROCommand *cmd = (__bridge MT8NROCommand *)cmd_handle;
    if (!nr_valid(cmd.ctx, cmd, NRK_COMMAND) || !cmd.begun || cmd.committed) return MT8NR_ERR_INVALID;
    if (!cmd.renderEnc || !cmd.pipeline || cmd.pipeline.pipelineKind != 2) return MT8NR_ERR_INVALID;
    if (!cmd.pipelineApplied) nr_apply_pipeline_render(cmd);
    [cmd.renderEnc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:first_vertex vertexCount:vertex_count
                    instanceCount:(instance_count ? instance_count : 1) baseInstance:first_instance];
    return MT8NR_OK;
}
int mt8nr_cmd_draw_indexed(MT8NRCommand cmd_handle, uint32_t index_count, uint32_t instance_count,
                           uint32_t first_index, int32_t vertex_offset, uint32_t first_instance) {
    if (!cmd_handle) return MT8NR_ERR_INVALID;
    MT8NROCommand *cmd = (__bridge MT8NROCommand *)cmd_handle;
    if (!nr_valid(cmd.ctx, cmd, NRK_COMMAND) || !cmd.begun || cmd.committed) return MT8NR_ERR_INVALID;
    if (!cmd.renderEnc || !cmd.pipeline || cmd.pipeline.pipelineKind != 2 || !cmd.indexBuffer) return MT8NR_ERR_INVALID;
    if (!cmd.pipelineApplied) nr_apply_pipeline_render(cmd);
    MTLIndexType it = cmd.indexType == 1 ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16;
    uint64_t isz = cmd.indexType == 1 ? 4 : 2;
    uint64_t addr = cmd.indexBuffer.mtl.gpuAddress + cmd.indexOffset + (uint64_t)first_index * isz;
    uint64_t remain = cmd.indexBuffer.desc.size > cmd.indexOffset + (uint64_t)first_index * isz ? cmd.indexBuffer.desc.size - (cmd.indexOffset + (uint64_t)first_index * isz) : 0;
    if (remain < (uint64_t)index_count * isz) return MT8NR_ERR_INVALID;
    [cmd.renderEnc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:index_count indexType:it
                             indexBuffer:addr indexBufferLength:(NSUInteger)remain
                           instanceCount:(instance_count ? instance_count : 1)
                              baseVertex:vertex_offset baseInstance:first_instance];
    return MT8NR_OK;
}
int mt8nr_cmd_draw_indirect(MT8NRCommand cmd_handle, MT8NRBuffer args_handle, uint64_t offset,
                            uint32_t draw_count, uint32_t stride) {
    if (!cmd_handle || !args_handle || !draw_count) return MT8NR_ERR_INVALID;
    MT8NROCommand *cmd = (__bridge MT8NROCommand *)cmd_handle;
    MT8NROCtx *ctx = cmd.ctx;
    if (!nr_valid(ctx, cmd, NRK_COMMAND) || !cmd.begun || cmd.committed) return MT8NR_ERR_INVALID;
    MT8NROBuffer *args = (__bridge MT8NROBuffer *)args_handle;
    if (!nr_valid(ctx, args, NRK_BUFFER) || !args.mtl || !cmd.renderEnc || !cmd.pipeline) return MT8NR_ERR_INVALID;
    if (stride < sizeof(MTLDrawPrimitivesIndirectArguments)) stride = (uint32_t)sizeof(MTLDrawPrimitivesIndirectArguments);
    if (offset + (uint64_t)draw_count * stride > args.desc.size) return MT8NR_ERR_INVALID;
    [cmd trackObject:args];
    if (!cmd.pipelineApplied) nr_apply_pipeline_render(cmd);
    for (uint32_t i = 0; i < draw_count; i++)
        [cmd.renderEnc drawPrimitives:MTLPrimitiveTypeTriangle indirectBuffer:args.mtl.gpuAddress + offset + (uint64_t)i * stride];
    return MT8NR_OK;
}
int mt8nr_cmd_draw_indexed_indirect(MT8NRCommand cmd_handle, MT8NRBuffer args_handle, uint64_t offset,
                                    uint32_t draw_count, uint32_t stride) {
    if (!cmd_handle || !args_handle || !draw_count) return MT8NR_ERR_INVALID;
    MT8NROCommand *cmd = (__bridge MT8NROCommand *)cmd_handle;
    MT8NROCtx *ctx = cmd.ctx;
    if (!nr_valid(ctx, cmd, NRK_COMMAND) || !cmd.begun || cmd.committed) return MT8NR_ERR_INVALID;
    MT8NROBuffer *args = (__bridge MT8NROBuffer *)args_handle;
    if (!nr_valid(ctx, args, NRK_BUFFER) || !args.mtl || !cmd.renderEnc || !cmd.pipeline || !cmd.indexBuffer) return MT8NR_ERR_INVALID;
    if (stride < sizeof(MTLDrawIndexedPrimitivesIndirectArguments)) stride = (uint32_t)sizeof(MTLDrawIndexedPrimitivesIndirectArguments);
    if (offset + (uint64_t)draw_count * stride > args.desc.size) return MT8NR_ERR_INVALID;
    [cmd trackObject:args];
    if (!cmd.pipelineApplied) nr_apply_pipeline_render(cmd);
    MTLIndexType it = cmd.indexType == 1 ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16;
    uint64_t ibAddr = cmd.indexBuffer.mtl.gpuAddress + cmd.indexOffset;
    uint64_t ibLen = cmd.indexBuffer.desc.size - cmd.indexOffset;
    for (uint32_t i = 0; i < draw_count; i++)
        [cmd.renderEnc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexType:it indexBuffer:ibAddr indexBufferLength:(NSUInteger)ibLen
                               indirectBuffer:args.mtl.gpuAddress + offset + (uint64_t)i * stride];
    return MT8NR_OK;
}
static id<MTL4ComputeCommandEncoder> nr_ensure_compute(MT8NROCommand *cmd) {
    if (cmd.computeEnc) return cmd.computeEnc;
    if (cmd.renderEnc) { [cmd.renderEnc endEncoding]; cmd.renderEnc = nil; cmd.renderTarget = nil; cmd.pipelineApplied = NO; }
    @autoreleasepool {
        cmd.computeEnc = [cmd.buffer computeCommandEncoder];
        if (!cmd.computeEnc) return nil;
        // Metal 4 has explicit synchronization: order prior render/dispatch/blit work
        // before compute/blit reads and writes in this encoder.
        [cmd.computeEnc barrierAfterQueueStages:(MTLStageVertex | MTLStageFragment | MTLStageDispatch | MTLStageBlit)
                                   beforeStages:(MTLStageVertex | MTLStageFragment | MTLStageDispatch | MTLStageBlit)
                              visibilityOptions:MTL4VisibilityOptionDevice];
        id<MTL4ArgumentTable> table = nr_ensure_argtable(cmd);
        if (table) [cmd.computeEnc setArgumentTable:table];
    }
    return cmd.computeEnc;
}
static int nr_dispatch_with_group(MT8NROCommand *cmd, MTLSize grid, MTLSize group, BOOL threadgroups) {
    if (!cmd.pipeline || cmd.pipeline.pipelineKind != 1) return MT8NR_ERR_INVALID;
    id<MTL4ComputeCommandEncoder> enc = nr_ensure_compute(cmd);
    if (!enc) return MT8NR_ERR_DEVICE;
    [enc setComputePipelineState:cmd.pipeline.computeState];
    if (threadgroups) [enc dispatchThreadgroups:grid threadsPerThreadgroup:group];
    else [enc dispatchThreads:grid threadsPerThreadgroup:group];
    return MT8NR_OK;
}
int mt8nr_cmd_dispatch(MT8NRCommand cmd_handle, uint32_t x, uint32_t y, uint32_t z) {
    if (!cmd_handle) return MT8NR_ERR_INVALID;
    MT8NROCommand *cmd = (__bridge MT8NROCommand *)cmd_handle;
    if (!nr_valid(cmd.ctx, cmd, NRK_COMMAND) || !cmd.begun || cmd.committed) return MT8NR_ERR_INVALID;
    uint32_t tx = cmd.pipeline && cmd.pipeline.computeState ? (uint32_t)cmd.pipeline.computeState.threadExecutionWidth : 1;
    if (!tx) tx = 1;
    return nr_dispatch_with_group(cmd, MTLSizeMake(x, y, z), MTLSizeMake(tx, 1, 1), NO);
}
int mt8nr_cmd_dispatch_threadgroups(MT8NRCommand cmd_handle, uint32_t gx, uint32_t gy, uint32_t gz,
                                    uint32_t tx, uint32_t ty, uint32_t tz) {
    if (!cmd_handle || !tx || !ty || !tz) return MT8NR_ERR_INVALID;
    MT8NROCommand *cmd = (__bridge MT8NROCommand *)cmd_handle;
    if (!nr_valid(cmd.ctx, cmd, NRK_COMMAND) || !cmd.begun || cmd.committed) return MT8NR_ERR_INVALID;
    return nr_dispatch_with_group(cmd, MTLSizeMake(gx, gy, gz), MTLSizeMake(tx, ty, tz), YES);
}
int mt8nr_cmd_dispatch_indirect(MT8NRCommand cmd_handle, MT8NRBuffer args_handle, uint64_t offset) {
    if (!cmd_handle || !args_handle) return MT8NR_ERR_INVALID;
    MT8NROCommand *cmd = (__bridge MT8NROCommand *)cmd_handle;
    MT8NROCtx *ctx = cmd.ctx;
    if (!nr_valid(ctx, cmd, NRK_COMMAND) || !cmd.begun || cmd.committed) return MT8NR_ERR_INVALID;
    MT8NROBuffer *args = (__bridge MT8NROBuffer *)args_handle;
    if (!nr_valid(ctx, args, NRK_BUFFER) || !args.mtl || offset + 12 > args.desc.size || !cmd.pipeline || cmd.pipeline.pipelineKind != 1) return MT8NR_ERR_INVALID;
    [cmd trackObject:args];
    id<MTL4ComputeCommandEncoder> enc = nr_ensure_compute(cmd);
    if (!enc) return MT8NR_ERR_DEVICE;
    uint32_t tx = cmd.pipeline.computeState ? (uint32_t)cmd.pipeline.computeState.threadExecutionWidth : 1;
    [enc setComputePipelineState:cmd.pipeline.computeState];
    [enc dispatchThreadgroupsWithIndirectBuffer:args.mtl.gpuAddress + offset threadsPerThreadgroup:MTLSizeMake(tx ? tx : 1, 1, 1)];
    return MT8NR_OK;
}
int mt8nr_pipeline_set_threadgroup(MT8NRPipeline pipe_handle, uint32_t tx, uint32_t ty, uint32_t tz) {
    if (!pipe_handle || !tx || !ty || !tz) return MT8NR_ERR_INVALID;
    MT8NROPipeline *p = (__bridge MT8NROPipeline *)pipe_handle;
    if (!p.generation || p.pipelineKind != 1) return MT8NR_ERR_INVALID;
    p.tgx = tx; p.tgy = ty; p.tgz = tz;
    return MT8NR_OK;
}
int mt8nr_cmd_dispatch_workgroups(MT8NRCommand cmd_handle, uint32_t gx, uint32_t gy, uint32_t gz) {
    if (!cmd_handle || !gx || !gy || !gz) return MT8NR_ERR_INVALID;
    MT8NROCommand *cmd = (__bridge MT8NROCommand *)cmd_handle;
    if (!nr_valid(cmd.ctx, cmd, NRK_COMMAND) || !cmd.begun || cmd.committed) return MT8NR_ERR_INVALID;
    if (!cmd.pipeline || cmd.pipeline.pipelineKind != 1) return MT8NR_ERR_INVALID;
    uint32_t tx = cmd.pipeline.tgx, ty = cmd.pipeline.tgy, tz = cmd.pipeline.tgz;
    if (!tx || !ty || !tz) return MT8NR_ERR_UNSUPPORTED;
    return nr_dispatch_with_group(cmd, MTLSizeMake(gx, gy, gz), MTLSizeMake(tx, ty, tz), YES);
}
int mt8nr_cmd_dispatch_indirect_workgroups(MT8NRCommand cmd_handle, MT8NRBuffer args_handle, uint64_t offset) {
    if (!cmd_handle || !args_handle) return MT8NR_ERR_INVALID;
    MT8NROCommand *cmd = (__bridge MT8NROCommand *)cmd_handle;
    MT8NROCtx *ctx = cmd.ctx;
    if (!nr_valid(ctx, cmd, NRK_COMMAND) || !cmd.begun || cmd.committed) return MT8NR_ERR_INVALID;
    MT8NROBuffer *args = (__bridge MT8NROBuffer *)args_handle;
    if (!nr_valid(ctx, args, NRK_BUFFER) || !args.mtl || offset + 12 > args.desc.size) return MT8NR_ERR_INVALID;
    if (!cmd.pipeline || cmd.pipeline.pipelineKind != 1) return MT8NR_ERR_INVALID;
    uint32_t tx = cmd.pipeline.tgx, ty = cmd.pipeline.tgy, tz = cmd.pipeline.tgz;
    if (!tx || !ty || !tz) return MT8NR_ERR_UNSUPPORTED;
    [cmd trackObject:args];
    id<MTL4ComputeCommandEncoder> enc = nr_ensure_compute(cmd);
    if (!enc) return MT8NR_ERR_DEVICE;
    [enc setComputePipelineState:cmd.pipeline.computeState];
    [enc dispatchThreadgroupsWithIndirectBuffer:args.mtl.gpuAddress + offset
                        threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
    return MT8NR_OK;
}
uint32_t mt8nr_descriptor_set_dynamic_count(MT8NRDescriptorSet set_handle) {
    if (!set_handle) return 0;
    MT8NRODescriptorSet *set = (__bridge MT8NRODescriptorSet *)set_handle;
    return set.layout ? set.layout.dynamicCount : 0;
}
int mt8nr_cmd_copy_buffer(MT8NRCommand cmd_handle, MT8NRBuffer src_handle, uint64_t src_offset,
                          MT8NRBuffer dst_handle, uint64_t dst_offset, uint64_t size) {
    if (!cmd_handle || !src_handle || !dst_handle || !size) return MT8NR_ERR_INVALID;
    MT8NROCommand *cmd = (__bridge MT8NROCommand *)cmd_handle;
    MT8NROCtx *ctx = cmd.ctx;
    if (!nr_valid(ctx, cmd, NRK_COMMAND) || !cmd.begun || cmd.committed) return MT8NR_ERR_INVALID;
    MT8NROBuffer *src = (__bridge MT8NROBuffer *)src_handle, *dst = (__bridge MT8NROBuffer *)dst_handle;
    if (!nr_valid(ctx, src, NRK_BUFFER) || !nr_valid(ctx, dst, NRK_BUFFER) || !src.mtl || !dst.mtl) return MT8NR_ERR_REGISTRY;
    if (src_offset + size > src.desc.size || dst_offset + size > dst.desc.size) return MT8NR_ERR_INVALID;
    id<MTL4ComputeCommandEncoder> enc = nr_ensure_compute(cmd);
    if (!enc) return MT8NR_ERR_DEVICE;
    [cmd trackObject:src]; [cmd trackObject:dst];
    [enc copyFromBuffer:src.mtl sourceOffset:(NSUInteger)src_offset toBuffer:dst.mtl destinationOffset:(NSUInteger)dst_offset size:(NSUInteger)size];
    return MT8NR_OK;
}
int mt8nr_cmd_fill_buffer(MT8NRCommand cmd_handle, MT8NRBuffer dst_handle, uint64_t offset, uint64_t size, uint32_t value) {
    if (!cmd_handle || !dst_handle || !size) return MT8NR_ERR_INVALID;
    MT8NROCommand *cmd = (__bridge MT8NROCommand *)cmd_handle;
    MT8NROCtx *ctx = cmd.ctx;
    if (!nr_valid(ctx, cmd, NRK_COMMAND) || !cmd.begun || cmd.committed) return MT8NR_ERR_INVALID;
    MT8NROBuffer *dst = (__bridge MT8NROBuffer *)dst_handle;
    if (!nr_valid(ctx, dst, NRK_BUFFER) || !dst.mtl || offset + size > dst.desc.size) return MT8NR_ERR_REGISTRY;
    id<MTL4ComputeCommandEncoder> enc = nr_ensure_compute(cmd);
    if (!enc) return MT8NR_ERR_DEVICE;
    [cmd trackObject:dst];
    [enc fillBuffer:dst.mtl range:NSMakeRange((NSUInteger)offset, (NSUInteger)size) value:(uint8_t)value];
    return MT8NR_OK;
}
int mt8nr_cmd_copy_buffer_to_image(MT8NRCommand cmd_handle, MT8NRBuffer src_handle, uint64_t src_offset,
                                   MT8NRImage dst_handle, uint32_t mip, uint32_t layer,
                                   uint32_t width, uint32_t height, uint32_t bytes_per_row) {
    if (!cmd_handle || !src_handle || !dst_handle || !width || !height || !bytes_per_row) return MT8NR_ERR_INVALID;
    MT8NROCommand *cmd = (__bridge MT8NROCommand *)cmd_handle;
    MT8NROCtx *ctx = cmd.ctx;
    if (!nr_valid(ctx, cmd, NRK_COMMAND) || !cmd.begun || cmd.committed) return MT8NR_ERR_INVALID;
    MT8NROBuffer *src = (__bridge MT8NROBuffer *)src_handle; MT8NROImage *dst = (__bridge MT8NROImage *)dst_handle;
    if (!nr_valid(ctx, src, NRK_BUFFER) || !nr_valid(ctx, dst, NRK_IMAGE) || !src.mtl || !dst.mtl) return MT8NR_ERR_REGISTRY;
    uint64_t need = (uint64_t)bytes_per_row * height;
    if (src_offset + need > src.desc.size) return MT8NR_ERR_INVALID;
    id<MTL4ComputeCommandEncoder> enc = nr_ensure_compute(cmd);
    if (!enc) return MT8NR_ERR_DEVICE;
    [cmd trackObject:src]; [cmd trackObject:dst];
    [enc copyFromBuffer:src.mtl sourceOffset:(NSUInteger)src_offset
     sourceBytesPerRow:bytes_per_row sourceBytesPerImage:(NSUInteger)need
              sourceSize:MTLSizeMake(width, height, 1) toTexture:dst.mtl
        destinationSlice:layer destinationLevel:mip destinationOrigin:MTLOriginMake(0, 0, 0)];
    return MT8NR_OK;
}
int mt8nr_cmd_copy_image_to_buffer(MT8NRCommand cmd_handle, MT8NRImage src_handle, uint32_t mip, uint32_t layer,
                                   MT8NRBuffer dst_handle, uint64_t dst_offset,
                                   uint32_t width, uint32_t height, uint32_t bytes_per_row) {
    if (!cmd_handle || !src_handle || !dst_handle || !width || !height || !bytes_per_row) return MT8NR_ERR_INVALID;
    MT8NROCommand *cmd = (__bridge MT8NROCommand *)cmd_handle;
    MT8NROCtx *ctx = cmd.ctx;
    if (!nr_valid(ctx, cmd, NRK_COMMAND) || !cmd.begun || cmd.committed) return MT8NR_ERR_INVALID;
    MT8NROImage *src = (__bridge MT8NROImage *)src_handle; MT8NROBuffer *dst = (__bridge MT8NROBuffer *)dst_handle;
    if (!nr_valid(ctx, src, NRK_IMAGE) || !nr_valid(ctx, dst, NRK_BUFFER) || !src.mtl || !dst.mtl) return MT8NR_ERR_REGISTRY;
    uint64_t need = (uint64_t)bytes_per_row * height;
    if (dst_offset + need > dst.desc.size) return MT8NR_ERR_INVALID;
    id<MTL4ComputeCommandEncoder> enc = nr_ensure_compute(cmd);
    if (!enc) return MT8NR_ERR_DEVICE;
    [cmd trackObject:src]; [cmd trackObject:dst];
    [enc copyFromTexture:src.mtl sourceSlice:layer sourceLevel:mip sourceOrigin:MTLOriginMake(0, 0, 0)
              sourceSize:MTLSizeMake(width, height, 1) toBuffer:dst.mtl destinationOffset:(NSUInteger)dst_offset
     destinationBytesPerRow:bytes_per_row destinationBytesPerImage:(NSUInteger)need];
    return MT8NR_OK;
}
int mt8nr_cmd_copy_image(MT8NRCommand cmd_handle, MT8NRImage src_handle, uint32_t src_mip, uint32_t src_layer,
                         MT8NRImage dst_handle, uint32_t dst_mip, uint32_t dst_layer,
                         uint32_t width, uint32_t height) {
    if (!cmd_handle || !src_handle || !dst_handle || !width || !height) return MT8NR_ERR_INVALID;
    MT8NROCommand *cmd = (__bridge MT8NROCommand *)cmd_handle;
    MT8NROCtx *ctx = cmd.ctx;
    if (!nr_valid(ctx, cmd, NRK_COMMAND) || !cmd.begun || cmd.committed) return MT8NR_ERR_INVALID;
    MT8NROImage *src = (__bridge MT8NROImage *)src_handle, *dst = (__bridge MT8NROImage *)dst_handle;
    if (!nr_valid(ctx, src, NRK_IMAGE) || !nr_valid(ctx, dst, NRK_IMAGE) || !src.mtl || !dst.mtl) return MT8NR_ERR_REGISTRY;
    id<MTL4ComputeCommandEncoder> enc = nr_ensure_compute(cmd);
    if (!enc) return MT8NR_ERR_DEVICE;
    [cmd trackObject:src]; [cmd trackObject:dst];
    [enc copyFromTexture:src.mtl sourceSlice:src_layer sourceLevel:src_mip sourceOrigin:MTLOriginMake(0, 0, 0)
              sourceSize:MTLSizeMake(width, height, 1) toTexture:dst.mtl destinationSlice:dst_layer
       destinationLevel:dst_mip destinationOrigin:MTLOriginMake(0, 0, 0)];
    return MT8NR_OK;
}
int mt8nr_cmd_clear_color_image(MT8NRCommand cmd_handle, MT8NRImage dst_handle, uint32_t mip, uint32_t layer, const float rgba[4]) {
    if (!cmd_handle || !dst_handle || !rgba) return MT8NR_ERR_INVALID;
    (void)mip; (void)layer;
    MT8NROCommand *cmd = (__bridge MT8NROCommand *)cmd_handle;
    MT8NROCtx *ctx = cmd.ctx;
    if (!nr_valid(ctx, cmd, NRK_COMMAND) || !cmd.begun || cmd.committed) return MT8NR_ERR_INVALID;
    MT8NROImage *dst = (__bridge MT8NROImage *)dst_handle;
    if (!nr_valid(ctx, dst, NRK_IMAGE) || !dst.mtl) return MT8NR_ERR_REGISTRY;
    @autoreleasepool {
        nr_close_encoders(cmd);
        MTL4RenderPassDescriptor *pass = [MTL4RenderPassDescriptor new];
        MTLRenderPassColorAttachmentDescriptor *att = pass.colorAttachments[0];
        att.texture = dst.mtl;
        att.loadAction = MTLLoadActionClear; att.storeAction = MTLStoreActionStore;
        att.clearColor = MTLClearColorMake(rgba[0], rgba[1], rgba[2], rgba[3]);
        pass.renderTargetWidth = dst.desc.width; pass.renderTargetHeight = dst.desc.height;
        pass.defaultRasterSampleCount = 1;
        id<MTL4RenderCommandEncoder> enc = [cmd.buffer renderCommandEncoderWithDescriptor:pass];
        if (!enc) return MT8NR_ERR_DEVICE;
        [enc endEncoding];
        [cmd trackObject:dst];
        return MT8NR_OK;
    }
}
int mt8nr_cmd_barrier(MT8NRCommand cmd_handle, uint32_t src_stage_mask, uint32_t dst_stage_mask, uint32_t memory_mask) {
    if (!cmd_handle) return MT8NR_ERR_INVALID;
    (void)src_stage_mask; (void)dst_stage_mask; (void)memory_mask;
    MT8NROCommand *cmd = (__bridge MT8NROCommand *)cmd_handle;
    if (!nr_valid(cmd.ctx, cmd, NRK_COMMAND) || !cmd.begun || cmd.committed) return MT8NR_ERR_INVALID;
    MTLStages all = MTLStageVertex | MTLStageFragment | MTLStageDispatch | MTLStageBlit;
    if (cmd.computeEnc) {
        [cmd.computeEnc barrierAfterEncoderStages:all beforeEncoderStages:all visibilityOptions:MTL4VisibilityOptionDevice];
    } else if (cmd.renderEnc) {
        [cmd.renderEnc barrierAfterQueueStages:all beforeStages:all visibilityOptions:MTL4VisibilityOptionDevice];
    }
    return MT8NR_OK;
}
int mt8nr_cmd_write_timestamp(MT8NRCommand cmd_handle, MT8NRTimestampPool pool_handle, uint32_t index) {
    if (!cmd_handle || !pool_handle) return MT8NR_ERR_INVALID;
    MT8NROCommand *cmd = (__bridge MT8NROCommand *)cmd_handle;
    MT8NROCtx *ctx = cmd.ctx;
    if (!nr_valid(ctx, cmd, NRK_COMMAND) || !cmd.begun || cmd.committed) return MT8NR_ERR_INVALID;
    MT8NROTimestampPool *pool = (__bridge MT8NROTimestampPool *)pool_handle;
    if (!nr_valid(ctx, pool, NRK_TIMESTAMP_POOL)) return MT8NR_ERR_REGISTRY;
    if (index >= pool.count) return MT8NR_ERR_INVALID;
    @synchronized (ctx) {
        nr_ts_set(pool.written, index, YES);
        nr_ts_set(pool.available, index, NO);
    }
    [cmd trackObject:pool];
    @synchronized (cmd) {
        if ([cmd.timestampPools indexOfObjectIdenticalTo:pool] == NSNotFound) [cmd.timestampPools addObject:pool];
    }
    // Buffer-level timestamp writes are only valid between encoders.
    nr_close_encoders(cmd);
    [cmd.buffer writeTimestampIntoHeap:pool.heap atIndex:index];
    return MT8NR_OK;
}
int mt8nr_timestamp_pool_get_results(MT8NRTimestampPool pool_handle, uint32_t first, uint32_t count,
                                     MT8NRTimestampResult *out, uint64_t timeout_ms) {
    if (!pool_handle || !out) return MT8NR_ERR_INVALID;
    MT8NROTimestampPool *p = (__bridge MT8NROTimestampPool *)pool_handle;
    if (!nr_valid(p.ctx, p, NRK_TIMESTAMP_POOL)) return MT8NR_ERR_REGISTRY;
    if ((uint64_t)first + count > p.count) return MT8NR_ERR_INVALID;
    if (count == 0) return MT8NR_OK;
    memset(out, 0, sizeof(MT8NRTimestampResult) * count);
    MT8NROFence *f = nil; uint64_t fv = 0; BOOL hasFence = NO;
    @synchronized (p.ctx) { f = p.lastFence; fv = p.lastFenceValue; hasFence = p.hasFence; }
    BOOL signaled = YES;
    if (hasFence && f) {
        if (f.event.signaledValue >= fv) signaled = YES;
        else if (timeout_ms) {
            uint64_t ms = timeout_ms > 600000 ? 600000 : timeout_ms;
            signaled = [f.event waitUntilSignaledValue:fv timeoutMS:ms];
        } else signaled = NO;
    }
    BOOL anyReady = NO, allReady = YES;
    @synchronized (p.ctx) {
        for (uint32_t i = 0; i < count; i++) {
            uint32_t qi = first + i;
            BOOL w = nr_ts_bit(p.written, qi), a = nr_ts_bit(p.available, qi);
            BOOL ready = w && (a || signaled);
            if (ready) anyReady = YES; else allReady = NO;
        }
    }
    if (!anyReady) return MT8NR_NOT_READY;
    NSData *resolved = [p.heap resolveCounterRange:NSMakeRange(first, count)];
    if (!resolved || resolved.length < (NSUInteger)count * sizeof(MTL4TimestampHeapEntry)) return MT8NR_NOT_READY;
    const MTL4TimestampHeapEntry *entries = (const MTL4TimestampHeapEntry *)resolved.bytes;
    @synchronized (p.ctx) {
        for (uint32_t i = 0; i < count; i++) {
            uint32_t qi = first + i;
            BOOL w = nr_ts_bit(p.written, qi), a = nr_ts_bit(p.available, qi);
            BOOL avail = w && (a || signaled);
            if (avail && !a) { nr_ts_set(p.available, qi, YES); a = YES; }
            if (avail) { out[i].value = entries ? entries[i].timestamp : 0; out[i].available = 1; }
            else { out[i].value = 0; out[i].available = 0; }
        }
    }
    return allReady ? MT8NR_OK : MT8NR_NOT_READY;
}

/* ---------------- B7 presentation: surface, swapchain, MetalFX spatial ---------------- */
@interface MT8NROSurface : MT8NROBase
@property (nonatomic, strong) CAMetalLayer *layer;
@end
@implementation MT8NROSurface
@end
@interface MT8NROSwapchain : MT8NROBase
@property (nonatomic, strong) MT8NROSurface *surface;
@property (nonatomic) uint32_t width, height, imageCount;
@property (nonatomic) MT8NRFormat format;
@end
@implementation MT8NROSwapchain
@end
@interface MT8NROMetalFXSpatial : MT8NROBase
@property (nonatomic, strong) id<MTL4FXSpatialScaler> scaler;
@property (nonatomic) uint32_t inputWidth, inputHeight, outputWidth, outputHeight;
@end
@implementation MT8NROMetalFXSpatial
@end

int mt8nr_surface_create(MT8NRContext handle, void *metal_layer, const char *label,
                         MT8NRSurface *out, char *err, size_t err_cap) {
    if (!handle || !metal_layer || !out) { nr_err(err, err_cap, "invalid surface args"); return MT8NR_ERR_INVALID; }
    *out = NULL;
    MT8NROCtx *ctx = (__bridge MT8NROCtx *)handle;
    id obj = (__bridge id)metal_layer;
    CAMetalLayer *layer = nil;
    if ([obj isKindOfClass:[CAMetalLayer class]]) layer = (CAMetalLayer *)obj;
    else { nr_err(err, err_cap, "metal_layer is not a CAMetalLayer"); return MT8NR_ERR_INVALID; }
    layer.device = ctx.device;
    layer.framebufferOnly = YES;
    layer.opaque = YES;
    MT8NROSurface *s = [MT8NROSurface new];
    s.layer = layer;
    nr_register(ctx, s, NRK_SURFACE, 0, label ? @(label) : @"surface");
    *out = (__bridge_retained void *)s;
    return MT8NR_OK;
}
void mt8nr_surface_destroy(MT8NRSurface handle) {
    if (!handle) return;
    @autoreleasepool { MT8NROSurface *s = (__bridge_transfer MT8NROSurface *)handle; nr_note_destroy(s.ctx, s); }
}
int mt8nr_swapchain_create(MT8NRSurface surface_handle, uint32_t width, uint32_t height,
                           MT8NRFormat format, uint32_t image_count,
                           MT8NRSwapchain *out, char *err, size_t err_cap) {
    if (!surface_handle || !out || !width || !height) { nr_err(err, err_cap, "invalid swapchain args"); return MT8NR_ERR_INVALID; }
    *out = NULL;
    MT8NROSurface *surf = (__bridge MT8NROSurface *)surface_handle;
    MT8NROCtx *ctx = surf.ctx;
    if (!nr_valid(ctx, surf, NRK_SURFACE)) return MT8NR_ERR_REGISTRY;
    MTLPixelFormat pf = nr_pixel_format(format);
    if (pf == MTLPixelFormatInvalid) { nr_err(err, err_cap, "unsupported swapchain format"); return MT8NR_ERR_UNSUPPORTED; }
    CAMetalLayer *layer = surf.layer;
    layer.pixelFormat = pf;
    layer.drawableSize = CGSizeMake(width, height);
    layer.maximumDrawableCount = image_count ? image_count : 3;
    @autoreleasepool {
        MT8NROSwapchain *sc = [MT8NROSwapchain new];
        sc.surface = surf; sc.width = width; sc.height = height; sc.imageCount = image_count ? image_count : 3; sc.format = format;
        nr_register(ctx, sc, NRK_SWAPCHAIN, 0, @"swapchain");
        *out = (__bridge_retained void *)sc;
        return MT8NR_OK;
    }
}
void mt8nr_swapchain_destroy(MT8NRSwapchain handle) {
    if (!handle) return;
    @autoreleasepool { MT8NROSwapchain *sc = (__bridge_transfer MT8NROSwapchain *)handle; nr_note_destroy(sc.ctx, sc); }
}
int mt8nr_swapchain_acquire_next_image(MT8NRSwapchain swapchain_handle, uint64_t timeout_ms,
                                       MT8NRImage *out_image, char *err, size_t err_cap) {
    (void)timeout_ms;
    if (!swapchain_handle || !out_image) { nr_err(err, err_cap, "invalid acquire args"); return MT8NR_ERR_INVALID; }
    *out_image = NULL;
    MT8NROSwapchain *sc = (__bridge MT8NROSwapchain *)swapchain_handle;
    MT8NROCtx *ctx = sc.ctx;
    if (!nr_valid(ctx, sc, NRK_SWAPCHAIN)) return MT8NR_ERR_REGISTRY;
    @autoreleasepool {
        id<CAMetalDrawable> drawable = [sc.surface.layer nextDrawable];
        if (!drawable) { nr_err(err, err_cap, "no drawable available"); return MT8NR_NOT_READY; }
        MT8NROImage *img = [MT8NROImage new];
        MT8NRImageDesc idesc; memset(&idesc, 0, sizeof idesc);
        idesc.width = (uint32_t)drawable.texture.width; idesc.height = (uint32_t)drawable.texture.height;
        idesc.depth = 1; idesc.mip_levels = 1; idesc.array_layers = 1;
        idesc.format = sc.format; idesc.usage = MT8NR_IMG_COLOR_ATTACHMENT | MT8NR_IMG_PRESENT;
        idesc.storage = MT8NR_STORAGE_SHARED;
        img.desc = idesc;
        img.mtl = drawable.texture; img.bound = YES; img.swapchainOwned = YES; img.drawable = drawable;
        img.cachedViews = [NSMutableArray new];
        nr_register(ctx, img, NRK_IMAGE, 0, @"swapchain-image");
        *out_image = (__bridge_retained void *)img;
        return MT8NR_OK;
    }
}
int mt8nr_swapchain_present(MT8NRSwapchain swapchain_handle, MT8NRImage image_handle, char *err, size_t err_cap) {
    if (!swapchain_handle || !image_handle) { nr_err(err, err_cap, "invalid present args"); return MT8NR_ERR_INVALID; }
    MT8NROSwapchain *sc = (__bridge MT8NROSwapchain *)swapchain_handle;
    MT8NROCtx *ctx = sc.ctx;
    if (!nr_valid(ctx, sc, NRK_SWAPCHAIN)) return MT8NR_ERR_REGISTRY;
    MT8NROImage *img = (__bridge MT8NROImage *)image_handle;
    if (!nr_valid(ctx, img, NRK_IMAGE) || !img.drawable) { nr_err(err, err_cap, "image not acquired from swapchain"); return MT8NR_ERR_INVALID; }
    [ctx.queue signalDrawable:img.drawable];
    img.drawable = nil;
    return MT8NR_OK;
}
int mt8nr_metalfx_spatial_create(MT8NRContext handle, MT8NRFormat input_format,
                                 MT8NRFormat output_format, uint32_t input_width,
                                 uint32_t input_height, uint32_t output_width,
                                 uint32_t output_height, uint32_t color_processing_mode,
                                 MT8NRMetalFXSpatial *out, char *err, size_t err_cap) {
    if (!handle || !out || !input_width || !input_height || !output_width || !output_height) { nr_err(err, err_cap, "invalid MetalFX args"); return MT8NR_ERR_INVALID; }
    *out = NULL;
    MT8NROCtx *ctx = (__bridge MT8NROCtx *)handle;
    @autoreleasepool {
        MTLPixelFormat inPF = nr_pixel_format(input_format), outPF = nr_pixel_format(output_format);
        if (inPF == MTLPixelFormatInvalid || outPF == MTLPixelFormatInvalid) { nr_err(err, err_cap, "unsupported MetalFX format"); return MT8NR_ERR_UNSUPPORTED; }
        if (![MTLFXSpatialScalerDescriptor supportsMetal4FX:ctx.device]) { nr_err(err, err_cap, "Metal 4 MetalFX unsupported on device"); return MT8NR_ERR_UNSUPPORTED; }
        if (!ctx.compiler) {
            NSError *ce = nil;
            ctx.compiler = [ctx.device newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&ce];
            if (!ctx.compiler) { nr_err(err, err_cap, "MTL4Compiler unavailable: %s", ce.localizedDescription.UTF8String ?: "error"); return MT8NR_ERR_DEVICE; }
        }
        MTLFXSpatialScalerDescriptor *d = [MTLFXSpatialScalerDescriptor new];
        d.colorTextureFormat = inPF; d.outputTextureFormat = outPF;
        d.inputWidth = input_width; d.inputHeight = input_height;
        d.outputWidth = output_width; d.outputHeight = output_height;
        d.colorProcessingMode = (MTLFXSpatialScalerColorProcessingMode)(color_processing_mode <= 2 ? color_processing_mode : 0);
        id<MTL4FXSpatialScaler> scaler = [d newSpatialScalerWithDevice:ctx.device compiler:ctx.compiler];
        if (!scaler) { nr_err(err, err_cap, "MetalFX spatial scaler creation failed"); return MT8NR_ERR_DEVICE; }
        MT8NROMetalFXSpatial *m = [MT8NROMetalFXSpatial new];
        m.scaler = scaler; m.inputWidth = input_width; m.inputHeight = input_height;
        m.outputWidth = output_width; m.outputHeight = output_height;
        nr_register(ctx, m, NRK_METALFX, 0, @"metalfx-spatial");
        *out = (__bridge_retained void *)m;
        return MT8NR_OK;
    }
}
void mt8nr_metalfx_spatial_destroy(MT8NRMetalFXSpatial scaler) {
    if (!scaler) return;
    @autoreleasepool { MT8NROMetalFXSpatial *m = (__bridge_transfer MT8NROMetalFXSpatial *)scaler; nr_note_destroy(m.ctx, m); }
}
int mt8nr_metalfx_spatial_encode(MT8NRMetalFXSpatial scaler_handle, MT8NRCommand cmd_handle,
                                 MT8NRImage input_handle, MT8NRImage output_handle, char *err, size_t err_cap) {
    if (!scaler_handle || !cmd_handle || !input_handle || !output_handle) { nr_err(err, err_cap, "invalid MetalFX encode args"); return MT8NR_ERR_INVALID; }
    MT8NROMetalFXSpatial *m = (__bridge MT8NROMetalFXSpatial *)scaler_handle;
    MT8NROCommand *cmd = (__bridge MT8NROCommand *)cmd_handle;
    MT8NROImage *in = (__bridge MT8NROImage *)input_handle, *out = (__bridge MT8NROImage *)output_handle;
    MT8NROCtx *ctx = cmd.ctx;
    if (!nr_valid(ctx, m, NRK_METALFX) || !nr_valid(ctx, cmd, NRK_COMMAND) || !cmd.begun || cmd.committed) return MT8NR_ERR_REGISTRY;
    if (!nr_valid(ctx, in, NRK_IMAGE) || !nr_valid(ctx, out, NRK_IMAGE) || !in.mtl || !out.mtl) return MT8NR_ERR_REGISTRY;
    @autoreleasepool {
        nr_close_encoders(cmd);
        m.scaler.colorTexture = in.mtl;
        m.scaler.outputTexture = out.mtl;
        m.scaler.inputContentWidth = in.desc.width;
        m.scaler.inputContentHeight = in.desc.height;
        [m.scaler encodeToCommandBuffer:cmd.buffer];
        [cmd trackObject:m]; [cmd trackObject:in]; [cmd trackObject:out];
        return MT8NR_OK;
    }
}
