// MT8 native platform layer (V14A168 B7): Metal 4 WSI / presentation via
// CAMetalLayer + MTL4CommandQueue and native temporal MetalFX
// (MTL4FXTemporalScaler). Objective-C/ARC; pure C ABI in MT8NativePlatform.h.
// No Vulkan / MoltenVK dependencies.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <QuartzCore/QuartzCore.h>
#import <CoreGraphics/CoreGraphics.h>

#include <math.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#import "MT8NativePlatform.h"

/* ------------------------------------------------------------------------- */
/* Internal kinds / classes                                                   */
/* ------------------------------------------------------------------------- */
enum {
    NP_KIND_NONE = 0,
    NP_KIND_CTX = 1,
    NP_KIND_SURFACE = 2,
    NP_KIND_SWAPCHAIN = 3,
    NP_KIND_TEMPORAL = 4,
    NP_KIND_INTERP = 5,
};

@class MT8NPOContext;

@interface MT8NPOBase : NSObject
@property (nonatomic, weak) MT8NPOContext *ctx;
@property (nonatomic) uint32_t kind;
@property (nonatomic) uint64_t generation;
@property (nonatomic) BOOL destroyed;
@end
@implementation MT8NPOBase
@end

@interface MT8NPOFeedback : NSObject
@property (nonatomic) uint64_t serial;
@property (nonatomic) double start;
@property (nonatomic) double end;
@property (nonatomic) BOOL ready;
@property (nonatomic) BOOL hasError;
@property (nonatomic, copy) NSString *message;
@end
@implementation MT8NPOFeedback
@end

@interface MT8NPOContext : MT8NPOBase {
@public
    MT8NPStats _stats;
    int8_t _probeState[MT8NP_FORMAT_MAX]; /* 0 unknown, 1 rejected, 2 accepted */
    int8_t _probeAvailable;
}
@property (nonatomic, strong) id<MTLDevice> device;
@property (nonatomic) BOOL ownsDevice;
@property (nonatomic, strong) id<MTL4CommandQueue> queue;
@property (nonatomic, strong) id<MTLResidencySet> residency;
@property (nonatomic, strong) id<MTL4Compiler> compiler;
@property (nonatomic, strong) NSMutableSet<MT8NPOBase *> *objects;
@property (nonatomic, copy) NSString *label;
@end
@implementation MT8NPOContext
@end

@interface MT8NPOSurface : MT8NPOBase
@property (nonatomic, strong) CAMetalLayer *layer;
@property (nonatomic) uint32_t flags;
@property (nonatomic, copy) NSString *label;
@end
@implementation MT8NPOSurface
@end

@interface MT8NPOSwapchain : MT8NPOBase
@property (nonatomic, strong) MT8NPOSurface *surface;
@property (nonatomic) uint32_t flags;
@property (nonatomic) uint32_t width;
@property (nonatomic) uint32_t height;
@property (nonatomic) uint32_t format;
@property (nonatomic) uint32_t imageCount;
@property (nonatomic) uint32_t presentMode;
@property (nonatomic) uint32_t displaySync;
@property (nonatomic) uint32_t colorspace;
@property (nonatomic) uint32_t resolvedSyncEnabled;
@property (nonatomic) BOOL offscreenTest;
@property (nonatomic) BOOL hdrEdr;
@property (nonatomic) BOOL srgb;
@property (nonatomic) BOOL allowSampling;
@property (nonatomic) BOOL presentWithTransaction;
@property (nonatomic) float edrHeadroomHint;
@property (nonatomic, copy) NSString *label;
@property (nonatomic, strong) NSArray<id<MTLTexture>> *poolTextures;
@property (nonatomic) BOOL poolTexturesResident;
@property (nonatomic, strong) NSMutableIndexSet *usedSlots;
@property (nonatomic) uint32_t nextSyntheticSlot;
@property (nonatomic, strong) id<CAMetalDrawable> inFlightDrawable;
@property (nonatomic, strong) id<MTLTexture> inFlightTexture;
@property (nonatomic) BOOL inFlight;
@property (nonatomic) BOOL inFlightSynthetic;
@property (nonatomic) uint32_t inFlightSlot;
@property (nonatomic) uint64_t acquireSerial;
@property (nonatomic) uint64_t presentCounter;
@property (nonatomic) uint64_t acquireCount;
@property (nonatomic) uint64_t presentCount;
@property (nonatomic) uint64_t acquireUnavailable;
@property (nonatomic) uint64_t resizeCount;
@property (nonatomic) uint64_t reconfigureCount;
@property (nonatomic) uint64_t discardCount;
@property (nonatomic) uint64_t lastSignalValue;
@property (nonatomic) double lastGpuStart;
@property (nonatomic) double lastGpuEnd;
@property (nonatomic, strong) MT8NPOFeedback *asyncFeedback;
@end
@implementation MT8NPOSwapchain
@end

@interface MT8NPOTemporal : MT8NPOBase
@property (nonatomic, strong) id<MTL4FXTemporalScaler> scaler;
@property (nonatomic) MT8NPTemporalInfo info;
@property (nonatomic, copy) NSString *label;
@property (nonatomic) uint32_t frameCount;
@property (nonatomic) uint32_t resetCount;
@property (nonatomic) uint32_t lastContentW;
@property (nonatomic) uint32_t lastContentH;
@property (nonatomic) float lastJitterX;
@property (nonatomic) float lastJitterY;
@property (nonatomic) uint32_t lastReset;
@property (nonatomic) uint32_t lastDepthReversed;
@property (nonatomic) BOOL frameSet;
@property (nonatomic) BOOL pendingReset;
@end
@implementation MT8NPOTemporal
@end

@interface MT8NPOInterp : MT8NPOBase
@property (nonatomic, strong) id<MTL4FXFrameInterpolator> interp;
@property (nonatomic) MT8NPInterpInfo info;
@property (nonatomic, copy) NSString *label;
@property (nonatomic) uint32_t frameCount;
@property (nonatomic) uint32_t resetCount;
@property (nonatomic) BOOL frameSet;
@property (nonatomic) BOOL pendingReset;
@end
@implementation MT8NPOInterp
@end

static void np_destroy_interp_internal(MT8NPOInterp *fi);

/* ------------------------------------------------------------------------- */
/* Global registry                                                            */
/* ------------------------------------------------------------------------- */
static NSMutableDictionary *gNPRegistry = nil;
static NSObject *gNPLock = nil;

static void np_registry_init(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        gNPRegistry = [NSMutableDictionary new];
        gNPLock = [NSObject new];
    });
}

static int np_fail(char *err, size_t cap, int code, const char *fmt, ...) {
    if (err && cap) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(err, cap, fmt ? fmt : "error", ap);
        va_end(ap);
    }
    return code;
}

static const char *np_ns(NSString *s, const char *fallback) {
    const char *c = s.UTF8String;
    return c ? c : fallback;
}

static MT8NPOBase *np_lookup(void *handle, uint32_t kind) {
    if (!handle || !gNPLock) return nil;
    NSValue *key = [NSValue valueWithPointer:handle];
    MT8NPOContext *rejCtx = nil;
    MT8NPOBase *found = nil;
    @synchronized (gNPLock) {
        MT8NPOBase *o = gNPRegistry[key];
        if (o && o.kind == kind && !o.destroyed && o.generation != 0) found = o;
        else if (o && o.kind == NP_KIND_CTX) rejCtx = (MT8NPOContext *)o;
        else if (o && o.ctx) rejCtx = o.ctx;
    }
    if (!found && rejCtx) @synchronized (rejCtx) { rejCtx->_stats.rejected_invalid_handles++; }
    return found;
}

static MT8NPOContext *np_ctx_from_handle(MT8NPContext handle, char *err, size_t cap, const char *who) {
    np_registry_init();
    MT8NPOBase *o = np_lookup(handle, NP_KIND_CTX);
    if (!o) {
        np_fail(err, cap, MT8NP_ERR_STATE, "%s: invalid MT8NPContext handle", who);
        return nil;
    }
    return (MT8NPOContext *)o;
}

static void np_registry_add(MT8NPOBase *o, uint32_t kind, uint64_t generation) {
    @synchronized (gNPLock) {
        o.kind = kind;
        o.generation = generation;
        o.destroyed = NO;
        gNPRegistry[[NSValue valueWithPointer:(__bridge void *)o]] = o;
    }
}

static void np_unregister(MT8NPOBase *o) {
    @synchronized (gNPLock) {
        if (o.destroyed) return;
        o.destroyed = YES;
        o.generation = 0;
        [gNPRegistry removeObjectForKey:[NSValue valueWithPointer:(__bridge void *)o]];
    }
}

static uint64_t np_next_gen(MT8NPOContext *ctx) {
    uint64_t g = 0;
    @synchronized (ctx) {
        if (ctx->_stats.next_generation == 0) ctx->_stats.next_generation = 1;
        g = ctx->_stats.next_generation++;
    }
    return g;
}

/* ------------------------------------------------------------------------- */
/* Format table                                                               */
/* ------------------------------------------------------------------------- */
typedef struct NPFormatEntry {
    MT8NPFormat fmt;
    MTLPixelFormat pf;
    const char *name;
    uint32_t presentable_static;
    uint32_t hdr_linear;
    uint32_t srgb;
    uint32_t rgb9e5;
    uint32_t renderable;
    uint32_t blendable;
    uint32_t filterable;
} NPFormatEntry;

static const NPFormatEntry kNPFormats[] = {
    { MT8NP_FMT_BGRA8_UNORM, MTLPixelFormatBGRA8Unorm, "BGRA8Unorm", 1, 0, 0, 0, 1, 1, 1 },
    { MT8NP_FMT_BGRA8_UNORM_SRGB, MTLPixelFormatBGRA8Unorm_sRGB, "BGRA8Unorm_sRGB", 1, 0, 1, 0, 1, 1, 1 },
    { MT8NP_FMT_RGBA8_UNORM, MTLPixelFormatRGBA8Unorm, "RGBA8Unorm", 0, 0, 0, 0, 1, 1, 1 },
    { MT8NP_FMT_RGBA8_UNORM_SRGB, MTLPixelFormatRGBA8Unorm_sRGB, "RGBA8Unorm_sRGB", 0, 0, 1, 0, 1, 1, 1 },
    { MT8NP_FMT_BGRA10_XR, MTLPixelFormatBGRA10_XR, "BGRA10_XR", 1, 1, 0, 0, 1, 1, 1 },
    { MT8NP_FMT_BGRA10_XR_SRGB, MTLPixelFormatBGRA10_XR_sRGB, "BGRA10_XR_sRGB", 1, 1, 1, 0, 1, 1, 1 },
    { MT8NP_FMT_RGBA16_FLOAT, MTLPixelFormatRGBA16Float, "RGBA16Float", 1, 1, 0, 0, 1, 1, 1 },
    { MT8NP_FMT_RGBA16_UNORM, MTLPixelFormatRGBA16Unorm, "RGBA16Unorm", 1, 0, 0, 0, 1, 1, 1 },
    { MT8NP_FMT_RGB10A2_UNORM, MTLPixelFormatRGB10A2Unorm, "RGB10A2Unorm", 0, 0, 0, 0, 1, 1, 1 },
    { MT8NP_FMT_BGR10A2_UNORM, MTLPixelFormatBGR10A2Unorm, "BGR10A2Unorm", 0, 0, 0, 0, 1, 1, 1 },
    { MT8NP_FMT_RGB9E5_FLOAT, MTLPixelFormatRGB9E5Float, "RGB9E5Float", 0, 0, 0, 1, 1, 1, 1 },
    { MT8NP_FMT_R16_FLOAT, MTLPixelFormatR16Float, "R16Float", 0, 0, 0, 0, 1, 1, 1 },
    { MT8NP_FMT_RG16_FLOAT, MTLPixelFormatRG16Float, "RG16Float", 0, 0, 0, 0, 1, 1, 1 },
    { MT8NP_FMT_RGBA32_FLOAT, MTLPixelFormatRGBA32Float, "RGBA32Float", 0, 0, 0, 0, 1, 1, 1 },
    { MT8NP_FMT_DEPTH32_FLOAT, MTLPixelFormatDepth32Float, "Depth32Float", 0, 0, 0, 0, 1, 0, 0 },
    { MT8NP_FMT_DEPTH32_FLOAT_STENCIL8, MTLPixelFormatDepth32Float_Stencil8, "Depth32Float_Stencil8", 0, 0, 0, 0, 1, 0, 0 },
};

static const NPFormatEntry *np_fmt_entry(MT8NPFormat fmt) {
    for (size_t i = 0; i < sizeof(kNPFormats) / sizeof(kNPFormats[0]); i++) {
        if (kNPFormats[i].fmt == fmt) return &kNPFormats[i];
    }
    return NULL;
}

static MTLPixelFormat np_pixfmt(uint32_t fmt) {
    const NPFormatEntry *e = np_fmt_entry((MT8NPFormat)fmt);
    return e ? e->pf : MTLPixelFormatInvalid;
}

static MT8NPFormat np_format_from_pixfmt(MTLPixelFormat pf) {
    for (size_t i = 0; i < sizeof(kNPFormats) / sizeof(kNPFormats[0]); i++) {
        if (kNPFormats[i].pf == pf) return kNPFormats[i].fmt;
    }
    return MT8NP_FMT_UNDEFINED;
}

const char *mt8np_format_name(MT8NPFormat format) {
    const NPFormatEntry *e = np_fmt_entry(format);
    return e ? e->name : "Undefined";
}

int mt8np_format_is_presentable(MT8NPFormat format) {
    const NPFormatEntry *e = np_fmt_entry(format);
    return (e && e->presentable_static && !e->rgb9e5) ? 1 : 0;
}

int mt8np_format_is_hdr_linear(MT8NPFormat format) {
    const NPFormatEntry *e = np_fmt_entry(format);
    return e ? (int)e->hdr_linear : 0;
}

int mt8np_format_is_rgb9e5(MT8NPFormat format) {
    const NPFormatEntry *e = np_fmt_entry(format);
    return e ? (int)e->rgb9e5 : 0;
}

uint32_t mt8np_format_native(MT8NPFormat format) {
    const NPFormatEntry *e = np_fmt_entry(format);
    return e ? (uint32_t)e->pf : 0u;
}

MT8NPFormat mt8np_format_from_native(uint32_t mtl_pixel_format) {
    return np_format_from_pixfmt((MTLPixelFormat)mtl_pixel_format);
}

int mt8np_format_caps(MT8NPFormat format, MT8NPFormatCaps *out) {
    if (!out) return MT8NP_ERR_INVALID;
    const NPFormatEntry *e = np_fmt_entry(format);
    if (!e) return MT8NP_ERR_NOT_FOUND;
    memset(out, 0, sizeof(*out));
    out->format = (uint32_t)format;
    out->presentable = e->presentable_static;
    out->hdr_linear = e->hdr_linear;
    out->srgb = e->srgb;
    out->rgb9e5_class = e->rgb9e5;
    out->color_renderable = e->renderable;
    out->blendable = e->blendable;
    out->filterable = e->filterable;
    out->native_format = (uint32_t)e->pf;
    snprintf(out->name, sizeof(out->name), "%s", e->name);
    return MT8NP_OK;
}

/* Live CAMetalLayer pixelFormat acceptance probe (cached per context). */
static int np_layer_probe_available(MT8NPOContext *ctx) {
    if (ctx->_probeAvailable != 0) return ctx->_probeAvailable > 0;
    BOOL ok = NO;
    @try {
        CAMetalLayer *probe = [CAMetalLayer layer];
        if (probe) {
            probe.device = ctx.device;
            probe.pixelFormat = MTLPixelFormatBGRA8Unorm;
            ok = (probe.pixelFormat == MTLPixelFormatBGRA8Unorm);
        }
    } @catch (NSException *ex) {
        (void)ex;
        ok = NO;
    }
    ctx->_probeAvailable = ok ? 1 : -1;
    for (uint32_t i = 0; i < MT8NP_FORMAT_MAX; i++) ctx->_probeState[i] = 0;
    return ok ? 1 : 0;
}

static int np_ctx_format_presentable(MT8NPOContext *ctx, MT8NPFormat fmt) {
    const NPFormatEntry *e = np_fmt_entry(fmt);
    if (!e || e->rgb9e5) return 0;
    if (!np_layer_probe_available(ctx)) return e->presentable_static ? 1 : 0;
    if (fmt < 1 || (uint32_t)fmt >= MT8NP_FORMAT_MAX) return 0;
    int8_t st = ctx->_probeState[fmt];
    if (st == 0) {
        BOOL ok = NO;
        @try {
            CAMetalLayer *probe = [CAMetalLayer layer];
            if (probe) {
                probe.device = ctx.device;
                probe.pixelFormat = e->pf;
                ok = (probe.pixelFormat == e->pf);
            }
        } @catch (NSException *ex) {
            (void)ex;
            ok = NO;
        }
        st = ok ? 2 : 1;
        ctx->_probeState[fmt] = st;
    }
    return st == 2 ? 1 : 0;
}

/* ------------------------------------------------------------------------- */
/* Context                                                                    */
/* ------------------------------------------------------------------------- */
int mt8np_context_create(MT8NPContext *out, const MT8NPContextDesc *desc, char *err, size_t err_cap) {
    np_registry_init();
    if (!out) return np_fail(err, err_cap, MT8NP_ERR_INVALID, "mt8np_context_create: out is NULL");
    *out = NULL;
    if (desc && desc->struct_size && desc->struct_size != sizeof(MT8NPContextDesc))
        return np_fail(err, err_cap, MT8NP_ERR_INVALID, "context descriptor struct_size mismatch (%u != %zu)",
                       desc->struct_size, sizeof(MT8NPContextDesc));
    @autoreleasepool {
        id<MTLDevice> dev = nil;
        BOOL owns = NO;
        if (desc && desc->device) {
            dev = (__bridge id<MTLDevice>)desc->device;
        } else {
            dev = MTLCreateSystemDefaultDevice();
            owns = YES;
        }
        if (!dev) return np_fail(err, err_cap, MT8NP_ERR_UNSUPPORTED, "no Metal device available");
        id<MTL4CommandQueue> q = (desc && desc->queue) ? (__bridge id<MTL4CommandQueue>)desc->queue : nil;
        id<MTLResidencySet> rs = (desc && desc->residency_set) ? (__bridge id<MTLResidencySet>)desc->residency_set : nil;
        MT8NPOContext *ctx = [MT8NPOContext new];
        ctx.device = dev;
        ctx.ownsDevice = owns;
        ctx.queue = q;
        ctx.residency = rs;
        ctx.compiler = nil;
        ctx.objects = [NSMutableSet new];
        ctx.label = (desc && desc->label && *desc->label) ? @(desc->label) : @"mt8-platform";
        ctx->_stats.next_generation = 1;
        ctx->_probeAvailable = 0;
        np_registry_add(ctx, NP_KIND_CTX, 1);
        *out = (__bridge_retained void *)ctx;
        return MT8NP_OK;
    }
}

int mt8np_context_create_standalone(MT8NPContext *out, char *err, size_t err_cap) {
    return mt8np_context_create(out, NULL, err, err_cap);
}

static void np_destroy_temporal_internal(MT8NPOTemporal *t, BOOL countStats) {
    if (!t) return;
    np_unregister(t);
    MT8NPOContext *ctx = t.ctx;
    if (ctx) {
        @synchronized (ctx) {
            [ctx.objects removeObject:t];
            if (countStats) {
                ctx->_stats.temporal_destroyed++;
                if (ctx->_stats.live_temporal_scalers) ctx->_stats.live_temporal_scalers--;
            }
        }
    }
    t.scaler = nil;
}

static void np_destroy_swapchain_internal(MT8NPOSwapchain *sc, BOOL countStats) {
    if (!sc) return;
    np_unregister(sc);
    MT8NPOContext *ctx = sc.ctx;
    if (ctx) {
        @synchronized (ctx) {
            [ctx.objects removeObject:sc];
            if (countStats) {
                ctx->_stats.swapchains_destroyed++;
                if (ctx->_stats.live_swapchains) ctx->_stats.live_swapchains--;
            }
        }
    }
    sc.inFlightDrawable = nil;
    sc.inFlightTexture = nil;
    if (sc.poolTexturesResident && sc.poolTextures && ctx && ctx.residency) {
        for (id<MTLTexture> t in sc.poolTextures) [ctx.residency removeAllocation:(id<MTLAllocation>)t];
        [ctx.residency commit];
    }
    sc.poolTexturesResident = NO;
    sc.poolTextures = nil;
    sc.asyncFeedback = nil;
}

static void np_destroy_surface_internal(MT8NPOSurface *s, BOOL countStats) {
    if (!s) return;
    np_unregister(s);
    MT8NPOContext *ctx = s.ctx;
    if (ctx) {
        @synchronized (ctx) {
            [ctx.objects removeObject:s];
            if (countStats) {
                ctx->_stats.surfaces_destroyed++;
                if (ctx->_stats.live_surfaces) ctx->_stats.live_surfaces--;
            }
        }
    }
    s.layer = nil;
}

void mt8np_context_destroy(MT8NPContext handle) {
    np_registry_init();
    if (!handle) return;
    MT8NPOContext *ctx = (MT8NPOContext *)np_lookup(handle, NP_KIND_CTX);
    if (!ctx) return;
    @autoreleasepool {
        np_unregister(ctx);
        NSArray<MT8NPOBase *> *objs = nil;
        @synchronized (ctx) { objs = [ctx.objects allObjects]; }
        for (MT8NPOBase *o in objs) {
            if (o.kind == NP_KIND_TEMPORAL) np_destroy_temporal_internal((MT8NPOTemporal *)o, NO);
            else if (o.kind == NP_KIND_INTERP) np_destroy_interp_internal((MT8NPOInterp *)o);
            else if (o.kind == NP_KIND_SWAPCHAIN) np_destroy_swapchain_internal((MT8NPOSwapchain *)o, NO);
            else if (o.kind == NP_KIND_SURFACE) np_destroy_surface_internal((MT8NPOSurface *)o, NO);
        }
        @synchronized (ctx) {
            [ctx.objects removeAllObjects];
            ctx.queue = nil;
            ctx.residency = nil;
            ctx.compiler = nil;
            ctx.device = nil;
        }
        void *raw = handle;
        MT8NPOContext *tmp = (__bridge_transfer MT8NPOContext *)raw;
        (void)tmp;
    }
}

void *mt8np_context_mtl_device(MT8NPContext handle) {
    MT8NPOContext *ctx = np_ctx_from_handle(handle, NULL, 0, "mt8np_context_mtl_device");
    return ctx ? (__bridge void *)ctx.device : NULL;
}

void *mt8np_context_mtl4_queue(MT8NPContext handle) {
    MT8NPOContext *ctx = np_ctx_from_handle(handle, NULL, 0, "mt8np_context_mtl4_queue");
    return (ctx && ctx.queue) ? (__bridge void *)ctx.queue : NULL;
}

int mt8np_context_info(MT8NPContext handle, MT8NPContextInfo *out) {
    if (!out) return MT8NP_ERR_INVALID;
    MT8NPOContext *ctx = np_ctx_from_handle(handle, NULL, 0, "mt8np_context_info");
    if (!ctx) return MT8NP_ERR_STATE;
    memset(out, 0, sizeof(*out));
    id<MTLDevice> dev = ctx.device;
    out->struct_size = (uint32_t)sizeof(*out);
    out->owns_device = ctx.ownsDevice ? 1u : 0u;
    out->queue_attached = ctx.queue ? 1u : 0u;
    out->shared_residency = ctx.residency ? 1u : 0u;
    out->metal4 = [dev supportsFamily:MTLGPUFamilyMetal4] ? 1u : 0u;
    out->supports_metalfx_spatial4 = [MTLFXSpatialScalerDescriptor supportsMetal4FX:dev] ? 1u : 0u;
    out->supports_metalfx_temporal = [MTLFXTemporalScalerDescriptor supportsDevice:dev] ? 1u : 0u;
    out->supports_metalfx_temporal4 = [MTLFXTemporalScalerDescriptor supportsMetal4FX:dev] ? 1u : 0u;
    int hdr = 0;
    if (np_ctx_format_presentable(ctx, MT8NP_FMT_RGBA16_FLOAT) || np_ctx_format_presentable(ctx, MT8NP_FMT_BGRA10_XR)) hdr = 1;
    out->supports_edr = hdr ? 1u : 0u;
    out->hdr_drawable_supported = hdr ? 1u : 0u;
    @synchronized (ctx) {
        out->live_surfaces = (uint32_t)ctx->_stats.live_surfaces;
        out->live_swapchains = (uint32_t)ctx->_stats.live_swapchains;
        out->live_temporal_scalers = (uint32_t)ctx->_stats.live_temporal_scalers;
    }
    out->device_registry_id = dev.registryID;
    out->recommended_max_working_set_size = dev.recommendedMaxWorkingSetSize;
    snprintf(out->device_name, sizeof(out->device_name), "%s", np_ns(dev.name, "Metal device"));
    snprintf(out->label, sizeof(out->label), "%s", np_ns(ctx.label, ""));
    return MT8NP_OK;
}

int mt8np_context_stats(MT8NPContext handle, MT8NPStats *out) {
    if (!out) return MT8NP_ERR_INVALID;
    MT8NPOContext *ctx = np_ctx_from_handle(handle, NULL, 0, "mt8np_context_stats");
    if (!ctx) return MT8NP_ERR_STATE;
    @synchronized (ctx) { *out = ctx->_stats; }
    return MT8NP_OK;
}

int mt8np_query_formats(MT8NPContext handle, MT8NPFormatCaps *out, uint32_t cap, uint32_t *out_count) {
    MT8NPOContext *ctx = np_ctx_from_handle(handle, NULL, 0, "mt8np_query_formats");
    if (!ctx) return MT8NP_ERR_STATE;
    uint32_t n = 0;
    for (int f = 1; f < (int)MT8NP_FMT_COUNT; f++) {
        const NPFormatEntry *e = np_fmt_entry((MT8NPFormat)f);
        if (!e) continue;
        if (out && n < cap) {
            MT8NPFormatCaps *c = &out[n];
            memset(c, 0, sizeof(*c));
            c->format = (uint32_t)f;
            c->presentable = (uint32_t)np_ctx_format_presentable(ctx, (MT8NPFormat)f);
            c->hdr_linear = e->hdr_linear;
            c->srgb = e->srgb;
            c->rgb9e5_class = e->rgb9e5;
            c->color_renderable = e->renderable;
            c->blendable = e->blendable;
            c->filterable = e->filterable;
            c->native_format = (uint32_t)e->pf;
            snprintf(c->name, sizeof(c->name), "%s", e->name);
        }
        n++;
    }
    if (out_count) *out_count = n;
    return MT8NP_OK;
}

int mt8np_metalfx_temporal_available(MT8NPContext handle, uint32_t *out_temporal, uint32_t *out_temporal4) {
    MT8NPOContext *ctx = np_ctx_from_handle(handle, NULL, 0, "mt8np_metalfx_temporal_available");
    if (!ctx) return MT8NP_ERR_STATE;
    if (out_temporal) *out_temporal = [MTLFXTemporalScalerDescriptor supportsDevice:ctx.device] ? 1u : 0u;
    if (out_temporal4) *out_temporal4 = [MTLFXTemporalScalerDescriptor supportsMetal4FX:ctx.device] ? 1u : 0u;
    return MT8NP_OK;
}

int mt8np_query_caps(MT8NPContext handle, MT8NPCaps *out, char *err, size_t err_cap) {
    if (!out) return np_fail(err, err_cap, MT8NP_ERR_INVALID, "mt8np_query_caps: out is NULL");
    MT8NPOContext *ctx = np_ctx_from_handle(handle, err, err_cap, "mt8np_query_caps");
    if (!ctx) return MT8NP_ERR_STATE;
    memset(out, 0, sizeof(*out));
    id<MTLDevice> dev = ctx.device;
    out->struct_size = (uint32_t)sizeof(*out);
    snprintf(out->device_name, sizeof(out->device_name), "%s", np_ns(dev.name, "Metal device"));
    out->device_registry_id = dev.registryID;
    out->recommended_max_working_set_size = dev.recommendedMaxWorkingSetSize;
    out->metal4 = [dev supportsFamily:MTLGPUFamilyMetal4] ? 1u : 0u;
    out->min_drawable_count = 2;
    out->max_drawable_count = 3;
    out->present_mode_count = 4;
    const uint32_t modes[4] = { MT8NP_PRESENT_MODE_FIFO, MT8NP_PRESENT_MODE_IMMEDIATE, MT8NP_PRESENT_MODE_MAILBOX, MT8NP_PRESENT_MODE_FIFO_RELAXED };
    const uint32_t approx[4] = { 0, 0, 1, 1 };
    for (int i = 0; i < 4; i++) { out->present_modes[i] = modes[i]; out->present_mode_approximated[i] = approx[i]; }
    uint32_t n = 0;
    mt8np_query_formats(handle, out->formats, MT8NP_FORMAT_MAX, &n);
    out->format_count = n;
    int hasEDR = 0, hasSrgb8 = 0, hasRGB9E5 = 0;
    char accepted[160];
    accepted[0] = 0;
    for (uint32_t i = 0; i < n && i < MT8NP_FORMAT_MAX; i++) {
        MT8NPFormatCaps *c = &out->formats[i];
        if (c->presentable) {
            if (c->hdr_linear) hasEDR = 1;
            if (c->srgb && c->format == MT8NP_FMT_BGRA8_UNORM_SRGB) hasSrgb8 = 1;
            size_t cur = strlen(accepted);
            snprintf(accepted + cur, sizeof(accepted) - cur, "%s%s", cur ? "," : "", c->name);
        }
        if (c->rgb9e5_class) hasRGB9E5 = 1;
    }
    out->supports_edr = hasEDR ? 1u : 0u;
    out->hdr_drawable_supported = hasEDR ? 1u : 0u;
    out->supports_metalfx_spatial4 = [MTLFXSpatialScalerDescriptor supportsMetal4FX:dev] ? 1u : 0u;
    out->supports_metalfx_temporal = [MTLFXTemporalScalerDescriptor supportsDevice:dev] ? 1u : 0u;
    out->supports_metalfx_temporal4 = [MTLFXTemporalScalerDescriptor supportsMetal4FX:dev] ? 1u : 0u;
    out->temporal_input_content_min_scale = [MTLFXTemporalScalerDescriptor supportedInputContentMinScaleForDevice:dev];
    out->temporal_input_content_max_scale = [MTLFXTemporalScalerDescriptor supportedInputContentMaxScaleForDevice:dev];
    out->temporal_auto_exposure_supported = 1;
    out->temporal_reactive_mask_supported = 1;
    BOOL hasOutResMotion = [MTLFXTemporalScalerDescriptor instancesRespondToSelector:@selector(setOutputResolutionMotionVectorsEnabled:)];
    BOOL hasJittered = [MTLFXTemporalScalerDescriptor instancesRespondToSelector:@selector(setJitteredMotionVectorsEnabled:)];
    out->temporal_output_res_motion_supported = hasOutResMotion ? 1u : 0u;
    out->temporal_jittered_motion_supported = hasJittered ? 1u : 0u;
    out->rgb9e5_offscreen_renderable = hasRGB9E5 ? 1u : 0u;
    if (np_layer_probe_available(ctx)) {
        snprintf(out->probe_summary, sizeof(out->probe_summary), "probe:ok accepted=%s", accepted[0] ? accepted : "none");
    } else {
        snprintf(out->probe_summary, sizeof(out->probe_summary), "probe:unavailable static_hdr=%d srgb8=%d rgb9e5_offscreen=%d",
                 hasEDR, hasSrgb8, hasRGB9E5);
    }
    return MT8NP_OK;
}

/* ------------------------------------------------------------------------- */
/* Surface                                                                    */
/* ------------------------------------------------------------------------- */
static BOOL np_layer_is_attached(CAMetalLayer *layer) {
    if (!layer) return NO;
    /* A CAMetalLayer is reachable by the window server when it is a
     * layer-backed view's backing layer (delegate == NSView) or when it has
     * been inserted into a layer hierarchy (superlayer != nil). Standalone
     * offscreen layers have neither and are never queried for drawables. */
    return (layer.delegate != nil) || (layer.superlayer != nil);
}

int mt8np_surface_create(MT8NPContext handle, const MT8NPSurfaceDesc *desc, MT8NPSurface *out,
                         char *err, size_t err_cap) {
    np_registry_init();
    if (out) *out = NULL;
    if (!out) return np_fail(err, err_cap, MT8NP_ERR_INVALID, "mt8np_surface_create: out is NULL");
    if (!desc) return np_fail(err, err_cap, MT8NP_ERR_INVALID, "surface descriptor is NULL");
    if (desc->struct_size && desc->struct_size != sizeof(MT8NPSurfaceDesc))
        return np_fail(err, err_cap, MT8NP_ERR_INVALID, "surface descriptor struct_size mismatch (%u != %zu)",
                       desc->struct_size, sizeof(MT8NPSurfaceDesc));
    if (!desc->metal_layer) return np_fail(err, err_cap, MT8NP_ERR_INVALID, "surface descriptor metal_layer is NULL");
    MT8NPOContext *ctx = np_ctx_from_handle(handle, err, err_cap, "mt8np_surface_create");
    if (!ctx) return MT8NP_ERR_STATE;
    @autoreleasepool {
        id obj = (__bridge id)desc->metal_layer;
        if (![obj isKindOfClass:[CAMetalLayer class]])
            return np_fail(err, err_cap, MT8NP_ERR_INVALID, "metal_layer is not a CAMetalLayer");
        CAMetalLayer *layer = (CAMetalLayer *)obj;
        @try {
            layer.device = ctx.device;
            layer.framebufferOnly = (desc->flags & MT8NP_SURFACE_FLAG_ALLOW_SAMPLING) ? NO : YES;
            layer.opaque = (desc->flags & MT8NP_SURFACE_FLAG_TRANSPARENT) ? NO : YES;
            layer.allowsNextDrawableTimeout = YES;
        } @catch (NSException *ex) {
            return np_fail(err, err_cap, MT8NP_ERR_METAL, "CAMetalLayer configuration raised: %s", np_ns(ex.reason, "exception"));
        }
        MT8NPOSurface *s = [MT8NPOSurface new];
        s.layer = layer;
        s.flags = desc->flags;
        s.label = (desc->label && *desc->label) ? @(desc->label) : @"surface";
        uint64_t gen = np_next_gen(ctx);
        @synchronized (ctx) {
            s.ctx = ctx;
            [ctx.objects addObject:s];
            ctx->_stats.surfaces_created++;
            ctx->_stats.live_surfaces++;
        }
        np_registry_add(s, NP_KIND_SURFACE, gen);
        *out = (__bridge_retained void *)s;
        return MT8NP_OK;
    }
}

int mt8np_surface_create_from_layer(MT8NPContext ctx, void *cametal_layer, const char *label,
                                    MT8NPSurface *out, char *err, size_t err_cap) {
    MT8NPSurfaceDesc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = (uint32_t)sizeof(d);
    d.metal_layer = cametal_layer;
    d.label = label;
    return mt8np_surface_create(ctx, &d, out, err, err_cap);
}

void mt8np_surface_destroy(MT8NPSurface handle) {
    np_registry_init();
    if (!handle) return;
    MT8NPOSurface *s = (MT8NPOSurface *)np_lookup(handle, NP_KIND_SURFACE);
    if (!s) return;
    np_destroy_surface_internal(s, YES);
    void *raw = handle;
    MT8NPOSurface *tmp = (__bridge_transfer MT8NPOSurface *)raw;
    (void)tmp;
}

int mt8np_surface_query(MT8NPSurface handle, MT8NPSurfaceInfo *out) {
    if (!out) return MT8NP_ERR_INVALID;
    np_registry_init();
    MT8NPOSurface *s = (MT8NPOSurface *)np_lookup(handle, NP_KIND_SURFACE);
    if (!s) return MT8NP_ERR_STATE;
    CAMetalLayer *layer = s.layer;
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->flags = s.flags;
    if (layer) {
        out->attached = np_layer_is_attached(layer) ? 1u : 0u;
        out->framebuffer_only = layer.framebufferOnly ? 1u : 0u;
        out->opaque = layer.opaque ? 1u : 0u;
        out->wants_edr = layer.wantsExtendedDynamicRangeContent ? 1u : 0u;
        out->has_edr_metadata = layer.EDRMetadata != nil ? 1u : 0u;
        out->display_sync_enabled = layer.displaySyncEnabled ? 1u : 0u;
        out->allows_next_drawable_timeout = layer.allowsNextDrawableTimeout ? 1u : 0u;
        out->maximum_drawable_count = (uint32_t)layer.maximumDrawableCount;
        out->layer_pixel_format = (uint32_t)np_format_from_pixfmt(layer.pixelFormat);
        out->drawable_width = (uint32_t)layer.drawableSize.width;
        out->drawable_height = (uint32_t)layer.drawableSize.height;
        out->contents_scale = (double)layer.contentsScale;
    }
    snprintf(out->label, sizeof(out->label), "%s", np_ns(s.label, ""));
    return MT8NP_OK;
}

/* ------------------------------------------------------------------------- */
/* Swapchain                                                                  */
/* ------------------------------------------------------------------------- */
static int np_swapchain_configure(MT8NPOSwapchain *sc, const MT8NPSwapchainDesc *desc,
                                  char *err, size_t err_cap) {
    if (!desc) return np_fail(err, err_cap, MT8NP_ERR_INVALID, "swapchain descriptor is NULL");
    if (desc->struct_size && desc->struct_size != sizeof(MT8NPSwapchainDesc))
        return np_fail(err, err_cap, MT8NP_ERR_INVALID, "swapchain descriptor struct_size mismatch (%u != %zu)",
                       desc->struct_size, sizeof(MT8NPSwapchainDesc));
    const uint32_t knownFlags = MT8NP_SWAPCHAIN_FLAG_HDR_EDR | MT8NP_SWAPCHAIN_FLAG_ALLOW_SAMPLING |
                                MT8NP_SWAPCHAIN_FLAG_OFFSCREEN_TEST | MT8NP_SWAPCHAIN_FLAG_PRESENT_WITH_TRANSACTION;
    if (desc->flags & ~knownFlags)
        return np_fail(err, err_cap, MT8NP_ERR_INVALID, "swapchain descriptor has unknown flags 0x%x", desc->flags & ~knownFlags);
    if (desc->width == 0 || desc->height == 0 || desc->width > 16384 || desc->height > 16384)
        return np_fail(err, err_cap, MT8NP_ERR_INVALID, "swapchain size %ux%u out of range (1..16384)", desc->width, desc->height);
    if ((uint64_t)desc->width * (uint64_t)desc->height > 8192ull * 8192ull)
        return np_fail(err, err_cap, MT8NP_ERR_INVALID, "swapchain size %ux%u exceeds pixel limit", desc->width, desc->height);
    MT8NPOContext *ctx = sc.ctx;
    MT8NPOSurface *surf = sc.surface;
    if (!surf || surf.destroyed || !surf.layer)
        return np_fail(err, err_cap, MT8NP_ERR_STATE, "swapchain surface has been destroyed");
    const NPFormatEntry *fe = np_fmt_entry((MT8NPFormat)desc->format);
    if (!fe || desc->format == MT8NP_FMT_UNDEFINED)
        return np_fail(err, err_cap, MT8NP_ERR_INVALID, "swapchain format %u is unknown", desc->format);
    if (fe->rgb9e5)
        return np_fail(err, err_cap, MT8NP_ERR_UNSUPPORTED,
                       "MT8NP_FMT_RGB9E5_FLOAT is an offscreen-only RGB9E5 render format and cannot be a CAMetalLayer drawable (RGB9E5-safe presentation excludes it)");
    if (!fe->presentable_static)
        return np_fail(err, err_cap, MT8NP_ERR_UNSUPPORTED, "format %s is not a presentable CAMetalLayer format", fe->name);
    uint32_t imageCount = desc->image_count ? desc->image_count : 3u;
    if (imageCount < 2 || imageCount > 3)
        return np_fail(err, err_cap, MT8NP_ERR_INVALID, "image_count %u invalid: CAMetalLayer maximumDrawableCount supports 2..3", imageCount);
    if (desc->present_mode >= MT8NP_PRESENT_MODE_COUNT)
        return np_fail(err, err_cap, MT8NP_ERR_INVALID, "present_mode %u unknown (0..3)", desc->present_mode);
    if (desc->display_sync > MT8NP_DISPLAY_SYNC_OFF)
        return np_fail(err, err_cap, MT8NP_ERR_INVALID, "display_sync %u unknown (0 auto, 1 on, 2 off)", desc->display_sync);
    if (desc->colorspace > MT8NP_COLORSPACE_EXTENDED_LINEAR_SRGB)
        return np_fail(err, err_cap, MT8NP_ERR_INVALID, "colorspace %u unknown (0..3)", desc->colorspace);
    if (sc.inFlight)
        return np_fail(err, err_cap, MT8NP_ERR_STATE,
                       "swapchain has an acquired image in flight; present or discard it before resize/reconfigure");

    BOOL offscreenTest = (desc->flags & MT8NP_SWAPCHAIN_FLAG_OFFSCREEN_TEST) != 0;
    BOOL hdrEdr = (desc->flags & MT8NP_SWAPCHAIN_FLAG_HDR_EDR) != 0;
    BOOL allowSampling = (desc->flags & MT8NP_SWAPCHAIN_FLAG_ALLOW_SAMPLING) != 0;
    BOOL presentWithTransaction = (desc->flags & MT8NP_SWAPCHAIN_FLAG_PRESENT_WITH_TRANSACTION) != 0;
    BOOL syncOn = YES;
    if (desc->display_sync == MT8NP_DISPLAY_SYNC_ON) syncOn = YES;
    else if (desc->display_sync == MT8NP_DISPLAY_SYNC_OFF) syncOn = NO;
    else syncOn = (desc->present_mode == MT8NP_PRESENT_MODE_FIFO || desc->present_mode == MT8NP_PRESENT_MODE_FIFO_RELAXED);

    CAMetalLayer *layer = surf.layer;
    if (!np_ctx_format_presentable(ctx, (MT8NPFormat)desc->format)) {
        /* Static table said presentable but the live layer probe rejected it. */
        return np_fail(err, err_cap, MT8NP_ERR_UNSUPPORTED, "live CAMetalLayer probe rejected pixel format %s", fe->name);
    }
    @try {
        layer.device = ctx.device;
        layer.pixelFormat = fe->pf;
        if (layer.pixelFormat != fe->pf)
            return np_fail(err, err_cap, MT8NP_ERR_UNSUPPORTED, "CAMetalLayer rejected pixel format %s (%u -> %u)",
                           fe->name, (unsigned)fe->pf, (unsigned)layer.pixelFormat);
        layer.drawableSize = CGSizeMake(desc->width, desc->height);
        layer.maximumDrawableCount = imageCount;
        layer.displaySyncEnabled = syncOn;
        layer.allowsNextDrawableTimeout = YES;
        layer.framebufferOnly = allowSampling ? NO : YES;
        layer.presentsWithTransaction = presentWithTransaction ? YES : NO;
        layer.wantsExtendedDynamicRangeContent = hdrEdr ? YES : NO;
        layer.EDRMetadata = nil; /* EDR metadata selection deferred to host */
        CGColorSpaceRef cs = NULL;
        if (desc->colorspace == MT8NP_COLORSPACE_SRGB) cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        else if (desc->colorspace == MT8NP_COLORSPACE_DISPLAY_P3) cs = CGColorSpaceCreateWithName(kCGColorSpaceDisplayP3);
        else if (desc->colorspace == MT8NP_COLORSPACE_EXTENDED_LINEAR_SRGB) cs = CGColorSpaceCreateWithName(kCGColorSpaceExtendedLinearSRGB);
        if (desc->colorspace != MT8NP_COLORSPACE_DEFAULT && cs == NULL)
            return np_fail(err, err_cap, MT8NP_ERR_UNSUPPORTED, "colorspace %u unavailable on this system", desc->colorspace);
        layer.colorspace = cs;
        if (cs) CGColorSpaceRelease(cs);
    } @catch (NSException *ex) {
        return np_fail(err, err_cap, MT8NP_ERR_METAL, "CAMetalLayer configuration raised: %s", np_ns(ex.reason, "exception"));
    }

    NSArray<id<MTLTexture>> *pool = nil;
    if (offscreenTest) {
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fe->pf
                                                                                      width:desc->width height:desc->height mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModePrivate;
        NSMutableArray<id<MTLTexture>> *arr = [NSMutableArray new];
        for (uint32_t i = 0; i < imageCount; i++) {
            id<MTLTexture> t = nil;
            @try { t = [ctx.device newTextureWithDescriptor:td]; } @catch (NSException *ex) { (void)ex; t = nil; }
            if (!t)
                return np_fail(err, err_cap, MT8NP_ERR_METAL, "failed to allocate synthetic offscreen drawable %u (%ux%u %s)",
                               i, desc->width, desc->height, fe->name);
            t.label = [NSString stringWithFormat:@"MT8 synthetic drawable %u", i];
            [arr addObject:t];
        }
        pool = arr;
    }
    /* Retire synthetic textures from a previous configuration (reconfigure/resize). */
    if (sc.poolTexturesResident && sc.poolTextures && ctx.residency) {
        for (id<MTLTexture> t in sc.poolTextures) [ctx.residency removeAllocation:(id<MTLAllocation>)t];
        [ctx.residency commit];
    }
    sc.poolTexturesResident = NO;
    if (pool && ctx.residency) {
        for (id<MTLTexture> t in pool) [ctx.residency addAllocation:(id<MTLAllocation>)t];
        [ctx.residency commit];
        sc.poolTexturesResident = YES;
    }

    sc.flags = desc->flags;
    sc.width = desc->width;
    sc.height = desc->height;
    sc.format = desc->format;
    sc.imageCount = imageCount;
    sc.presentMode = desc->present_mode;
    sc.displaySync = desc->display_sync;
    sc.resolvedSyncEnabled = syncOn ? 1u : 0u;
    sc.colorspace = desc->colorspace;
    sc.offscreenTest = offscreenTest;
    sc.hdrEdr = hdrEdr;
    sc.srgb = fe->srgb ? YES : NO;
    sc.allowSampling = allowSampling;
    sc.presentWithTransaction = presentWithTransaction;
    sc.edrHeadroomHint = desc->edr_headroom_hint > 0.0f ? desc->edr_headroom_hint : 1.0f;
    sc.poolTextures = pool;
    sc.usedSlots = [NSMutableIndexSet new];
    sc.nextSyntheticSlot = 0;
    sc.inFlight = NO;
    sc.inFlightSynthetic = NO;
    sc.inFlightDrawable = nil;
    sc.inFlightTexture = nil;
    return MT8NP_OK;
}

int mt8np_swapchain_create(MT8NPSurface surface_handle, const MT8NPSwapchainDesc *desc,
                           MT8NPSwapchain *out, char *err, size_t err_cap) {
    np_registry_init();
    if (out) *out = NULL;
    if (!out) return np_fail(err, err_cap, MT8NP_ERR_INVALID, "mt8np_swapchain_create: out is NULL");
    if (!surface_handle) return np_fail(err, err_cap, MT8NP_ERR_INVALID, "swapchain surface is NULL");
    MT8NPOSurface *surf = (MT8NPOSurface *)np_lookup(surface_handle, NP_KIND_SURFACE);
    if (!surf || surf.destroyed) {
        if (surf) { MT8NPOContext *c = surf.ctx; @synchronized (c) { c->_stats.rejected_invalid_handles++; } }
        return np_fail(err, err_cap, MT8NP_ERR_STATE, "invalid or destroyed MT8NPSurface handle");
    }
    MT8NPOContext *ctx = surf.ctx;
    @autoreleasepool {
        MT8NPOSwapchain *sc = [MT8NPOSwapchain new];
        sc.surface = surf;
        sc.ctx = ctx;
        sc.label = (desc && desc->label && *desc->label) ? @(desc->label) : @"swapchain";
        sc.asyncFeedback = nil;
        int rc = np_swapchain_configure(sc, desc, err, err_cap);
        if (rc != MT8NP_OK) return rc;
        uint64_t gen = np_next_gen(ctx);
        @synchronized (ctx) {
            [ctx.objects addObject:sc];
            ctx->_stats.swapchains_created++;
            ctx->_stats.live_swapchains++;
        }
        np_registry_add(sc, NP_KIND_SWAPCHAIN, gen);
        *out = (__bridge_retained void *)sc;
        return MT8NP_OK;
    }
}

static MT8NPOSwapchain *np_swapchain_from_handle(MT8NPSwapchain handle, char *err, size_t cap, const char *who) {
    np_registry_init();
    if (!handle) {
        np_fail(err, cap, MT8NP_ERR_INVALID, "%s: MT8NPSwapchain handle is NULL", who);
        return nil;
    }
    MT8NPOSwapchain *sc = (MT8NPOSwapchain *)np_lookup(handle, NP_KIND_SWAPCHAIN);
    if (!sc) {
        np_fail(err, cap, MT8NP_ERR_STATE, "%s: invalid or destroyed MT8NPSwapchain handle", who);
        return nil;
    }
    if (!sc.surface || sc.surface.destroyed) {
        np_fail(err, cap, MT8NP_ERR_STATE, "%s: swapchain surface was destroyed", who);
        return nil;
    }
    return sc;
}

void mt8np_swapchain_destroy(MT8NPSwapchain handle) {
    np_registry_init();
    if (!handle) return;
    MT8NPOSwapchain *sc = (MT8NPOSwapchain *)np_lookup(handle, NP_KIND_SWAPCHAIN);
    if (!sc) return;
    np_destroy_swapchain_internal(sc, YES);
    void *raw = handle;
    MT8NPOSwapchain *tmp = (__bridge_transfer MT8NPOSwapchain *)raw;
    (void)tmp;
}

int mt8np_swapchain_resize(MT8NPSwapchain handle, uint32_t width, uint32_t height,
                           char *err, size_t err_cap) {
    MT8NPOSwapchain *sc = np_swapchain_from_handle(handle, err, err_cap, "mt8np_swapchain_resize");
    if (!sc) return MT8NP_ERR_STATE;
    MT8NPSwapchainDesc d;
    memset(&d, 0, sizeof(d));
    d.struct_size = (uint32_t)sizeof(d);
    d.flags = sc.flags;
    d.width = width;
    d.height = height;
    d.format = sc.format;
    d.image_count = sc.imageCount;
    d.present_mode = sc.presentMode;
    d.display_sync = sc.displaySync;
    d.colorspace = sc.colorspace;
    d.edr_headroom_hint = sc.edrHeadroomHint;
    d.label = NULL;
    int rc = np_swapchain_configure(sc, &d, err, err_cap);
    if (rc == MT8NP_OK) {
        @synchronized (sc.ctx) { sc.ctx->_stats.resizes++; }
        sc.resizeCount++;
    }
    return rc;
}

int mt8np_swapchain_reconfigure(MT8NPSwapchain handle, const MT8NPSwapchainDesc *desc,
                                char *err, size_t err_cap) {
    MT8NPOSwapchain *sc = np_swapchain_from_handle(handle, err, err_cap, "mt8np_swapchain_reconfigure");
    if (!sc) return MT8NP_ERR_STATE;
    int rc = np_swapchain_configure(sc, desc, err, err_cap);
    if (rc == MT8NP_OK) {
        @synchronized (sc.ctx) { sc.ctx->_stats.reconfigures++; }
        sc.reconfigureCount++;
    }
    return rc;
}

int mt8np_swapchain_query(MT8NPSwapchain handle, MT8NPSwapchainInfo *out) {
    if (!out) return MT8NP_ERR_INVALID;
    MT8NPOSwapchain *sc = np_swapchain_from_handle(handle, NULL, 0, "mt8np_swapchain_query");
    if (!sc) return MT8NP_ERR_STATE;
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->flags = sc.flags;
    out->width = sc.width;
    out->height = sc.height;
    out->format = sc.format;
    out->native_pixel_format = (uint32_t)np_pixfmt(sc.format);
    out->image_count = sc.imageCount;
    out->present_mode = sc.presentMode;
    out->display_sync_enabled = sc.resolvedSyncEnabled;
    out->present_mode_approximated = (sc.presentMode == MT8NP_PRESENT_MODE_MAILBOX || sc.presentMode == MT8NP_PRESENT_MODE_FIFO_RELAXED) ? 1u : 0u;
    out->offscreen_test = sc.offscreenTest ? 1u : 0u;
    out->hdr_edr = sc.hdrEdr ? 1u : 0u;
    out->srgb = sc.srgb ? 1u : 0u;
    out->rgb9e5_safe = (sc.format != MT8NP_FMT_RGB9E5_FLOAT && !np_fmt_entry((MT8NPFormat)sc.format)->rgb9e5) ? 1u : 0u;
    out->colorspace = sc.colorspace;
    out->attached = np_layer_is_attached(sc.surface.layer) ? 1u : 0u;
    out->in_flight = sc.inFlight ? 1u : 0u;
    out->acquire_count = (uint32_t)sc.acquireCount;
    out->present_count = (uint32_t)sc.presentCount;
    out->acquire_unavailable = (uint32_t)sc.acquireUnavailable;
    out->resize_count = (uint32_t)sc.resizeCount;
    out->reconfigure_count = (uint32_t)sc.reconfigureCount;
    out->discard_count = (uint32_t)sc.discardCount;
    out->acquire_serial = sc.acquireSerial;
    out->present_serial = sc.presentCounter;
    out->last_signal_value = sc.lastSignalValue;
    out->last_gpu_start_s = sc.lastGpuStart;
    out->last_gpu_end_s = sc.lastGpuEnd;
    out->edr_headroom_hint = sc.edrHeadroomHint;
    snprintf(out->label, sizeof(out->label), "%s", np_ns(sc.label, ""));
    return MT8NP_OK;
}

int mt8np_swapchain_acquire_next_image(MT8NPSwapchain handle, uint64_t timeout_ms,
                                       MT8NPSwapchainImage *out_image, char *err, size_t err_cap) {
    (void)timeout_ms;
    if (!out_image) return np_fail(err, err_cap, MT8NP_ERR_INVALID, "mt8np_swapchain_acquire_next_image: out_image is NULL");
    memset(out_image, 0, sizeof(*out_image));
    out_image->struct_size = (uint32_t)sizeof(*out_image);
    MT8NPOSwapchain *sc = np_swapchain_from_handle(handle, err, err_cap, "mt8np_swapchain_acquire_next_image");
    if (!sc) return MT8NP_ERR_STATE;
    MT8NPOContext *ctx = sc.ctx;
    if (sc.inFlight)
        return np_fail(err, err_cap, MT8NP_ERR_STATE,
                       "swapchain already has an acquired image (serial %llu); present or discard it before acquiring again",
                       (unsigned long long)sc.acquireSerial);
    CAMetalLayer *layer = sc.surface.layer;
    if (!sc.offscreenTest) {
        if (!np_layer_is_attached(layer)) {
            sc.acquireUnavailable++;
            @synchronized (ctx) { ctx->_stats.acquires_unavailable++; }
            return np_fail(err, err_cap, MT8NP_NOT_READY,
                           "CAMetalLayer is detached (delegate=nil, superlayer=nil): nextDrawable is not called; "
                           "attach the layer to a view/window or use MT8NP_SWAPCHAIN_FLAG_OFFSCREEN_TEST");
        }
        id<CAMetalDrawable> drawable = nil;
        @try {
            drawable = [layer nextDrawable];
        } @catch (NSException *ex) {
            return np_fail(err, err_cap, MT8NP_ERR_METAL, "nextDrawable raised: %s", np_ns(ex.reason, "exception"));
        }
        if (!drawable) {
            sc.acquireUnavailable++;
            @synchronized (ctx) { ctx->_stats.acquires_unavailable++; }
            return np_fail(err, err_cap, MT8NP_NOT_READY, "CAMetalLayer nextDrawable returned nil (no free drawable within Metal's timeout)");
        }
        id<MTLTexture> tex = drawable.texture;
        if (!tex) {
            return np_fail(err, err_cap, MT8NP_ERR_METAL, "CAMetalDrawable has no texture");
        }
        uint64_t serial = ++sc.acquireSerial;
        sc.inFlight = YES;
        sc.inFlightSynthetic = NO;
        sc.inFlightDrawable = drawable;
        sc.inFlightTexture = tex;
        sc.inFlightSlot = (uint32_t)((serial - 1) % sc.imageCount);
        sc.acquireCount++;
        @synchronized (ctx) { ctx->_stats.acquires_ok++; }
        out_image->synthetic = 0;
        out_image->width = (uint32_t)tex.width;
        out_image->height = (uint32_t)tex.height;
        out_image->format = (uint32_t)np_format_from_pixfmt(tex.pixelFormat);
        if (out_image->format == MT8NP_FMT_UNDEFINED) out_image->format = sc.format;
        out_image->first_use = (serial <= sc.imageCount) ? 1u : 0u;
        out_image->pool_index = sc.inFlightSlot;
        out_image->acquire_serial = serial;
        out_image->mtl_texture = (__bridge void *)tex;
        out_image->mtl_drawable = (__bridge void *)drawable;
        return MT8NP_OK;
    }
    if (!sc.poolTextures || sc.poolTextures.count == 0)
        return np_fail(err, err_cap, MT8NP_ERR_STATE, "synthetic offscreen swapchain has no drawable pool");
    uint32_t slot = sc.nextSyntheticSlot % (uint32_t)sc.poolTextures.count;
    sc.nextSyntheticSlot = (slot + 1) % (uint32_t)sc.poolTextures.count;
    id<MTLTexture> tex = sc.poolTextures[slot];
    uint64_t serial = ++sc.acquireSerial;
    BOOL firstUse = ![sc.usedSlots containsIndex:slot];
    [sc.usedSlots addIndex:slot];
    sc.inFlight = YES;
    sc.inFlightSynthetic = YES;
    sc.inFlightDrawable = nil;
    sc.inFlightTexture = tex;
    sc.inFlightSlot = slot;
    sc.acquireCount++;
    @synchronized (ctx) {
        ctx->_stats.acquires_ok++;
        ctx->_stats.acquires_synthetic++;
    }
    out_image->synthetic = 1;
    out_image->width = sc.width;
    out_image->height = sc.height;
    out_image->format = sc.format;
    out_image->first_use = firstUse ? 1u : 0u;
    out_image->pool_index = slot;
    out_image->acquire_serial = serial;
    out_image->mtl_texture = (__bridge void *)tex;
    out_image->mtl_drawable = NULL;
    return MT8NP_OK;
}

int mt8np_swapchain_discard_acquired(MT8NPSwapchain handle, char *err, size_t err_cap) {
    MT8NPOSwapchain *sc = np_swapchain_from_handle(handle, err, err_cap, "mt8np_swapchain_discard_acquired");
    if (!sc) return MT8NP_ERR_STATE;
    if (!sc.inFlight) return np_fail(err, err_cap, MT8NP_ERR_STATE, "swapchain has no acquired image to discard");
    sc.inFlight = NO;
    sc.inFlightDrawable = nil;
    sc.inFlightTexture = nil;
    sc.discardCount++;
    @synchronized (sc.ctx) { sc.ctx->_stats.discards++; }
    return MT8NP_OK;
}

int mt8np_swapchain_present(MT8NPSwapchain handle, const MT8NPSwapchainImage *image,
                            const MT8NPPresentOptions *opts, MT8NPPresentResult *out_result,
                            char *err, size_t err_cap) {
    if (out_result) { memset(out_result, 0, sizeof(*out_result)); out_result->struct_size = (uint32_t)sizeof(*out_result); }
    MT8NPOSwapchain *sc = np_swapchain_from_handle(handle, err, err_cap, "mt8np_swapchain_present");
    if (!sc) return MT8NP_ERR_STATE;
    if (!image) return np_fail(err, err_cap, MT8NP_ERR_INVALID, "present image is NULL");
    if (image->struct_size && image->struct_size != sizeof(MT8NPSwapchainImage))
        return np_fail(err, err_cap, MT8NP_ERR_INVALID, "present image struct_size mismatch (%u != %zu)",
                       image->struct_size, sizeof(MT8NPSwapchainImage));
    if (!sc.inFlight || image->acquire_serial != sc.acquireSerial)
        return np_fail(err, err_cap, MT8NP_ERR_STATE,
                       "present image (acquire serial %llu) is not the currently acquired swapchain image (in_flight=%d, serial=%llu)",
                       (unsigned long long)image->acquire_serial, sc.inFlight ? 1 : 0, (unsigned long long)sc.acquireSerial);
    MT8NPPresentOptions defaults;
    memset(&defaults, 0, sizeof(defaults));
    if (!opts) opts = &defaults;
    if (opts->struct_size && opts->struct_size != sizeof(MT8NPPresentOptions))
        return np_fail(err, err_cap, MT8NP_ERR_INVALID, "present options struct_size mismatch (%u != %zu)",
                       opts->struct_size, sizeof(MT8NPPresentOptions));
    if (opts->reserved0 != 0) return np_fail(err, err_cap, MT8NP_ERR_INVALID, "present options reserved0 must be 0");
    const uint32_t known = MT8NP_PRESENT_FLAG_WAIT_FEEDBACK | MT8NP_PRESENT_FLAG_NO_SIGNAL_EVENT;
    if (opts->flags & ~known)
        return np_fail(err, err_cap, MT8NP_ERR_INVALID, "present options have unknown flags 0x%x", opts->flags & ~known);
    MT8NPOContext *ctx = sc.ctx;
    id<MTL4CommandQueue> q = opts->bridged_queue ? (__bridge id<MTL4CommandQueue>)opts->bridged_queue : ctx.queue;
    id<MTL4CommandBuffer> cb = opts->bridged_command_buffer ? (__bridge id<MTL4CommandBuffer>)opts->bridged_command_buffer : nil;
    id<MTLSharedEvent> ev = opts->bridged_signal_event ? (__bridge id<MTLSharedEvent>)opts->bridged_signal_event : nil;
    BOOL synthetic = sc.inFlightSynthetic;
    BOOL signalEvent = (ev != nil) && !(opts->flags & MT8NP_PRESENT_FLAG_NO_SIGNAL_EVENT);
    if ((cb || signalEvent || !synthetic) && !q)
        return np_fail(err, err_cap, MT8NP_ERR_INVALID,
                       "no MTL4CommandQueue available for present: pass opts->bridged_queue or create the context with the renderer queue");
    double gpuStart = 0, gpuEnd = 0;
    BOOL feedbackReady = NO, feedbackError = NO;
    char message[128];
    message[0] = 0;
    uint32_t resultFlags = synthetic ? MT8NP_PRESENT_RESULT_SYNTHETIC : 0;

    /* 1. Optional commit of a caller-provided ended MTL4CommandBuffer with feedback. */
    if (cb) {
        MTL4CommitOptions *co = [MTL4CommitOptions new];
        BOOL waitFeedback = (opts->flags & MT8NP_PRESENT_FLAG_WAIT_FEEDBACK) != 0;
        dispatch_semaphore_t sem = waitFeedback ? dispatch_semaphore_create(0) : NULL;
        __block double fbStart = 0, fbEnd = 0;
        __block BOOL fbDone = NO, fbErr = NO;
        __block NSString *fbMsg = nil;
        uint64_t pserial = sc.presentCounter + 1;
        [co addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
            fbStart = fb.GPUStartTime;
            fbEnd = fb.GPUEndTime;
            fbDone = YES;
            if (fb.error) {
                fbErr = YES;
                fbMsg = fb.error.localizedDescription ?: @"commit feedback error";
            }
            if (!waitFeedback) {
                MT8NPOFeedback *rec = [MT8NPOFeedback new];
                rec.serial = pserial;
                rec.start = fbStart;
                rec.end = fbEnd;
                rec.ready = YES;
                rec.hasError = fbErr;
                rec.message = fbMsg;
                @synchronized (sc) { sc.asyncFeedback = rec; }
            }
            if (sem) dispatch_semaphore_signal(sem);
        }];
        id<MTL4CommandBuffer> bufs[1] = { cb };
        @try {
            [q commit:bufs count:1 options:co];
        } @catch (NSException *ex) {
            return np_fail(err, err_cap, MT8NP_ERR_METAL, "present commit raised: %s", np_ns(ex.reason, "exception"));
        }
        @synchronized (ctx) { ctx->_stats.present_commits++; }
        resultFlags |= MT8NP_PRESENT_RESULT_COMMITTED_CB;
        if (waitFeedback) {
            uint32_t tmo = opts->timeout_ms ? opts->timeout_ms : 5000u;
            long w = dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, (int64_t)tmo * NSEC_PER_MSEC));
            if (w == 0 && fbDone && !fbErr) {
                feedbackReady = YES;
                gpuStart = fbStart;
                gpuEnd = fbEnd;
                resultFlags |= MT8NP_PRESENT_RESULT_FEEDBACK_READY;
            } else if (w != 0) {
                snprintf(message, sizeof(message), "present commit feedback timed out after %u ms", tmo);
            } else if (fbErr) {
                feedbackError = YES;
                snprintf(message, sizeof(message), "present commit feedback error: %s", fbMsg ? fbMsg.UTF8String : "error");
            }
        }
    }

    /* 2. Present: signal the drawable on the queue (real CAMetalLayer drawable). */
    BOOL signalFailed = NO;
    if (!synthetic) {
        id<CAMetalDrawable> drawable = sc.inFlightDrawable;
        if (!drawable) {
            return np_fail(err, err_cap, MT8NP_ERR_STATE, "swapchain has no in-flight CAMetalDrawable to present");
        }
        @try {
            [q signalDrawable:drawable];
        } @catch (NSException *ex) {
            return np_fail(err, err_cap, MT8NP_ERR_METAL, "signalDrawable raised: %s", np_ns(ex.reason, "exception"));
        }
        resultFlags |= MT8NP_PRESENT_RESULT_DRAWABLE_SIGNALED;
    }

    /* 3. Optional completion event signaled after the drawable signal. */
    uint64_t signalValue = 0;
    if (signalEvent) {
        uint64_t pserial = sc.presentCounter + 1;
        signalValue = opts->signal_value ? opts->signal_value : pserial;
        @try {
            [q signalEvent:ev value:signalValue];
        } @catch (NSException *ex) {
            signalFailed = YES;
            snprintf(message, sizeof(message), "signalEvent raised: %s", np_ns(ex.reason, "exception"));
        }
        if (!signalFailed) {
            resultFlags |= MT8NP_PRESENT_RESULT_EVENT_SIGNALED;
            sc.lastSignalValue = signalValue;
        }
    }

    /* 4. Complete present bookkeeping. */
    uint64_t pserial = ++sc.presentCounter;
    uint64_t acqSerial = sc.acquireSerial;
    sc.presentCount++;
    sc.inFlight = NO;
    sc.inFlightDrawable = nil;
    sc.inFlightTexture = nil;
    sc.lastGpuStart = gpuStart;
    sc.lastGpuEnd = gpuEnd;
    @synchronized (ctx) {
        if (synthetic) ctx->_stats.presents_synthetic++;
        else ctx->_stats.presents_ok++;
        if (feedbackReady) ctx->_stats.present_feedback_ready++;
        if (resultFlags & MT8NP_PRESENT_RESULT_EVENT_SIGNALED) ctx->_stats.present_signal_events++;
    }
    if (out_result) {
        out_result->flags = resultFlags;
        out_result->present_serial = pserial;
        out_result->acquire_serial = acqSerial;
        out_result->signal_value = signalValue;
        out_result->gpu_start_s = gpuStart;
        out_result->gpu_end_s = gpuEnd;
        out_result->drawable_count = sc.imageCount;
        snprintf(out_result->message, sizeof(out_result->message), "%s", message);
    }
    if (feedbackError) return np_fail(err, err_cap, MT8NP_ERR_METAL, "%s", message);
    if (signalFailed) return np_fail(err, err_cap, MT8NP_ERR_METAL, "%s", message);
    if ((opts->flags & MT8NP_PRESENT_FLAG_WAIT_FEEDBACK) && cb && !feedbackReady)
        return np_fail(err, err_cap, MT8NP_ERR_TIMEOUT, "%s", message[0] ? message : "present commit feedback unavailable");
    return MT8NP_OK;
}

int mt8np_swapchain_poll_feedback(MT8NPSwapchain handle, double *out_gpu_start_s,
                                  double *out_gpu_end_s, char *message, size_t message_cap) {
    MT8NPOSwapchain *sc = np_swapchain_from_handle(handle, NULL, 0, "mt8np_swapchain_poll_feedback");
    if (!sc) return MT8NP_ERR_STATE;
    MT8NPOFeedback *rec = nil;
    @synchronized (sc) {
        rec = sc.asyncFeedback;
        if (rec && rec.ready) {
            if (out_gpu_start_s) *out_gpu_start_s = rec.start;
            if (out_gpu_end_s) *out_gpu_end_s = rec.end;
            BOOL errFlag = rec.hasError;
            if (message && message_cap) snprintf(message, message_cap, "%s", rec.message ? rec.message.UTF8String : "");
            sc.asyncFeedback = nil;
            return errFlag ? MT8NP_ERR_METAL : MT8NP_OK;
        }
    }
    return MT8NP_NOT_READY;
}

/* ------------------------------------------------------------------------- */
/* Temporal MetalFX                                                           */
/* ------------------------------------------------------------------------- */
void mt8np_temporal_desc_init(MT8NPTemporalDesc *desc) {
    if (!desc) return;
    memset(desc, 0, sizeof(*desc));
    desc->struct_size = (uint32_t)sizeof(*desc);
    desc->input_format = MT8NP_FMT_RGBA16_FLOAT;
    desc->output_format = MT8NP_FMT_RGBA16_FLOAT;
    desc->depth_format = MT8NP_FMT_DEPTH32_FLOAT;
    desc->motion_format = MT8NP_FMT_RG16_FLOAT;
    desc->reactive_mask_format = MT8NP_FMT_RGBA8_UNORM;
}

static int np_temporal_build(MT8NPOContext *ctx, const MT8NPTemporalDesc *desc,
                             id<MTL4FXTemporalScaler> __strong *outScaler, MT8NPTemporalInfo *outInfo,
                             char *err, size_t err_cap) {
    if (!desc) return np_fail(err, err_cap, MT8NP_ERR_INVALID, "temporal descriptor is NULL");
    if (desc->struct_size && desc->struct_size != sizeof(MT8NPTemporalDesc))
        return np_fail(err, err_cap, MT8NP_ERR_INVALID, "temporal descriptor struct_size mismatch (%u != %zu)",
                       desc->struct_size, sizeof(MT8NPTemporalDesc));
    if (desc->flags != 0) return np_fail(err, err_cap, MT8NP_ERR_INVALID, "temporal descriptor flags must be 0 (reserved)");
    if (desc->reserved0 != 0) return np_fail(err, err_cap, MT8NP_ERR_INVALID, "temporal descriptor reserved0 must be 0");
    if (desc->input_width == 0 || desc->input_height == 0 || desc->output_width == 0 || desc->output_height == 0)
        return np_fail(err, err_cap, MT8NP_ERR_INVALID, "temporal input/output sizes must be non-zero (got %ux%u -> %ux%u)",
                       desc->input_width, desc->input_height, desc->output_width, desc->output_height);
    if (desc->input_width > 16384 || desc->input_height > 16384 || desc->output_width > 16384 || desc->output_height > 16384)
        return np_fail(err, err_cap, MT8NP_ERR_INVALID, "temporal sizes exceed 16384");
    MTLPixelFormat inPf = np_pixfmt(desc->input_format), outPf = np_pixfmt(desc->output_format);
    MTLPixelFormat depthPf = np_pixfmt(desc->depth_format), motionPf = np_pixfmt(desc->motion_format);
    MTLPixelFormat reactivePf = np_pixfmt(desc->reactive_mask_format);
    if (inPf == MTLPixelFormatInvalid || outPf == MTLPixelFormatInvalid || depthPf == MTLPixelFormatInvalid || motionPf == MTLPixelFormatInvalid)
        return np_fail(err, err_cap, MT8NP_ERR_UNSUPPORTED,
                       "temporal formats invalid: input=%u output=%u depth=%u motion=%u", desc->input_format,
                       desc->output_format, desc->depth_format, desc->motion_format);
    if (desc->reactive_mask_enabled && reactivePf == MTLPixelFormatInvalid)
        return np_fail(err, err_cap, MT8NP_ERR_UNSUPPORTED, "temporal reactive_mask_format %u is invalid while reactive_mask_enabled=1",
                       desc->reactive_mask_format);
    id<MTLDevice> dev = ctx.device;
    if (![MTLFXTemporalScalerDescriptor supportsDevice:dev])
        return np_fail(err, err_cap, MT8NP_ERR_UNSUPPORTED, "MetalFX temporal scaling is not supported on device '%s'", np_ns(dev.name, "?"));
    if (![MTLFXTemporalScalerDescriptor supportsMetal4FX:dev])
        return np_fail(err, err_cap, MT8NP_ERR_UNSUPPORTED,
                       "MTL4FXTemporalScaler is not supported on device '%s' (only the Metal 3 temporal scaler exists; it cannot encode into MTL4CommandBuffer)",
                       np_ns(dev.name, "?"));

    @autoreleasepool {
        if (!ctx.compiler) {
            NSError *ce = nil;
            MTL4CompilerDescriptor *cd = [MTL4CompilerDescriptor new];
            id<MTL4Compiler> comp = nil;
            @try { comp = [dev newCompilerWithDescriptor:cd error:&ce]; } @catch (NSException *ex) { (void)ex; comp = nil; }
            if (!comp)
                return np_fail(err, err_cap, MT8NP_ERR_METAL, "MTL4Compiler unavailable: %s",
                               np_ns(ce.localizedDescription, "error"));
            ctx.compiler = comp;
        }
        float supMin = [MTLFXTemporalScalerDescriptor supportedInputContentMinScaleForDevice:dev];
        float supMax = [MTLFXTemporalScalerDescriptor supportedInputContentMaxScaleForDevice:dev];
        MTLFXTemporalScalerDescriptor *d = [MTLFXTemporalScalerDescriptor new];
        d.colorTextureFormat = inPf;
        d.outputTextureFormat = outPf;
        d.depthTextureFormat = depthPf;
        d.motionTextureFormat = motionPf;
        d.inputWidth = desc->input_width;
        d.inputHeight = desc->input_height;
        d.outputWidth = desc->output_width;
        d.outputHeight = desc->output_height;
        d.autoExposureEnabled = desc->auto_exposure ? YES : NO;
        d.requiresSynchronousInitialization = desc->synchronous_init ? YES : NO;
        float resolvedMin = 1.0f, resolvedMax = 1.0f;
        if (desc->input_content_properties_enabled) {
            d.inputContentPropertiesEnabled = YES;
            /* The device's supported range is authoritative: on Apple M4 Pro
             * (macOS 27.2) supportedInputContentMinScale = 1.0 and
             * supportedInputContentMaxScale = 3.0; MTLFX rejects values outside
             * [supportedMin, supportedMax] with a nil scaler. Defaults: min =
             * supportedMin (or 1.0 when unspecified), max = 1.0. */
            resolvedMax = desc->input_content_max_scale > 0.0f ? desc->input_content_max_scale : 1.0f;
            resolvedMin = desc->input_content_min_scale > 0.0f ? desc->input_content_min_scale : (supMin > 0.0f ? supMin : 1.0f);
            if (resolvedMin > resolvedMax + 1e-5f)
                return np_fail(err, err_cap, MT8NP_ERR_INVALID, "temporal input_content_min_scale %.4f exceeds max scale %.4f",
                               resolvedMin, resolvedMax);
            if (supMin > 0.0f && resolvedMin < supMin - 1e-4f)
                return np_fail(err, err_cap, MT8NP_ERR_INVALID, "temporal input_content_min_scale %.4f below device supported minimum %.4f",
                               resolvedMin, supMin);
            if (supMax > 0.0f && resolvedMax > supMax + 1e-4f)
                return np_fail(err, err_cap, MT8NP_ERR_INVALID, "temporal input_content_max_scale %.4f above device supported maximum %.4f",
                               resolvedMax, supMax);
            d.inputContentMinScale = resolvedMin;
            d.inputContentMaxScale = resolvedMax;
        }
        BOOL outResMotion = NO, jitteredMotion = NO;
        SEL selOutRes = NSSelectorFromString(@"setOutputResolutionMotionVectorsEnabled:");
        SEL selJit = NSSelectorFromString(@"setJitteredMotionVectorsEnabled:");
        if ([d respondsToSelector:selOutRes]) {
            if (desc->output_resolution_motion_vectors) {
                d.outputResolutionMotionVectorsEnabled = YES;
                outResMotion = YES;
            }
        } else if (desc->output_resolution_motion_vectors) {
            return np_fail(err, err_cap, MT8NP_ERR_UNSUPPORTED,
                           "temporal output_resolution_motion_vectors requires macOS 27+ (MTLFXTemporalScalerDescriptor property unavailable)");
        }
        if ([d respondsToSelector:selJit]) {
            if (desc->jittered_motion_vectors) {
                d.jitteredMotionVectorsEnabled = YES;
                jitteredMotion = YES;
            }
        } else if (desc->jittered_motion_vectors) {
            return np_fail(err, err_cap, MT8NP_ERR_UNSUPPORTED,
                           "temporal jittered_motion_vectors requires macOS 27+ (MTLFXTemporalScalerDescriptor property unavailable)");
        }
        if (desc->reactive_mask_enabled) {
            d.reactiveMaskTextureEnabled = YES;
            d.reactiveMaskTextureFormat = reactivePf;
        }
        id<MTL4FXTemporalScaler> scaler = nil;
        @try {
            scaler = [d newTemporalScalerWithDevice:dev compiler:ctx.compiler];
        } @catch (NSException *ex) {
            return np_fail(err, err_cap, MT8NP_ERR_METAL, "newTemporalScalerWithDevice:compiler: raised: %s", np_ns(ex.reason, "exception"));
        }
        if (!scaler)
            return np_fail(err, err_cap, MT8NP_ERR_METAL,
                           "MetalFX temporal scaler creation failed (newTemporalScalerWithDevice:compiler: returned nil) for %ux%u -> %ux%u (in=0x%x out=0x%x depth=0x%x motion=0x%x)",
                           desc->input_width, desc->input_height, desc->output_width, desc->output_height,
                           (unsigned)inPf, (unsigned)outPf, (unsigned)depthPf, (unsigned)motionPf);
        memset(outInfo, 0, sizeof(*outInfo));
        outInfo->struct_size = (uint32_t)sizeof(*outInfo);
        outInfo->native_metal4fx = 1;
        outInfo->input_format = desc->input_format;
        outInfo->output_format = desc->output_format;
        outInfo->depth_format = desc->depth_format;
        outInfo->motion_format = desc->motion_format;
        outInfo->reactive_mask_format = desc->reactive_mask_format;
        outInfo->native_input_format = (uint32_t)scaler.colorTextureFormat;
        outInfo->native_output_format = (uint32_t)scaler.outputTextureFormat;
        outInfo->native_depth_format = (uint32_t)scaler.depthTextureFormat;
        outInfo->native_motion_format = (uint32_t)scaler.motionTextureFormat;
        outInfo->native_reactive_format = (uint32_t)scaler.reactiveMaskTextureFormat;
        outInfo->input_width = (uint32_t)scaler.inputWidth;
        outInfo->input_height = (uint32_t)scaler.inputHeight;
        outInfo->output_width = (uint32_t)scaler.outputWidth;
        outInfo->output_height = (uint32_t)scaler.outputHeight;
        outInfo->auto_exposure = desc->auto_exposure ? 1u : 0u;
        outInfo->reactive_mask_enabled = desc->reactive_mask_enabled ? 1u : 0u;
        outInfo->output_resolution_motion_vectors = outResMotion ? 1u : 0u;
        outInfo->jittered_motion_vectors = jitteredMotion ? 1u : 0u;
        outInfo->input_content_properties_enabled = desc->input_content_properties_enabled ? 1u : 0u;
        outInfo->synchronous_init = desc->synchronous_init ? 1u : 0u;
        outInfo->input_content_min_scale = desc->input_content_properties_enabled ? scaler.inputContentMinScale : resolvedMin;
        outInfo->input_content_max_scale = desc->input_content_properties_enabled ? scaler.inputContentMaxScale : resolvedMax;
        @try {
            outInfo->color_texture_usage = (uint32_t)scaler.colorTextureUsage;
            outInfo->depth_texture_usage = (uint32_t)scaler.depthTextureUsage;
            outInfo->motion_texture_usage = (uint32_t)scaler.motionTextureUsage;
            outInfo->output_texture_usage = (uint32_t)scaler.outputTextureUsage;
            outInfo->reactive_mask_texture_usage = desc->reactive_mask_enabled ? (uint32_t)scaler.reactiveMaskTextureUsage : 0u;
        } @catch (NSException *ex) {
            (void)ex;
        }
        snprintf(outInfo->label, sizeof(outInfo->label), "%s", (desc->label && *desc->label) ? desc->label : "metalfx-temporal");
        outInfo->has_frame = 0;
        *outScaler = scaler;
        return MT8NP_OK;
    }
}

int mt8np_temporal_create(MT8NPContext handle, const MT8NPTemporalDesc *desc,
                          MT8NPTemporalScaler *out, char *err, size_t err_cap) {
    np_registry_init();
    if (out) *out = NULL;
    if (!out) return np_fail(err, err_cap, MT8NP_ERR_INVALID, "mt8np_temporal_create: out is NULL");
    MT8NPOContext *ctx = np_ctx_from_handle(handle, err, err_cap, "mt8np_temporal_create");
    if (!ctx) return MT8NP_ERR_STATE;
    @autoreleasepool {
        id<MTL4FXTemporalScaler> scaler = nil;
        MT8NPTemporalInfo info;
        memset(&info, 0, sizeof(info));
        int rc = np_temporal_build(ctx, desc, &scaler, &info, err, err_cap);
        if (rc != MT8NP_OK) return rc;
        MT8NPOTemporal *t = [MT8NPOTemporal new];
        t.scaler = scaler;
        t.info = info;
        t.label = [NSString stringWithUTF8String:info.label];
        t.frameCount = 0;
        t.resetCount = 0;
        t.frameSet = NO;
        t.pendingReset = NO;
        uint64_t gen = np_next_gen(ctx);
        @synchronized (ctx) {
            t.ctx = ctx;
            [ctx.objects addObject:t];
            ctx->_stats.temporal_created++;
            ctx->_stats.live_temporal_scalers++;
        }
        np_registry_add(t, NP_KIND_TEMPORAL, gen);
        *out = (__bridge_retained void *)t;
        return MT8NP_OK;
    }
}

static MT8NPOTemporal *np_temporal_from_handle(MT8NPTemporalScaler handle, char *err, size_t cap, const char *who) {
    np_registry_init();
    if (!handle) {
        np_fail(err, cap, MT8NP_ERR_INVALID, "%s: MT8NPTemporalScaler handle is NULL", who);
        return nil;
    }
    MT8NPOTemporal *t = (MT8NPOTemporal *)np_lookup(handle, NP_KIND_TEMPORAL);
    if (!t) {
        np_fail(err, cap, MT8NP_ERR_STATE, "%s: invalid or destroyed MT8NPTemporalScaler handle", who);
        return nil;
    }
    return t;
}

int mt8np_temporal_reconfigure(MT8NPTemporalScaler handle, const MT8NPTemporalDesc *desc,
                               char *err, size_t err_cap) {
    MT8NPOTemporal *t = np_temporal_from_handle(handle, err, err_cap, "mt8np_temporal_reconfigure");
    if (!t) return MT8NP_ERR_STATE;
    MT8NPOContext *ctx = t.ctx;
    @autoreleasepool {
        id<MTL4FXTemporalScaler> scaler = nil;
        MT8NPTemporalInfo info;
        memset(&info, 0, sizeof(info));
        int rc = np_temporal_build(ctx, desc, &scaler, &info, err, err_cap);
        if (rc != MT8NP_OK) return rc;
        uint32_t keepFrames = t.frameCount, keepResets = t.resetCount;
        t.scaler = scaler;
        info.frame_count = keepFrames;
        info.reset_count = keepResets;
        info.has_frame = 0;
        t.info = info;
        t.label = [NSString stringWithUTF8String:info.label];
        t.frameCount = keepFrames;
        t.resetCount = keepResets;
        t.lastContentW = 0; t.lastContentH = 0;
        t.lastJitterX = 0; t.lastJitterY = 0;
        t.lastReset = 0; t.lastDepthReversed = 0;
        t.frameSet = NO;
        t.pendingReset = NO;
        @synchronized (ctx) { ctx->_stats.temporal_reconfigures++; }
        return MT8NP_OK;
    }
}

void mt8np_temporal_destroy(MT8NPTemporalScaler handle) {
    np_registry_init();
    if (!handle) return;
    MT8NPOTemporal *t = (MT8NPOTemporal *)np_lookup(handle, NP_KIND_TEMPORAL);
    if (!t) return;
    np_destroy_temporal_internal(t, YES);
    void *raw = handle;
    MT8NPOTemporal *tmp = (__bridge_transfer MT8NPOTemporal *)raw;
    (void)tmp;
}

int mt8np_temporal_query(MT8NPTemporalScaler handle, MT8NPTemporalInfo *out) {
    if (!out) return MT8NP_ERR_INVALID;
    MT8NPOTemporal *t = np_temporal_from_handle(handle, NULL, 0, "mt8np_temporal_query");
    if (!t) return MT8NP_ERR_STATE;
    *out = t.info;
    out->struct_size = (uint32_t)sizeof(*out);
    out->frame_count = t.frameCount;
    out->reset_count = t.resetCount;
    out->last_input_content_width = t.lastContentW;
    out->last_input_content_height = t.lastContentH;
    out->last_jitter_x = t.lastJitterX;
    out->last_jitter_y = t.lastJitterY;
    out->last_reset = t.lastReset;
    out->last_depth_reversed = t.lastDepthReversed;
    out->has_frame = t.frameSet ? 1u : 0u;
    return MT8NP_OK;
}

void *mt8np_temporal_native_scaler(MT8NPTemporalScaler handle) {
    MT8NPOTemporal *t = np_temporal_from_handle(handle, NULL, 0, "mt8np_temporal_native_scaler");
    return (t && t.scaler) ? (__bridge void *)t.scaler : NULL;
}

static BOOL np_is_mtl_texture(void *ptr) {
    if (!ptr) return NO;
    id obj = (__bridge id)ptr;
    return [obj conformsToProtocol:@protocol(MTLTexture)] ? YES : NO;
}

int mt8np_temporal_set_frame(MT8NPTemporalScaler handle, const MT8NPTemporalFrame *frame,
                             char *err, size_t err_cap) {
    MT8NPOTemporal *t = np_temporal_from_handle(handle, err, err_cap, "mt8np_temporal_set_frame");
    if (!t) return MT8NP_ERR_STATE;
    if (!frame) return np_fail(err, err_cap, MT8NP_ERR_INVALID, "temporal frame is NULL");
    if (frame->struct_size && frame->struct_size != sizeof(MT8NPTemporalFrame))
        return np_fail(err, err_cap, MT8NP_ERR_INVALID, "temporal frame struct_size mismatch (%u != %zu)",
                       frame->struct_size, sizeof(MT8NPTemporalFrame));
    const uint32_t known = MT8NP_TEMPORAL_FRAME_FLAG_RESET | MT8NP_TEMPORAL_FRAME_FLAG_DEPTH_REVERSED |
                           MT8NP_TEMPORAL_FRAME_FLAG_NO_EXPOSURE_TEXTURE | MT8NP_TEMPORAL_FRAME_FLAG_NO_REACTIVE_MASK;
    if (frame->flags & ~known)
        return np_fail(err, err_cap, MT8NP_ERR_INVALID, "temporal frame has unknown flags 0x%x", frame->flags & ~known);
    if (frame->reserved0 != 0) return np_fail(err, err_cap, MT8NP_ERR_INVALID, "temporal frame reserved0 must be 0");
    if (!np_is_mtl_texture(frame->color_texture))
        return np_fail(err, err_cap, MT8NP_ERR_INVALID, "temporal frame color_texture is NULL or not an MTLTexture");
    if (!np_is_mtl_texture(frame->depth_texture))
        return np_fail(err, err_cap, MT8NP_ERR_INVALID, "temporal frame depth_texture is NULL or not an MTLTexture");
    if (!np_is_mtl_texture(frame->motion_texture))
        return np_fail(err, err_cap, MT8NP_ERR_INVALID, "temporal frame motion_texture is NULL or not an MTLTexture");
    if (!np_is_mtl_texture(frame->output_texture))
        return np_fail(err, err_cap, MT8NP_ERR_INVALID, "temporal frame output_texture is NULL or not an MTLTexture");
    if (frame->exposure_texture && !np_is_mtl_texture(frame->exposure_texture))
        return np_fail(err, err_cap, MT8NP_ERR_INVALID, "temporal frame exposure_texture is not an MTLTexture");
    if (frame->reactive_mask_texture && !np_is_mtl_texture(frame->reactive_mask_texture))
        return np_fail(err, err_cap, MT8NP_ERR_INVALID, "temporal frame reactive_mask_texture is not an MTLTexture");
    if (frame->fence) {
        id fobj = (__bridge id)frame->fence;
        if (![fobj conformsToProtocol:@protocol(MTLFence)])
            return np_fail(err, err_cap, MT8NP_ERR_INVALID, "temporal frame fence is not an MTLFence");
    }
    id<MTLTexture> outTex = (__bridge id<MTLTexture>)frame->output_texture;
    if (outTex.storageMode != MTLStorageModePrivate)
        return np_fail(err, err_cap, MT8NP_ERR_INVALID,
                       "temporal frame output_texture must use MTLStorageModePrivate (got storageMode=%lu)",
                       (unsigned long)outTex.storageMode);
    uint32_t inW = t.info.input_width, inH = t.info.input_height;
    uint32_t contentW = frame->input_content_width ? frame->input_content_width : inW;
    uint32_t contentH = frame->input_content_height ? frame->input_content_height : inH;
    if (contentW == 0 || contentH == 0 || contentW > inW || contentH > inH)
        return np_fail(err, err_cap, MT8NP_ERR_INVALID, "temporal input content size %ux%u invalid for scaler input %ux%u",
                       contentW, contentH, inW, inH);
    id<MTL4FXTemporalScaler> s = t.scaler;
    if (!s) return np_fail(err, err_cap, MT8NP_ERR_STATE, "temporal scaler has no native MetalFX object");
    @try {
        s.colorTexture = (__bridge id<MTLTexture>)frame->color_texture;
        s.depthTexture = (__bridge id<MTLTexture>)frame->depth_texture;
        s.motionTexture = (__bridge id<MTLTexture>)frame->motion_texture;
        s.outputTexture = outTex;
        if (t.info.auto_exposure || (frame->flags & MT8NP_TEMPORAL_FRAME_FLAG_NO_EXPOSURE_TEXTURE) || !frame->exposure_texture)
            s.exposureTexture = nil;
        else
            s.exposureTexture = (__bridge id<MTLTexture>)frame->exposure_texture;
        if (t.info.reactive_mask_enabled && !(frame->flags & MT8NP_TEMPORAL_FRAME_FLAG_NO_REACTIVE_MASK) && frame->reactive_mask_texture)
            s.reactiveMaskTexture = (__bridge id<MTLTexture>)frame->reactive_mask_texture;
        else
            s.reactiveMaskTexture = nil;
        s.fence = frame->fence ? (__bridge id<MTLFence>)frame->fence : nil;
        s.inputContentWidth = contentW;
        s.inputContentHeight = contentH;
        s.preExposure = frame->pre_exposure > 0.0f ? frame->pre_exposure : 1.0f;
        s.jitterOffsetX = frame->jitter_offset_x;
        s.jitterOffsetY = frame->jitter_offset_y;
        float msx = frame->motion_vector_scale_x, msy = frame->motion_vector_scale_y;
        if (msx == 0.0f && msy == 0.0f) { msx = 1.0f; msy = 1.0f; }
        s.motionVectorScaleX = msx;
        s.motionVectorScaleY = msy;
        BOOL reset = (frame->flags & MT8NP_TEMPORAL_FRAME_FLAG_RESET) != 0;
        s.reset = reset;
        s.depthReversed = (frame->flags & MT8NP_TEMPORAL_FRAME_FLAG_DEPTH_REVERSED) != 0;
        t.frameSet = YES;
        t.pendingReset = reset;
        t.lastContentW = contentW;
        t.lastContentH = contentH;
        t.lastJitterX = frame->jitter_offset_x;
        t.lastJitterY = frame->jitter_offset_y;
        t.lastReset = reset ? 1u : 0u;
        t.lastDepthReversed = (frame->flags & MT8NP_TEMPORAL_FRAME_FLAG_DEPTH_REVERSED) ? 1u : 0u;
    } @catch (NSException *ex) {
        @synchronized (t.ctx) { t.ctx->_stats.temporal_errors++; }
        return np_fail(err, err_cap, MT8NP_ERR_METAL, "MetalFX temporal property assignment raised: %s", np_ns(ex.reason, "exception"));
    }
    return MT8NP_OK;
}

int mt8np_temporal_encode(MT8NPTemporalScaler handle, void *bridged_mtl4_command_buffer,
                          char *err, size_t err_cap) {
    MT8NPOTemporal *t = np_temporal_from_handle(handle, err, err_cap, "mt8np_temporal_encode");
    if (!t) return MT8NP_ERR_STATE;
    if (!bridged_mtl4_command_buffer)
        return np_fail(err, err_cap, MT8NP_ERR_INVALID, "bridged_mtl4_command_buffer is NULL");
    id cbo = (__bridge id)bridged_mtl4_command_buffer;
    if (![cbo conformsToProtocol:@protocol(MTL4CommandBuffer)])
        return np_fail(err, err_cap, MT8NP_ERR_INVALID, "bridged_mtl4_command_buffer is not an id<MTL4CommandBuffer>");
    if (!t.frameSet)
        return np_fail(err, err_cap, MT8NP_ERR_STATE, "call mt8np_temporal_set_frame before mt8np_temporal_encode");
    id<MTL4FXTemporalScaler> s = t.scaler;
    if (!s) return np_fail(err, err_cap, MT8NP_ERR_STATE, "temporal scaler has no native MetalFX object");
    @try {
        [s encodeToCommandBuffer:(__bridge id<MTL4CommandBuffer>)bridged_mtl4_command_buffer];
    } @catch (NSException *ex) {
        @synchronized (t.ctx) { t.ctx->_stats.temporal_errors++; }
        return np_fail(err, err_cap, MT8NP_ERR_METAL, "MetalFX temporal encodeToCommandBuffer raised: %s", np_ns(ex.reason, "exception"));
    }
    t.frameCount++;
    MT8NPTemporalInfo inf = t.info;
    inf.frame_count = t.frameCount;
    if (t.pendingReset) {
        t.resetCount++;
        inf.reset_count = t.resetCount;
        t.pendingReset = NO;
        @synchronized (t.ctx) { t.ctx->_stats.temporal_reset_frames++; }
    }
    t.info = inf;
    @synchronized (t.ctx) { t.ctx->_stats.temporal_encodes++; }
    return MT8NP_OK;
}

int mt8np_temporal_encode_frame(MT8NPTemporalScaler handle, void *bridged_mtl4_command_buffer,
                                const MT8NPTemporalFrame *frame, char *err, size_t err_cap) {
    int rc = mt8np_temporal_set_frame(handle, frame, err, err_cap);
    if (rc != MT8NP_OK) return rc;
    return mt8np_temporal_encode(handle, bridged_mtl4_command_buffer, err, err_cap);
}

/* ------------------------------------------------------------------------- */
/* Frame interpolation (MTL4FXFrameInterpolator)                              */
/* ------------------------------------------------------------------------- */
static void np_destroy_interp_internal(MT8NPOInterp *fi) {
    if (!fi) return;
    np_unregister(fi);
    MT8NPOContext *ctx = fi.ctx;
    if (ctx) {
        @synchronized (ctx) { [ctx.objects removeObject:fi]; }
    }
    fi.interp = nil;
}

int mt8np_metalfx_interp_available(MT8NPContext handle, uint32_t *out_interp3, uint32_t *out_interp4) {
    np_registry_init();
    MT8NPOContext *ctx = np_ctx_from_handle(handle, NULL, 0, "mt8np_metalfx_interp_available");
    if (!ctx) return MT8NP_ERR_STATE;
    id<MTLDevice> dev = ctx.device;
    uint32_t a = 0, b = 0;
    @try {
        a = [MTLFXFrameInterpolatorDescriptor supportsDevice:dev] ? 1u : 0u;
        b = [MTLFXFrameInterpolatorDescriptor supportsMetal4FX:dev] ? 1u : 0u;
    } @catch (NSException *ex) { (void)ex; }
    if (out_interp3) *out_interp3 = a;
    if (out_interp4) *out_interp4 = b;
    return MT8NP_OK;
}

static int np_interp_build(MT8NPOContext *ctx, const MT8NPInterpDesc *desc,
                           id<MTL4FXFrameInterpolator> __strong *outInterp, MT8NPInterpInfo *outInfo,
                           char *err, size_t err_cap) {
    if (!desc) return np_fail(err, err_cap, MT8NP_ERR_INVALID, "interpolation descriptor is NULL");
    if (desc->struct_size && desc->struct_size != sizeof(MT8NPInterpDesc))
        return np_fail(err, err_cap, MT8NP_ERR_INVALID, "interpolation descriptor struct_size mismatch (%u != %zu)",
                       desc->struct_size, sizeof(MT8NPInterpDesc));
    if (desc->flags != 0) return np_fail(err, err_cap, MT8NP_ERR_INVALID, "interpolation descriptor flags must be 0 (reserved)");
    if (desc->reserved0 != 0) return np_fail(err, err_cap, MT8NP_ERR_INVALID, "interpolation descriptor reserved0 must be 0");
    if (!desc->input_width || !desc->input_height || !desc->output_width || !desc->output_height)
        return np_fail(err, err_cap, MT8NP_ERR_INVALID, "interpolation sizes must be non-zero");
    if (desc->input_width > 16384 || desc->input_height > 16384 || desc->output_width > 16384 || desc->output_height > 16384)
        return np_fail(err, err_cap, MT8NP_ERR_INVALID, "interpolation sizes exceed 16384");
    MTLPixelFormat colorPf = np_pixfmt(desc->color_format);
    MTLPixelFormat outputPf = np_pixfmt(desc->output_format);
    MTLPixelFormat depthPf = np_pixfmt(desc->depth_format);
    MTLPixelFormat motionPf = np_pixfmt(desc->motion_format);
    MTLPixelFormat uiPf = np_pixfmt(desc->ui_format ? desc->ui_format : desc->output_format);
    if (colorPf == MTLPixelFormatInvalid || outputPf == MTLPixelFormatInvalid || depthPf == MTLPixelFormatInvalid ||
        motionPf == MTLPixelFormatInvalid || uiPf == MTLPixelFormatInvalid)
        return np_fail(err, err_cap, MT8NP_ERR_UNSUPPORTED,
                       "interpolation formats invalid: color=%u output=%u depth=%u motion=%u ui=%u",
                       desc->color_format, desc->output_format, desc->depth_format, desc->motion_format,
                       desc->ui_format ? desc->ui_format : desc->output_format);
    id<MTLDevice> dev = ctx.device;
    if (![MTLFXFrameInterpolatorDescriptor supportsMetal4FX:dev])
        return np_fail(err, err_cap, MT8NP_ERR_UNSUPPORTED,
                       "MetalFX frame interpolation (Metal 4) is not supported on device '%s'", np_ns(dev.name, "?"));
    if (!ctx.compiler) {
        NSError *ce = nil;
        MTL4CompilerDescriptor *cd = [MTL4CompilerDescriptor new];
        id<MTL4Compiler> comp = nil;
        @try { comp = [dev newCompilerWithDescriptor:cd error:&ce]; } @catch (NSException *ex) { (void)ex; comp = nil; }
        if (!comp)
            return np_fail(err, err_cap, MT8NP_ERR_METAL, "MTL4Compiler unavailable: %s", np_ns(ce.localizedDescription, "error"));
        ctx.compiler = comp;
    }
    MTLFXFrameInterpolatorDescriptor *d = [MTLFXFrameInterpolatorDescriptor new];
    d.colorTextureFormat = colorPf;
    d.outputTextureFormat = outputPf;
    d.depthTextureFormat = depthPf;
    d.motionTextureFormat = motionPf;
    d.uiTextureFormat = uiPf;
    d.inputWidth = desc->input_width;
    d.inputHeight = desc->input_height;
    d.outputWidth = desc->output_width;
    d.outputHeight = desc->output_height;
    id<MTL4FXFrameInterpolator> interp = nil;
    @try {
        interp = [d newFrameInterpolatorWithDevice:dev compiler:ctx.compiler];
    } @catch (NSException *ex) {
        return np_fail(err, err_cap, MT8NP_ERR_METAL, "newFrameInterpolatorWithDevice:compiler: raised: %s",
                       np_ns(ex.reason, "exception"));
    }
    if (!interp)
        return np_fail(err, err_cap, MT8NP_ERR_METAL,
                       "MetalFX frame interpolator creation failed for %ux%u -> %ux%u (color=0x%x output=0x%x depth=0x%x motion=0x%x ui=0x%x)",
                       desc->input_width, desc->input_height, desc->output_width, desc->output_height,
                       (unsigned)colorPf, (unsigned)outputPf, (unsigned)depthPf, (unsigned)motionPf, (unsigned)uiPf);
    memset(outInfo, 0, sizeof(*outInfo));
    outInfo->struct_size = (uint32_t)sizeof(*outInfo);
    outInfo->native_metal4fx = 1;
    outInfo->color_format = desc->color_format;
    outInfo->output_format = desc->output_format;
    outInfo->depth_format = desc->depth_format;
    outInfo->motion_format = desc->motion_format;
    outInfo->ui_format = desc->ui_format ? desc->ui_format : desc->output_format;
    outInfo->input_width = (uint32_t)interp.inputWidth;
    outInfo->input_height = (uint32_t)interp.inputHeight;
    outInfo->output_width = (uint32_t)interp.outputWidth;
    outInfo->output_height = (uint32_t)interp.outputHeight;
    @try {
        outInfo->color_texture_usage = (uint32_t)interp.colorTextureUsage;
        outInfo->prev_color_texture_usage = (uint32_t)interp.colorTextureUsage;
        outInfo->depth_texture_usage = (uint32_t)interp.depthTextureUsage;
        outInfo->motion_texture_usage = (uint32_t)interp.motionTextureUsage;
        outInfo->output_texture_usage = (uint32_t)interp.outputTextureUsage;
        outInfo->ui_texture_usage = (uint32_t)interp.uiTextureUsage;
    } @catch (NSException *ex) { (void)ex; }
    snprintf(outInfo->label, sizeof(outInfo->label), "%s", (desc->label && *desc->label) ? desc->label : "metalfx-interp");
    outInfo->has_frame = 0;
    *outInterp = interp;
    return MT8NP_OK;
}

int mt8np_interp_create(MT8NPContext handle, const MT8NPInterpDesc *desc,
                        MT8NPFrameInterpolator *out, char *err, size_t err_cap) {
    np_registry_init();
    if (out) *out = NULL;
    if (!out) return np_fail(err, err_cap, MT8NP_ERR_INVALID, "mt8np_interp_create: out is NULL");
    MT8NPOContext *ctx = np_ctx_from_handle(handle, err, err_cap, "mt8np_interp_create");
    if (!ctx) return MT8NP_ERR_STATE;
    @autoreleasepool {
        id<MTL4FXFrameInterpolator> interp = nil;
        MT8NPInterpInfo info;
        memset(&info, 0, sizeof(info));
        int rc = np_interp_build(ctx, desc, &interp, &info, err, err_cap);
        if (rc != MT8NP_OK) return rc;
        MT8NPOInterp *fi = [MT8NPOInterp new];
        fi.interp = interp;
        fi.info = info;
        fi.label = [NSString stringWithUTF8String:info.label];
        fi.frameCount = 0;
        fi.resetCount = 0;
        fi.frameSet = NO;
        fi.pendingReset = NO;
        uint64_t gen = np_next_gen(ctx);
        @synchronized (ctx) {
            fi.ctx = ctx;
            [ctx.objects addObject:fi];
        }
        np_registry_add(fi, NP_KIND_INTERP, gen);
        *out = (__bridge_retained void *)fi;
        return MT8NP_OK;
    }
}

void mt8np_interp_destroy(MT8NPFrameInterpolator handle) {
    np_registry_init();
    if (!handle) return;
    MT8NPOInterp *fi = (MT8NPOInterp *)np_lookup(handle, NP_KIND_INTERP);
    if (!fi) return;
    np_destroy_interp_internal(fi);
    void *raw = handle;
    MT8NPOInterp *tmp = (__bridge_transfer MT8NPOInterp *)raw;
    (void)tmp;
}

int mt8np_interp_query(MT8NPFrameInterpolator handle, MT8NPInterpInfo *out) {
    if (!out) return MT8NP_ERR_INVALID;
    np_registry_init();
    MT8NPOInterp *fi = (MT8NPOInterp *)np_lookup(handle, NP_KIND_INTERP);
    if (!fi) return MT8NP_ERR_STATE;
    *out = fi.info;
    out->struct_size = (uint32_t)sizeof(*out);
    out->frame_count = fi.frameCount;
    out->reset_count = fi.resetCount;
    out->has_frame = fi.frameSet ? 1u : 0u;
    return MT8NP_OK;
}

static MT8NPOInterp *np_interp_from_handle(MT8NPFrameInterpolator handle, char *err, size_t cap, const char *who) {
    np_registry_init();
    if (!handle) {
        np_fail(err, cap, MT8NP_ERR_INVALID, "%s: MT8NPFrameInterpolator handle is NULL", who);
        return nil;
    }
    MT8NPOInterp *fi = (MT8NPOInterp *)np_lookup(handle, NP_KIND_INTERP);
    if (!fi) {
        np_fail(err, cap, MT8NP_ERR_STATE, "%s: invalid or destroyed MT8NPFrameInterpolator handle", who);
        return nil;
    }
    return fi;
}

int mt8np_interp_set_frame(MT8NPFrameInterpolator handle, const MT8NPInterpFrame *frame,
                           char *err, size_t err_cap) {
    MT8NPOInterp *fi = np_interp_from_handle(handle, err, err_cap, "mt8np_interp_set_frame");
    if (!fi) return MT8NP_ERR_STATE;
    if (!frame) return np_fail(err, err_cap, MT8NP_ERR_INVALID, "interpolation frame is NULL");
    if (frame->struct_size && frame->struct_size != sizeof(MT8NPInterpFrame))
        return np_fail(err, err_cap, MT8NP_ERR_INVALID, "interpolation frame struct_size mismatch (%u != %zu)",
                       frame->struct_size, sizeof(MT8NPInterpFrame));
    const uint32_t known = MT8NP_INTERP_FRAME_FLAG_RESET | MT8NP_INTERP_FRAME_FLAG_DEPTH_REVERSED |
                           MT8NP_INTERP_FRAME_FLAG_UI_COMPOSITED;
    if (frame->flags & ~known)
        return np_fail(err, err_cap, MT8NP_ERR_INVALID, "interpolation frame has unknown flags 0x%x", frame->flags & ~known);
    if (frame->reserved0 != 0) return np_fail(err, err_cap, MT8NP_ERR_INVALID, "interpolation frame reserved0 must be 0");
    if (!np_is_mtl_texture(frame->prev_color_texture) || !np_is_mtl_texture(frame->color_texture) ||
        !np_is_mtl_texture(frame->depth_texture) || !np_is_mtl_texture(frame->motion_texture) ||
        !np_is_mtl_texture(frame->output_texture))
        return np_fail(err, err_cap, MT8NP_ERR_INVALID, "interpolation frame requires prevColor, color, depth, motion and output MTLTexture objects");
    if (frame->ui_texture && !np_is_mtl_texture(frame->ui_texture))
        return np_fail(err, err_cap, MT8NP_ERR_INVALID, "interpolation frame ui_texture is not an MTLTexture");
    id<MTLTexture> outTex = (__bridge id<MTLTexture>)frame->output_texture;
    if (outTex.storageMode != MTLStorageModePrivate)
        return np_fail(err, err_cap, MT8NP_ERR_INVALID,
                       "interpolation output_texture must use MTLStorageModePrivate (got storageMode=%lu)",
                       (unsigned long)outTex.storageMode);
    id<MTL4FXFrameInterpolator> s = fi.interp;
    if (!s) return np_fail(err, err_cap, MT8NP_ERR_STATE, "frame interpolator has no native MetalFX object");
    @try {
        s.prevColorTexture = (__bridge id<MTLTexture>)frame->prev_color_texture;
        s.colorTexture = (__bridge id<MTLTexture>)frame->color_texture;
        s.depthTexture = (__bridge id<MTLTexture>)frame->depth_texture;
        s.motionTexture = (__bridge id<MTLTexture>)frame->motion_texture;
        s.outputTexture = outTex;
        s.uiTexture = frame->ui_texture ? (__bridge id<MTLTexture>)frame->ui_texture : nil;
        s.deltaTime = frame->delta_time > 0.0f ? frame->delta_time : (1.0f / 60.0f);
        s.nearPlane = frame->near_plane > 0.0f ? frame->near_plane : 0.1f;
        s.farPlane = frame->far_plane > frame->near_plane ? frame->far_plane : 1000.0f;
        s.fieldOfView = frame->field_of_view > 1.0f ? frame->field_of_view : 90.0f;
        s.aspectRatio = frame->aspect_ratio > 0.0f ? frame->aspect_ratio : 1.0f;
        float msx = frame->motion_vector_scale_x, msy = frame->motion_vector_scale_y;
        if (msx == 0.0f && msy == 0.0f) { msx = 1.0f; msy = 1.0f; }
        s.motionVectorScaleX = msx;
        s.motionVectorScaleY = msy;
        s.jitterOffsetX = frame->jitter_offset_x;
        s.jitterOffsetY = frame->jitter_offset_y;
        BOOL reset = (frame->flags & MT8NP_INTERP_FRAME_FLAG_RESET) != 0;
        s.shouldResetHistory = reset;
        s.depthReversed = (frame->flags & MT8NP_INTERP_FRAME_FLAG_DEPTH_REVERSED) != 0;
        s.uiTextureComposited = (frame->flags & MT8NP_INTERP_FRAME_FLAG_UI_COMPOSITED) != 0;
        fi.frameSet = YES;
        fi.pendingReset = reset;
        MT8NPInterpInfo inf = fi.info;
        inf.has_frame = 1;
        fi.info = inf;
    } @catch (NSException *ex) {
        return np_fail(err, err_cap, MT8NP_ERR_METAL, "MetalFX interpolation property assignment raised: %s",
                       np_ns(ex.reason, "exception"));
    }
    return MT8NP_OK;
}

int mt8np_interp_encode(MT8NPFrameInterpolator handle, void *bridged_mtl4_command_buffer,
                        char *err, size_t err_cap) {
    MT8NPOInterp *fi = np_interp_from_handle(handle, err, err_cap, "mt8np_interp_encode");
    if (!fi) return MT8NP_ERR_STATE;
    if (!bridged_mtl4_command_buffer)
        return np_fail(err, err_cap, MT8NP_ERR_INVALID, "bridged_mtl4_command_buffer is NULL");
    id cbo = (__bridge id)bridged_mtl4_command_buffer;
    if (![cbo conformsToProtocol:@protocol(MTL4CommandBuffer)])
        return np_fail(err, err_cap, MT8NP_ERR_INVALID, "bridged_mtl4_command_buffer is not an id<MTL4CommandBuffer>");
    if (!fi.frameSet)
        return np_fail(err, err_cap, MT8NP_ERR_STATE, "call mt8np_interp_set_frame before mt8np_interp_encode");
    id<MTL4FXFrameInterpolator> s = fi.interp;
    if (!s) return np_fail(err, err_cap, MT8NP_ERR_STATE, "frame interpolator has no native MetalFX object");
    @try {
        [s encodeToCommandBuffer:(__bridge id<MTL4CommandBuffer>)bridged_mtl4_command_buffer];
    } @catch (NSException *ex) {
        return np_fail(err, err_cap, MT8NP_ERR_METAL, "MetalFX interpolation encodeToCommandBuffer raised: %s",
                       np_ns(ex.reason, "exception"));
    }
    fi.frameCount++;
    if (fi.pendingReset) {
        fi.resetCount++;
        fi.pendingReset = NO;
    }
    MT8NPInterpInfo inf = fi.info;
    inf.frame_count = fi.frameCount;
    inf.reset_count = fi.resetCount;
    fi.info = inf;
    return MT8NP_OK;
}

int mt8np_interp_encode_frame(MT8NPFrameInterpolator handle, void *bridged_mtl4_command_buffer,
                              const MT8NPInterpFrame *frame, char *err, size_t err_cap) {
    int rc = mt8np_interp_set_frame(handle, frame, err, err_cap);
    if (rc != MT8NP_OK) return rc;
    return mt8np_interp_encode(handle, bridged_mtl4_command_buffer, err, err_cap);
}

void *mt8np_interp_native_interpolator(MT8NPFrameInterpolator handle) {
    MT8NPOInterp *fi = np_interp_from_handle(handle, NULL, 0, "mt8np_interp_native_interpolator");
    return (fi && fi.interp) ? (__bridge void *)fi.interp : NULL;
}
