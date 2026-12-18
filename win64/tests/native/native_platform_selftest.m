// MT8 native platform layer selftest (V14A168 B7: WSI/presentation + temporal MetalFX).
// GPU-validates MT8NativePlatform on Apple Silicon (M4 Pro, macOS 27.2):
//   * platform context standalone + attached to shared device/queue/residency
//   * format/capability queries incl. live CAMetalLayer pixelFormat probe,
//     HDR/EDR presentable formats and RGB9E5 offscreen-only classification
//   * surface from an offscreen CAMetalLayer; detached-layer acquire returns
//     NOT_READY deterministically (nextDrawable is never called / cannot hang)
//   * swapchain configuration: 1920x1080 BGRA8 / sRGB / HDR RGBA16Float, present
//     modes, colorspaces, resize/reconfigure, RGB9E5 rejection
//   * synthetic offscreen drawable pool: acquire/present/discard/pool reuse,
//     present commit with MTL4CommitFeedback + shared-event completion signal,
//     async feedback polling, resize, HDR + sRGB reconfiguration
//   * temporal MetalFX (MTL4FXTemporalScaler): 960x540 -> 1920x1080 RGBA16Float
//     creation/query/encode/readback (reset + temporal follow-up frame),
//     reconfigure to 480x270 -> 960x540, fence + native property checks,
//     auto-exposure + output-resolution-motion config, teardown live=0

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <QuartzCore/QuartzCore.h>

#include <math.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "../../runtime/native/renderer/MT8NativePlatform.h"

static int gChecks = 0;
static int gFails = 0;

static int expect(BOOL cond, const char *fmt, ...) {
    char buf[1500];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (cond) {
        printf("[MT8-NATIVE-PLATFORM] PASS %s\n", buf);
        gChecks++;
        return 1;
    }
    printf("[MT8-NATIVE-PLATFORM] FAIL %s\n", buf);
    gFails++;
    gChecks++;
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Half float helpers                                                         */
/* ------------------------------------------------------------------------- */
static float half_to_float(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) & 1u;
    uint32_t exp = (uint32_t)(h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)h & 0x3FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign << 31;
        } else {
            uint32_t e = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; e--; }
            mant &= ~0x400u;
            f = (sign << 31) | (e << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = (sign << 31) | 0x7F800000u | (mant << 13);
    } else {
        f = (sign << 31) | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, sizeof(out));
    return out;
}

static uint16_t float_to_half(float v) {
    uint32_t x;
    memcpy(&x, &v, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        mant >>= (uint32_t)(1 - exp);
        return (uint16_t)(sign | (mant >> 13));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t round = mant & 0x1FFFu;
    mant >>= 13;
    if (round > 0x1000u || (round == 0x1000u && (mant & 1u))) {
        mant++;
        if (mant == 0x400u) {
            mant = 0;
            exp++;
            if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

/* ------------------------------------------------------------------------- */
/* Metal helpers                                                              */
/* ------------------------------------------------------------------------- */
static NSMutableArray *gAllocs;     /* command allocators kept alive */
static NSMutableArray *gUploads;    /* manually managed residency allocations */

static void res_add(id<MTLResidencySet> rs, id alloc) {
    if (!rs || !alloc) return;
    [rs addAllocation:(id<MTLAllocation>)alloc];
    [rs commit];
    [gUploads addObject:alloc];
}

static void res_remove_all(id<MTLResidencySet> rs) {
    if (!rs) return;
    for (id alloc in gUploads) [rs removeAllocation:(id<MTLAllocation>)alloc];
    [rs commit];
    [gUploads removeAllObjects];
}

static id<MTLTexture> make_tex(id<MTLDevice> dev, MTLPixelFormat pf, NSUInteger w, NSUInteger h,
                               MTLTextureUsage usage, MTLStorageMode storage, NSString *label) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pf width:w height:h mipmapped:NO];
    d.usage = usage;
    d.storageMode = storage;
    id<MTLTexture> t = [dev newTextureWithDescriptor:d];
    t.label = label;
    return t;
}

static id<MTL4CommandBuffer> begin_cb(id<MTLDevice> dev, id<MTLResidencySet> rs) {
    id<MTL4CommandAllocator> a = [dev newCommandAllocator];
    [gAllocs addObject:a];
    id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
    [cb beginCommandBufferWithAllocator:a];
    if (rs) [cb useResidencySet:rs];
    return cb;
}

static BOOL submit_wait(id<MTL4CommandQueue> q, id<MTL4CommandBuffer> cb, id<MTLSharedEvent> ev, uint64_t value,
                        double *outStart, double *outEnd, NSString **outMsg) {
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    __block double gs = 0, ge = 0;
    __block BOOL hasErr = NO;
    __block NSString *msg = nil;
    MTL4CommitOptions *co = [MTL4CommitOptions new];
    [co addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
        gs = fb.GPUStartTime;
        ge = fb.GPUEndTime;
        if (fb.error) { hasErr = YES; msg = fb.error.localizedDescription; }
        dispatch_semaphore_signal(sem);
    }];
    id<MTL4CommandBuffer> bufs[1] = { cb };
    @try {
        [q commit:bufs count:1 options:co];
    } @catch (NSException *ex) {
        if (outMsg) *outMsg = ex.reason;
        return NO;
    }
    if (ev) {
        @try { [q signalEvent:ev value:value]; } @catch (NSException *ex) { if (outMsg) *outMsg = ex.reason; return NO; }
    }
    long w = dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, (int64_t)20 * NSEC_PER_SEC));
    BOOL evOk = YES;
    if (ev) evOk = [ev waitUntilSignaledValue:value timeoutMS:20000];
    if (outStart) *outStart = gs;
    if (outEnd) *outEnd = ge;
    if (outMsg) *outMsg = msg;
    return (w == 0) && evOk && !hasErr;
}

static void enc_queue_barrier(id<MTL4ComputeCommandEncoder> enc) {
    [enc barrierAfterQueueStages:(MTLStageVertex | MTLStageFragment | MTLStageDispatch | MTLStageBlit)
                    beforeStages:MTLStageBlit
               visibilityOptions:MTL4VisibilityOptionDevice];
}

static void enc_upload(id<MTL4ComputeCommandEncoder> enc, id<MTLBuffer> b, NSUInteger bpr, NSUInteger w, NSUInteger h, id<MTLTexture> t) {
    [enc copyFromBuffer:b sourceOffset:0 sourceBytesPerRow:bpr sourceBytesPerImage:bpr * h
             sourceSize:MTLSizeMake(w, h, 1) toTexture:t destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
}

static void enc_readback(id<MTL4ComputeCommandEncoder> enc, id<MTLTexture> t, id<MTLBuffer> b, NSUInteger bpr, NSUInteger w, NSUInteger h) {
    [enc copyFromTexture:t sourceSlice:0 sourceLevel:0
             sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1)
                 toBuffer:b destinationOffset:0 destinationBytesPerRow:bpr destinationBytesPerImage:bpr * h options:MTLBlitOptionNone];
}

/* RGBA16Float frame statistics. */
typedef struct {
    int nonzero;
    int nonuniform;
    double meanR, meanG, meanB, meanA;
    float minR, maxR;
} ImgStats;

static void analyze_rgba16f(const uint16_t *pix, uint32_t w, uint32_t h, ImgStats *out) {
    memset(out, 0, sizeof(*out));
    double sr = 0, sg = 0, sb = 0, sa = 0;
    float minR = 1e9f, maxR = -1e9f;
    int nz = 0, nonuni = 0;
    uint16_t first[4] = { pix[0], pix[1], pix[2], pix[3] };
    size_t n = (size_t)w * (size_t)h;
    for (size_t i = 0; i < n; i++) {
        const uint16_t *p = pix + i * 4;
        float r = half_to_float(p[0]), g = half_to_float(p[1]), b = half_to_float(p[2]), a = half_to_float(p[3]);
        if (r != 0.0f || g != 0.0f || b != 0.0f) nz++;
        if (p[0] != first[0] || p[1] != first[1] || p[2] != first[2]) nonuni++;
        if (r < minR) minR = r;
        if (r > maxR) maxR = r;
        sr += r; sg += g; sb += b; sa += a;
    }
    out->nonzero = nz;
    out->nonuniform = nonuni;
    out->meanR = sr / (double)n;
    out->meanG = sg / (double)n;
    out->meanB = sb / (double)n;
    out->meanA = sa / (double)n;
    out->minR = minR;
    out->maxR = maxR;
}

static BOOL img_looks_right(const ImgStats *s, uint32_t w, uint32_t h) {
    size_t n = (size_t)w * (size_t)h;
    return (s->nonzero > (int)(n * 90 / 100)) && (s->nonuniform > (int)(n / 20)) &&
           s->meanR > 0.25 && s->meanR < 0.65 && s->meanG > 0.25 && s->meanG < 0.65 &&
           s->meanB > 0.30 && s->meanB < 0.80 && s->meanA > 0.8 && s->meanA < 1.2;
}

/* Fill RGBA16Float upload buffer with a smooth gradient + block checker pattern. */
static void fill_rgba16f_gradient(uint16_t *dst, uint32_t w, uint32_t h) {
    uint32_t bw = w / 8 ? w / 8 : 1, bh = h / 6 ? h / 6 : 1;
    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            float fx = (float)x / (float)(w > 1 ? w - 1 : 1);
            float fy = (float)y / (float)(h > 1 ? h - 1 : 1);
            int checker = (((x / bw) ^ (y / bh)) & 1);
            uint16_t *p = dst + ((size_t)y * w + x) * 4;
            p[0] = float_to_half(0.15f + 0.6f * fx);
            p[1] = float_to_half(0.20f + 0.5f * fy);
            p[2] = float_to_half(checker ? 0.85f : 0.25f);
            p[3] = float_to_half(1.0f);
        }
    }
}

static int run_selftest(void) {
    char err[1024];
    err[0] = 0;
    gAllocs = [NSMutableArray new];
    gUploads = [NSMutableArray new];

    /* ================================================================== */
    /* 1. Standalone context + capability/format queries                   */
    /* ================================================================== */
    {
        MT8NPContext solo = NULL;
        int rc = mt8np_context_create_standalone(&solo, err, sizeof(err));
        if (!expect(rc == MT8NP_OK && solo != NULL, "standalone platform context created (rc=%d%s%s)", rc, rc ? " err=" : "", rc ? err : ""))
            return 1;
        MT8NPContextInfo info;
        memset(&info, 0, sizeof(info));
        rc = mt8np_context_info(solo, &info);
        expect(rc == MT8NP_OK && info.owns_device == 1 && info.queue_attached == 0 && info.shared_residency == 0 &&
                   info.metal4 == 1 && info.device_name[0] != 0 && info.supports_metalfx_temporal == 1 &&
                   info.supports_metalfx_temporal4 == 1,
               "standalone ctx info: device='%s' metal4=%u owns_device=%u temporal=%u temporal4=%u spatial4=%u hdr_drawable=%u",
               info.device_name, info.metal4, info.owns_device, info.supports_metalfx_temporal,
               info.supports_metalfx_temporal4, info.supports_metalfx_spatial4, info.hdr_drawable_supported);
        expect(mt8np_context_mtl_device(solo) != NULL && mt8np_context_mtl4_queue(solo) == NULL,
               "standalone ctx exposes bridged MTLDevice=%p and no implicit MTL4CommandQueue", mt8np_context_mtl_device(solo));

        MT8NPFormatCaps caps[MT8NP_FORMAT_MAX];
        memset(caps, 0, sizeof(caps));
        uint32_t count = 0;
        rc = mt8np_query_formats(solo, caps, MT8NP_FORMAT_MAX, &count);
        uint32_t *found = NULL;
        (void)found;
        int idxGradient = 0;
        for (uint32_t i = 0; i < count && i < MT8NP_FORMAT_MAX; i++) {
            char label[64];
            snprintf(label, sizeof(label), "[%s]", caps[i].name);
            if (caps[i].format == MT8NP_FMT_RGBA16_FLOAT) idxGradient = (int)i;
        }
        expect(rc == MT8NP_OK && count == (uint32_t)(MT8NP_FMT_COUNT - 1) && idxGradient >= 0,
               "query_formats enumerates %u MT8NPFormat entries", count);
        MT8NPCaps npc;
        memset(&npc, 0, sizeof(npc));
        rc = mt8np_query_caps(solo, &npc, err, sizeof(err));
        printf("[MT8-NATIVE-PLATFORM] INFO caps: %s | present_modes=%u (MAILBOX/FIFO_RELAXED approximated=%u/%u) formats=%u metal4=%u temporal=%u temporal4=%u spatial4=%u "
               "temporal_scale[min=%.3f max=%.3f] out_res_motion=%u jittered_motion=%u rgb9e5_offscreen=%u edr=%u\n",
               npc.probe_summary, npc.present_mode_count, npc.present_mode_approximated[2], npc.present_mode_approximated[3],
               npc.format_count, npc.metal4, npc.supports_metalfx_temporal, npc.supports_metalfx_temporal4, npc.supports_metalfx_spatial4,
               npc.temporal_input_content_min_scale, npc.temporal_input_content_max_scale, npc.temporal_output_res_motion_supported,
               npc.temporal_jittered_motion_supported, npc.rgb9e5_offscreen_renderable, npc.supports_edr);
        expect(rc == MT8NP_OK && npc.struct_size == sizeof(npc) && npc.format_count == count && npc.min_drawable_count == 2 &&
                   npc.max_drawable_count == 3 && npc.present_mode_count == 4 && npc.present_modes[0] == MT8NP_PRESENT_MODE_FIFO &&
                   npc.present_modes[1] == MT8NP_PRESENT_MODE_IMMEDIATE && npc.present_modes[2] == MT8NP_PRESENT_MODE_MAILBOX &&
                   npc.present_mode_approximated[0] == 0 && npc.present_mode_approximated[1] == 0 &&
                   npc.present_mode_approximated[2] == 1 && npc.present_mode_approximated[3] == 1 &&
                   npc.probe_summary[0] != 0 && npc.metal4 == 1 && npc.supports_metalfx_temporal == 1 &&
                   npc.supports_metalfx_temporal4 == 1 && npc.temporal_input_content_max_scale > 0.0f,
               "caps: present modes FIFO/IMMEDIATE/MAILBOX(approx)/FIFO_RELAXED(approx), drawables 2..3, Metal4=%u, temporal=%u/%u, temporal scale range %.3f..%.3f",
               npc.metal4, npc.supports_metalfx_temporal, npc.supports_metalfx_temporal4,
               npc.temporal_input_content_min_scale, npc.temporal_input_content_max_scale);
        /* Format classification checks. */
        MT8NPFormatCaps fc;
        int rc9 = mt8np_format_caps(MT8NP_FMT_RGB9E5_FLOAT, &fc);
        BOOL rgb9e5ok = (rc9 == MT8NP_OK && fc.rgb9e5_class == 1 && fc.presentable == 0 && fc.hdr_linear == 0 &&
                         strcmp(fc.name, "RGB9E5Float") == 0 && fc.native_format == (uint32_t)MTLPixelFormatRGB9E5Float &&
                         mt8np_format_is_rgb9e5(MT8NP_FMT_RGB9E5_FLOAT) == 1 && mt8np_format_is_presentable(MT8NP_FMT_RGB9E5_FLOAT) == 0 &&
                         mt8np_format_native(MT8NP_FMT_RGB9E5_FLOAT) == (uint32_t)MTLPixelFormatRGB9E5Float);
        int rch = mt8np_format_caps(MT8NP_FMT_RGBA16_FLOAT, &fc);
        BOOL hdrok = (rch == MT8NP_OK && fc.hdr_linear == 1 && fc.presentable == 1 && fc.srgb == 0 && fc.color_renderable == 1 &&
                      mt8np_format_is_hdr_linear(MT8NP_FMT_RGBA16_FLOAT) == 1 && mt8np_format_is_presentable(MT8NP_FMT_RGBA16_FLOAT) == 1);
        int rcb = mt8np_format_caps(MT8NP_FMT_BGRA8_UNORM_SRGB, &fc);
        BOOL srgbb = (rcb == MT8NP_OK && fc.srgb == 1 && fc.presentable == 1 && fc.hdr_linear == 0 &&
                      mt8np_format_from_native((uint32_t)MTLPixelFormatBGRA8Unorm_sRGB) == MT8NP_FMT_BGRA8_UNORM_SRGB &&
                      mt8np_format_from_native(0xDEADu) == MT8NP_FMT_UNDEFINED);
        expect(rgb9e5ok && hdrok && srgbb,
               "format classification: RGB9E5 offscreen-only/never presentable (native=%u), RGBA16Float linear HDR presentable=%u, BGRA8_sRGB srgb=%u presentable=%u, from_native round-trip ok",
               (unsigned)mt8np_format_native(MT8NP_FMT_RGB9E5_FLOAT), fc.presentable, fc.srgb, fc.presentable);
        expect(strcmp(mt8np_format_name(MT8NP_FMT_BGRA8_UNORM), "BGRA8Unorm") == 0 &&
                   strcmp(mt8np_format_name((MT8NPFormat)999), "Undefined") == 0 && mt8np_format_caps((MT8NPFormat)999, &fc) == MT8NP_ERR_NOT_FOUND,
               "format_name helpers (BGRA8Unorm, unknown -> Undefined)");
        uint32_t tAvail = 0, t4Avail = 0;
        int arc = mt8np_metalfx_temporal_available(solo, &tAvail, &t4Avail);
        expect(arc == MT8NP_OK && tAvail == 1 && t4Avail == 1 && info.supports_edr == npc.supports_edr,
               "metalfx_temporal_available: device=%u metal4fx=%u (caps edr=%u)", tAvail, t4Avail, npc.supports_edr);
        mt8np_context_destroy(solo);
    }

    /* ================================================================== */
    /* 2. Shared context (device + queue + residency from renderer)        */
    /* ================================================================== */
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTL4CommandQueue> queue = dev ? [dev newMTL4CommandQueue] : nil;
    NSError *rse = nil;
    id<MTLResidencySet> rs = dev ? [dev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&rse] : nil;
    if (!dev || !queue || !rs) {
        expect(NO, "Metal 4 device/queue/residency unavailable");
        return 1;
    }
    [queue addResidencySet:rs];
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    uint64_t evVal = 0;
    MT8NPContextDesc cd;
    memset(&cd, 0, sizeof(cd));
    cd.struct_size = (uint32_t)sizeof(cd);
    cd.flags = MT8NP_CONTEXT_ATTACH_DEVICE | MT8NP_CONTEXT_ATTACH_QUEUE | MT8NP_CONTEXT_SHARED_RESIDENCY;
    cd.device = (__bridge void *)dev;
    cd.queue = (__bridge void *)queue;
    cd.residency_set = (__bridge void *)rs;
    cd.label = "platform-selftest-shared";
    MT8NPContext np = NULL;
    int rc = mt8np_context_create(&np, &cd, err, sizeof(err));
    if (!expect(rc == MT8NP_OK && np != NULL && ev != nil, "shared platform context created from bridged device/queue/residency (rc=%d%s%s)",
                rc, rc ? " err=" : "", rc ? err : ""))
        return 1;
    {
        MT8NPContextInfo info;
        memset(&info, 0, sizeof(info));
        mt8np_context_info(np, &info);
        expect(info.owns_device == 0 && info.queue_attached == 1 && info.shared_residency == 1 &&
                   mt8np_context_mtl_device(np) == (__bridge void *)dev && mt8np_context_mtl4_queue(np) == (__bridge void *)queue &&
                   strcmp(info.label, "platform-selftest-shared") == 0,
               "shared ctx info: owns_device=%u queue_attached=%u shared_residency=%u bridged device/queue accessors match",
               info.owns_device, info.queue_attached, info.shared_residency);
    }

    /* ================================================================== */
    /* 3. Surface + real-detached-layer swapchain configuration            */
    /* ================================================================== */
    CAMetalLayer *layer = [CAMetalLayer layer];
    if (!expect(layer != nil, "CAMetalLayer created offscreen (no window/view attached)"))
        return 1;
    MT8NPSurface surf = NULL;
    rc = mt8np_surface_create_from_layer(np, (__bridge void *)layer, "offscreen-layer", &surf, err, sizeof(err));
    if (!expect(rc == MT8NP_OK && surf != NULL, "surface created from bridged offscreen CAMetalLayer (rc=%d%s%s)", rc, rc ? " err=" : "", rc ? err : ""))
        return 1;
    {
        MT8NPSurfaceInfo si;
        memset(&si, 0, sizeof(si));
        int qrc = mt8np_surface_query(surf, &si);
        expect(qrc == MT8NP_OK && si.attached == 0 && layer.device == dev && si.framebuffer_only == 1 && si.opaque == 1 &&
                   si.allows_next_drawable_timeout == 1 && si.wants_edr == 0 && si.has_edr_metadata == 0 && strcmp(si.label, "offscreen-layer") == 0,
               "surface info (detached offscreen layer): attached=%u framebuffer_only=%u opaque=%u timeout=%u label='%s'",
               si.attached, si.framebuffer_only, si.opaque, si.allows_next_drawable_timeout, si.label);
        /* Surface validation negatives. */
        MT8NPSurface bad = NULL;
        int b1 = mt8np_surface_create_from_layer(np, NULL, "null-layer", &bad, err, sizeof(err));
        NSObject *notALayer = [NSObject new];
        int b2 = mt8np_surface_create_from_layer(np, (__bridge void *)notALayer, "bad-layer", &bad, err, sizeof(err));
        int b3 = mt8np_surface_create_from_layer((MT8NPContext)surf, (__bridge void *)layer, "bad-ctx", &bad, err, sizeof(err));
        MT8NPSurfaceInfo bi;
        int b4 = mt8np_surface_query((MT8NPSurface)np, &bi);
        expect(b1 == MT8NP_ERR_INVALID && b2 == MT8NP_ERR_INVALID && b3 == MT8NP_ERR_STATE && b4 == MT8NP_ERR_STATE && bad == NULL,
               "surface validation: NULL layer rc=%d, non-CAMetalLayer rc=%d, wrong-kind ctx rc=%d, wrong-kind surface query rc=%d", b1, b2, b3, b4);
    }

    MT8NPSwapchain scReal = NULL;
    MT8NPSwapchainDesc sdd;
    memset(&sdd, 0, sizeof(sdd));
    sdd.struct_size = (uint32_t)sizeof(sdd);
    sdd.width = 1920;
    sdd.height = 1080;
    sdd.format = MT8NP_FMT_BGRA8_UNORM;
    sdd.image_count = 3;
    sdd.present_mode = MT8NP_PRESENT_MODE_FIFO;
    sdd.display_sync = MT8NP_DISPLAY_SYNC_AUTO;
    sdd.colorspace = MT8NP_COLORSPACE_DEFAULT;
    sdd.label = "real-config-1080p";
    rc = mt8np_swapchain_create(surf, &sdd, &scReal, err, sizeof(err));
    if (!expect(rc == MT8NP_OK && scReal != NULL, "swapchain created 1920x1080 BGRA8Unorm image_count=3 FIFO on offscreen layer (rc=%d%s%s)",
                rc, rc ? " err=" : "", rc ? err : ""))
        return 1;
    {
        MT8NPSwapchainInfo qi;
        memset(&qi, 0, sizeof(qi));
        int qrc = mt8np_swapchain_query(scReal, &qi);
        expect(qrc == MT8NP_OK && qi.width == 1920 && qi.height == 1080 && qi.format == MT8NP_FMT_BGRA8_UNORM &&
                   qi.native_pixel_format == (uint32_t)MTLPixelFormatBGRA8Unorm && qi.image_count == 3 &&
                   qi.present_mode == MT8NP_PRESENT_MODE_FIFO && qi.display_sync_enabled == 1 && qi.present_mode_approximated == 0 &&
                   qi.offscreen_test == 0 && qi.hdr_edr == 0 && qi.srgb == 0 && qi.rgb9e5_safe == 1 && qi.attached == 0 &&
                   qi.in_flight == 0 && layer.pixelFormat == MTLPixelFormatBGRA8Unorm &&
                   (uint32_t)layer.drawableSize.width == 1920 && (uint32_t)layer.drawableSize.height == 1080 &&
                   layer.maximumDrawableCount == 3 && layer.displaySyncEnabled == YES && layer.allowsNextDrawableTimeout == YES &&
                   layer.framebufferOnly == YES,
               "swapchain config applied to layer: 1920x1080 pixelFormat=%u(80=BGRA8Unorm) drawables=%lu displaySync=%d timeout=YES rgb9e5_safe=%u attached=%u",
               qi.native_pixel_format, (unsigned long)layer.maximumDrawableCount, layer.displaySyncEnabled, qi.rgb9e5_safe, qi.attached);
        /* Detached-layer acquire must return NOT_READY immediately (never call nextDrawable). */
        MT8NPSwapchainImage img;
        memset(&img, 0, sizeof(img));
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        int arcq = mt8np_swapchain_acquire_next_image(scReal, 1000, &img, err, sizeof(err));
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double ms = (t1.tv_sec - t0.tv_sec) * 1000.0 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
        int arc2 = mt8np_swapchain_acquire_next_image(scReal, 1000, &img, err, sizeof(err));
        MT8NPSwapchainInfo qi2;
        memset(&qi2, 0, sizeof(qi2));
        mt8np_swapchain_query(scReal, &qi2);
        expect(arcq == MT8NP_NOT_READY && arc2 == MT8NP_NOT_READY && ms < 250.0 && qi2.acquire_unavailable == 2 &&
                   qi2.in_flight == 0 && qi2.acquire_count == 0 && img.mtl_texture == NULL,
               "detached CAMetalLayer acquire returns NOT_READY deterministically without calling nextDrawable (rc=%d took %.3f ms, unavailable=%u, in_flight=%u)",
               arcq, ms, qi2.acquire_unavailable, qi2.in_flight);
        MT8NPPresentResult pr;
        MT8NPPresentOptions po;
        memset(&po, 0, sizeof(po));
        int p1 = mt8np_swapchain_present(scReal, NULL, &po, &pr, err, sizeof(err));
        int d1 = mt8np_swapchain_discard_acquired(scReal, err, sizeof(err));
        expect(p1 == MT8NP_ERR_INVALID && d1 == MT8NP_ERR_STATE, "present NULL image rejected rc=%d; discard with nothing in flight rejected rc=%d", p1, d1);
    }
    /* Swapchain descriptor validation. */
    {
        MT8NPSwapchain bad = NULL;
        MT8NPSwapchainDesc d = sdd;
        d.format = MT8NP_FMT_RGB9E5_FLOAT;
        int v1 = mt8np_swapchain_create(surf, &d, &bad, err, sizeof(err));
        char rgbMsg[256];
        snprintf(rgbMsg, sizeof(rgbMsg), "%s", err);
        d = sdd; d.image_count = 1;
        int v2 = mt8np_swapchain_create(surf, &d, &bad, err, sizeof(err));
        d = sdd; d.image_count = 4;
        int v3 = mt8np_swapchain_create(surf, &d, &bad, err, sizeof(err));
        d = sdd; d.width = 0;
        int v4 = mt8np_swapchain_create(surf, &d, &bad, err, sizeof(err));
        d = sdd; d.format = MT8NP_FMT_UNDEFINED;
        int v5 = mt8np_swapchain_create(surf, &d, &bad, err, sizeof(err));
        d = sdd; d.format = MT8NP_FMT_DEPTH32_FLOAT;
        int v6 = mt8np_swapchain_create(surf, &d, &bad, err, sizeof(err));
        d = sdd; d.present_mode = 9;
        int v7 = mt8np_swapchain_create(surf, &d, &bad, err, sizeof(err));
        d = sdd; d.display_sync = 3;
        int v8 = mt8np_swapchain_create(surf, &d, &bad, err, sizeof(err));
        d = sdd; d.colorspace = 9;
        int v9 = mt8np_swapchain_create(surf, &d, &bad, err, sizeof(err));
        d = sdd; d.flags = 0x80000000u;
        int v10 = mt8np_swapchain_create(surf, &d, &bad, err, sizeof(err));
        expect(v1 == MT8NP_ERR_UNSUPPORTED && v2 == MT8NP_ERR_INVALID && v3 == MT8NP_ERR_INVALID && v4 == MT8NP_ERR_INVALID &&
                   v5 == MT8NP_ERR_INVALID && v6 == MT8NP_ERR_UNSUPPORTED && v7 == MT8NP_ERR_INVALID && v8 == MT8NP_ERR_INVALID &&
                   v9 == MT8NP_ERR_INVALID && v10 == MT8NP_ERR_INVALID && bad == NULL && strstr(rgbMsg, "RGB9E5") != NULL,
               "swapchain validation: RGB9E5 rejected rc=%d ('RGB9E5-safe' message), image_count 1/4 rc=%d/%d, width 0 rc=%d, undefined/depth format rc=%d/%d, present_mode rc=%d, display_sync rc=%d, colorspace rc=%d, flags rc=%d",
               v1, v2, v3, v4, v5, v6, v7, v8, v9, v10);
    }
    /* Reconfigure real config to HDR RGBA16Float + EDR + linear colorspace, then resize, then sRGB. */
    {
        MT8NPSwapchainDesc d = sdd;
        d.format = MT8NP_FMT_RGBA16_FLOAT;
        d.flags = MT8NP_SWAPCHAIN_FLAG_HDR_EDR;
        d.present_mode = MT8NP_PRESENT_MODE_IMMEDIATE;
        d.colorspace = MT8NP_COLORSPACE_EXTENDED_LINEAR_SRGB;
        d.label = "real-config-hdr";
        int rrc = mt8np_swapchain_reconfigure(scReal, &d, err, sizeof(err));
        MT8NPSwapchainInfo qi;
        memset(&qi, 0, sizeof(qi));
        mt8np_swapchain_query(scReal, &qi);
        expect(rrc == MT8NP_OK && qi.format == MT8NP_FMT_RGBA16_FLOAT && qi.native_pixel_format == (uint32_t)MTLPixelFormatRGBA16Float &&
                   qi.flags == MT8NP_SWAPCHAIN_FLAG_HDR_EDR && qi.hdr_edr == 1 && qi.display_sync_enabled == 0 &&
                   qi.colorspace == MT8NP_COLORSPACE_EXTENDED_LINEAR_SRGB && qi.rgb9e5_safe == 1 && qi.reconfigure_count == 1 &&
                   layer.pixelFormat == MTLPixelFormatRGBA16Float && layer.wantsExtendedDynamicRangeContent == YES &&
                   layer.displaySyncEnabled == NO && layer.colorspace != NULL,
               "reconfigure HDR 1920x1080 RGBA16Float + HDR_EDR + EXTENDED_LINEAR_SRGB colorspace + IMMEDIATE: pixelFormat=%u wantsEDR=%d displaySync=%d colorspace=%s",
               qi.native_pixel_format, layer.wantsExtendedDynamicRangeContent, layer.displaySyncEnabled,
               layer.colorspace ? "set" : "nil");
        int rz = mt8np_swapchain_resize(scReal, 1280, 720, err, sizeof(err));
        MT8NPSwapchainInfo qi2;
        memset(&qi2, 0, sizeof(qi2));
        mt8np_swapchain_query(scReal, &qi2);
        expect(rz == MT8NP_OK && qi2.width == 1280 && qi2.height == 720 && qi2.resize_count == 1 &&
                   (uint32_t)layer.drawableSize.width == 1280 && (uint32_t)layer.drawableSize.height == 720 && qi2.format == MT8NP_FMT_RGBA16_FLOAT,
               "resize to 1280x720: query=%ux%u layer.drawableSize=%ux%u resize_count=%u",
               qi2.width, qi2.height, (uint32_t)layer.drawableSize.width, (uint32_t)layer.drawableSize.height, qi2.resize_count);
        MT8NPSwapchainDesc d2 = sdd;
        d2.width = 1920; d2.height = 1080;
        d2.format = MT8NP_FMT_BGRA8_UNORM_SRGB;
        d2.present_mode = MT8NP_PRESENT_MODE_FIFO;
        d2.colorspace = MT8NP_COLORSPACE_SRGB;
        d2.label = "real-config-srgb";
        int rrc2 = mt8np_swapchain_reconfigure(scReal, &d2, err, sizeof(err));
        MT8NPSwapchainInfo qi3;
        memset(&qi3, 0, sizeof(qi3));
        mt8np_swapchain_query(scReal, &qi3);
        expect(rrc2 == MT8NP_OK && qi3.width == 1920 && qi3.height == 1080 && qi3.format == MT8NP_FMT_BGRA8_UNORM_SRGB &&
                   qi3.srgb == 1 && qi3.hdr_edr == 0 && qi3.display_sync_enabled == 1 && qi3.reconfigure_count == 2 &&
                   layer.pixelFormat == MTLPixelFormatBGRA8Unorm_sRGB && layer.wantsExtendedDynamicRangeContent == NO &&
                   layer.displaySyncEnabled == YES && layer.colorspace != NULL,
               "reconfigure sRGB 1920x1080 BGRA8Unorm_sRGB + SRGB colorspace + FIFO: srgb=%u hdr=%u displaySync=%d",
               qi3.srgb, qi3.hdr_edr, layer.displaySyncEnabled);
        /* RGB9E5 reconfigure must fail and leave configuration intact. */
        MT8NPSwapchainDesc d9 = sdd;
        d9.format = MT8NP_FMT_RGB9E5_FLOAT;
        int rrc9 = mt8np_swapchain_reconfigure(scReal, &d9, err, sizeof(err));
        MT8NPSwapchainInfo qi4;
        memset(&qi4, 0, sizeof(qi4));
        mt8np_swapchain_query(scReal, &qi4);
        expect(rrc9 == MT8NP_ERR_UNSUPPORTED && qi4.format == MT8NP_FMT_BGRA8_UNORM_SRGB && qi4.width == 1920 && qi4.height == 1080,
               "RGB9E5 reconfigure rejected rc=%d and previous configuration preserved (format=%s)",
               rrc9, mt8np_format_name((MT8NPFormat)qi4.format));
    }

    /* ================================================================== */
    /* 387. Synthetic offscreen drawable pool: acquire/present/discard      */
    /* ================================================================== */
    MT8NPSwapchain scSyn = NULL;
    {
        MT8NPSwapchainDesc d = sdd;
        d.flags = MT8NP_SWAPCHAIN_FLAG_OFFSCREEN_TEST;
        d.width = 1920; d.height = 1080;
        d.format = MT8NP_FMT_BGRA8_UNORM;
        d.label = "synthetic-1080p";
        int crc = mt8np_swapchain_create(surf, &d, &scSyn, err, sizeof(err));
        if (!expect(crc == MT8NP_OK && scSyn != NULL, "synthetic offscreen swapchain created (OFFSCREEN_TEST, 1920x1080 BGRA8Unorm, pool 3) rc=%d", crc))
            return 1;
        MT8NPSwapchainInfo qi;
        memset(&qi, 0, sizeof(qi));
        mt8np_swapchain_query(scSyn, &qi);
        expect(qi.offscreen_test == 1 && qi.width == 1920 && qi.height == 1080 && qi.image_count == 3 && qi.rgb9e5_safe == 1,
               "synthetic swapchain info: offscreen_test=%u size=%ux%u image_count=%u rgb9e5_safe=%u",
               qi.offscreen_test, qi.width, qi.height, qi.image_count, qi.rgb9e5_safe);
        MT8NPSwapchainImage img;
        memset(&img, 0, sizeof(img));
        int arc = mt8np_swapchain_acquire_next_image(scSyn, 1000, &img, err, sizeof(err));
        id<MTLTexture> t0 = img.mtl_texture ? (__bridge id<MTLTexture>)img.mtl_texture : nil;
        expect(arc == MT8NP_OK && img.synthetic == 1 && img.mtl_drawable == NULL && t0 != nil &&
                   img.width == 1920 && img.height == 1080 && img.format == MT8NP_FMT_BGRA8_UNORM && img.first_use == 1 &&
                   img.pool_index == 0 && img.acquire_serial == 1 &&
                   t0.pixelFormat == MTLPixelFormatBGRA8Unorm && t0.width == 1920 && t0.height == 1080 &&
                   t0.storageMode == MTLStorageModePrivate && (t0.usage & MTLTextureUsageRenderTarget) != 0,
               "synthetic acquire #1: pool_index=%u first_use=%u texture=%lux%lu pixelFormat=%lu usage=0x%lx serial=%llu (no synthetic nextDrawable / no window)",
               img.pool_index, img.first_use, (unsigned long)t0.width, (unsigned long)t0.height,
               (unsigned long)t0.pixelFormat, (unsigned long)t0.usage, (unsigned long long)img.acquire_serial);
        /* Acquire/resize while in flight must fail; present with NULL opts succeeds. */
        MT8NPSwapchainImage img2;
        int a2 = mt8np_swapchain_acquire_next_image(scSyn, 1000, &img2, err, sizeof(err));
        int r2 = mt8np_swapchain_resize(scSyn, 1280, 720, err, sizeof(err));
        MT8NPPresentResult pr;
        MT8NPPresentOptions po;
        memset(&po, 0, sizeof(po));
        int prc = mt8np_swapchain_present(scSyn, &img, &po, &pr, err, sizeof(err));
        expect(a2 == MT8NP_ERR_STATE && r2 == MT8NP_ERR_STATE && prc == MT8NP_OK &&
                   pr.flags == MT8NP_PRESENT_RESULT_SYNTHETIC && pr.present_serial == 1 && pr.acquire_serial == 1 &&
                   pr.signal_value == 0 && pr.drawable_count == 3 && pr.message[0] == 0,
               "synthetic present #1 (no queue needed): flags=0x%x present_serial=%llu acquire_serial=%llu; second acquire rc=%d and resize-in-flight rc=%d rejected",
               pr.flags, (unsigned long long)pr.present_serial, (unsigned long long)pr.acquire_serial, a2, r2);
        /* Re-acquire pool slots, discard, and reuse detection. */
        memset(&img, 0, sizeof(img));
        int a3 = mt8np_swapchain_acquire_next_image(scSyn, 1000, &img, err, sizeof(err));
        int drc = mt8np_swapchain_discard_acquired(scSyn, err, sizeof(err));
        MT8NPSwapchainInfo qi2;
        memset(&qi2, 0, sizeof(qi2));
        mt8np_swapchain_query(scSyn, &qi2);
        expect(a3 == MT8NP_OK && img.pool_index == 1 && img.first_use == 1 && drc == MT8NP_OK &&
                   qi2.in_flight == 0 && qi2.discard_count == 1 && qi2.acquire_count == 2 && qi2.present_count == 1,
               "synthetic acquire #2 pool_index=%u first_use=%u then discard -> in_flight=%u discard_count=%u", img.pool_index, img.first_use, qi2.in_flight, qi2.discard_count);
        /* Acquire #3 (pool slot 2) + present #2, then acquire #4 (slot 0 reuse -> first_use=0). */
        memset(&po, 0, sizeof(po));
        memset(&img, 0, sizeof(img));
        int a4 = mt8np_swapchain_acquire_next_image(scSyn, 1000, &img, err, sizeof(err));
        uint32_t idxSlot2 = img.pool_index; uint32_t first2 = img.first_use; uint64_t serAcq3 = img.acquire_serial;
        int prc3 = mt8np_swapchain_present(scSyn, &img, &po, &pr, err, sizeof(err));
        memset(&img, 0, sizeof(img));
        int a5 = mt8np_swapchain_acquire_next_image(scSyn, 1000, &img, err, sizeof(err));
        expect(prc3 == MT8NP_OK && a4 == MT8NP_OK && idxSlot2 == 2 && first2 == 1 && serAcq3 == 3 &&
                   a5 == MT8NP_OK && img.pool_index == 0 && img.first_use == 0 && img.acquire_serial == 4 &&
                   pr.present_serial == 2 && pr.acquire_serial == 3,
               "synthetic pool rotation: acquire #3 pool_index=%u first_use=%u presented (present_serial 2, acquire_serial 3), acquire #4 reused pool_index=%u first_use=%u (acquire_serial=%llu)",
               idxSlot2, first2, img.pool_index, img.first_use, (unsigned long long)img.acquire_serial);

        /* Present #3 (acquire #4): commit caller's ended MTL4CommandBuffer with WAIT_FEEDBACK and signal shared event. */
        id<MTLBuffer> testBuf = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        testBuf.label = @"present-test-buffer";
        res_add(rs, testBuf);
        memset(testBuf.contents, 0, 4096);
        id<MTL4CommandBuffer> cb = begin_cb(dev, rs);
        id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc fillBuffer:testBuf range:NSMakeRange(0, 1024) value:0x5A];
        [enc endEncoding];
        [cb endCommandBuffer];
        MT8NPPresentOptions poF;
        memset(&poF, 0, sizeof(poF));
        poF.struct_size = (uint32_t)sizeof(poF);
        poF.flags = MT8NP_PRESENT_FLAG_WAIT_FEEDBACK;
        poF.bridged_queue = (__bridge void *)queue;
        poF.bridged_command_buffer = (__bridge void *)cb;
        poF.bridged_signal_event = (__bridge void *)ev;
        poF.signal_value = 0; /* => present_serial (3) */
        poF.timeout_ms = 5000;
        MT8NPPresentResult prF;
        int prcF = mt8np_swapchain_present(scSyn, &img, &poF, &prF, err, sizeof(err));
        BOOL evOk = [ev waitUntilSignaledValue:prF.signal_value timeoutMS:10000];
        const uint8_t *tb = (const uint8_t *)testBuf.contents;
        BOOL bufOk = YES;
        for (int i = 0; i < 1024; i++) if (tb[i] != 0x5A) { bufOk = NO; break; }
        for (int i = 1024; i < 4096; i++) if (tb[i] != 0) { bufOk = NO; break; }
        expect(prcF == MT8NP_OK && (prF.flags & MT8NP_PRESENT_RESULT_SYNTHETIC) != 0 &&
                   (prF.flags & MT8NP_PRESENT_RESULT_COMMITTED_CB) != 0 && (prF.flags & MT8NP_PRESENT_RESULT_FEEDBACK_READY) != 0 &&
                   (prF.flags & MT8NP_PRESENT_RESULT_EVENT_SIGNALED) != 0 && (prF.flags & MT8NP_PRESENT_RESULT_DRAWABLE_SIGNALED) == 0 &&
                   prF.present_serial == 3 && prF.acquire_serial == 4 && prF.signal_value == 3 &&
                   prF.gpu_start_s > 0 && prF.gpu_end_s >= prF.gpu_start_s && evOk && ev.signaledValue == 3 && bufOk,
               "synthetic present #3 commits caller MTL4CommandBuffer: flags=0x%x serial=%llu acquire=%llu signal_value=%llu event_signaled=%d GPU %.4f->%.4f ms, fillBuffer verified",
               prF.flags, (unsigned long long)prF.present_serial, (unsigned long long)prF.acquire_serial,
               (unsigned long long)prF.signal_value, evOk, prF.gpu_start_s, prF.gpu_end_s);
        MT8NPSwapchainInfo qiF;
        memset(&qiF, 0, sizeof(qiF));
        mt8np_swapchain_query(scSyn, &qiF);
        expect(qiF.last_signal_value == 3 && qiF.last_gpu_start_s > 0 && qiF.last_gpu_end_s >= qiF.last_gpu_start_s &&
                   qiF.present_count == 3 && qiF.acquire_count == 4 && qiF.in_flight == 0,
               "swapchain info records last present: signal_value=%llu gpu %.4f->%.4f ms presents=%u acquires=%u",
               (unsigned long long)qiF.last_signal_value, qiF.last_gpu_start_s, qiF.last_gpu_end_s, qiF.present_count, qiF.acquire_count);

        /* Present #4 (acquire #5): explicit queue + explicit signal_value + stale image serial rejection. */
        memset(&img, 0, sizeof(img));
        int a6 = mt8np_swapchain_acquire_next_image(scSyn, 1000, &img, err, sizeof(err));
        MT8NPSwapchainImage stale = img;
        stale.acquire_serial = img.acquire_serial - 1;
        MT8NPPresentResult prS;
        int prcStale = mt8np_swapchain_present(scSyn, &stale, &po, &prS, err, sizeof(err));
        MT8NPPresentOptions poE;
        memset(&poE, 0, sizeof(poE));
        poE.struct_size = (uint32_t)sizeof(poE);
        poE.bridged_queue = (__bridge void *)queue;
        poE.bridged_signal_event = (__bridge void *)ev;
        poE.signal_value = 42;
        int prcE = mt8np_swapchain_present(scSyn, &img, &poE, &prS, err, sizeof(err));
        BOOL ev42 = [ev waitUntilSignaledValue:42 timeoutMS:10000];
        expect(a6 == MT8NP_OK && prcStale == MT8NP_ERR_STATE && prcE == MT8NP_OK && prS.present_serial == 4 &&
                   prS.acquire_serial == 5 && prS.signal_value == 42 && (prS.flags & MT8NP_PRESENT_RESULT_EVENT_SIGNALED) != 0 &&
                   ev42 && ev.signaledValue == 42 && prS.gpu_end_s == 0,
               "present #4: stale image serial rejected rc=%d; explicit bridged_queue + signal_value=42 signaled on shared event (%d), flags=0x%x",
               prcStale, ev42, prS.flags);

        /* Present #5 (acquire #6): async commit feedback polled via mt8np_swapchain_poll_feedback. */
        memset(&img, 0, sizeof(img));
        int a7 = mt8np_swapchain_acquire_next_image(scSyn, 1000, &img, err, sizeof(err));
        memset(testBuf.contents, 0, 1024);
        id<MTL4CommandBuffer> cb2 = begin_cb(dev, rs);
        id<MTL4ComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
        [enc2 fillBuffer:testBuf range:NSMakeRange(0, 512) value:0x3C];
        [enc2 endEncoding];
        [cb2 endCommandBuffer];
        MT8NPPresentOptions poA;
        memset(&poA, 0, sizeof(poA));
        poA.struct_size = (uint32_t)sizeof(poA);
        poA.bridged_command_buffer = (__bridge void *)cb2; /* queue from ctx */
        MT8NPPresentResult prA;
        int prcA = mt8np_swapchain_present(scSyn, &img, &poA, &prA, err, sizeof(err));
        double as = 0, ae = 0;
        int pollRc = MT8NP_NOT_READY;
        for (int i = 0; i < 400 && pollRc == MT8NP_NOT_READY; i++) {
            pollRc = mt8np_swapchain_poll_feedback(scSyn, &as, &ae, NULL, 0);
            if (pollRc == MT8NP_NOT_READY) usleep(1000);
        }
        const uint8_t *tb2 = (const uint8_t *)testBuf.contents;
        BOOL buf2Ok = YES;
        for (int i = 0; i < 512; i++) if (tb2[i] != 0x3C) { buf2Ok = NO; break; }
        expect(a7 == MT8NP_OK && prcA == MT8NP_OK && (prA.flags & MT8NP_PRESENT_RESULT_COMMITTED_CB) != 0 &&
                   (prA.flags & MT8NP_PRESENT_RESULT_FEEDBACK_READY) == 0 && prA.present_serial == 5 && prA.acquire_serial == 6 &&
                   pollRc == MT8NP_OK && as > 0 && ae >= as && buf2Ok,
               "present #5 async commit feedback: present flags=0x%x, poll_feedback rc=%d GPU %.4f->%.4f ms, buffer filled",
               prA.flags, pollRc, as, ae);
        int pollAgain = mt8np_swapchain_poll_feedback(scSyn, &as, &ae, NULL, 0);
        expect(pollAgain == MT8NP_NOT_READY, "poll_feedback after consumption returns NOT_READY rc=%d", pollAgain);

        /* Resize synthetic pool -> 1280x720, verify new drawable dimensions. */
        int rz = mt8np_swapchain_resize(scSyn, 1280, 720, err, sizeof(err));
        memset(&img, 0, sizeof(img));
        int a8 = mt8np_swapchain_acquire_next_image(scSyn, 1000, &img, err, sizeof(err));
        id<MTLTexture> t8 = img.mtl_texture ? (__bridge id<MTLTexture>)img.mtl_texture : nil;
        MT8NPSwapchainInfo qiR;
        memset(&qiR, 0, sizeof(qiR));
        mt8np_swapchain_query(scSyn, &qiR);
        expect(rz == MT8NP_OK && a8 == MT8NP_OK && qiR.width == 1280 && qiR.height == 720 && qiR.resize_count == 1 &&
                   img.width == 1280 && img.height == 720 && t8 != nil && t8.width == 1280 && t8.height == 720 && img.first_use == 1,
               "synthetic resize to 1280x720: new pool drawable %lux%lu first_use=%u resize_count=%u",
               (unsigned long)t8.width, (unsigned long)t8.height, img.first_use, qiR.resize_count);
        int prcR = mt8np_swapchain_present(scSyn, &img, &po, &pr, err, sizeof(err));

        /* Reconfigure synthetic pool to HDR RGBA16Float 1920x1080 + FIFO_RELAXED (approximated). */
        MT8NPSwapchainDesc dH = sdd;
        dH.flags = MT8NP_SWAPCHAIN_FLAG_OFFSCREEN_TEST | MT8NP_SWAPCHAIN_FLAG_HDR_EDR;
        dH.width = 1920; dH.height = 1080;
        dH.format = MT8NP_FMT_RGBA16_FLOAT;
        dH.present_mode = MT8NP_PRESENT_MODE_FIFO_RELAXED;
        dH.colorspace = MT8NP_COLORSPACE_EXTENDED_LINEAR_SRGB;
        dH.label = "synthetic-hdr-1080p";
        int rch = mt8np_swapchain_reconfigure(scSyn, &dH, err, sizeof(err));
        memset(&img, 0, sizeof(img));
        int a9 = mt8np_swapchain_acquire_next_image(scSyn, 1000, &img, err, sizeof(err));
        id<MTLTexture> t9 = img.mtl_texture ? (__bridge id<MTLTexture>)img.mtl_texture : nil;
        MT8NPSwapchainInfo qiH;
        memset(&qiH, 0, sizeof(qiH));
        mt8np_swapchain_query(scSyn, &qiH);
        expect(rch == MT8NP_OK && a9 == MT8NP_OK && qiH.format == MT8NP_FMT_RGBA16_FLOAT && qiH.hdr_edr == 1 &&
                   qiH.display_sync_enabled == 1 && qiH.present_mode_approximated == 1 && qiH.colorspace == MT8NP_COLORSPACE_EXTENDED_LINEAR_SRGB &&
                   qiH.reconfigure_count == 1 && qiH.width == 1920 && qiH.height == 1080 && qiH.rgb9e5_safe == 1 &&
                   img.format == MT8NP_FMT_RGBA16_FLOAT && t9 != nil && t9.pixelFormat == MTLPixelFormatRGBA16Float &&
                   t9.width == 1920 && t9.height == 1080,
               "synthetic reconfigure HDR 1920x1080 RGBA16Float + HDR_EDR + FIFO_RELAXED(approx, sync=%u): drawable pixelFormat=%lu %lux%lu rgb9e5_safe=%u",
               qiH.display_sync_enabled, (unsigned long)t9.pixelFormat, (unsigned long)t9.width, (unsigned long)t9.height, qiH.rgb9e5_safe);
        int prcH = mt8np_swapchain_present(scSyn, &img, &po, &pr, err, sizeof(err));
        /* Reconfigure synthetic pool to BGRA8Unorm_sRGB + display_sync OFF + IMMEDIATE. */
        MT8NPSwapchainDesc dS = sdd;
        dS.flags = MT8NP_SWAPCHAIN_FLAG_OFFSCREEN_TEST;
        dS.width = 1920; dS.height = 1080;
        dS.format = MT8NP_FMT_BGRA8_UNORM_SRGB;
        dS.present_mode = MT8NP_PRESENT_MODE_IMMEDIATE;
        dS.display_sync = MT8NP_DISPLAY_SYNC_AUTO;
        dS.label = "synthetic-srgb-1080p";
        int rcs = mt8np_swapchain_reconfigure(scSyn, &dS, err, sizeof(err));
        memset(&img, 0, sizeof(img));
        int a10 = mt8np_swapchain_acquire_next_image(scSyn, 1000, &img, err, sizeof(err));
        id<MTLTexture> t10 = img.mtl_texture ? (__bridge id<MTLTexture>)img.mtl_texture : nil;
        MT8NPSwapchainInfo qiS;
        memset(&qiS, 0, sizeof(qiS));
        mt8np_swapchain_query(scSyn, &qiS);
        expect(rcs == MT8NP_OK && a10 == MT8NP_OK && qiS.format == MT8NP_FMT_BGRA8_UNORM_SRGB && qiS.srgb == 1 &&
                   qiS.hdr_edr == 0 && qiS.display_sync_enabled == 0 && qiS.reconfigure_count == 2 &&
                   t10 != nil && t10.pixelFormat == MTLPixelFormatBGRA8Unorm_sRGB,
               "synthetic reconfigure sRGB BGRA8Unorm_sRGB + IMMEDIATE (auto sync=%u): drawable pixelFormat=%lu srgb=%u",
               qiS.display_sync_enabled, (unsigned long)t10.pixelFormat, qiS.srgb);
        int prcS = mt8np_swapchain_present(scSyn, &img, &po, &pr, err, sizeof(err));
        expect(prcR == MT8NP_OK && prcH == MT8NP_OK && prcS == MT8NP_OK, "synthetic presents after resize/reconfigures all completed");
    }

    /* ================================================================== */
    /* 4. Temporal MetalFX (MTL4FXTemporalScaler)                          */
    /* ================================================================== */
    {
        MT8NPTemporalDesc td;
        mt8np_temporal_desc_init(&td);
        expect(td.struct_size == sizeof(td) && td.input_format == MT8NP_FMT_RGBA16_FLOAT && td.output_format == MT8NP_FMT_RGBA16_FLOAT &&
                   td.depth_format == MT8NP_FMT_DEPTH32_FLOAT && td.motion_format == MT8NP_FMT_RG16_FLOAT &&
                   td.reactive_mask_format == MT8NP_FMT_RGBA8_UNORM && td.input_width == 0,
               "temporal_desc_init defaults: RGBA16Float in/out, Depth32Float depth, RG16Float motion, RGBA8Unorm reactive");

        MT8NPTemporalScaler badScaler = NULL;
        MT8NPTemporalDesc bd = td;
        int n1 = mt8np_temporal_create(np, &bd, &badScaler, err, sizeof(err)); /* zero sizes */
        bd = td; bd.input_width = 960; bd.input_height = 540; bd.output_width = 1920; bd.output_height = 1080;
        bd.flags = 1;
        int n2 = mt8np_temporal_create(np, &bd, &badScaler, err, sizeof(err));
        bd = td; bd.input_width = 960; bd.input_height = 540; bd.output_width = 1920; bd.output_height = 1080;
        bd.input_format = 999;
        int n3 = mt8np_temporal_create(np, &bd, &badScaler, err, sizeof(err));
        bd = td; bd.input_width = 960; bd.input_height = 540; bd.output_width = 1920; bd.output_height = 1080;
        int n4 = mt8np_temporal_create(np, NULL, &badScaler, err, sizeof(err));
        int n5 = mt8np_temporal_create((MT8NPContext)surf, &bd, &badScaler, err, sizeof(err));
        expect(n1 == MT8NP_ERR_INVALID && n2 == MT8NP_ERR_INVALID && n3 == MT8NP_ERR_UNSUPPORTED && n4 == MT8NP_ERR_INVALID &&
                   n5 == MT8NP_ERR_STATE && badScaler == NULL,
               "temporal create validation: zero sizes rc=%d, reserved flags rc=%d, invalid input format rc=%d, NULL desc rc=%d, wrong-kind ctx rc=%d",
               n1, n2, n3, n4, n5);

        /* ---- Config A: 960x540 -> 1920x1080 HDR RGBA16Float, jittered motion, reactive mask enabled ---- */
        MT8NPTemporalDesc descA;
        mt8np_temporal_desc_init(&descA);
        descA.input_width = 960; descA.input_height = 540;
        descA.output_width = 1920; descA.output_height = 1080;
        descA.reactive_mask_enabled = 1;
        descA.jittered_motion_vectors = 1;
        descA.label = "temporal-A-960x540-to-1080p";
        MT8NPTemporalScaler ts = NULL;
        int crc = mt8np_temporal_create(np, &descA, &ts, err, sizeof(err));
        if (!expect(crc == MT8NP_OK && ts != NULL, "temporal scaler created: 960x540 -> 1920x1080 RGBA16Float (MTL4FXTemporalScaler) rc=%d%s%s",
                    crc, crc ? " err=" : "", crc ? err : ""))
            return 1;
        MT8NPTemporalInfo tinfo;
        memset(&tinfo, 0, sizeof(tinfo));
        int qrc = mt8np_temporal_query(ts, &tinfo);
        printf("[MT8-NATIVE-PLATFORM] INFO temporal A: native_metal4fx=%u in=%ux%u(0x%x) out=%ux%u(0x%x) depth=0x%x motion=0x%x reactive=0x%x "
               "usages(color=0x%x depth=0x%x motion=0x%x output=0x%x reactive=0x%x) autoExp=%u reactiveEn=%u jitteredMotion=%u outResMotion=%u\n",
               tinfo.native_metal4fx, tinfo.input_width, tinfo.input_height, tinfo.native_input_format, tinfo.output_width, tinfo.output_height,
               tinfo.native_output_format, tinfo.native_depth_format, tinfo.native_motion_format, tinfo.native_reactive_format,
               tinfo.color_texture_usage, tinfo.depth_texture_usage, tinfo.motion_texture_usage, tinfo.output_texture_usage,
               tinfo.reactive_mask_texture_usage, tinfo.auto_exposure, tinfo.reactive_mask_enabled, tinfo.jittered_motion_vectors,
               tinfo.output_resolution_motion_vectors);
        expect(qrc == MT8NP_OK && tinfo.native_metal4fx == 1 && tinfo.input_width == 960 && tinfo.input_height == 540 &&
                   tinfo.output_width == 1920 && tinfo.output_height == 1080 &&
                   tinfo.native_input_format == (uint32_t)MTLPixelFormatRGBA16Float &&
                   tinfo.native_output_format == (uint32_t)MTLPixelFormatRGBA16Float &&
                   tinfo.native_depth_format == (uint32_t)MTLPixelFormatDepth32Float &&
                   tinfo.native_motion_format == (uint32_t)MTLPixelFormatRG16Float &&
                   tinfo.reactive_mask_enabled == 1 && tinfo.jittered_motion_vectors == 1 && tinfo.auto_exposure == 0 &&
                   tinfo.output_resolution_motion_vectors == 0 && tinfo.color_texture_usage != 0 && tinfo.output_texture_usage != 0 &&
                   tinfo.frame_count == 0 && tinfo.has_frame == 0 && strcmp(tinfo.label, "temporal-A-960x540-to-1080p") == 0,
               "temporal A info: 960x540->1920x1080 native formats RGBA16Float/Depth32Float/RG16Float, reactive=%u jittered_motion=%u, usages color=0x%x output=0x%x, frame_count=0",
               tinfo.reactive_mask_enabled, tinfo.jittered_motion_vectors, tinfo.color_texture_usage, tinfo.output_texture_usage);
        /* Encode before set_frame must fail with STATE; NULL cmd buffer / bogus object rejected. */
        {
            id<MTL4CommandBuffer> cbn = begin_cb(dev, rs);
            [cbn endCommandBuffer];
            int e1 = mt8np_temporal_encode(ts, (__bridge void *)cbn, err, sizeof(err));
            int e2 = mt8np_temporal_encode(ts, NULL, err, sizeof(err));
            NSObject *notCb = [NSObject new];
            int e3 = mt8np_temporal_encode(ts, (__bridge void *)notCb, err, sizeof(err));
            expect(e1 == MT8NP_ERR_STATE && e2 == MT8NP_ERR_INVALID && e3 == MT8NP_ERR_INVALID,
                   "temporal encode before set_frame rejected rc=%d; NULL command buffer rc=%d; non-MTL4CommandBuffer rc=%d", e1, e2, e3);
        }

        /* Allocate textures + staging buffers for config A. */
        MTLTextureUsage cu = (MTLTextureUsage)tinfo.color_texture_usage;
        MTLTextureUsage du = (MTLTextureUsage)tinfo.depth_texture_usage;
        MTLTextureUsage mu = (MTLTextureUsage)tinfo.motion_texture_usage;
        MTLTextureUsage ou = (MTLTextureUsage)tinfo.output_texture_usage;
        MTLTextureUsage ru = (MTLTextureUsage)tinfo.reactive_mask_texture_usage;
        id<MTLTexture> colorA = make_tex(dev, MTLPixelFormatRGBA16Float, 960, 540, cu, MTLStorageModePrivate, @"temporal-color-960x540");
        id<MTLTexture> depthA = make_tex(dev, MTLPixelFormatDepth32Float, 960, 540, du, MTLStorageModePrivate, @"temporal-depth-960x540");
        id<MTLTexture> motionA = make_tex(dev, MTLPixelFormatRG16Float, 960, 540, mu, MTLStorageModePrivate, @"temporal-motion-960x540");
        id<MTLTexture> reactiveA = make_tex(dev, MTLPixelFormatRGBA8Unorm, 960, 540, ru, MTLStorageModePrivate, @"temporal-reactive-960x540");
        id<MTLTexture> exposureA = make_tex(dev, MTLPixelFormatR16Float, 1, 1, MTLTextureUsageShaderRead, MTLStorageModePrivate, @"temporal-exposure-1x1");
        id<MTLTexture> outA = make_tex(dev, MTLPixelFormatRGBA16Float, 1920, 1080, ou, MTLStorageModePrivate, @"temporal-output-1920x1080");
        if (!expect(colorA && depthA && motionA && reactiveA && exposureA && outA, "temporal A textures allocated (private, scaler-reported usages) for 960x540 inputs and 1920x1080 output"))
            return 1;
        res_add(rs, colorA); res_add(rs, depthA); res_add(rs, motionA); res_add(rs, reactiveA); res_add(rs, exposureA); res_add(rs, outA);
        NSUInteger colorBytes = 960 * 540 * 8, depthBytes = 960 * 540 * 4, motionBytes = 960 * 540 * 4, reactiveBytes = 960 * 540 * 4;
        id<MTLBuffer> colorStage = [dev newBufferWithLength:colorBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> depthStage = [dev newBufferWithLength:depthBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> motionStage = [dev newBufferWithLength:motionBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> reactiveStage = [dev newBufferWithLength:reactiveBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> exposureStage = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        id<MTLBuffer> readbackA = [dev newBufferWithLength:(NSUInteger)1920 * 1080 * 8 options:MTLResourceStorageModeShared];
        res_add(rs, colorStage); res_add(rs, depthStage); res_add(rs, motionStage); res_add(rs, reactiveStage);
        res_add(rs, exposureStage); res_add(rs, readbackA);
        fill_rgba16f_gradient((uint16_t *)colorStage.contents, 960, 540);
        {
            float *dp = (float *)depthStage.contents;
            for (size_t i = 0; i < 960 * 540; i++) dp[i] = 0.5f;
            memset(motionStage.contents, 0, motionBytes);
            memset(reactiveStage.contents, 0, reactiveBytes);
            uint16_t expOne = float_to_half(1.0f);
            memcpy(exposureStage.contents, &expOne, sizeof(expOne));
        }
        /* Upload frame-A inputs in a prior command buffer (fully ordered before MetalFX encode). */
        {
            id<MTL4CommandBuffer> cbU = begin_cb(dev, rs);
            id<MTL4ComputeCommandEncoder> encU = [cbU computeCommandEncoder];
            enc_upload(encU, colorStage, 960 * 8, 960, 540, colorA);
            enc_upload(encU, depthStage, 960 * 4, 960, 540, depthA);
            enc_upload(encU, motionStage, 960 * 4, 960, 540, motionA);
            enc_upload(encU, reactiveStage, 960 * 4, 960, 540, reactiveA);
            enc_upload(encU, exposureStage, 2, 1, 1, exposureA);
            [encU endEncoding];
            [cbU endCommandBuffer];
            BOOL upOk = submit_wait(queue, cbU, ev, ++evVal, NULL, NULL, NULL);
            if (!expect(upOk, "temporal A input textures uploaded (color/depth/motion/reactive/exposure) via MTL4 blit copies")) return 1;
        }
        /* Frame 1: reset=YES, jitter (0.25,-0.25) -> encode + readback 1920x1080. */
        MT8NPTemporalFrame frame;
        memset(&frame, 0, sizeof(frame));
        frame.struct_size = (uint32_t)sizeof(frame);
        frame.flags = MT8NP_TEMPORAL_FRAME_FLAG_RESET;
        frame.color_texture = (__bridge void *)colorA;
        frame.depth_texture = (__bridge void *)depthA;
        frame.motion_texture = (__bridge void *)motionA;
        frame.output_texture = (__bridge void *)outA;
        frame.exposure_texture = (__bridge void *)exposureA;
        frame.reactive_mask_texture = (__bridge void *)reactiveA;
        frame.jitter_offset_x = 0.25f;
        frame.jitter_offset_y = -0.25f;
        frame.pre_exposure = 1.0f;
        double gs1 = 0, ge1 = 0;
        {
            id<MTL4CommandBuffer> cb1 = begin_cb(dev, rs);
            int erc = mt8np_temporal_encode_frame(ts, (__bridge void *)cb1, &frame, err, sizeof(err));
            id<MTL4ComputeCommandEncoder> enc1 = [cb1 computeCommandEncoder];
            enc_queue_barrier(enc1);
            enc_readback(enc1, outA, readbackA, 1920 * 8, 1920, 1080);
            [enc1 endEncoding];
            [cb1 endCommandBuffer];
            BOOL ok1 = submit_wait(queue, cb1, ev, ++evVal, &gs1, &ge1, NULL);
            ImgStats st1;
            analyze_rgba16f((const uint16_t *)readbackA.contents, 1920, 1080, &st1);
            printf("[MT8-NATIVE-PLATFORM] INFO temporal A frame1 (reset): rc=%d submit=%d GPU %.4f->%.4f ms nonzero=%d/%d nonuniform=%d mean=(%.4f,%.4f,%.4f,%.4f) R[%.3f..%.3f]\n",
                   erc, ok1, gs1, ge1, st1.nonzero, 1920 * 1080, st1.nonuniform, st1.meanR, st1.meanG, st1.meanB, st1.meanA, st1.minR, st1.maxR);
            expect(erc == MT8NP_OK && ok1 && ge1 >= gs1 && gs1 > 0 && img_looks_right(&st1, 1920, 1080),
                   "temporal A frame 1 (reset=YES, jitter 0.25/-0.25): 960x540 -> 1920x1080 encode + readback nonzero=%d nonuniform=%d mean=(%.3f,%.3f,%.3f,%.3f) matches input gradient/checker",
                   st1.nonzero, st1.nonuniform, st1.meanR, st1.meanG, st1.meanB, st1.meanA);
        }
        /* Frame 2: reset=NO, jitter (-0.25,0.25) -> encode + readback, temporal accumulation. */
        {
            frame.flags = MT8NP_TEMPORAL_FRAME_FLAG_NONE;
            frame.jitter_offset_x = -0.25f;
            frame.jitter_offset_y = 0.25f;
            id<MTL4CommandBuffer> cb2 = begin_cb(dev, rs);
            int erc = mt8np_temporal_encode_frame(ts, (__bridge void *)cb2, &frame, err, sizeof(err));
            id<MTL4ComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
            enc_queue_barrier(enc2);
            enc_readback(enc2, outA, readbackA, 1920 * 8, 1920, 1080);
            [enc2 endEncoding];
            [cb2 endCommandBuffer];
            BOOL ok2 = submit_wait(queue, cb2, ev, ++evVal, NULL, NULL, NULL);
            ImgStats st2;
            analyze_rgba16f((const uint16_t *)readbackA.contents, 1920, 1080, &st2);
            MT8NPTemporalInfo ti2;
            memset(&ti2, 0, sizeof(ti2));
            mt8np_temporal_query(ts, &ti2);
            printf("[MT8-NATIVE-PLATFORM] INFO temporal A frame2 (temporal): rc=%d submit=%d nonzero=%d nonuniform=%d mean=(%.4f,%.4f,%.4f,%.4f) frame_count=%u reset_count=%u last_reset=%u last_jitter=(%.2f,%.2f)\n",
                   erc, ok2, st2.nonzero, st2.nonuniform, st2.meanR, st2.meanG, st2.meanB, st2.meanA, ti2.frame_count, ti2.reset_count, ti2.last_reset, ti2.last_jitter_x, ti2.last_jitter_y);
            expect(erc == MT8NP_OK && ok2 && img_looks_right(&st2, 1920, 1080) && ti2.frame_count == 2 && ti2.reset_count == 1 &&
                       ti2.last_reset == 0 && ti2.last_jitter_x == -0.25f && ti2.last_jitter_y == 0.25f &&
                       ti2.last_input_content_width == 960 && ti2.last_input_content_height == 540 && ti2.has_frame == 1 &&
                       ti2.last_depth_reversed == 0,
                   "temporal A frame 2 (temporal follow-up, no reset): output valid nonzero=%d nonuniform=%d, frame_count=%u reset_count=%u, last jitter (-0.25,0.25)",
                   st2.nonzero, st2.nonuniform, ti2.frame_count, ti2.reset_count);
        }
        /* Frame validation negatives (using config A scaler before reconfigure). */
        {
            MT8NPTemporalFrame bf = frame;
            MT8NPTemporalFrame saved = frame;
            bf.color_texture = NULL;
            int f1 = mt8np_temporal_set_frame(ts, &bf, err, sizeof(err));
            bf = saved; bf.output_texture = (__bridge void *)colorA; /* private but wrong? still private -> accepted; use shared output instead */
            id<MTLTexture> sharedOut = make_tex(dev, MTLPixelFormatRGBA16Float, 1920, 1080, MTLTextureUsageShaderRead, MTLStorageModeShared, @"shared-out");
            bf = saved; bf.output_texture = (__bridge void *)sharedOut;
            int f2 = mt8np_temporal_set_frame(ts, &bf, err, sizeof(err));
            bf = saved; bf.input_content_width = 1920; bf.input_content_height = 1080; /* > scaler input 960x540 */
            int f3 = mt8np_temporal_set_frame(ts, &bf, err, sizeof(err));
            bf = saved; NSObject *notFence = [NSObject new]; bf.fence = (__bridge void *)notFence;
            int f4 = mt8np_temporal_set_frame(ts, &bf, err, sizeof(err));
            bf = saved; bf.struct_size = 123;
            int f5 = mt8np_temporal_set_frame(ts, &bf, err, sizeof(err));
            int f6 = mt8np_temporal_set_frame(ts, NULL, err, sizeof(err));
            expect(f1 == MT8NP_ERR_INVALID && f2 == MT8NP_ERR_INVALID && f3 == MT8NP_ERR_INVALID && f4 == MT8NP_ERR_INVALID &&
                       f5 == MT8NP_ERR_INVALID && f6 == MT8NP_ERR_INVALID,
                   "temporal frame validation: NULL color rc=%d, shared-storage output rc=%d, content size > input rc=%d, non-MTLFence rc=%d, bad struct_size rc=%d, NULL frame rc=%d",
                   f1, f2, f3, f4, f5, f6);
            (void)saved;
        }

        /* ---- Reconfigure to 480x270 -> 960x540; verify state reset + encode + fence + native props ---- */
        MT8NPTemporalDesc descB = descA;
        descB.input_width = 480; descB.input_height = 270;
        descB.output_width = 960; descB.output_height = 540;
        descB.jittered_motion_vectors = 0;
        descB.reactive_mask_enabled = 0;
        descB.label = "temporal-B-480x270-to-960x540";
        int rrc = mt8np_temporal_reconfigure(ts, &descB, err, sizeof(err));
        MT8NPTemporalInfo tib;
        memset(&tib, 0, sizeof(tib));
        mt8np_temporal_query(ts, &tib);
        expect(rrc == MT8NP_OK && tib.input_width == 480 && tib.input_height == 270 && tib.output_width == 960 && tib.output_height == 540 &&
                   tib.native_metal4fx == 1 && tib.frame_count == 2 && tib.reset_count == 1 && tib.has_frame == 0 &&
                   tib.jittered_motion_vectors == 0 && tib.reactive_mask_enabled == 0 && strcmp(tib.label, "temporal-B-480x270-to-960x540") == 0,
               "temporal reconfigure 960x540->1920x1080 to 480x270->960x540 (MTL4FX, frameCount preserved=%u, has_frame cleared=%u)", tib.frame_count, tib.has_frame);
        {
            id<MTL4CommandBuffer> cb0 = begin_cb(dev, rs);
            [cb0 endCommandBuffer];
            int e0 = mt8np_temporal_encode(ts, (__bridge void *)cb0, err, sizeof(err));
            expect(e0 == MT8NP_ERR_STATE, "temporal encode after reconfigure before set_frame rejected rc=%d", e0);
        }
        /* Invalid reconfigure (zero sizes) leaves the old scaler/configuration intact. */
        {
            MT8NPTemporalDesc bad = descB;
            bad.input_width = 0;
            int brc = mt8np_temporal_reconfigure(ts, &bad, err, sizeof(err));
            MT8NPTemporalInfo tiOld;
            memset(&tiOld, 0, sizeof(tiOld));
            mt8np_temporal_query(ts, &tiOld);
            expect(brc == MT8NP_ERR_INVALID && tiOld.input_width == 480 && tiOld.output_width == 960 && tiOld.native_metal4fx == 1,
                   "invalid reconfigure rejected rc=%d and previous 480x270->960x540 scaler remains active", brc);
        }
        /* Allocate config B textures + staging, upload, encode with set_frame + encode + fence, readback. */
        id<MTLTexture> colorB = make_tex(dev, MTLPixelFormatRGBA16Float, 480, 270, (MTLTextureUsage)tib.color_texture_usage, MTLStorageModePrivate, @"temporal-color-480x270");
        id<MTLTexture> depthB = make_tex(dev, MTLPixelFormatDepth32Float, 480, 270, (MTLTextureUsage)tib.depth_texture_usage, MTLStorageModePrivate, @"temporal-depth-480x270");
        id<MTLTexture> motionB = make_tex(dev, MTLPixelFormatRG16Float, 480, 270, (MTLTextureUsage)tib.motion_texture_usage, MTLStorageModePrivate, @"temporal-motion-480x270");
        id<MTLTexture> outB = make_tex(dev, MTLPixelFormatRGBA16Float, 960, 540, (MTLTextureUsage)tib.output_texture_usage, MTLStorageModePrivate, @"temporal-output-960x540");
        id<MTLBuffer> colorStageB = [dev newBufferWithLength:(NSUInteger)480 * 270 * 8 options:MTLResourceStorageModeShared];
        id<MTLBuffer> depthStageB = [dev newBufferWithLength:(NSUInteger)480 * 270 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> motionStageB = [dev newBufferWithLength:(NSUInteger)480 * 270 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> readbackB = [dev newBufferWithLength:(NSUInteger)960 * 540 * 8 options:MTLResourceStorageModeShared];
        if (!expect(colorB && depthB && motionB && outB && readbackB && colorStageB && depthStageB && motionStageB,
                    "temporal B textures + staging allocated (480x270 inputs, 960x540 output)"))
            return 1;
        res_add(rs, colorB); res_add(rs, depthB); res_add(rs, motionB); res_add(rs, outB);
        res_add(rs, colorStageB); res_add(rs, depthStageB); res_add(rs, motionStageB); res_add(rs, readbackB);
        fill_rgba16f_gradient((uint16_t *)colorStageB.contents, 480, 270);
        {
            float *dp = (float *)depthStageB.contents;
            for (size_t i = 0; i < 480 * 270; i++) dp[i] = 0.5f;
            memset(motionStageB.contents, 0, (size_t)480 * 270 * 4);
        }
        {
            id<MTL4CommandBuffer> cbU = begin_cb(dev, rs);
            id<MTL4ComputeCommandEncoder> encU = [cbU computeCommandEncoder];
            enc_upload(encU, colorStageB, 480 * 8, 480, 270, colorB);
            enc_upload(encU, depthStageB, 480 * 4, 480, 270, depthB);
            enc_upload(encU, motionStageB, 480 * 4, 480, 270, motionB);
            [encU endEncoding];
            [cbU endCommandBuffer];
            BOOL upOk = submit_wait(queue, cbU, ev, ++evVal, NULL, NULL, NULL);
            if (!expect(upOk, "temporal B input textures uploaded")) return 1;
        }
        {
            MT8NPTemporalFrame fb;
            memset(&fb, 0, sizeof(fb));
            fb.struct_size = (uint32_t)sizeof(fb);
            fb.flags = MT8NP_TEMPORAL_FRAME_FLAG_RESET | MT8NP_TEMPORAL_FRAME_FLAG_DEPTH_REVERSED;
            fb.color_texture = (__bridge void *)colorB;
            fb.depth_texture = (__bridge void *)depthB;
            fb.motion_texture = (__bridge void *)motionB;
            fb.output_texture = (__bridge void *)outB;
            fb.jitter_offset_x = 0.5f;
            fb.jitter_offset_y = 0.5f;
            id<MTLFence> fence = [dev newFence];
            fb.fence = (__bridge void *)fence;
            int frc = mt8np_temporal_set_frame(ts, &fb, err, sizeof(err));
            id<MTL4FXTemporalScaler> native = (__bridge id<MTL4FXTemporalScaler>)mt8np_temporal_native_scaler(ts);
            BOOL propsOk = (native != nil && native.colorTexture == colorB && native.depthTexture == depthB &&
                            native.motionTexture == motionB && native.outputTexture == outB && native.reset == YES &&
                            native.isDepthReversed == YES && native.jitterOffsetX == 0.5f && native.jitterOffsetY == 0.5f &&
                            native.motionVectorScaleX == 1.0f && native.motionVectorScaleY == 1.0f &&
                            native.preExposure == 1.0f && native.fence == fence &&
                            native.inputContentWidth == 480 && native.inputContentHeight == 270 &&
                            native.exposureTexture == nil && native.reactiveMaskTexture == nil);
            MT8NPTemporalInfo tiSet;
            memset(&tiSet, 0, sizeof(tiSet));
            mt8np_temporal_query(ts, &tiSet);
            expect(frc == MT8NP_OK && propsOk && tiSet.has_frame == 1 && tiSet.last_reset == 1 && tiSet.last_depth_reversed == 1 &&
                       tiSet.last_jitter_x == 0.5f && tiSet.last_jitter_y == 0.5f && tiSet.last_input_content_width == 480 &&
                       tiSet.last_input_content_height == 270 && tiSet.frame_count == 2,
                   "temporal B set_frame: native MTL4FXTemporalScaler configured (textures/fence/reset=YES/depthReversed=YES/jitter 0.5/motionScale 1.0/preExposure 1.0/content 480x270, no exposure/reactive textures)");
            if (!frc) {
                id<MTL4CommandBuffer> cbB = begin_cb(dev, rs);
                int encB = mt8np_temporal_encode(ts, (__bridge void *)cbB, err, sizeof(err));
                id<MTL4ComputeCommandEncoder> eB = [cbB computeCommandEncoder];
                enc_queue_barrier(eB);
                enc_readback(eB, outB, readbackB, 960 * 8, 960, 540);
                [eB endEncoding];
                [cbB endCommandBuffer];
                BOOL okB = submit_wait(queue, cbB, ev, ++evVal, NULL, NULL, NULL);
                ImgStats stB;
                analyze_rgba16f((const uint16_t *)readbackB.contents, 960, 540, &stB);
                MT8NPTemporalInfo tiAfter;
                memset(&tiAfter, 0, sizeof(tiAfter));
                mt8np_temporal_query(ts, &tiAfter);
                MT8NPStats stNow;
                memset(&stNow, 0, sizeof(stNow));
                mt8np_context_stats(np, &stNow);
                printf("[MT8-NATIVE-PLATFORM] INFO temporal B frame3 (reset, 480x270->960x540): enc_rc=%d submit=%d nonzero=%d nonuniform=%d mean=(%.4f,%.4f,%.4f,%.4f) frame_count=%u reset_count=%u encodes=%llu resets=%llu reconfigures=%llu\n",
                       encB, okB, stB.nonzero, stB.nonuniform, stB.meanR, stB.meanG, stB.meanB, stB.meanA,
                       tiAfter.frame_count, tiAfter.reset_count, (unsigned long long)stNow.temporal_encodes,
                       (unsigned long long)stNow.temporal_reset_frames, (unsigned long long)stNow.temporal_reconfigures);
                expect(encB == MT8NP_OK && okB && img_looks_right(&stB, 960, 540) && tiAfter.frame_count == 3 &&
                           tiAfter.reset_count == 2 && tiAfter.last_reset == 1 && tiAfter.last_depth_reversed == 1 &&
                           stNow.temporal_encodes == 3 && stNow.temporal_reset_frames == 2 && stNow.temporal_reconfigures == 1,
                       "temporal B frame 3 (reconfigured 480x270->960x540, reset=YES): encode + readback valid nonzero=%d nonuniform=%d, counters frames=%u resets=%u encodes=%llu",
                       stB.nonzero, stB.nonuniform, tiAfter.frame_count, tiAfter.reset_count, (unsigned long long)stNow.temporal_encodes);
            }
        }
        /* Config C: auto exposure + output-resolution motion vectors (macOS 27 props) with BGRA8 in/out. */
        {
            MT8NPTemporalDesc dc;
            mt8np_temporal_desc_init(&dc);
            dc.input_width = 320; dc.input_height = 180;
            dc.output_width = 640; dc.output_height = 360;
            dc.input_format = MT8NP_FMT_BGRA8_UNORM;
            dc.output_format = MT8NP_FMT_BGRA8_UNORM;
            dc.motion_format = MT8NP_FMT_RG16_FLOAT;
            dc.auto_exposure = 1;
            dc.output_resolution_motion_vectors = 1;
            dc.input_content_properties_enabled = 0;
            dc.label = "temporal-C-autoexposure-outresmotion";
            MT8NPTemporalScaler tc = NULL;
            int crcC = mt8np_temporal_create(np, &dc, &tc, err, sizeof(err));
            MT8NPTemporalInfo tic;
            memset(&tic, 0, sizeof(tic));
            if (crcC == MT8NP_OK) mt8np_temporal_query(tc, &tic);
            expect(crcC == MT8NP_OK && tc != NULL && tic.native_metal4fx == 1 && tic.auto_exposure == 1 &&
                       tic.output_resolution_motion_vectors == 1 && tic.input_width == 320 && tic.output_width == 640 &&
                       tic.native_input_format == (uint32_t)MTLPixelFormatBGRA8Unorm &&
                       tic.native_output_format == (uint32_t)MTLPixelFormatBGRA8Unorm,
                   "temporal C: 320x180->640x360 BGRA8 with autoExposure=1 + output-resolution motion vectors=1 (macOS 27 props) created rc=%d outResMotion=%u",
                   crcC, tic.output_resolution_motion_vectors);
            if (tc) mt8np_temporal_destroy(tc);
            /* inputContentPropertiesEnabled path (dynamic resolution range). The device's
             * supported scale range (probed by MT8NativePlatform) is authoritative; on M4 Pro
             * macOS 27.2 supportedInputContentMinScale=1.0, MaxScale=3.0. */
            MT8NPCaps capsT;
            memset(&capsT, 0, sizeof(capsT));
            mt8np_query_caps(np, &capsT, err, sizeof(err));
            float sMin = capsT.temporal_input_content_min_scale > 0.0f ? capsT.temporal_input_content_min_scale : 1.0f;
            float sMax = capsT.temporal_input_content_max_scale > sMin ? capsT.temporal_input_content_max_scale : sMin;
            float wantMax = (sMin + 0.5f <= sMax + 1e-4f) ? sMin + 0.5f : sMax;
            MT8NPTemporalDesc dd;
            mt8np_temporal_desc_init(&dd);
            dd.input_width = 320; dd.input_height = 180; dd.output_width = 640; dd.output_height = 360;
            dd.input_content_properties_enabled = 1;
            dd.input_content_min_scale = sMin;
            dd.input_content_max_scale = wantMax;
            dd.label = "temporal-D-dynamic-res";
            MT8NPTemporalScaler tds = NULL;
            int crcD = mt8np_temporal_create(np, &dd, &tds, err, sizeof(err));
            MT8NPTemporalInfo tid;
            memset(&tid, 0, sizeof(tid));
            if (crcD == MT8NP_OK) mt8np_temporal_query(tds, &tid);
            expect(crcD == MT8NP_OK && tds != NULL && tid.input_content_properties_enabled == 1 &&
                       fabsf(tid.input_content_min_scale - sMin) < 1e-4f && fabsf(tid.input_content_max_scale - wantMax) < 1e-4f,
                   "temporal D: dynamic-resolution inputContentPropertiesEnabled min=%.3f max=%.3f within device range %.3f..%.3f created rc=%d",
                   tid.input_content_min_scale, tid.input_content_max_scale, sMin, sMax, crcD);
            if (tds) mt8np_temporal_destroy(tds);
            MT8NPTemporalDesc dbad = dd;
            dbad.input_content_min_scale = sMax + 1.0f; dbad.input_content_max_scale = wantMax;
            MT8NPTemporalScaler tbadS = NULL;
            int crcBad = mt8np_temporal_create(np, &dbad, &tbadS, err, sizeof(err));
            expect(crcBad == MT8NP_ERR_INVALID, "temporal scale min=%.3f outside device range %.3f..%.3f rejected rc=%d",
                   dbad.input_content_min_scale, sMin, sMax, crcBad);
        }
        /* Destroy scaler + destroyed-handle rejection. */
        mt8np_temporal_destroy(ts);
        MT8NPTemporalInfo dead;
        int deadRc = mt8np_temporal_query(ts, &dead);
        int deadEnc = mt8np_temporal_encode(ts, (__bridge void *)rs, err, sizeof(err));
        MT8NPStats stD;
        memset(&stD, 0, sizeof(stD));
        mt8np_context_stats(np, &stD);
        expect(deadRc == MT8NP_ERR_STATE && deadEnc == MT8NP_ERR_STATE && stD.live_temporal_scalers == 0 &&
                   stD.temporal_created == 3 && stD.temporal_destroyed == 3 && stD.temporal_errors == 0,
               "temporal teardown: destroyed scaler handle rejected (query rc=%d encode rc=%d), live=%llu created=%llu destroyed=%llu errors=%llu",
               deadRc, deadEnc, (unsigned long long)stD.live_temporal_scalers, (unsigned long long)stD.temporal_created,
               (unsigned long long)stD.temporal_destroyed, (unsigned long long)stD.temporal_errors);
    }

    /* ================================================================== */
    /* 5. Stats + teardown                                                 */
    /* ================================================================== */
    {
        MT8NPStats st;
        memset(&st, 0, sizeof(st));
        mt8np_context_stats(np, &st);
        printf("[MT8-NATIVE-PLATFORM] INFO stats: live(surfaces=%llu swapchains=%llu temporal=%llu) surfaces(created=%llu destroyed=%llu) "
               "swapchains(created=%llu destroyed=%llu) acquires(ok=%llu synthetic=%llu unavailable=%llu) resizes=%llu reconfigures=%llu discards=%llu "
               "presents(ok=%llu synthetic=%llu commits=%llu feedback_ready=%llu signal_events=%llu) temporal(created=%llu destroyed=%llu reconfigures=%llu encodes=%llu resets=%llu errors=%llu) rejected=%llu\n",
               (unsigned long long)st.live_surfaces, (unsigned long long)st.live_swapchains, (unsigned long long)st.live_temporal_scalers,
               (unsigned long long)st.surfaces_created, (unsigned long long)st.surfaces_destroyed,
               (unsigned long long)st.swapchains_created, (unsigned long long)st.swapchains_destroyed,
               (unsigned long long)st.acquires_ok, (unsigned long long)st.acquires_synthetic, (unsigned long long)st.acquires_unavailable,
               (unsigned long long)st.resizes, (unsigned long long)st.reconfigures, (unsigned long long)st.discards,
               (unsigned long long)st.presents_ok, (unsigned long long)st.presents_synthetic, (unsigned long long)st.present_commits,
               (unsigned long long)st.present_feedback_ready, (unsigned long long)st.present_signal_events,
               (unsigned long long)st.temporal_created, (unsigned long long)st.temporal_destroyed, (unsigned long long)st.temporal_reconfigures,
               (unsigned long long)st.temporal_encodes, (unsigned long long)st.temporal_reset_frames, (unsigned long long)st.temporal_errors,
               (unsigned long long)st.rejected_invalid_handles);
        expect(st.swapchains_created == 2 && st.surfaces_created == 1 && st.acquires_ok == 9 && st.acquires_synthetic == 9 &&
                   st.acquires_unavailable == 2 && st.presents_synthetic == 8 && st.presents_ok == 0 && st.present_commits == 2 &&
                   st.present_feedback_ready == 1 && st.present_signal_events == 2 && st.resizes == 2 && st.reconfigures == 4 &&
                   st.discards == 1 && st.temporal_created == 3 && st.temporal_destroyed == 3 && st.temporal_encodes == 3 &&
                   st.temporal_reset_frames == 2 && st.temporal_errors == 0 && st.rejected_invalid_handles >= 1,
               "platform activity counters: acquires(ok=%llu synthetic=%llu unavailable=%llu) presents(synthetic=%llu commits=%llu feedback=%llu events=%llu) resizes=%llu reconfigures=%llu discards=%llu encodes=%llu",
               (unsigned long long)st.acquires_ok, (unsigned long long)st.acquires_synthetic, (unsigned long long)st.acquires_unavailable,
               (unsigned long long)st.presents_synthetic, (unsigned long long)st.present_commits, (unsigned long long)st.present_feedback_ready,
               (unsigned long long)st.present_signal_events, (unsigned long long)st.resizes, (unsigned long long)st.reconfigures,
               (unsigned long long)st.discards, (unsigned long long)st.temporal_encodes);
    }
    mt8np_swapchain_destroy(scSyn);
    mt8np_swapchain_destroy(scReal);
    /* Destroying the surface after swapchains is clean; swapchain handles are gone. */
    mt8np_surface_destroy(surf);
    {
        /* Wrong-kind handle rejection: ctx passed as temporal scaler. */
        MT8NPTemporalInfo ti;
        int wrc = mt8np_temporal_query((MT8NPTemporalScaler)np, &ti);
        MT8NPStats st2;
        memset(&st2, 0, sizeof(st2));
        mt8np_context_stats(np, &st2);
        expect(wrc == MT8NP_ERR_STATE && st2.rejected_invalid_handles >= 1 && st2.live_surfaces == 0 &&
                   st2.live_swapchains == 0 && st2.live_temporal_scalers == 0,
               "wrong-kind handle (ctx as temporal scaler) rejected rc=%d rejected=%llu; live surfaces=%llu swapchains=%llu scalers=%llu",
               wrc, (unsigned long long)st2.rejected_invalid_handles, (unsigned long long)st2.live_surfaces,
               (unsigned long long)st2.live_swapchains, (unsigned long long)st2.live_temporal_scalers);
    }
    /* Drain our own residency allocations; the synthetic pool textures must already be removed by swapchain destroy. */
    res_remove_all(rs);
    NSUInteger allocsBeforeCtxDestroy = rs.allocationCount;
    expect(allocsBeforeCtxDestroy == 0, "shared residency set drained before context destroy (allocationCount=%lu; synthetic pool textures released with swapchain)", (unsigned long)allocsBeforeCtxDestroy);
    mt8np_context_destroy(np);
    gAllocs = nil;
    gUploads = nil;

    if (gFails == 0) printf("selftest PASS checks=%d\n", gChecks);
    else printf("selftest FAIL checks=%d fails=%d\n", gChecks, gFails);
    return gFails == 0 ? 0 : 1;
}

int main(void) {
    @autoreleasepool {
        return run_selftest();
    }
}
