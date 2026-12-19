/*
 * MT8 Native Platform Layer (V14A168 batch B7): Metal 4 WSI / presentation +
 * temporal MetalFX scaling.
 *
 * Independent, Metal-4-native presentation subsystem with zero Vulkan /
 * MoltenVK dependencies. Built directly on CAMetalLayer, MTL4CommandQueue
 * (signalDrawable / signalEvent / commit with MTL4CommitOptions feedback) and
 * MetalFX temporal scaling (MTLFXTemporalScalerDescriptor +
 * MTL4FXTemporalScaler, macOS 26+ / MTL4 command buffers).
 *
 * ---------------------------------------------------------------------------
 * SURFACES, SWAPCHAINS AND PRESENTATION
 * ---------------------------------------------------------------------------
 *  - Opaque handles are retained native objects validated through a global
 *    pointer-keyed registry (kind + generation):
 *      MT8NPContext        device (+ optional shared queue/residency) + registries
 *      MT8NPSurface        wraps a CAMetalLayer (bridged void*); configures the
 *                          layer's device, framebufferOnly, opaque, timeout
 *      MT8NPSwapchain      drawable configuration over one surface: size,
 *                          pixel format, drawable count, present mode, vsync,
 *                          colorspace, HDR/EDR, resize/reconfigure
 *      MT8NPTemporalScaler native temporal MetalFX upscaler
 *
 *  - Native present model (CAMetalLayer has no Vulkan swapchain queue):
 *      acquire  -> `mt8np_swapchain_acquire_next_image` obtains the next
 *                  CAMetalDrawable texture from `[CAMetalLayer nextDrawable]`
 *                  (or a synthetic offscreen texture when
 *                  MT8NP_SWAPCHAIN_FLAG_OFFSCREEN_TEST is set). The layer is
 *                  configured with `allowsNextDrawableTimeout = YES` so Metal's
 *                  own 1 s timeout bounds blocking; layers that are not attached
 *                  to a window/view (layer.window == nil && layer.delegate == nil)
 *                  are never asked for a drawable: acquire returns
 *                  MT8NP_NOT_READY immediately and deterministically, so a
 *                  detached/offscreen layer can never hang a call.
 *      present  -> `mt8np_swapchain_present` signals the drawable on the
 *                  caller-provided bridged id<MTL4CommandQueue> (or the
 *                  context's shared queue) with `signalDrawable:` AFTER the
 *                  caller has committed its rendering MTL4CommandBuffer(s) on
 *                  that queue. Optionally present commits a caller-provided
 *                  already-ended bridged id<MTL4CommandBuffer> itself with
 *                  MTL4CommitOptions + MTL4CommitFeedback (WAIT_FEEDBACK waits
 *                  for GPU start/end times), and signals a caller-provided
 *                  bridged MTLSharedEvent after `signalDrawable:` so the caller
 *                  can observe presentation completion with its own fence.
 *      resize / reconfigure -> updates drawableSize / layer properties (and
 *                  rebuilds synthetic offscreen drawables in test mode).
 *  - Present modes (mapped to CAMetalLayer flags; no FIFO queue exists in
 *    Metal, ordering is the MTL4 queue order):
 *      MT8NP_PRESENT_MODE_FIFO          displaySyncEnabled = YES (vsync throttled)
 *      MT8NP_PRESENT_MODE_IMMEDIATE     displaySyncEnabled = NO  (unthrottled)
 *      MT8NP_PRESENT_MODE_MAILBOX       approximated: displaySyncEnabled = NO + 3-drawable pool
 *                                       (CAMetalLayer does not guarantee Vulkan mailbox FIFO semantics)
 *      MT8NP_PRESENT_MODE_FIFO_RELAXED  approximated as FIFO (no late-vsync mode in CAMetalLayer)
 *  - HDR / RGB9E5: drawable formats are restricted to CAMetalLayer-presentable
 *    formats. Linear HDR/EDR presentation uses MTLPixelFormatRGBA16Float or
 *    BGRA10_XR[_sRGB] with `wantsExtendedDynamicRangeContent = YES` (and an
 *    optional linear colorspace). RGB9E5 (MTLPixelFormatRGB9E5Float) is an
 *    offscreen render-target format only and is never accepted for a drawable:
 *    swapchain creation rejects it with MT8NP_ERR_UNSUPPORTED ("RGB9E5-safe":
 *    the presentation path never rewrites or wraps RGB9E5 targets; internal
 *    RGB9E5 targets stay untouched). EDRMetadata selection is deferred to the
 *    host (left nil by default).
 *
 * ---------------------------------------------------------------------------
 * TEMPORAL METALFX (MTL4FXTemporalScaler)
 * ---------------------------------------------------------------------------
 *  - SDK availability (verified against macOS 27.2 SDK, Apple M4 Pro):
 *      MTLFXTemporalScalerDescriptor                 macOS 13+
 *      +supportsDevice:, +supportsMetal4FX:          macOS 13+ / 26+
 *      -newTemporalScalerWithDevice:compiler:        macOS 26+ -> id<MTL4FXTemporalScaler>
 *      -[MTL4FXTemporalScaler encodeToCommandBuffer:] (takes id<MTL4CommandBuffer>)
 *      Descriptor properties: color/depth/motion/output/reactive formats,
 *      input/output width/height, autoExposureEnabled, reactiveMaskTextureEnabled
 *      (macOS 14.4+), inputContentPropertiesEnabled + min/max scale,
 *      requiresSynchronousInitialization, outputResolutionMotionVectorsEnabled
 *      and jitteredMotionVectorsEnabled (macOS 27+).
 *      Frame properties: colorTexture, depthTexture, motionTexture,
 *      outputTexture (must be private storage), exposureTexture (1x1 R16Float),
 *      reactiveMaskTexture, preExposure, jitterOffsetX/Y, motionVectorScaleX/Y,
 *      reset, depthReversed, inputContentWidth/Height, fence (id<MTLFence>),
 *      plus content/output offsets (macOS 27+; exposed through info only).
 *  - Creation requires [MTLFXTemporalScalerDescriptor supportsMetal4FX:device]
 *    (creates an id<MTL4FXTemporalScaler> with the context's MTL4Compiler);
 *    devices that only support the Metal 3 scaler return MT8NP_ERR_UNSUPPORTED
 *    because the MTL3 protocol cannot encode into MTL4CommandBuffer.
 *  - Encode path: `mt8np_temporal_set_frame` configures textures + per-frame
 *    parameters, then `mt8np_temporal_encode(scaler, bridged_mtl4_cb, err, cap)`
 *    calls `[scaler encodeToCommandBuffer:]` on a caller-provided embedded
 *    MTL4CommandBuffer. `mt8np_temporal_encode_frame` combines both. The caller
 *    owns the command buffer / encoders and must order a barrier after MetalFX
 *    before reading the output texture in a subsequent encoder (Metal 4 is
 *    untracked). Output texture handling: caller-provided bridged
 *    id<MTLTexture> with MTLStorageModePrivate (validated).
 *  - MetalFX frame interpolation (MTL4FXFrameInterpolator) is provided through
 *    the separate MT8NPFrameInterpolator API below (macOS 26+ / Metal 4 only):
 *    create with MTL4Compiler, configure prev/current color, depth, motion,
 *    optional UI and private output textures plus camera/delta parameters, then
 *    encode into a bridged id<MTL4CommandBuffer>. The host supplies texture
 *    history, residency and presentation pacing.
 *  - Not provided / deferred: temporal denoised scaler, automatic exposure
 *    generation beyond MetalFX's autoExposureEnabled, content offset subregions
 *    (macOS 27 properties exist in the SDK but are not exposed in this batch),
 *    and Metal 3 scaler/interpolator fallback.
 *
 * ---------------------------------------------------------------------------
 * INTEGRATION RECIPE
 * ---------------------------------------------------------------------------
 *   MT8NPContextDesc pd = {0};
 *   pd.struct_size = sizeof(pd);
 *   pd.device = mt8nr_context_device(nrCtx);
 *   pd.queue  = mt8nr_context_queue(nrCtx);
 *   pd.residency_set = mt8nr_context_residency(nrCtx);
 *   MT8NPContext np = NULL;
 *   mt8np_context_create(&np, &pd, err, sizeof err);
 *   mt8np_surface_create_from_layer(np, (__bridge void *)engineLayer, "main", &surf, err, sizeof err);
 *   MT8NPSwapchainDesc sd = {0};
 *   sd.struct_size = sizeof(sd); sd.width = 1920; sd.height = 1080;
 *   sd.format = MT8NP_FMT_BGRA8_UNORM; sd.image_count = 3; sd.present_mode = MT8NP_PRESENT_MODE_FIFO;
 *   mt8np_swapchain_create(surf, &sd, &sc, err, sizeof err);
 *   // per frame:
 *   MT8NPSwapchainImage img;
 *   if (mt8np_swapchain_acquire_next_image(sc, 1000, &img, err, sizeof err) == MT8NP_OK) {
 *       // render into (__bridge id<MTLTexture>)img.mtl_texture on renderer MTL4CommandBuffer...
 *       // renderer commits that command buffer on the shared queue, then:
 *       MT8NPPresentOptions po = {0}; po.struct_size = sizeof(po);
 *       po.bridged_queue = mt8nr_context_queue(nrCtx);
 *       MT8NPPresentResult pr;
 *       mt8np_swapchain_present(sc, &img, &po, &pr, err, sizeof err);
 *   }
 *   // temporal MetalFX: create once, set frame + encode into the renderer's
 *   // embedded MTL4CommandBuffer before the final present commit.
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------------- */
/* Opaque handles                                                            */
/* ------------------------------------------------------------------------- */
typedef void *MT8NPContext;          /* platform context (device + optional shared queue/residency) */
typedef void *MT8NPSurface;          /* CAMetalLayer wrapper */
typedef void *MT8NPSwapchain;        /* drawable configuration over a surface */
typedef void *MT8NPTemporalScaler;   /* native MTL4FXTemporalScaler wrapper */
typedef void *MT8NPFrameInterpolator; /* native MTL4FXFrameInterpolator wrapper */

/* ------------------------------------------------------------------------- */
/* Result codes                                                              */
/* ------------------------------------------------------------------------- */
typedef enum MT8NPResult {
    MT8NP_OK = 0,
    MT8NP_NOT_READY = 1,          /* no drawable currently available (layer detached or pool exhausted) */
    MT8NP_ERR_INVALID = -1,       /* NULL / malformed descriptor / bad argument */
    MT8NP_ERR_UNSUPPORTED = -2,   /* capability, format or MetalFX variant unavailable */
    MT8NP_ERR_METAL = -3,         /* Metal / MetalFX allocation, compile, encode or commit failure */
    MT8NP_ERR_STATE = -4,         /* wrong object kind, destroyed handle, acquire/present ordering */
    MT8NP_ERR_TIMEOUT = -5,       /* feedback / fence wait timed out */
    MT8NP_ERR_NOT_FOUND = -6,     /* unknown serial / object */
} MT8NPResult;

/* ------------------------------------------------------------------------- */
/* Formats, present modes, colorspaces                                       */
/* ------------------------------------------------------------------------- */
#define MT8NP_FORMAT_MAX 24u

typedef enum MT8NPFormat {
    MT8NP_FMT_UNDEFINED = 0,
    MT8NP_FMT_BGRA8_UNORM = 1,
    MT8NP_FMT_BGRA8_UNORM_SRGB = 2,
    MT8NP_FMT_RGBA8_UNORM = 3,
    MT8NP_FMT_RGBA8_UNORM_SRGB = 4,
    MT8NP_FMT_BGRA10_XR = 5,            /* linear HDR/EDR 10-bit BGR (MTLPixelFormatBGRA10_XR) */
    MT8NP_FMT_BGRA10_XR_SRGB = 6,
    MT8NP_FMT_RGBA16_FLOAT = 7,         /* linear HDR/EDR 16-bit float */
    MT8NP_FMT_RGBA16_UNORM = 8,
    MT8NP_FMT_RGB10A2_UNORM = 9,
    MT8NP_FMT_BGR10A2_UNORM = 10,
    MT8NP_FMT_RGB9E5_FLOAT = 11,        /* offscreen-only RGB9E5 render format; never a drawable/present format */
    MT8NP_FMT_R16_FLOAT = 12,
    MT8NP_FMT_RG16_FLOAT = 13,
    MT8NP_FMT_RGBA32_FLOAT = 14,
    MT8NP_FMT_DEPTH32_FLOAT = 15,
    MT8NP_FMT_DEPTH32_FLOAT_STENCIL8 = 16,
    MT8NP_FMT_COUNT = 17,
} MT8NPFormat;

typedef struct MT8NPFormatCaps {
    uint32_t format;              /* MT8NPFormat */
    uint32_t presentable;         /* accepted as CAMetalLayer.pixelFormat by the live probe (0 for RGB9E5/depth) */
    uint32_t hdr_linear;          /* 1 for linear HDR/EDR presentation formats (RGBA16Float, BGRA10_XR) */
    uint32_t srgb;                /* 1 for sRGB-encoded formats */
    uint32_t rgb9e5_class;        /* 1 for MT8NP_FMT_RGB9E5_FLOAT (offscreen render format only) */
    uint32_t color_renderable;    /* 1 when usable as an offscreen color attachment / render target */
    uint32_t blendable;           /* 1 when blending is meaningful on the format */
    uint32_t filterable;          /* 1 when linear filtering / sampling is meaningful */
    uint32_t native_format;       /* MTLPixelFormat raw value */
    uint32_t reserved0;
    char name[32];
} MT8NPFormatCaps;

typedef enum MT8NPPresentMode {
    MT8NP_PRESENT_MODE_FIFO = 0,          /* displaySyncEnabled=YES */
    MT8NP_PRESENT_MODE_IMMEDIATE = 1,     /* displaySyncEnabled=NO */
    MT8NP_PRESENT_MODE_MAILBOX = 2,       /* approximated: displaySyncEnabled=NO + 3-drawable pool */
    MT8NP_PRESENT_MODE_FIFO_RELAXED = 3,  /* approximated as FIFO */
    MT8NP_PRESENT_MODE_COUNT = 4,
} MT8NPPresentMode;

typedef enum MT8NPColorSpace {
    MT8NP_COLORSPACE_DEFAULT = 0,                 /* leave layer.colorspace unset */
    MT8NP_COLORSPACE_SRGB = 1,                    /* kCGColorSpaceSRGB */
    MT8NP_COLORSPACE_DISPLAY_P3 = 2,              /* kCGColorSpaceDisplayP3 */
    MT8NP_COLORSPACE_EXTENDED_LINEAR_SRGB = 3,    /* kCGColorSpaceExtendedLinearSRGB (HDR/EDR) */
} MT8NPColorSpace;

typedef enum MT8NPDisplaySync {
    MT8NP_DISPLAY_SYNC_AUTO = 0,   /* derive from present_mode */
    MT8NP_DISPLAY_SYNC_ON = 1,     /* layer.displaySyncEnabled = YES */
    MT8NP_DISPLAY_SYNC_OFF = 2,    /* layer.displaySyncEnabled = NO */
} MT8NPDisplaySync;

/* ------------------------------------------------------------------------- */
/* Context                                                                    */
/* ------------------------------------------------------------------------- */
enum {
    MT8NP_CONTEXT_FLAG_NONE = 0,
    MT8NP_CONTEXT_ATTACH_DEVICE = 1u << 0,      /* descriptive; desc->device selects attach */
    MT8NP_CONTEXT_ATTACH_QUEUE = 1u << 1,       /* descriptive; desc->queue selects attach */
    MT8NP_CONTEXT_SHARED_RESIDENCY = 1u << 2,   /* descriptive; desc->residency_set selects attach */
};

typedef struct MT8NPContextDesc {
    uint32_t struct_size;       /* sizeof(MT8NPContextDesc) or 0 */
    uint32_t flags;             /* MT8NP_CONTEXT_* (informational) */
    void *device;               /* borrowed bridged id<MTLDevice>; NULL => system default device (owned) */
    void *queue;                /* optional borrowed bridged id<MTL4CommandQueue> (default present/commit queue) */
    void *residency_set;        /* optional borrowed bridged id<MTLResidencySet> (recorded; not modified) */
    const char *label;
} MT8NPContextDesc;

typedef struct MT8NPContextInfo {
    uint32_t struct_size;
    uint32_t owns_device;
    uint32_t queue_attached;          /* 1 when a shared MTL4CommandQueue was supplied */
    uint32_t shared_residency;        /* 1 when a shared MTLResidencySet was supplied */
    uint32_t metal4;
    uint32_t supports_edr;            /* 1 when HDR/EDR drawable formats are accepted by the layer probe */
    uint32_t hdr_drawable_supported;
    uint32_t supports_metalfx_spatial4;
    uint32_t supports_metalfx_temporal;
    uint32_t supports_metalfx_temporal4;
    uint32_t live_surfaces;
    uint32_t live_swapchains;
    uint32_t live_temporal_scalers;
    uint32_t reserved0;
    uint64_t device_registry_id;
    uint64_t recommended_max_working_set_size;
    char device_name[128];
    char label[64];
} MT8NPContextInfo;

typedef struct MT8NPStats {
    uint64_t live_surfaces;
    uint64_t live_swapchains;
    uint64_t live_temporal_scalers;
    uint64_t surfaces_created;
    uint64_t surfaces_destroyed;
    uint64_t swapchains_created;
    uint64_t swapchains_destroyed;
    uint64_t acquires_ok;
    uint64_t acquires_synthetic;
    uint64_t acquires_unavailable;     /* NOT_READY results (detached layer / no drawable) */
    uint64_t resizes;
    uint64_t reconfigures;
    uint64_t discards;
    uint64_t presents_ok;
    uint64_t presents_synthetic;
    uint64_t present_commits;          /* bridged_command_buffer committed by present */
    uint64_t present_feedback_ready;   /* commit feedback received within the wait */
    uint64_t present_signal_events;    /* bridged_signal_event signaled by present */
    uint64_t temporal_created;
    uint64_t temporal_destroyed;
    uint64_t temporal_reconfigures;
    uint64_t temporal_encodes;
    uint64_t temporal_reset_frames;
    uint64_t temporal_errors;
    uint64_t rejected_invalid_handles;
    uint64_t next_generation;
} MT8NPStats;

int mt8np_context_create(MT8NPContext *out, const MT8NPContextDesc *desc, char *err, size_t err_cap);
int mt8np_context_create_standalone(MT8NPContext *out, char *err, size_t err_cap);
void mt8np_context_destroy(MT8NPContext ctx); /* destroys live surfaces/swapchains/scalers first */
void *mt8np_context_mtl_device(MT8NPContext ctx);   /* borrowed bridged id<MTLDevice> */
void *mt8np_context_mtl4_queue(MT8NPContext ctx);   /* borrowed bridged id<MTL4CommandQueue> or NULL */
int mt8np_context_info(MT8NPContext ctx, MT8NPContextInfo *out);
int mt8np_context_stats(MT8NPContext ctx, MT8NPStats *out);

/* ------------------------------------------------------------------------- */
/* Format / capability queries (for guest adapter B7 queries)                 */
/* ------------------------------------------------------------------------- */
const char *mt8np_format_name(MT8NPFormat format);
int mt8np_format_is_presentable(MT8NPFormat format);  /* static classification (RGB9E5/depth => 0) */
int mt8np_format_is_hdr_linear(MT8NPFormat format);   /* RGBA16Float / BGRA10_XR => 1 */
int mt8np_format_is_rgb9e5(MT8NPFormat format);
uint32_t mt8np_format_native(MT8NPFormat format);     /* MTLPixelFormat raw value (0 if invalid) */
MT8NPFormat mt8np_format_from_native(uint32_t mtl_pixel_format);
int mt8np_format_caps(MT8NPFormat format, MT8NPFormatCaps *out);

/* Per-format table incl. live CAMetalLayer acceptance probe (presentable). */
int mt8np_query_formats(MT8NPContext ctx, MT8NPFormatCaps *out, uint32_t cap, uint32_t *out_count);

typedef struct MT8NPCaps {
    uint32_t struct_size;
    uint32_t flags;
    char device_name[128];
    uint64_t device_registry_id;
    uint64_t recommended_max_working_set_size;
    uint32_t metal4;
    uint32_t supports_edr;                     /* drawable probe accepted linear HDR formats */
    uint32_t hdr_drawable_supported;
    uint32_t max_drawable_count;               /* 3 (CAMetalLayer maximumDrawableCount upper bound) */
    uint32_t min_drawable_count;               /* 2 */
    uint32_t present_mode_count;
    uint32_t present_modes[8];                 /* available MT8NPPresentMode values */
    uint32_t present_mode_approximated[8];     /* 1 when approximated on CAMetalLayer */
    uint32_t format_count;
    MT8NPFormatCaps formats[MT8NP_FORMAT_MAX]; /* all MT8NPFormat entries with probed presentable flag */
    uint32_t supports_metalfx_spatial4;        /* [MTLFXSpatialScalerDescriptor supportsMetal4FX:] */
    uint32_t supports_metalfx_temporal;        /* [MTLFXTemporalScalerDescriptor supportsDevice:] */
    uint32_t supports_metalfx_temporal4;       /* [MTLFXTemporalScalerDescriptor supportsMetal4FX:] */
    float temporal_input_content_min_scale;
    float temporal_input_content_max_scale;
    uint32_t temporal_auto_exposure_supported;
    uint32_t temporal_reactive_mask_supported;
    uint32_t temporal_output_res_motion_supported; /* macOS 27+ runtime property */
    uint32_t temporal_jittered_motion_supported;   /* macOS 27+ runtime property */
    uint32_t rgb9e5_offscreen_renderable;      /* 1: RGB9E5 usable for offscreen render targets; never presentable */
    uint32_t reserved0;
    char probe_summary[192];                   /* layer pixelFormat probe result summary */
} MT8NPCaps;

int mt8np_query_caps(MT8NPContext ctx, MT8NPCaps *out, char *err, size_t err_cap);
int mt8np_metalfx_temporal_available(MT8NPContext ctx, uint32_t *out_temporal, uint32_t *out_temporal4);

/* ------------------------------------------------------------------------- */
/* Surface (CAMetalLayer wrapper)                                             */
/* ------------------------------------------------------------------------- */
enum {
    MT8NP_SURFACE_FLAG_NONE = 0,
    MT8NP_SURFACE_FLAG_ALLOW_SAMPLING = 1u << 0, /* layer.framebufferOnly = NO (drawables sampleable) */
    MT8NP_SURFACE_FLAG_TRANSPARENT = 1u << 1,    /* layer.opaque = NO */
};

typedef struct MT8NPSurfaceDesc {
    uint32_t struct_size;   /* sizeof or 0 */
    uint32_t flags;         /* MT8NP_SURFACE_FLAG_* */
    void *metal_layer;      /* bridged CAMetalLayer* (required) */
    const char *label;
} MT8NPSurfaceDesc;

typedef struct MT8NPSurfaceInfo {
    uint32_t struct_size;
    uint32_t flags;
    uint32_t attached;               /* layer.window != nil || layer.delegate != nil: real drawables possible */
    uint32_t framebuffer_only;
    uint32_t opaque;
    uint32_t wants_edr;
    uint32_t has_edr_metadata;
    uint32_t display_sync_enabled;
    uint32_t allows_next_drawable_timeout;
    uint32_t maximum_drawable_count;
    uint32_t layer_pixel_format;     /* MT8NPFormat (UNDEFINED if not mapped) */
    uint32_t drawable_width;
    uint32_t drawable_height;
    double contents_scale;
    char label[64];
} MT8NPSurfaceInfo;

int mt8np_surface_create(MT8NPContext ctx, const MT8NPSurfaceDesc *desc, MT8NPSurface *out,
                         char *err, size_t err_cap);
int mt8np_surface_create_from_layer(MT8NPContext ctx, void *cametal_layer, const char *label,
                                    MT8NPSurface *out, char *err, size_t err_cap);
void mt8np_surface_destroy(MT8NPSurface surface);
int mt8np_surface_query(MT8NPSurface surface, MT8NPSurfaceInfo *out);

/* ------------------------------------------------------------------------- */
/* Swapchain                                                                  */
/* ------------------------------------------------------------------------- */
enum {
    MT8NP_SWAPCHAIN_FLAG_NONE = 0,
    MT8NP_SWAPCHAIN_FLAG_HDR_EDR = 1u << 0,        /* layer.wantsExtendedDynamicRangeContent = YES */
    MT8NP_SWAPCHAIN_FLAG_ALLOW_SAMPLING = 1u << 1, /* layer.framebufferOnly = NO */
    MT8NP_SWAPCHAIN_FLAG_OFFSCREEN_TEST = 1u << 2,/* synthetic private drawable textures; never calls nextDrawable */
    MT8NP_SWAPCHAIN_FLAG_PRESENT_WITH_TRANSACTION = 1u << 3, /* layer.presentsWithTransaction = YES */
};

typedef struct MT8NPSwapchainDesc {
    uint32_t struct_size;       /* sizeof or 0 */
    uint32_t flags;             /* MT8NP_SWAPCHAIN_FLAG_* */
    uint32_t width;             /* drawable width in pixels (e.g. 1920) */
    uint32_t height;            /* drawable height in pixels (e.g. 1080) */
    uint32_t format;            /* MT8NPFormat; must be presentable (RGB9E5 rejected as UNSUPPORTED) */
    uint32_t image_count;       /* 0 => 3; CAMetalLayer allows 2..3 */
    uint32_t present_mode;      /* MT8NPPresentMode (default FIFO) */
    uint32_t display_sync;      /* MT8NPDisplaySync: AUTO derives from present_mode */
    uint32_t colorspace;        /* MT8NPColorSpace */
    float edr_headroom_hint;    /* recorded hint only (0 => 1.0) */
    const char *label;
} MT8NPSwapchainDesc;

typedef struct MT8NPSwapchainInfo {
    uint32_t struct_size;
    uint32_t flags;
    uint32_t width;
    uint32_t height;
    uint32_t format;                /* MT8NPFormat */
    uint32_t native_pixel_format;   /* MTLPixelFormat raw value */
    uint32_t image_count;
    uint32_t present_mode;
    uint32_t display_sync_enabled;
    uint32_t present_mode_approximated;
    uint32_t offscreen_test;        /* 1 = synthetic offscreen drawable pool */
    uint32_t hdr_edr;
    uint32_t srgb;
    uint32_t rgb9e5_safe;           /* 1: drawable format is not RGB9E5 and RGB9E5 targets are never presented */
    uint32_t colorspace;
    uint32_t attached;              /* surface layer attached to a window/view */
    uint32_t in_flight;             /* 1 while an acquired image has not been presented/discarded */
    uint32_t acquire_count;         /* successful acquires */
    uint32_t present_count;         /* successful presents */
    uint32_t acquire_unavailable;   /* acquire attempts returning NOT_READY */
    uint32_t resize_count;
    uint32_t reconfigure_count;
    uint32_t discard_count;
    uint64_t acquire_serial;
    uint64_t present_serial;
    uint64_t last_signal_value;
    double last_gpu_start_s;
    double last_gpu_end_s;
    float edr_headroom_hint;
    uint32_t reserved0;
    char label[64];
} MT8NPSwapchainInfo;

typedef struct MT8NPSwapchainImage {
    uint32_t struct_size;   /* filled with sizeof(MT8NPSwapchainImage) */
    uint32_t synthetic;     /* 1 = synthetic offscreen drawable (not a CAMetalDrawable) */
    uint32_t width;
    uint32_t height;
    uint32_t format;        /* MT8NPFormat */
    uint32_t first_use;     /* 1 the first time this drawable slot is acquired */
    uint32_t pool_index;    /* drawable slot hint (0..image_count-1) */
    uint32_t reserved0;
    uint64_t acquire_serial;
    void *mtl_texture;      /* borrowed bridged id<MTLTexture>; valid until present/discard */
    void *mtl_drawable;     /* borrowed bridged id<CAMetalDrawable>; NULL for synthetic; retained by swapchain until present */
} MT8NPSwapchainImage;

int mt8np_swapchain_create(MT8NPSurface surface, const MT8NPSwapchainDesc *desc,
                           MT8NPSwapchain *out, char *err, size_t err_cap);
void mt8np_swapchain_destroy(MT8NPSwapchain swapchain);
/* Resize the drawable configuration (must not have an in-flight acquired image). */
int mt8np_swapchain_resize(MT8NPSwapchain swapchain, uint32_t width, uint32_t height,
                           char *err, size_t err_cap);
/* Apply a full new configuration (format/present mode/HDR/etc.); same in-flight rule. */
int mt8np_swapchain_reconfigure(MT8NPSwapchain swapchain, const MT8NPSwapchainDesc *desc,
                                char *err, size_t err_cap);
int mt8np_swapchain_query(MT8NPSwapchain swapchain, MT8NPSwapchainInfo *out);
/* Acquire the next drawable (real CAMetalLayer drawable or synthetic offscreen
 * texture). Returns MT8NP_NOT_READY when the layer is detached/offscreen or no
 * drawable is available; never blocks on a detached layer. */
int mt8np_swapchain_acquire_next_image(MT8NPSwapchain swapchain, uint64_t timeout_ms,
                                       MT8NPSwapchainImage *out_image, char *err, size_t err_cap);
/* Release the currently acquired image without presenting it. */
int mt8np_swapchain_discard_acquired(MT8NPSwapchain swapchain, char *err, size_t err_cap);

enum {
    MT8NP_PRESENT_FLAG_NONE = 0,
    MT8NP_PRESENT_FLAG_WAIT_FEEDBACK = 1u << 0,  /* with bridged_command_buffer: wait for MTL4CommitFeedback (timeout_ms) */
    MT8NP_PRESENT_FLAG_NO_SIGNAL_EVENT = 1u << 1,/* do not signal bridged_signal_event */
};

typedef struct MT8NPPresentOptions {
    uint32_t struct_size;               /* sizeof or 0 */
    uint32_t flags;                     /* MT8NP_PRESENT_FLAG_* */
    void *bridged_queue;                /* optional bridged id<MTL4CommandQueue>; NULL => context queue */
    void *bridged_command_buffer;       /* optional already-ended bridged id<MTL4CommandBuffer>; committed by present with feedback handler */
    void *bridged_signal_event;         /* optional bridged MTLSharedEvent; signaled after signalDrawable/commit */
    uint64_t signal_value;              /* explicit event value; 0 => swapchain present_serial (1-based) */
    uint32_t timeout_ms;                /* feedback wait timeout when WAIT_FEEDBACK (0 => 5000) */
    uint32_t reserved0;                 /* must be 0 */
    const char *label;
} MT8NPPresentOptions;

enum {
    MT8NP_PRESENT_RESULT_NONE = 0,
    MT8NP_PRESENT_RESULT_SYNTHETIC = 1u << 0,          /* offscreen synthetic drawable (no signalDrawable) */
    MT8NP_PRESENT_RESULT_DRAWABLE_SIGNALED = 1u << 1,  /* [queue signalDrawable:] issued */
    MT8NP_PRESENT_RESULT_COMMITTED_CB = 1u << 2,       /* bridged_command_buffer committed */
    MT8NP_PRESENT_RESULT_FEEDBACK_READY = 1u << 3,     /* commit feedback received within timeout */
    MT8NP_PRESENT_RESULT_EVENT_SIGNALED = 1u << 4,     /* bridged_signal_event signaled */
};

typedef struct MT8NPPresentResult {
    uint32_t struct_size;
    uint32_t flags;                     /* MT8NP_PRESENT_RESULT_* */
    uint64_t present_serial;            /* swapchain-monotonic present counter (1-based) */
    uint64_t acquire_serial;
    uint64_t signal_value;              /* value signaled on bridged_signal_event (0 when none) */
    double gpu_start_s;                 /* MTL4CommitFeedback GPUStartTime when feedback arrived */
    double gpu_end_s;                   /* MTL4CommitFeedback GPUEndTime when feedback arrived */
    uint32_t drawable_count;            /* image_count / pool size */
    uint32_t reserved0;
    char message[128];                  /* feedback error text or diagnostic */
} MT8NPPresentResult;

/* Present the acquired image. In real-layer mode this issues
 * `[queue signalDrawable:]` on the present queue (call after committing render
 * command buffers on the same queue); in synthetic offscreen mode the image is
 * completed locally. Optionally commits bridged_command_buffer with feedback and
 * signals bridged_signal_event (swapchain present_serial when signal_value == 0). */
int mt8np_swapchain_present(MT8NPSwapchain swapchain, const MT8NPSwapchainImage *image,
                            const MT8NPPresentOptions *opts, MT8NPPresentResult *out_result,
                            char *err, size_t err_cap);
/* Non-blocking poll for asynchronous present feedback (when present committed a
 * command buffer without WAIT_FEEDBACK): returns MT8NP_OK when the feedback for
 * the most recent async commit arrived, MT8NP_NOT_READY otherwise. */
int mt8np_swapchain_poll_feedback(MT8NPSwapchain swapchain, double *out_gpu_start_s,
                                  double *out_gpu_end_s, char *message, size_t message_cap);

/* ------------------------------------------------------------------------- */
/* Temporal MetalFX scaler (MTL4FXTemporalScaler)                            */
/* ------------------------------------------------------------------------- */
typedef struct MT8NPTemporalDesc {
    uint32_t struct_size;               /* sizeof or 0 */
    uint32_t flags;                     /* reserved; must be 0 */
    uint32_t input_format;              /* MT8NPFormat (e.g. RGBA16Float / BGRA8 / RGBA8) */
    uint32_t output_format;             /* MT8NPFormat (e.g. RGBA16Float / BGRA8) */
    uint32_t depth_format;              /* MT8NPFormat (e.g. Depth32Float) */
    uint32_t motion_format;             /* MT8NPFormat (e.g. RG16Float) */
    uint32_t reactive_mask_format;      /* MT8NPFormat used when reactive_mask_enabled */
    uint32_t input_width;
    uint32_t input_height;
    uint32_t output_width;
    uint32_t output_height;
    uint32_t auto_exposure;             /* 1: MetalFX computes exposure (exposure_texture ignored) */
    uint32_t reactive_mask_enabled;     /* 1: enable reactive mask input */
    uint32_t output_resolution_motion_vectors; /* 1: motion vectors at output resolution (macOS 27+) */
    uint32_t jittered_motion_vectors;   /* 1: scaler subtracts jitter from motion vectors (macOS 27+) */
    uint32_t input_content_properties_enabled; /* 1: dynamic-resolution scale range */
    float input_content_min_scale;      /* 0 => device supported minimum (see MT8NPCaps temporal_input_content_min/max_scale; M4 Pro macOS 27.2: 1.0..3.0) */
    float input_content_max_scale;      /* 0 => 1.0; must lie within the device supported scale range */
    uint32_t synchronous_init;          /* 1: requiresSynchronousInitialization */
    uint32_t reserved0;                 /* must be 0 */
    const char *label;
} MT8NPTemporalDesc;

/* Fill desc with struct_size and defaults: RGBA16Float input/output,
 * Depth32Float depth, RG16Float motion, RGBA8Unorm reactive, sizes 0. */
void mt8np_temporal_desc_init(MT8NPTemporalDesc *desc);

enum {
    MT8NP_TEMPORAL_FRAME_FLAG_NONE = 0,
    MT8NP_TEMPORAL_FRAME_FLAG_RESET = 1u << 0,            /* scaler.reset = YES (discard history) */
    MT8NP_TEMPORAL_FRAME_FLAG_DEPTH_REVERSED = 1u << 1,   /* scaler.depthReversed = YES (0 = far) */
    MT8NP_TEMPORAL_FRAME_FLAG_NO_EXPOSURE_TEXTURE = 1u << 2, /* leave exposureTexture nil */
    MT8NP_TEMPORAL_FRAME_FLAG_NO_REACTIVE_MASK = 1u << 3, /* leave reactiveMaskTexture nil */
};

typedef struct MT8NPTemporalFrame {
    uint32_t struct_size;               /* sizeof or 0 */
    uint32_t flags;                     /* MT8NP_TEMPORAL_FRAME_FLAG_* */
    void *color_texture;                /* bridged id<MTLTexture> input (required) */
    void *depth_texture;                /* bridged id<MTLTexture> input (required) */
    void *motion_texture;               /* bridged id<MTLTexture> input (required) */
    void *output_texture;               /* bridged id<MTLTexture> output (required; MTLStorageModePrivate) */
    void *exposure_texture;             /* optional 1x1 R16Float bridged id<MTLTexture> */
    void *reactive_mask_texture;        /* optional bridged id<MTLTexture> when reactive_mask_enabled */
    void *fence;                        /* optional bridged id<MTLFence> assigned to scaler.fence */
    float jitter_offset_x;
    float jitter_offset_y;
    float motion_vector_scale_x;        /* both 0 => 1.0 */
    float motion_vector_scale_y;
    float pre_exposure;                 /* 0 => 1.0 */
    uint32_t input_content_width;       /* 0 => scaler input_width */
    uint32_t input_content_height;      /* 0 => scaler input_height */
    uint32_t reserved0;
} MT8NPTemporalFrame;

typedef struct MT8NPTemporalInfo {
    uint32_t struct_size;
    uint32_t native_metal4fx;           /* 1: MTL4FXTemporalScaler (created with MTL4Compiler) */
    uint32_t input_format;
    uint32_t output_format;
    uint32_t depth_format;
    uint32_t motion_format;
    uint32_t reactive_mask_format;
    uint32_t native_input_format;       /* MTLPixelFormat raw values */
    uint32_t native_output_format;
    uint32_t native_depth_format;
    uint32_t native_motion_format;
    uint32_t native_reactive_format;
    uint32_t input_width;
    uint32_t input_height;
    uint32_t output_width;
    uint32_t output_height;
    uint32_t auto_exposure;
    uint32_t reactive_mask_enabled;
    uint32_t output_resolution_motion_vectors;
    uint32_t jittered_motion_vectors;
    uint32_t input_content_properties_enabled;
    uint32_t synchronous_init;
    float input_content_min_scale;
    float input_content_max_scale;
    /* Texture usage requirements reported by the MetalFX scaler */
    uint32_t color_texture_usage;
    uint32_t depth_texture_usage;
    uint32_t motion_texture_usage;
    uint32_t output_texture_usage;
    uint32_t reactive_mask_texture_usage;
    uint32_t frame_count;               /* encodes performed */
    uint32_t reset_count;
    uint32_t last_input_content_width;
    uint32_t last_input_content_height;
    float last_jitter_x;
    float last_jitter_y;
    uint32_t last_reset;
    uint32_t last_depth_reversed;
    uint32_t has_frame;                 /* 1 once set_frame has configured textures */
    char label[64];
} MT8NPTemporalInfo;

int mt8np_temporal_create(MT8NPContext ctx, const MT8NPTemporalDesc *desc,
                          MT8NPTemporalScaler *out, char *err, size_t err_cap);
/* Recreate the native scaler in place with a new configuration (wait for GPU
 * work using the old scaler first; frame state is reset). */
int mt8np_temporal_reconfigure(MT8NPTemporalScaler scaler, const MT8NPTemporalDesc *desc,
                               char *err, size_t err_cap);
void mt8np_temporal_destroy(MT8NPTemporalScaler scaler);
int mt8np_temporal_query(MT8NPTemporalScaler scaler, MT8NPTemporalInfo *out);
/* Configure per-frame textures + parameters on the native scaler. */
int mt8np_temporal_set_frame(MT8NPTemporalScaler scaler, const MT8NPTemporalFrame *frame,
                             char *err, size_t err_cap);
/* Encode the configured frame into a caller-provided bridged embedded
 * MTL4CommandBuffer (id<MTL4CommandBuffer>). Requires set_frame since create. */
int mt8np_temporal_encode(MT8NPTemporalScaler scaler, void *bridged_mtl4_command_buffer,
                          char *err, size_t err_cap);
/* set_frame + encode convenience. */
int mt8np_temporal_encode_frame(MT8NPTemporalScaler scaler, void *bridged_mtl4_command_buffer,
                                const MT8NPTemporalFrame *frame, char *err, size_t err_cap);
/* Borrowed bridged id<MTL4FXTemporalScaler> for advanced host queries. */
void *mt8np_temporal_native_scaler(MT8NPTemporalScaler scaler);

/* ------------------------------------------------------------------------- */
/* Frame interpolation (MTL4FXFrameInterpolator)                             */
/* ------------------------------------------------------------------------- */
typedef struct MT8NPInterpDesc {
    uint32_t struct_size;       /* sizeof or 0 */
    uint32_t flags;             /* reserved; must be 0 */
    uint32_t color_format;      /* MT8NPFormat of color/prev-color textures (display resolution) */
    uint32_t output_format;     /* MT8NPFormat of the interpolated output texture (display resolution) */
    uint32_t depth_format;      /* MT8NPFormat of the depth texture (input/motion resolution) */
    uint32_t motion_format;     /* MT8NPFormat of the motion texture (input/motion resolution) */
    uint32_t ui_format;         /* MT8NPFormat of optional UI texture (0 => output format) */
    uint32_t input_width;       /* width of depth/motion textures */
    uint32_t input_height;      /* height of depth/motion textures */
    uint32_t output_width;      /* width of color/output textures */
    uint32_t output_height;     /* height of color/output textures */
    uint32_t reserved0;         /* must be 0 */
    const char *label;
} MT8NPInterpDesc;

enum {
    MT8NP_INTERP_FRAME_FLAG_NONE = 0,
    MT8NP_INTERP_FRAME_FLAG_RESET = 1u << 0,           /* shouldResetHistory = YES */
    MT8NP_INTERP_FRAME_FLAG_DEPTH_REVERSED = 1u << 1,  /* depthReversed = YES (near = 1) */
    MT8NP_INTERP_FRAME_FLAG_UI_COMPOSITED = 1u << 2,   /* uiTexture already contains color+UI composite hint */
};

typedef struct MT8NPInterpFrame {
    uint32_t struct_size;       /* sizeof or 0 */
    uint32_t flags;             /* MT8NP_INTERP_FRAME_FLAG_* */
    void *prev_color_texture;   /* bridged id<MTLTexture> previous frame color */
    void *color_texture;        /* bridged id<MTLTexture> current frame color */
    void *depth_texture;        /* bridged id<MTLTexture> current frame depth */
    void *motion_texture;       /* bridged id<MTLTexture> current frame motion vectors */
    void *output_texture;       /* bridged id<MTLTexture> output (must be MTLStorageModePrivate) */
    void *ui_texture;           /* optional bridged UI texture */
    float delta_time;           /* seconds between previous and current frame */
    float near_plane;
    float far_plane;
    float field_of_view;        /* vertical FOV in degrees */
    float aspect_ratio;         /* width / height */
    float motion_vector_scale_x; /* pixel scale applied to motion vectors (0 => 1.0) */
    float motion_vector_scale_y;
    float jitter_offset_x;
    float jitter_offset_y;
    uint32_t reserved0;
} MT8NPInterpFrame;

typedef struct MT8NPInterpInfo {
    uint32_t struct_size;
    uint32_t native_metal4fx;   /* 1: MTL4FXFrameInterpolator */
    uint32_t color_format;
    uint32_t output_format;
    uint32_t depth_format;
    uint32_t motion_format;
    uint32_t ui_format;
    uint32_t input_width;
    uint32_t input_height;
    uint32_t output_width;
    uint32_t output_height;
    uint32_t color_texture_usage;
    uint32_t prev_color_texture_usage;
    uint32_t depth_texture_usage;
    uint32_t motion_texture_usage;
    uint32_t output_texture_usage;
    uint32_t ui_texture_usage;
    uint32_t frame_count;
    uint32_t reset_count;
    uint32_t has_frame;
    char label[64];
} MT8NPInterpInfo;

int mt8np_metalfx_interp_available(MT8NPContext ctx, uint32_t *out_interp3, uint32_t *out_interp4);
int mt8np_interp_create(MT8NPContext ctx, const MT8NPInterpDesc *desc,
                        MT8NPFrameInterpolator *out, char *err, size_t err_cap);
void mt8np_interp_destroy(MT8NPFrameInterpolator interp);
int mt8np_interp_query(MT8NPFrameInterpolator interp, MT8NPInterpInfo *out);
int mt8np_interp_set_frame(MT8NPFrameInterpolator interp, const MT8NPInterpFrame *frame,
                           char *err, size_t err_cap);
int mt8np_interp_encode(MT8NPFrameInterpolator interp, void *bridged_mtl4_command_buffer,
                        char *err, size_t err_cap);
int mt8np_interp_encode_frame(MT8NPFrameInterpolator interp, void *bridged_mtl4_command_buffer,
                              const MT8NPInterpFrame *frame, char *err, size_t err_cap);
void *mt8np_interp_native_interpolator(MT8NPFrameInterpolator interp);

#ifdef __cplusplus
}
#endif
