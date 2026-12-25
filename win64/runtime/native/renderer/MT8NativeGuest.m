// V14A168 native guest Vulkan ABI -> Metal 4 production driver.
// Independent of Vulkan/MoltenVK objects and libraries: every engine operation is
// implemented directly on Metal 4 (MTL4CommandQueue/CommandBuffer, render/compute
// encoders, argument tables, precompiled SPIR-V->MSL metallib and argument buffers).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#import <QuartzCore/QuartzCore.h>
#import <AppKit/AppKit.h>
#include <mach-o/dyld.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <mach/mach.h>
#include <mach/task_info.h>
#include <time.h>
#include <os/lock.h>
static inline uint64_t ng_now_ns(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec; }

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include "rt.h"
#include "MT8NativeGuest.h"
#include "MT8NativeGuestOps.inc"
#include "MT8NativeRT.h"
#include "MT8NativePlatform.h"
#include "MT8NativeGuestFFX.h"

extern void *rt_window_metal_layer(uint64_t hwnd);
extern uint64_t rt_last_surface_hwnd;

#define NG_LOG(...) do { fprintf(stderr, "[MT8-NATIVE-GUEST] " __VA_ARGS__); fprintf(stderr, "\n"); fflush(stderr); } while (0)
static _Atomic int g_gpuFault = 0;
static _Atomic int g_safeStop = 0;
static _Atomic uint64_t g_lastCommitMs = 0;
static _Atomic uint64_t g_mtlHighWaterMb = 0;
static _Atomic uint64_t g_timeoutHist[64];
static _Atomic uint32_t g_timeoutHistPos = 0;
static _Atomic int g_watchdogStarted = 0;
extern int rt_window_visible_active(uint64_t hwnd);
static _Atomic uint64_t g_gpuFaultCode = 0, g_gpuFaultSerial = 0;
static _Atomic uint64_t g_gpuQueueErrorCount = 0;
static _Atomic int g_gpuTimeoutStreak = 0;
static _Atomic uint64_t g_lastGovMs = 0;
static _Atomic uint64_t g_lastCritLogMs = 0;
static _Atomic int g_memGovCritical = 0;
static _Atomic int g_memGovEmergency = 0;
static _Atomic int g_forceMemReclaim = 0;
static _Atomic uint32_t g_icbPurgeEpoch = 2;
static _Atomic int g_heavyCmdCount;
static _Atomic uint64_t g_compactSwaps, g_compactSavedBytes, g_compactInflightBytes;
static _Atomic uint64_t g_accelContentEpoch = 1;
static _Atomic uint64_t g_ledgerQueryBeforeBytes = 0, g_ledgerQueryAfterBytes = 0;
/* P1a guest COPY audit: per-mode call counts and sizing samples. */
static _Atomic uint64_t g_copyAuditCalls = 0;
static _Atomic uint64_t g_copyModeCalls[8], g_copyModeNewCount[8], g_copyModeNewBytes[8];
static _Atomic uint64_t g_copyModeDeclaredBytes[8], g_copyModeNativeAfterBytes[8];
static _Atomic uint64_t g_qpoolGpuWriteOps = 0, g_qpoolGpuReadOps = 0, g_qpoolDrains = 0;
static _Atomic uint64_t g_copyCloneUndersized = 0, g_copyCompactZero = 0;
@class NGCommand;
@class NGSwapchain;
@class NGSubmitBatch;
@class NGQueryPool;
static BOOL ng_fg_enabled(void);
static BOOL ng_fg_present_drawable(NGSwapchain *sc, id<CAMetalDrawable> dr);
static void ng_fg_note_real_present(void);
static uint64_t g_fgLastDeltaNs, g_fgLastFovX1000;
static int64_t g_fgLastMvX1000, g_fgLastMvY1000, g_fgLastJitX1000, g_fgLastJitY1000;
static uint32_t g_fgLastDepthRev;
static void ng_compact_cancel_cmd_jobs(NGCommand *cmd);
static void ng_query_gpu_complete_batch(NGSubmitBatch *batch, BOOL success);
static void ng_rid_master_set(uint64_t token, uint64_t rid);
static void ng_log_mem_snapshot(const char *tag);
static void ng_as_ledger_try_dump(const char *tag);
static void ng_memory_governor_tick(void);
static BOOL ng_gpu_memory_at_wall(void);
static int ng_safe_stop_pct(void);
static void ng_request_safe_stop(const char *reason, int code);
static void ng_watchdog_start(void);
static void ng_update_high_water(void);
static uint64_t ng_timeout_count_window(uint64_t nowMs, uint64_t winMs);
static void ng_command_cache_trim(NSUInteger keepLimit, BOOL purgeIdleChunks);
static long g_traceFrame = 0;
static _Atomic int g_traceLines = 0;
static uint64_t ng_present_count(void);
static int g_traceHeavy = 0, g_traceArmed = 0;
static uint64_t ng_sync_tms(void) { static _Atomic uint64_t t0; uint64_t a = atomic_load(&t0); if (!a) { uint64_t n = ng_now_ns(); if (atomic_compare_exchange_strong(&t0, &a, n)) a = n; } return (ng_now_ns() - a) / 1000000ull; }
static int ng_synctrace_on(uint64_t pn) {
    const char *e = getenv("MT8_SYNC_TRACE"); if (!e || !*e) return 0;
    static _Atomic int cnt;
    static long s0 = -1, s1 = -1;
    if (s0 < 0) { const char *a = getenv("MT8_SYNC_START"), *b = getenv("MT8_SYNC_END"); s0 = a ? strtol(a, NULL, 10) : 0; s1 = b ? strtol(b, NULL, 10) : (s0 + 2); }
    if ((long)pn < s0 || (long)pn > s1) return 0;
    return atomic_fetch_add(&cnt, 1) < 4000;
}
static inline bool ng_tr(void) {
    if (atomic_load(&g_traceLines) >= 40000) return false;
    if (g_traceHeavy) return g_traceArmed != 0;
    long tf = g_traceFrame;
    return tf > 0 && (long)ng_present_count() >= tf - 1;
}
#define NG_TR(...) do { if (ng_tr()) { atomic_fetch_add(&g_traceLines, 1); NG_LOG("TR " __VA_ARGS__); } } while (0)
#define NG_SETS 8
#define NG_MAX_SLOTS 8
#define NG_VERT 0
#define NG_FRAG 1
#define NG_COMP 2
#define NG_VB_INDEX(b) (30 - (b))

static bool ng_env_on(const char *name, bool defval) {
    const char *v = getenv(name);
    if (!v || !*v) return defval;
    return v[0] == '1';
}
bool mt8_native_guest_mode(void) {
    static int mode = -1;
    if (mode < 0) {
        // Mac Tech 8 defaults to the native Metal 4 guest driver, not the historical Vulkan path. The original
        // Vulkan/KosmicKrisp backend is an explicit fallback: MT8_RENDERER_MODE=historical (or RT_GRAPHICS=
        // kosmickrisp/vulkan) or MT8_NATIVE_GUEST=0.
        const char *m = getenv("MT8_RENDERER_MODE");
        const char *g = getenv("RT_GRAPHICS");
        if ((m && !strcmp(m, "historical")) || (g && (!strcmp(g, "kosmickrisp") || !strcmp(g, "vulkan") ||
                                                      !strcmp(g, "historical"))))
            mode = 0;
        else if (m && !strcmp(m, "native"))
            mode = 1;
        else
            mode = ng_env_on("MT8_NATIVE_GUEST", 1) ? 1 : 0;
    }
    return mode != 0;
}

// ---------------------------------------------------------------------------
// Shader manifest (generated by tools/mt8_guest_shaders.py)
// ---------------------------------------------------------------------------
@interface NGField : NSObject
@property (nonatomic) uint32_t binding, offset, count, set;
@property (nonatomic) char kind;
@end
@implementation NGField
@end

typedef struct NGFieldC { uint32_t binding, offset, count; uint8_t kind, pad[3]; } NGFieldC;
@interface NGShaderInfo : NSObject {
@public
    uint32_t _setSize[NG_SETS];
    int32_t _setBuf[NG_SETS];
    uint32_t _wg[3];
    uint64_t _setSig[NG_SETS];
    uint8_t _setHasAccel[NG_SETS];
    NGFieldC *_fieldsC[NG_SETS];
    uint32_t _fieldCount[NG_SETS];
    uint64_t _ssboLo[NG_SETS], _ssboHi[NG_SETS]; // bindings potentially written by GPU (StorageBuffer variables)
}
@property (nonatomic) uint64_t hash64;
@property (nonatomic) char stage; // v f c
@property (nonatomic, copy) NSString *entry;
@property (nonatomic, copy) NSString *lib;
@property (nonatomic, strong) NSMutableArray<NSMutableArray<NGField *> *> *setFields;
@property (nonatomic) int32_t pushIndex;
@end
@implementation NGShaderInfo
- (instancetype)init {
    self = [super init];
    if (self) {
        _setFields = [NSMutableArray new];
        for (int i = 0; i < NG_SETS; i++) { [_setFields addObject:[NSMutableArray new]]; _setBuf[i] = -1; }
        _pushIndex = -1; _wg[0] = _wg[1] = _wg[2] = 1;
    }
    return self;
}
@end

static NSString *g_aot_dir;
static NSMutableDictionary<NSNumber *, NGShaderInfo *> *g_shaders;
static NSMutableDictionary<NSString *, id<MTLLibrary>> *g_libs;
static NSMutableDictionary<NSNumber *, id<MTLFunction>> *g_funcs;
@class NGDevice;
static NGDevice *g_ng_dev;
static id<MTLDevice> g_mtl_device;
static NSMutableDictionary *g_ngAccelByToken;
static NSMutableArray *g_ngRtAuxRetire;
static _Atomic uint64_t g_ngAccelEpoch = 1;
static _Atomic uint64_t g_dbg_bs[8], g_dbg_hm[8], g_dbg_el[8];
static _Atomic uint64_t g_t_exec_ns, g_t_submit_ns, g_t_res_ns, g_t_resflush_ns, g_t_resact_ns, g_t_subwait_ns, g_op_calls;
static _Atomic uint64_t g_t_nd_ns, g_t_acq_ns, g_t_present_ns, g_t_waitf_ns, g_t_inflight_wait_ns, g_t_submit_wall_ns, g_waitf_calls, g_acquires, g_presents;
static _Atomic uint64_t g_t_waitsem_ns, g_waitsem_calls;
#define NG_DSTAT_N 48
static _Atomic uint64_t g_dstat_hash[NG_DSTAT_N], g_dstat_groups[NG_DSTAT_N], g_dstat_calls[NG_DSTAT_N];
static void ng_dstat_add(uint64_t hash, uint64_t groups) {
    static int n_entries = 0;
    for (int i = 0; i < NG_DSTAT_N; i++) {
        uint64_t h = atomic_load_explicit(&g_dstat_hash[i], memory_order_relaxed);
        if (h == hash) { atomic_fetch_add_explicit(&g_dstat_groups[i], groups, memory_order_relaxed); atomic_fetch_add_explicit(&g_dstat_calls[i], 1, memory_order_relaxed); return; }
        if (h == 0 && hash != 0) {
            uint64_t expect = 0;
            if (atomic_compare_exchange_strong(&g_dstat_hash[i], &expect, hash)) { atomic_fetch_add(&g_dstat_groups[i], groups); atomic_fetch_add(&g_dstat_calls[i], 1); (void)n_entries; return; }
            if (expect == hash) { atomic_fetch_add(&g_dstat_groups[i], groups); atomic_fetch_add(&g_dstat_calls[i], 1); return; }
        }
    }
}
static void ng_dstat_dump(void) {
    static int on = -1; if (on < 0) { const char *v = getenv("MT8_DISPATCH_STAT"); on = (v && *v) ? 1 : 0; }
    if (!on) return;
    for (int k = 0; k < 12; k++) {
        int best = -1; uint64_t bestg = 0;
        for (int i = 0; i < NG_DSTAT_N; i++) { uint64_t gg = atomic_load(&g_dstat_groups[i]); if (gg > bestg) { bestg = gg; best = i; } }
        if (best < 0 || !bestg) break;
        uint64_t h = atomic_load(&g_dstat_hash[best]); uint64_t gg = atomic_exchange(&g_dstat_groups[best], 0); uint64_t cc = atomic_exchange(&g_dstat_calls[best], 0);
        atomic_store(&g_dstat_hash[best], 0);
        NG_LOG("DSTAT shader=%016llx groups=%llu calls=%llu", (unsigned long long)h, (unsigned long long)gg, (unsigned long long)cc);
    }
}
static _Atomic uint64_t g_dbg_63_disp, g_dbg_63_ind;
static _Atomic uint64_t g_rt_b_blas, g_rt_b_tlas, g_rt_b_existed, g_rt_b_prims, g_rt_b_geoms, g_rt_b_inst;
static _Atomic uint64_t g_cp_buf_bytes, g_cp_buf_calls, g_cp_img_pixels, g_cp_img_calls, g_upd_elems, g_upd_big;
static _Atomic uint64_t g_bigenc_calls, g_bigenc_elems, g_bigenc_bytes;
static _Atomic uint64_t g_ngViewEpoch = 1;
static _Atomic uint64_t g_ngBufEpoch = 1;
static _Atomic uint64_t g_rtp_ns[8];
static _Atomic uint64_t g_ascopy_calls, g_ascopy_compact, g_ascopy_bytes;
static _Atomic uint64_t g_arg_hits, g_arg_miss, g_arg_bytes_enc, g_arg_skips;
typedef struct {
    uint64_t h1, h2, sig, epoch, addr;
    uint32_t setBuf, size, pad;
} NGArgCacheEnt;
#define NG_ARG_CACHE_CAP 32768
static NGArgCacheEnt *g_argCache = NULL;
static pthread_mutex_t g_argCacheLock = PTHREAD_MUTEX_INITIALIZER;
static id<MTLBuffer> g_argChunkCur = nil; static NSUInteger g_argChunkOff = 0; static uint64_t g_argBytesTotal = 0;
static NSMutableArray *g_argChunks = nil;
static inline uint64_t ng_mix64(uint64_t h, uint64_t v) { h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2); return h ? h : 1; }
static _Atomic uint64_t g_bd_sameaccel_samekey, g_bd_samekey_seen, g_bd_newkey, g_bd_content_changed, g_bd_content_same, g_bd_builds, g_bd_scratch_overlap, g_bd_scratch_calls, g_bd_maxscratch, g_bd_same_prims, g_bd_changed_prims;
typedef struct { uint64_t key, lastP, content; int valid; uint64_t lastSeenFrame; } NGBdEnt;
static NGBdEnt g_bd_tab[4096];
static pthread_mutex_t g_bd_lock = PTHREAD_MUTEX_INITIALIZER;
static _Atomic uint64_t g_gpu_busy_ns, g_gpu_commits;
static _Atomic uint64_t g_live_mem_bytes;
static NSHashTable *g_allMemBlocks = nil;
static pthread_mutex_t g_allMemBlocksLock = PTHREAD_MUTEX_INITIALIZER;
static _Atomic uint64_t g_dc_ns[8], g_dc_cnt[8];
enum { NG_T_PREP=0, NG_T_PREP_STATE, NG_T_PREP_VB, NG_T_PREP_BIND, NG_T_BIND_HIT, NG_T_BIND_MISS, NG_T_RENC, NG_T_COMP, NG_T_DC_RENC, NG_T_DC_BAR, NG_T_DC_ATT, NG_T_DC_PREP, NG_T_DC_EXEC, NG_T_BEGIN_CREATE, NG_T_PUSH, NG_T_PUSH_PTR, NG_T_PUSH_CPY, NG_T_PUSH_SET, NG_T_COUNT };
static _Atomic uint64_t g_ngt[NG_T_COUNT];
#define NGT_ADD(i, dt) atomic_fetch_add(&g_ngt[i], (uint64_t)(dt))
static _Atomic uint64_t g_dbg_arena_bytes, g_dbg_icb_cmds, g_dbg_icb_chunks, g_dbg_desc_bytes, g_dbg_desc_bufs, g_dbg_tlas_aux_bytes, g_dbg_mem_bytes, g_dbg_mem_max, g_dbg_img_bytes, g_dbg_img_max;
static _Atomic uint64_t g_dbg_live_sparse_buf_bytes, g_dbg_live_sparse_buf_count, g_dbg_sparse_buf_created;
/* P8 sparse-buffer semantics/lifetime/residency tracking (64 KiB guest sparse pages). */
#define NG_SPARSE_PAGE_SIZE 65536ull
typedef struct NGSparsePageRef { void *mem; uint64_t memPage; } NGSparsePageRef;
typedef struct NGSparseBufTrack {
    uint64_t size, createMs, destroyMs;
    uint32_t flags, usage, pageCount, placement;
    NGSparsePageRef *pages;
    uint64_t mappedPages, peakMappedPages, peakMappedMs;
    uint64_t mapEvents, unmapEvents, replacePages, duplicatePages, bindCalls;
    uint64_t mapPagesCum, unmapPagesCum;
    void *lastMem;
    uint64_t lastMemOff;
} NGSparseBufTrack;
static NSHashTable *g_sparseLiveBufs = nil;
static pthread_mutex_t g_sparseLock = PTHREAD_MUTEX_INITIALIZER;
static _Atomic uint64_t g_sparseLiveVirtBytes, g_sparsePeakVirtBytes, g_sparseMappedBytes, g_sparsePeakMappedBytes;
static _Atomic uint64_t g_sparseQueueCalls, g_sparseRanges, g_sparseMapRanges, g_sparseUnmapRanges;
static _Atomic uint64_t g_sparseMappedPages, g_sparseMapPagesTotal, g_sparseUnmapPagesTotal, g_sparseReplacePages, g_sparseDupPages;
static _Atomic uint64_t g_sparseOverlapEvents, g_sparseLiveCount, g_sparseCreated, g_sparseFreed, g_sparseBadMem, g_sparseBoundsErrors;
static _Atomic uint64_t g_sparseBackingHeapBytes, g_sparseBackingHeapPeakBytes, g_sparseMetalMapOps, g_sparseMetalUnmapOps, g_sparseMetalFail;
static _Atomic uint64_t g_icbColdTrimBytes, g_icbColdTrimEvents;
static _Atomic uint64_t g_procFootprintHighWaterMb;
static _Atomic uint64_t g_dbg_live_icb_bytes;
static _Atomic uint64_t g_dbg_live_img_bytes, g_dbg_live_img_count, g_dbg_img_created, g_dbg_img_destroyed, g_dbg_live_mtl_buf_bytes, g_dbg_live_tlas_aux_bytes, g_dbg_live_accel_recycle_bytes, g_dbg_live_desc_bytes;
#define NG_IMG_HIST_N 256
static _Atomic uint64_t g_img_hist_bytes[NG_IMG_HIST_N], g_img_hist_count[NG_IMG_HIST_N];
static _Atomic uint64_t g_img_req_mb_hist[8];
static _Atomic uint64_t g_dbg_alloc_calls, g_dbg_bind_calls, g_dbg_bind_msize_sum, g_dbg_bind_bytes, g_dbg_bind_big_img_bytes, g_dbg_bind_big_mem_bytes;
static _Atomic uint64_t g_dbg_live_img_heap_bytes, g_dbg_live_img_heap_count, g_dbg_live_img_standalone_bytes, g_dbg_img_logical_live_bytes, g_dbg_img_heap_binds, g_dbg_img_heap_fallbacks;
static _Atomic uint64_t g_blas_cache_hits, g_blas_cache_misses, g_blas_cache_dynamic, g_blas_builds_fresh, g_blas_hash_bytes;
static _Atomic uint64_t g_blas_hash_written, g_blas_hash_unreadable, g_blas_hash_toolarge;
static _Atomic uint64_t g_wr_persist_new, g_wr_persist_mb, g_wr_transient_new;
static _Atomic uint64_t g_dbg_cmd_live, g_dbg_cmd_created, g_dbg_cmd_freed;
static _Atomic uint64_t g_lastPresentMs;
static _Atomic uint64_t g_submitIssuedSerial = 0;
static _Atomic uint64_t g_submitCompletedSerial = 0;
static int g_maxInflight = 12;
static _Atomic int g_maxInflightCur = 12;
static _Atomic int g_adaptiveInflight = 0;
typedef struct { uint64_t gpu, size, until; } NGGpuWriteRange;
static NGGpuWriteRange *g_gpuWriteRanges = NULL;
static uint32_t g_gpuWriteCount = 0, g_gpuWriteCap = 0;
static pthread_mutex_t g_gpuWriteLock = PTHREAD_MUTEX_INITIALIZER;
/* Persistent entries (UINT64_MAX) come from shaders binding potentially-writable
 * storage buffers and never expire. Transfer writes expire once the batch that
 * may contain them has completed; while pending they conservatively block
 * host-content caching so a static-BLAS cache can never observe stale uploads. */
static void ng_mark_gpu_write_range_ex(uint64_t gpu, uint64_t size, BOOL persistent) {
    if (!gpu || !size) return;
    uint64_t until = persistent ? UINT64_MAX : (atomic_load_explicit(&g_submitIssuedSerial, memory_order_relaxed) + (uint64_t)g_maxInflight * 4ull + 16ull);
    pthread_mutex_lock(&g_gpuWriteLock);
    for (uint32_t i = 0; i < g_gpuWriteCount; i++) {
        NGGpuWriteRange *r = &g_gpuWriteRanges[i];
        if (r->gpu == gpu && r->size == size) {
            if (persistent) { if (r->until != UINT64_MAX) { r->until = UINT64_MAX; atomic_fetch_add(&g_wr_persist_new, 1); atomic_fetch_add(&g_wr_persist_mb, (size + 999999) / 1000000); } pthread_mutex_unlock(&g_gpuWriteLock); return; }
            if (r->until == UINT64_MAX || r->until >= until) { pthread_mutex_unlock(&g_gpuWriteLock); return; }
            r->until = until; pthread_mutex_unlock(&g_gpuWriteLock); return;
        }
    }
    if (g_gpuWriteCount == g_gpuWriteCap) {
        uint32_t nc = g_gpuWriteCap ? g_gpuWriteCap * 2 : 256;
        NGGpuWriteRange *nr = (NGGpuWriteRange *)realloc(g_gpuWriteRanges, (size_t)nc * sizeof(*nr));
        if (!nr) { pthread_mutex_unlock(&g_gpuWriteLock); return; }
        g_gpuWriteRanges = nr; g_gpuWriteCap = nc;
    }
    g_gpuWriteRanges[g_gpuWriteCount].gpu = gpu;
    g_gpuWriteRanges[g_gpuWriteCount].size = size;
    g_gpuWriteRanges[g_gpuWriteCount].until = until;
    g_gpuWriteCount++;
    if (persistent) { atomic_fetch_add(&g_wr_persist_new, 1); atomic_fetch_add(&g_wr_persist_mb, (size + 999999) / 1000000); }
    else atomic_fetch_add(&g_wr_transient_new, 1);
    pthread_mutex_unlock(&g_gpuWriteLock);
}
static inline void ng_mark_gpu_write_range(uint64_t gpu, uint64_t size) { ng_mark_gpu_write_range_ex(gpu, size, NO); }
static inline void ng_mark_gpu_write_range_persistent(uint64_t gpu, uint64_t size) { ng_mark_gpu_write_range_ex(gpu, size, YES); }
static BOOL ng_range_gpu_written(uint64_t gpu, uint64_t size) {
    if (!gpu || !size) return NO;
    uint64_t completed = atomic_load_explicit(&g_submitCompletedSerial, memory_order_acquire);
    pthread_mutex_lock(&g_gpuWriteLock);
    if (g_gpuWriteCount == 0) { pthread_mutex_unlock(&g_gpuWriteLock); return NO; }
    uint32_t w = 0;
    for (uint32_t i = 0; i < g_gpuWriteCount; i++) {
        NGGpuWriteRange r = g_gpuWriteRanges[i];
        if (r.until != UINT64_MAX && r.until <= completed) continue;
        g_gpuWriteRanges[w++] = r;
    }
    g_gpuWriteCount = w;
    uint64_t end = gpu + size;
    BOOL hit = NO;
    for (uint32_t i = 0; i < g_gpuWriteCount; i++) {
        NGGpuWriteRange *r = &g_gpuWriteRanges[i];
        if (r->gpu < end && r->gpu + r->size > gpu) { hit = YES; break; }
    }
    pthread_mutex_unlock(&g_gpuWriteLock);
    return hit;
}
static BOOL ng_gpu_write_overlap_info(uint64_t gpu, uint64_t size, uint64_t *outGpu, uint64_t *outSize, uint64_t *outUntil) {
    uint64_t completed = atomic_load_explicit(&g_submitCompletedSerial, memory_order_acquire);
    pthread_mutex_lock(&g_gpuWriteLock);
    uint64_t end = gpu + size; BOOL hit = NO;
    for (uint32_t i = 0; i < g_gpuWriteCount; i++) {
        NGGpuWriteRange *r = &g_gpuWriteRanges[i];
        if (r->until != UINT64_MAX && r->until <= completed) continue;
        if (r->gpu < end && r->gpu + r->size > gpu) {
            hit = YES;
            if (outGpu) *outGpu = r->gpu; if (outSize) *outSize = r->size; if (outUntil) *outUntil = r->until;
            break;
        }
    }
    pthread_mutex_unlock(&g_gpuWriteLock);
    return hit;
}
#define NG_PROF_MAX_ENTRIES 1024
#define NG_PROF_HEAPS 16
#define NG_PROF_SLICES_PER_HEAP 4
#define NG_PROF_SLICES (NG_PROF_HEAPS * NG_PROF_SLICES_PER_HEAP)
static int g_gpu_prof = 0;
static int g_op_timing = 0;
static int g_dbg_timers = 0;
static int g_hazard_untracked = 0;
static id<MTL4CounterHeap> g_profHeaps[NG_PROF_HEAPS];
static _Atomic uint64_t g_profNoSlice, g_profOverflow;
static int g_profHeapN = 0;
static _Atomic uint64_t g_profSliceMask;
static inline int ng_prof_slice_acquire(void) {
    uint64_t mask = atomic_load_explicit(&g_profSliceMask, memory_order_relaxed);
    for (;;) {
        uint64_t freeBits = (~mask) & ((g_profHeapN * NG_PROF_SLICES_PER_HEAP >= 64) ? ~0ull : ((1ull << (g_profHeapN * NG_PROF_SLICES_PER_HEAP)) - 1ull));
        if (!freeBits) return -1;
        int sl = __builtin_ctzll(freeBits);
        if (atomic_compare_exchange_weak_explicit(&g_profSliceMask, &mask, mask | (1ull << sl), memory_order_acq_rel, memory_order_relaxed)) return sl;
    }
}
static inline void ng_prof_slice_release(int sl) {
    if (sl >= 0 && sl < NG_PROF_SLICES) atomic_fetch_and_explicit(&g_profSliceMask, ~(1ull << sl), memory_order_acq_rel);
}
static uint64_t g_profHeapCount;
static pthread_mutex_t g_gp_lock = PTHREAD_MUTEX_INITIALIZER;
static uint64_t g_gp_tag[512]; static double g_gp_raw[512]; static uint64_t g_gp_cnt[512]; static int g_gp_n = 0;
static _Atomic uint64_t g_profBadTs, g_profResolves, g_profEntriesSum, g_profEntriesMax;
static NSMutableDictionary *g_gp_desc;
static void ng_gp_add(uint64_t tag, uint64_t dt) {
    pthread_mutex_lock(&g_gp_lock);
    int i; for (i = 0; i < g_gp_n; i++) if (g_gp_tag[i] == tag) break;
    if (i == g_gp_n && g_gp_n < 512) { g_gp_tag[g_gp_n++] = tag; }
    if (i < 512) { g_gp_raw[i] += (double)dt; g_gp_cnt[i]++; }
    pthread_mutex_unlock(&g_gp_lock);
}
static void ng_gp_reg_desc(uint64_t tag, NSString *desc) {
    pthread_mutex_lock(&g_gp_lock);
    if (!g_gp_desc) g_gp_desc = [NSMutableDictionary new];
    if (!g_gp_desc[@(tag)]) g_gp_desc[@(tag)] = desc;
    pthread_mutex_unlock(&g_gp_lock);
}
static void ng_gp_dump(double frames) {
    if (!g_gpu_prof) return;
    struct { uint64_t tag; double raw; uint64_t cnt; } e[512]; int n;
    NSString *descs[512];
    pthread_mutex_lock(&g_gp_lock);
    n = g_gp_n;
    for (int i = 0; i < n; i++) { e[i].tag = g_gp_tag[i]; e[i].raw = g_gp_raw[i]; e[i].cnt = g_gp_cnt[i]; descs[i] = g_gp_desc ? (g_gp_desc[@(e[i].tag)] ?: @"?") : @"?"; }
    g_gp_n = 0; memset(g_gp_raw, 0, sizeof g_gp_raw); memset(g_gp_cnt, 0, sizeof g_gp_cnt);
    pthread_mutex_unlock(&g_gp_lock);
    for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) if (e[j].raw > e[i].raw) { typeof(e[0]) t = e[i]; e[i] = e[j]; e[j] = t; NSString *td = descs[i]; descs[i] = descs[j]; descs[j] = td; }
    double total = 0;
    for (int i = 0; i < n; i++) total += e[i].raw;
    double fr = frames > 0 ? frames : 1.0;
    NG_LOG("GPUPROF total_ticks=%.0f total_ms_per_frame=%.2f tags=%d badts=%llu resolves=%llu entrysum=%llu entrymax=%llu", total, total / 24000.0 / fr, n, (unsigned long long)atomic_exchange(&g_profBadTs, 0), (unsigned long long)g_profResolves, (unsigned long long)g_profEntriesSum, (unsigned long long)g_profEntriesMax);
    g_profEntriesSum = 0; g_profEntriesMax = 0;
    for (int i = 0; i < n && i < 80; i++) {
        NG_LOG("GPUPROF tag=0x%llx ms=%.2f calls=%.1f %s", (unsigned long long)e[i].tag, e[i].raw / 24000.0 / fr, (double)e[i].cnt / fr, descs[i].UTF8String);
    }
}
static _Atomic uint64_t g_dbg_dynbinds, g_dbg_cachehits, g_dbg_cachemiss, g_dbg_encodeelems, g_dbg_encodebytes, g_dbg_bindsets, g_dbg_usedres, g_dbg_resuniq, g_st_draw, g_st_draw_skip, g_st_draw_ind, g_st_draw_count, g_st_bind_pipe, g_st_bind_set, g_st_dispatch, g_st_clear, g_st_present, g_st_acq, g_st_trace, g_st_tlas, g_st_blas;
static uint64_t ng_present_count(void) { return atomic_load(&g_st_present); }
static NSRecursiveLock *g_ngResLock;
static NSLock *g_ngSubmitLock;
static NSRecursiveLock *g_ngRangeLock;
static void ng_locks_init(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{ g_ngResLock = [NSRecursiveLock new]; g_ngSubmitLock = [NSLock new]; g_ngRangeLock = [NSRecursiveLock new]; });
}
// Fast open-addressed set of unretained object pointers (raw residency tracking).
typedef struct { uintptr_t *keys; uint32_t cap, count; } NGPtrSet;
static inline uint64_t ng_ptr_hash(uintptr_t k) { k ^= k >> 33; k *= 0xff51afd7ed558ccdull; k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ull; k ^= k >> 33; return k; }
static void ng_ps_init(NGPtrSet *s) { s->keys = NULL; s->cap = 0; s->count = 0; }
static void ng_ps_free(NGPtrSet *s) { free(s->keys); s->keys = NULL; s->cap = 0; s->count = 0; }
static void ng_ps_clear(NGPtrSet *s) { if (s->keys && s->count) memset(s->keys, 0, (size_t)s->cap * sizeof(uintptr_t)); s->count = 0; }
static void ng_ps_grow(NGPtrSet *s) {
    uint32_t nc = s->cap ? s->cap * 2 : 64;
    uintptr_t *nk = (uintptr_t *)calloc(nc, sizeof(uintptr_t));
    if (!nk) abort();
    if (s->keys) {
        uint32_t mask = nc - 1;
        for (uint32_t j = 0; j < s->cap; j++) { uintptr_t v = s->keys[j]; if (v) { uint32_t i = (uint32_t)ng_ptr_hash(v) & mask; while (nk[i]) i = (i + 1) & mask; nk[i] = v; } }
        free(s->keys);
    }
    s->keys = nk; s->cap = nc;
}
static inline BOOL ng_ps_add(NGPtrSet *s, uintptr_t k) {
    if (!k) return NO;
    if ((uint64_t)s->count * 10 >= (uint64_t)s->cap * 7) ng_ps_grow(s);
    uint32_t mask = s->cap - 1, i = (uint32_t)ng_ptr_hash(k) & mask;
    while (s->keys[i]) { if (s->keys[i] == k) return NO; i = (i + 1) & mask; }
    s->keys[i] = k; s->count++; return YES;
}
static inline BOOL ng_ps_has(const NGPtrSet *s, uintptr_t k) {
    if (!s->cap) return NO;
    uint32_t mask = s->cap - 1, i = (uint32_t)ng_ptr_hash(k) & mask;
    while (s->keys[i]) { if (s->keys[i] == k) return YES; i = (i + 1) & mask; }
    return NO;
}
static BOOL ng_ps_remove(NGPtrSet *s, uintptr_t k) {
    if (!s->cap) return NO;
    uint32_t mask = s->cap - 1, i = (uint32_t)ng_ptr_hash(k) & mask;
    while (s->keys[i]) { if (s->keys[i] == k) break; i = (i + 1) & mask; }
    if (!s->keys[i]) return NO;
    s->count--;
    uint32_t j = i;
    for (;;) {
        j = (j + 1) & mask; uintptr_t v = s->keys[j];
        if (!v) { s->keys[i] = 0; break; }
        uint32_t h = (uint32_t)ng_ptr_hash(v) & mask;
        if ((j > i) ? (h <= i || h > j) : (h <= i && h > j)) { s->keys[i] = v; i = j; }
    }
    return YES;
}
// Stamped residency map: key -> last used batch number.
typedef struct { uintptr_t *keys; uint64_t *stamps; uint32_t cap, count; } NGResMap;
static NGResMap g_resMap;
static NGPtrSet g_liveAccels;
static NGPtrSet g_activeRes;
static os_unfair_lock g_activeResLock = OS_UNFAIR_LOCK_INIT;
static uint64_t g_resBatch = 1;
static _Atomic uint64_t g_ngFrameEpoch = 1;
static _Atomic uint64_t g_descSetSerial = 1;
static int g_displaySync = 1;
static int g_swapImages = 3;
static int g_gpu_split = 0;
static int g_gpu_inenc = 0;
static int g_lowLatency = 0;   // 0 off, 1 native low-latency scheduling, 2 low-latency + boost
static int g_latencyStats = 0;
static _Atomic uint64_t g_inputEventNs = 0, g_inputEventCount = 0;
static _Atomic int g_inAcqPending = 0, g_inPresPending = 0;
static _Atomic uint64_t g_latAcqSamples = 0, g_latAcqSumNs = 0, g_latAcqMaxNs = 0;
static _Atomic uint64_t g_latPresSamples = 0, g_latPresSumNs = 0, g_latPresMaxNs = 0;
static _Atomic uint64_t g_latLastFrameNs = 0, g_latFrameSamples = 0, g_latFrameSumNs = 0, g_latFrameMaxNs = 0;
static _Atomic uint64_t g_latLastStatNs = 0, g_latLastStatPresent = 0, g_latLastStatInput = 0, g_latLastStatGen = 0;
static _Atomic uint64_t g_fgGenTotal = 0;
void mt8_native_guest_note_input_event(void) {
    uint64_t t = ng_now_ns();
    atomic_store_explicit(&g_inputEventNs, t, memory_order_relaxed);
    atomic_store_explicit(&g_inAcqPending, 1, memory_order_release);
    atomic_store_explicit(&g_inPresPending, 1, memory_order_release);
    atomic_fetch_add_explicit(&g_inputEventCount, 1, memory_order_relaxed);
}
static void ng_latency_note_acquire(void) {
    if (atomic_exchange_explicit(&g_inAcqPending, 0, memory_order_acq_rel) != 1) return;
    uint64_t now = ng_now_ns(), in = atomic_load_explicit(&g_inputEventNs, memory_order_relaxed);
    if (!in || now < in || now - in > 500000000ull) return;
    uint64_t d = now - in;
    atomic_fetch_add(&g_latAcqSamples, 1);
    atomic_fetch_add(&g_latAcqSumNs, d);
    uint64_t m = atomic_load(&g_latAcqMaxNs);
    while (d > m && !atomic_compare_exchange_weak(&g_latAcqMaxNs, &m, d)) {}
}
static void ng_latency_note_present(uint64_t pn) {
    uint64_t now = ng_now_ns();
    if (atomic_exchange_explicit(&g_inPresPending, 0, memory_order_acq_rel) == 1) {
        uint64_t in = atomic_load_explicit(&g_inputEventNs, memory_order_relaxed);
        if (in && now >= in && now - in <= 500000000ull) {
            uint64_t d = now - in;
            atomic_fetch_add(&g_latPresSamples, 1);
            atomic_fetch_add(&g_latPresSumNs, d);
            uint64_t m = atomic_load(&g_latPresMaxNs);
            while (d > m && !atomic_compare_exchange_weak(&g_latPresMaxNs, &m, d)) {}
        }
    }
    uint64_t prev = atomic_exchange(&g_latLastFrameNs, now);
    if (prev && now > prev && now - prev < 500000000ull) {
        uint64_t d = now - prev;
        atomic_fetch_add(&g_latFrameSamples, 1);
        atomic_fetch_add(&g_latFrameSumNs, d);
        uint64_t m = atomic_load(&g_latFrameMaxNs);
        while (d > m && !atomic_compare_exchange_weak(&g_latFrameMaxNs, &m, d)) {}
    }
    if (!g_latencyStats) return;
    uint64_t lastStat = atomic_load(&g_latLastStatNs);
    if (!lastStat) { atomic_store(&g_latLastStatNs, now); atomic_store(&g_latLastStatPresent, pn); atomic_store(&g_latLastStatInput, atomic_load(&g_inputEventCount)); return; }
    if (now - lastStat < 5000000000ull) return;
    uint64_t prevPn = atomic_exchange(&g_latLastStatPresent, pn);
    uint64_t inCnt = atomic_load(&g_inputEventCount);
    uint64_t prevIn = atomic_exchange(&g_latLastStatInput, inCnt);
    atomic_store(&g_latLastStatNs, now);
    uint64_t acqN = atomic_exchange(&g_latAcqSamples, 0), acqS = atomic_exchange(&g_latAcqSumNs, 0), acqM = atomic_exchange(&g_latAcqMaxNs, 0);
    uint64_t presN = atomic_exchange(&g_latPresSamples, 0), presS = atomic_exchange(&g_latPresSumNs, 0), presM = atomic_exchange(&g_latPresMaxNs, 0);
    uint64_t frN = atomic_exchange(&g_latFrameSamples, 0), frS = atomic_exchange(&g_latFrameSumNs, 0), frM = atomic_exchange(&g_latFrameMaxNs, 0);
    uint64_t iw = atomic_load(&g_t_inflight_wait_ns);
    (void)iw;
    double elapsed = (double)(now - lastStat) / 1e9;
    uint64_t genTotal = atomic_load(&g_fgGenTotal);
    uint64_t prevGen = atomic_exchange(&g_latLastStatGen, genTotal);
    uint64_t genDelta = genTotal >= prevGen ? genTotal - prevGen : 0;
    uint64_t presented = pn - prevPn;
    NG_LOG("[MT8-LL] mode=%d max_inflight=%d swap_images=%d display_sync=%d rendered=%llu generated=%llu render_fps=%.1f display_fps=%.1f input_events=%llu | in->acquire avg=%.2fms max=%.2fms n=%llu | in->present avg=%.2fms max=%.2fms n=%llu | frame_interval mean=%.2fms max=%.2fms n=%llu",
           g_lowLatency, g_maxInflight, g_swapImages, g_displaySync, (unsigned long long)presented,
           (unsigned long long)genDelta, elapsed > 0 ? (double)presented / elapsed : 0.0,
           elapsed > 0 ? (double)(presented + genDelta) / elapsed : 0.0,
           (unsigned long long)(inCnt - prevIn),
           acqN ? (double)acqS / 1e6 / (double)acqN : 0.0, (double)acqM / 1e6, (unsigned long long)acqN,
           presN ? (double)presS / 1e6 / (double)presN : 0.0, (double)presM / 1e6, (unsigned long long)presN,
           frN ? (double)frS / 1e6 / (double)frN : 0.0, (double)frM / 1e6, (unsigned long long)frN);
}
static void ng_rm_grow(NGResMap *m) {
    uint32_t nc = m->cap ? m->cap * 2 : 1024;
    uintptr_t *nk = (uintptr_t *)calloc(nc, sizeof(uintptr_t));
    uint64_t *ns = (uint64_t *)calloc(nc, sizeof(uint64_t));
    if (!nk || !ns) abort();
    if (m->keys) {
        uint32_t mask = nc - 1;
        for (uint32_t j = 0; j < m->cap; j++) { uintptr_t v = m->keys[j]; if (v) { uint32_t i = (uint32_t)ng_ptr_hash(v) & mask; while (nk[i]) i = (i + 1) & mask; nk[i] = v; ns[i] = m->stamps[j]; } }
        free(m->keys); free(m->stamps);
    }
    m->keys = nk; m->stamps = ns; m->cap = nc;
}
static BOOL ng_rm_touch(NGResMap *m, uintptr_t k, uint64_t stamp) {
    if (!k) return NO;
    if ((uint64_t)m->count * 10 >= (uint64_t)m->cap * 7) ng_rm_grow(m);
    uint32_t mask = m->cap - 1, i = (uint32_t)ng_ptr_hash(k) & mask;
    while (m->keys[i]) { if (m->keys[i] == k) { m->stamps[i] = stamp; return NO; } i = (i + 1) & mask; }
    m->keys[i] = k; m->stamps[i] = stamp; m->count++; return YES;
}
static BOOL ng_rm_remove(NGResMap *m, uintptr_t k) {
    if (!m->cap) return NO;
    uint32_t mask = m->cap - 1, i = (uint32_t)ng_ptr_hash(k) & mask;
    while (m->keys[i]) { if (m->keys[i] == k) break; i = (i + 1) & mask; }
    if (!m->keys[i]) return NO;
    m->count--;
    uint32_t j = i;
    for (;;) {
        j = (j + 1) & mask; uintptr_t v = m->keys[j];
        if (!v) { m->keys[i] = 0; m->stamps[i] = 0; break; }
        uint32_t h = (uint32_t)ng_ptr_hash(v) & mask;
        if ((j > i) ? (h <= i || h > j) : (h <= i && h > j)) { m->keys[i] = v; m->stamps[i] = m->stamps[j]; i = j; }
    }
    return YES;
}
@class NGDevice;
static void ng_capture_pending_screenshot(NGDevice *dev, id<MTLTexture> tex);
static void ng_load_manifest(void) {
    if (g_shaders) return;
    { const char *tv = getenv("MT8_TRACE_PRESENT"); if (tv && *tv) g_traceFrame = strtol(tv, NULL, 10); }
    { const char *gv = getenv("MT8_GPU_PROF"); if (gv && *gv) g_gpu_prof = 1; }
    { const char *hv = getenv("MT8_TRACE_HEAVY"); if (hv && *hv) g_traceHeavy = atoi(hv); }
    g_shaders = [NSMutableDictionary new];
    g_libs = [NSMutableDictionary new];
    g_funcs = [NSMutableDictionary new];
    NSMutableArray<NSString *> *cands = [NSMutableArray new];
    const char *env = getenv("MT8_GUEST_AOT_DIR");
    if (env && *env) [cands addObject:@(env)];
    char exe[1024]; uint32_t n = sizeof exe;
    if (_NSGetExecutablePath(exe, &n) == 0) {
        char *slash = strrchr(exe, '/'); if (slash) *slash = 0;
        [cands addObject:[NSString stringWithFormat:@"%s/../Resources/guest-aot", exe]];
        [cands addObject:[NSString stringWithFormat:@"%s/Resources/guest-aot", exe]];
    }
    [cands addObject:@"optimized-renderer/guest-aot"];
    NSString *found = nil;
    for (NSString *c in cands) {
        if ([[NSFileManager defaultManager] fileExistsAtPath:[c stringByAppendingPathComponent:@"manifest.txt"]]) { found = c; break; }
    }
    if (!found) { NG_LOG("FATAL manifest.txt not found (resources dir missing)"); abort(); }
    g_aot_dir = found;
    for (NSString *mf in @[@"manifest.txt", @"guest_rt_manifest.txt"]) {
        NSString *mpath = [found stringByAppendingPathComponent:mf];
        if (![[NSFileManager defaultManager] fileExistsAtPath:mpath]) continue;
        NSString *text = [NSString stringWithContentsOfFile:mpath encoding:NSUTF8StringEncoding error:nil];
        if (!text) { NG_LOG("FATAL cannot read manifest %s", mpath.UTF8String); abort(); }
        for (NSString *line in [text componentsSeparatedByString:@"\n"]) {
            if (line.length < 2) continue;
            char k = 0; unsigned long long h = 0; char a[256] = "", b[256] = "";
            if (sscanf(line.UTF8String, "S %llx %c %255s %127s", &h, &k, a, b) == 4) {
                NGShaderInfo *s = [NGShaderInfo new]; s.hash64 = h; s.stage = k; s.entry = @(a); s.lib = @(b);
                g_shaders[@(h)] = s; continue;
            }
            unsigned long long lh = 0;
            if (sscanf(line.UTF8String, "T %llx", &lh) == 1) {
                NGShaderInfo *s = g_shaders[@(lh)];
                unsigned set, buf, size;
                if (s && sscanf(line.UTF8String, "T %llx %u %u %u", &lh, &set, &buf, &size) == 4 && set < NG_SETS) { s->_setBuf[set] = (int32_t)buf; s->_setSize[set] = size; }
                continue;
            }
            if (sscanf(line.UTF8String, "F %llx", &lh) == 1) {
                NGShaderInfo *s = g_shaders[@(lh)];
                unsigned set, bind, off, cnt; char kind;
                if (s && sscanf(line.UTF8String, "F %llx %u %u %u %u %c", &lh, &set, &bind, &off, &cnt, &kind) == 6 && set < NG_SETS) {
                    NGField *f = [NGField new]; f.set = set; f.binding = bind; f.offset = off; f.count = cnt; f.kind = kind;
                    [s.setFields[set] addObject:f];
                    if (kind == 'a' || kind == 'x') s->_setHasAccel[set] = 1;
                }
                continue;
            }
            if ((line.UTF8String[0] == 'P' || line.UTF8String[0] == 'W') && sscanf(line.UTF8String, "%*c %llx", &lh) == 1) {
                NGShaderInfo *s = g_shaders[@(lh)];
                if (!s) continue;
                if (line.UTF8String[0] == 'P') { unsigned buf; if (sscanf(line.UTF8String, "P %llx %u", &lh, &buf) == 2) s.pushIndex = (int32_t)buf; }
                else { unsigned x = 1, y = 1, z = 1; if (sscanf(line.UTF8String, "W %llx %u %u %u", &lh, &x, &y, &z) >= 2) { s->_wg[0] = x; s->_wg[1] = y; s->_wg[2] = z; } }
                continue;
            }
        }
    }
    for (NSNumber *key in g_shaders) {
        NGShaderInfo *s = g_shaders[key];
        for (int set = 0; set < NG_SETS; set++) {
            uint64_t sig = 0xcbf29ce484222325ull ^ ((uint64_t)s->_setSize[set] << 1) ^ (uint64_t)(uint32_t)s->_setBuf[set];
            NSArray<NGField *> *fa = s.setFields[set];
            uint32_t fn = (uint32_t)fa.count;
            if (fn) {
                s->_fieldsC[set] = (NGFieldC *)calloc(fn, sizeof(NGFieldC));
                if (!s->_fieldsC[set]) abort();
            }
            s->_fieldCount[set] = fn;
            uint32_t k = 0;
            for (NGField *f in fa) {
                NGFieldC *d = &s->_fieldsC[set][k++];
                d->binding = f.binding; d->offset = f.offset; d->count = f.count; d->kind = (uint8_t)f.kind;
                uint64_t v = (uint64_t)f.binding | ((uint64_t)(uint8_t)f.kind << 16) | ((uint64_t)f.offset << 24) | ((uint64_t)f.count << 48);
                sig = (sig ^ v) * 0x100000001b3ull;
            }
            s->_setSig[set] = sig | 1ull;
        }
    }
    { NSString *sp = [found stringByAppendingPathComponent:@"ssbo_writes.txt"];
      if (![[NSFileManager defaultManager] fileExistsAtPath:sp]) sp = [found stringByAppendingPathComponent:@"ssbo.txt"];
      NSString *st = [[NSFileManager defaultManager] fileExistsAtPath:sp] ? [NSString stringWithContentsOfFile:sp encoding:NSUTF8StringEncoding error:nil] : nil;
      NSUInteger write_entries = 0;
      if (st) {
          for (NSString *line in [st componentsSeparatedByString:@"\n"]) {
              unsigned long long sh = 0; unsigned set = 0, bind = 0;
              if (sscanf(line.UTF8String, "%llx %u %u", &sh, &set, &bind) == 3 && set < NG_SETS) {
                  NGShaderInfo *si = g_shaders[@(sh)];
                  if (si) { if (bind < 64) si->_ssboLo[set] |= (1ull << bind); else if (bind < 128) si->_ssboHi[set] |= (1ull << (bind - 64)); write_entries++; }
              }
          }
      }
      if (!st || write_entries == 0) {
          NG_LOG("FATAL ssbo_writes.txt / ssbo.txt is missing or empty in %s; refusing unsafe static BLAS caching (generate a conservative map from the shader manifest)", g_aot_dir.UTF8String);
          abort();
      }
    }
    NG_LOG("manifest loaded dir=%s shaders=%lu", g_aot_dir.UTF8String, (unsigned long)g_shaders.count);
}
static NGShaderInfo *ng_shader_info(uint64_t hash) {
    ng_load_manifest();
    return g_shaders[@(hash)];
}
static id<MTLLibrary> ng_library(NSString *libfile) {
    @synchronized (g_libs) {
        id<MTLLibrary> l = g_libs[libfile];
        if (l) return l;
        NSString *path = [g_aot_dir stringByAppendingPathComponent:libfile];
        NSError *e = nil;
        l = [g_mtl_device newLibraryWithURL:[NSURL fileURLWithPath:path] error:&e];
        if (!l) { NG_LOG("FATAL metallib load %s: %s", path.UTF8String, e.localizedDescription.UTF8String ?: "error"); abort(); }
        g_libs[libfile] = l;
        return l;
    }
}
static id<MTLFunction> ng_function(NGShaderInfo *si) {
    @synchronized (g_funcs) {
        id<MTLFunction> f = g_funcs[@(si.hash64)];
        if (f) return f;
        id<MTLLibrary> l = ng_library(si.lib);
        f = [l newFunctionWithName:si.entry];
        if (!f) { NG_LOG("FATAL function %s missing in %s (hash=%016llx)", si.entry.UTF8String, si.lib.UTF8String, si.hash64); abort(); }
        g_funcs[@(si.hash64)] = f;
        return f;
    }
}

// ---------------------------------------------------------------------------
// Core native objects
// ---------------------------------------------------------------------------
typedef struct NGSlot {
    uint32_t type, initialized;
    union {
        struct { uint64_t buffer, offset, range; };
        struct { uint64_t imageView, sampler; };
        struct { uint64_t texel; };
        struct { uint64_t accel; };
    };
} NGSlot;

static uint64_t ng_hash_fnv(const void *data, size_t len) {
    const unsigned char *b = data;
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < len; i++) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

@class NGDevice, NGBuffer, NGMemory, NGImage, NGImageView, NGSampler, NGCommand, NGPipeline, NGDescriptorSet;

@interface NGResRem : NSObject
@property (nonatomic, strong) id<MTLAllocation> res;
@property (nonatomic) uint64_t target;
@end
@implementation NGResRem
@end

@class NGQueryPool;
@interface NGQueryGpuWriteRef : NSObject
@property (nonatomic, weak) NGQueryPool *pool;
@property (nonatomic) uint32_t first, count;
@end
@implementation NGQueryGpuWriteRef
@end
@interface NGSubmitBatch : NSObject
@property (nonatomic) uint64_t serial;
@property (nonatomic, strong) NSArray *cmds;
@property (nonatomic, strong) NSArray *fences;
@property (nonatomic, strong) NSArray *sems;
@property (nonatomic, strong) NSData *semVals;
@property (nonatomic, strong) NSArray *compactJobs;
@property (nonatomic, strong) NSArray *queryGpus;
@property (nonatomic) BOOL done;
@end
@implementation NGSubmitBatch
@end

@interface NGDevice : NSObject
@property (nonatomic, strong) id<MTLDevice> dev;
@property (nonatomic, strong) id<MTL4CommandQueue> queue;
@property (nonatomic, strong) id<MTLResidencySet> residency;
@property (nonatomic, strong) id<MTLSharedEvent> idleEvent;
@property (nonatomic) uint64_t idleValue;
@property (nonatomic, strong) NSMutableArray *pendingResidentAdd, *pendingResidentRemove, *deferredResidentRemove;
@property (nonatomic, strong) NSCondition *inflightCond;
@property (nonatomic, strong) NSMutableArray<NGSubmitBatch *> *pendingBatches;
@property (nonatomic) uint64_t completedSerial;
@property (nonatomic, strong) NSMutableSet *activeResidents;
@property (nonatomic, strong) NSMutableDictionary<NSNumber *, id<MTLComputePipelineState>> *computeStates;
@property (nonatomic, strong) id<MTLDepthStencilState> defaultDSS;
@property (nonatomic, strong) id<MTLBuffer> dummyMetaBuffer;
@property (nonatomic) uint64_t dummyMetaAddress;
@property (nonatomic) MT8RTContext rtCtx;
@property (nonatomic) void *rtCtxRaw;
@property (nonatomic, strong) id<MTL4Compiler> rtCompiler;
@property (nonatomic, strong) id<MTLCommandQueue> shotQueue;
@property (nonatomic, strong) id<MTLBuffer> rtLockTable;
@property (nonatomic, strong) id<MTLComputePipelineState> sanitizeState;
@property (nonatomic, strong) id<MTLComputePipelineState> icbEncodeState;
@property (nonatomic, strong) id<MTLComputePipelineState> tlasConvertState;
@property (nonatomic, strong) id<MTLBuffer> compactQueryBuf;
@property (nonatomic, strong) NSMutableDictionary<NSString *, id<MTLRenderPipelineState>> *clearPipelines;
- (void)addResident:(id<MTLAllocation>)a;
- (void)useResident:(id<MTLAllocation>)a;
- (void)removeResidentLater:(id<MTLAllocation>)a;
- (void)removeResidentDone:(id<MTLAllocation>)a;
- (void)markResidentBatch:(const id __unsafe_unretained *)objs count:(NSUInteger)n;
- (void)flushResidency;
- (void)activateResidents:(NSSet *)set;
- (void)deactivateResidents;
@end
static void ng_sys_mem_snapshot(uint64_t *swap_used, uint64_t *free_mb, uint64_t *avail_mb) {
    uint64_t su = 0, fm = 0, am = 0;
    /* P4: struct xsw_usage fields are total, avail, used, pagesize, encrypted.
     * The old array read used swap[1] = xsu_avail, not xsu_used. */
    struct xsw_usage swap = {0}; size_t sl = sizeof swap;
    if (sysctlbyname("vm.swapusage", &swap, &sl, NULL, 0) == 0) su = (uint64_t)swap.xsu_used;
    vm_statistics64_data_t vmst; mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vmst, &cnt) == KERN_SUCCESS) {
        uint64_t page = (uint64_t)sysconf(_SC_PAGESIZE);
        fm = ((uint64_t)vmst.free_count + vmst.speculative_count) * page / (1024ull * 1024ull);
        am = fm + (uint64_t)vmst.inactive_count * page / (1024ull * 1024ull);
    }
    if (swap_used) *swap_used = su;
    if (free_mb) *free_mb = fm;
    if (avail_mb) *avail_mb = am;
}
static void ng_as_diag_dump(const char *tag);
static void ng_log_mem_snapshot(const char *tag) {
    uint64_t sw = 0, fm = 0, am = 0;
    ng_sys_mem_snapshot(&sw, &fm, &am);
    MT8RTStats rst; memset(&rst, 0, sizeof rst);
    if (g_ng_dev && g_ng_dev.rtCtx) mt8_rt_context_stats(g_ng_dev.rtCtx, &rst);
    NG_LOG("MEMSNAP %s mtl_mb=%.0f maxws_mb=%.0f mem_live_mb=%.0f buf_live_mb=%.0f img_phys_mb=%.0f img_logical_mb=%.0f accel_live=%llu accel_mb=%.0f accel_retired=%llu recycle_mb=%.0f tlas_aux_mb=%.0f icb_live_mb=%.1f icb_chunks=%llu heavy=%d ascomp_swaps=%llu ascomp_saved_mb=%.1f ascomp_inflight_mb=%.1f swap_mb=%.0f free_mb=%.0f avail_mb=%.0f fault=%d",
           tag ? tag : "?",
           g_mtl_device ? (double)g_mtl_device.currentAllocatedSize / 1e6 : 0.0,
           g_mtl_device ? (double)g_mtl_device.recommendedMaxWorkingSetSize / 1e6 : 0.0,
           (double)atomic_load(&g_live_mem_bytes) / 1e6,
           (double)atomic_load(&g_dbg_live_mtl_buf_bytes) / 1e6,
           (double)(atomic_load(&g_dbg_live_img_bytes) + atomic_load(&g_dbg_live_img_heap_bytes)) / 1e6,
           (double)atomic_load(&g_dbg_img_logical_live_bytes) / 1e6,
           (unsigned long long)rst.live_accels, (double)rst.live_accel_bytes / 1e6, (unsigned long long)rst.retired_pending,
           (double)rst.accel_recycle_bytes / 1e6, (double)atomic_load(&g_dbg_live_tlas_aux_bytes) / 1e6,
           (double)atomic_load(&g_dbg_live_icb_bytes) / 1e6, (unsigned long long)atomic_load(&g_dbg_icb_chunks),
           (int)atomic_load(&g_heavyCmdCount),
           (unsigned long long)atomic_load(&g_compactSwaps), (double)atomic_load(&g_compactSavedBytes) / 1e6,
           (double)atomic_load(&g_compactInflightBytes) / 1e6,
           (double)sw / (1024.0 * 1024.0), (double)fm, (double)am, (int)atomic_load(&g_gpuFault));
}
static void ng_adaptive_inflight_update(uint64_t mtl, uint64_t maxws) {
    if (!atomic_load(&g_adaptiveInflight) || !maxws) return;
    int base = g_maxInflight;
    if (base <= 6) return;
    static int hiPct = -1, midPct = -1, loPct = -1;
    if (hiPct < 0) {
        hiPct = 48; midPct = 44; loPct = 38;
        const char *e = getenv("MT8_ADAPTIVE_INFLIGHT_PCT");
        if (e && *e) {
            int a = atoi(e);
            if (a >= 24 && a <= 80) { hiPct = a; midPct = a - 4; loPct = a - 10; if (loPct < 10) loPct = 10; }
        }
    }
    uint64_t hi = maxws * (uint64_t)hiPct / 100ull, mid = maxws * (uint64_t)midPct / 100ull, lo = maxws * (uint64_t)loPct / 100ull;
    int cur = atomic_load(&g_maxInflightCur), want = cur;
    if (mtl > hi) want = MIN(base, 6);
    else if (mtl > mid) { if (cur > 8) want = MIN(base, 8); }
    else if (cur == 6) want = (mtl < lo) ? base : 8;
    else if (cur == 8 && mtl < lo) want = base;
    if (want != cur) {
        atomic_store(&g_maxInflightCur, want);
        NG_LOG("MEMGOV adaptive_inflight old=%d new=%d base=%d mtl_mb=%.0f maxws_mb=%.0f pct=%d/%d/%d", cur, want, base,
               (double)mtl / 1e6, (double)maxws / 1e6, hiPct, midPct, loPct);
    }
}
static void ng_memory_governor_tick(void) {
    if (!g_mtl_device || !g_ng_dev) return;
    if (atomic_load(&g_safeStop)) return;
    { static int nd = -1; if (nd < 0) nd = getenv("MT8_NO_GOV") ? 1 : 0; if (nd) return; }
    uint64_t now = ng_now_ns() / 1000000ull;
    int forced = atomic_exchange(&g_forceMemReclaim, 0);
    if (!forced) {
        uint64_t last = atomic_load_explicit(&g_lastGovMs, memory_order_relaxed);
        if (now - last < 500ull) return;
        if (!atomic_compare_exchange_strong(&g_lastGovMs, &last, now)) return;
    } else {
        atomic_store_explicit(&g_lastGovMs, now, memory_order_relaxed);
    }
    uint64_t sw = 0, fm = 0, am = 0;
    ng_sys_mem_snapshot(&sw, &fm, &am);
    uint64_t mtl = g_mtl_device.currentAllocatedSize;
    uint64_t maxws = g_mtl_device.recommendedMaxWorkingSetSize ? g_mtl_device.recommendedMaxWorkingSetSize : (16ull << 30);
    ng_adaptive_inflight_update(mtl, maxws);
    /* Note: vm.swapusage on a machine that has been up for a while can have a baseline
     * of ~1 GB before the game starts, so swap thresholds must sit above that baseline. */
    BOOL over = (mtl > maxws * 68 / 100) || (sw > (2048ull << 20)) || (am < 2048ull);
    BOOL criticalNow = (mtl > maxws * 72 / 100) || (sw > (3072ull << 20)) || (am < 1280ull);
    BOOL emergency = (mtl > maxws * 85 / 100) || (sw > (2560ull << 20)) || (am < 768ull);
    int wasCrit = atomic_load_explicit(&g_memGovCritical, memory_order_relaxed);
    int wasEm = atomic_load_explicit(&g_memGovEmergency, memory_order_relaxed);
    BOOL critical = criticalNow || forced || emergency ||
                    (wasCrit && ((mtl > maxws * 69 / 100) || (sw > (3072ull << 20)) || (am < 1536ull)));
    int prevCrit = atomic_exchange(&g_memGovCritical, critical ? 1 : 0);
    int prevEm = atomic_exchange(&g_memGovEmergency, emergency ? 1 : 0);
    BOOL entered = critical && !prevCrit;
    BOOL emEntered = emergency && !prevEm;
    uint32_t epBumped = 0;
    if (entered || emEntered) epBumped = atomic_fetch_add(&g_icbPurgeEpoch, 1) + 1;
    if (entered) {
        NG_LOG("MEMGOV critical enter mtl_mb=%.0f/%.0f swap_mb=%.0f avail_mb=%.0f icb_live_mb=%.1f heavy=%d icb_epoch=%u forced=%d emergency=%d ascomp_swaps=%llu ascomp_saved_mb=%.1f",
               (double)mtl / 1e6, (double)maxws / 1e6, (double)sw / (1024.0 * 1024.0), (double)am,
               (double)atomic_load(&g_dbg_live_icb_bytes) / 1e6, (int)atomic_load(&g_heavyCmdCount),
               epBumped ? epBumped : atomic_load(&g_icbPurgeEpoch), forced, emergency ? 1 : 0,
               (unsigned long long)atomic_load(&g_compactSwaps), (double)atomic_load(&g_compactSavedBytes) / 1e6);
    }
    if (emEntered && !entered) {
        NG_LOG("MEMGOV emergency enter mtl_mb=%.0f/%.0f swap_mb=%.0f avail_mb=%.0f icb_live_mb=%.1f heavy=%d icb_epoch=%u ascomp_swaps=%llu ascomp_saved_mb=%.1f",
               (double)mtl / 1e6, (double)maxws / 1e6, (double)sw / (1024.0 * 1024.0), (double)am,
               (double)atomic_load(&g_dbg_live_icb_bytes) / 1e6, (int)atomic_load(&g_heavyCmdCount),
               epBumped ? epBumped : atomic_load(&g_icbPurgeEpoch),
               (unsigned long long)atomic_load(&g_compactSwaps), (double)atomic_load(&g_compactSavedBytes) / 1e6);
    }
    BOOL critLog = NO;
    uint64_t lastCL = atomic_load_explicit(&g_lastCritLogMs, memory_order_relaxed);
    if (critical && (entered || emEntered || forced || now - lastCL >= 2000ull)) {
        if (atomic_compare_exchange_strong(&g_lastCritLogMs, &lastCL, now)) critLog = YES;
    }
    if (over || critical) {
        /* Reclaim optional resources first; never lower rendering quality silently. */
        if (g_ng_dev.rtCtx) {
            uint64_t freed = 0;
            [g_ngResLock lock];
            mt8_rt_context_reap(g_ng_dev.rtCtx, NULL);
            if (critical || mtl > maxws * 8 / 10 || sw > (1024ull << 20)) {
                mt8_rt_context_trim(g_ng_dev.rtCtx, &freed);
            }
            [g_ngResLock unlock];
            if (freed + (1ull << 20) >= (8ull << 20)) NG_LOG("MEMGOV trimmed_rt_cache_mb=%.1f", (double)freed / 1e6);
        }
        if (critical) {
            /* Under working-set pressure release older idle command-buffer pools and re-pack
             * idle ICB/arena chunks once per pressure epoch. Emergency pressure (>=85% of the
             * recommended working set, low available memory, or heavy swap) keeps a tighter
             * idle command-cache limit and forces an epoch re-pack on entry. */
            ng_command_cache_trim(emergency ? 8 : 16, YES);
        }
        static _Atomic int trims;
        int tr = atomic_fetch_add(&trims, 1) + 1;
        if (critLog || tr <= 24 || forced || emEntered) {
            ng_log_mem_snapshot(emergency ? "MEMGOV-EMERG" : (critical ? "MEMGOV-CRIT" : "MEMGOV"));
        }
    } else if (prevCrit) {
        ng_log_mem_snapshot("MEMGOV-CLEAR");
    }
    if (!atomic_load(&g_gpuFault) && ng_gpu_memory_at_wall()) {
        uint64_t mtl2 = g_mtl_device.currentAllocatedSize;
        uint64_t maxws2 = g_mtl_device.recommendedMaxWorkingSetSize ? g_mtl_device.recommendedMaxWorkingSetSize : (16ull << 30);
        uint64_t sw2 = 0, fm2 = 0, am2 = 0;
        ng_sys_mem_snapshot(&sw2, &fm2, &am2);
        char why[192];
        snprintf(why, sizeof why, "GPU working-set safety ceiling %d%% reached (Metal %.0f/%.0f MB, swap %.0f MB, avail %.0f MB)",
                 ng_safe_stop_pct(), (double)mtl2 / 1e6, (double)maxws2 / 1e6,
                 (double)sw2 / (1024.0 * 1024.0), (double)am2);
        ng_request_safe_stop(why, 134);
        return;
    }
    ng_as_ledger_try_dump(emergency ? "em" : (critical ? "cr" : "tick"));
    if (emergency || critical || getenv("MT8_AS_DIAG")) ng_as_diag_dump(emergency ? "em" : (critical ? "cr" : "tick"));
}
@implementation NGDevice
- (instancetype)init {
    self = [super init];
    if (self) { _pendingResidentAdd = [NSMutableArray new]; _pendingResidentRemove = [NSMutableArray new]; _deferredResidentRemove = [NSMutableArray new]; _activeResidents = [NSMutableSet new]; _computeStates = [NSMutableDictionary new]; _clearPipelines = [NSMutableDictionary new]; _inflightCond = [NSCondition new]; _pendingBatches = [NSMutableArray new]; }
    return self;
}
- (void)addResident:(id<MTLAllocation>)a {
    if (!a) return;
    @synchronized (self) { [_pendingResidentAdd addObject:a]; }
}
- (void)useResident:(id<MTLAllocation>)a {
    if (!a) return;
    uintptr_t k = (uintptr_t)(__bridge void *)a;
    os_unfair_lock_lock(&g_activeResLock);
    BOOL added = ng_ps_add(&g_activeRes, k);
    os_unfair_lock_unlock(&g_activeResLock);
    if (!added) return;
    @synchronized (self) { [_pendingResidentAdd addObject:a]; }
}
- (void)markResidentBatch:(const id __unsafe_unretained *)objs count:(NSUInteger)n {
    if (!objs || !n) return;
    id __unsafe_unretained stackNew[64];
    id __unsafe_unretained *fresh = stackNew;
    NSUInteger freshCap = 64, freshN = 0;
    os_unfair_lock_lock(&g_activeResLock);
    for (NSUInteger i = 0; i < n; i++) {
        id a = objs[i];
        if (!a) continue;
        uintptr_t k = (uintptr_t)(__bridge void *)a;
        if (!ng_ps_add(&g_activeRes, k)) continue;
        if (freshN == freshCap) {
            freshCap *= 2;
            id __unsafe_unretained *nb = (id __unsafe_unretained *)malloc(freshCap * sizeof(id));
            if (!nb) abort();
            memcpy(nb, fresh, freshN * sizeof(id));
            if (fresh != stackNew) free((void *)fresh);
            fresh = nb;
        }
        fresh[freshN++] = a;
    }
    os_unfair_lock_unlock(&g_activeResLock);
    if (freshN) {
        @synchronized (self) {
            for (NSUInteger i = 0; i < freshN; i++) [_pendingResidentAdd addObject:fresh[i]];
        }
    }
    if (fresh != stackNew) free((void *)fresh);
}
- (void)removeResidentLater:(id<MTLAllocation>)a {
    if (!a) return;
    NGResRem *r = [NGResRem new];
    r.res = a;
    r.target = atomic_load_explicit(&g_submitIssuedSerial, memory_order_relaxed);
    @synchronized (self) { [_pendingResidentRemove addObject:r]; }
}
/* P18: release a resource whose owning command is already idle and has no in-flight
 * GPU work (last completed serial <= current completed serial). Eligibility is 0 so
 * the next residency sync can drop it immediately instead of pinning it until a future
 * commit completes; used only by purgeCachedChunks after its caller's idle check. */
- (void)removeResidentDone:(id<MTLAllocation>)a {
    if (!a) return;
    NGResRem *r = [NGResRem new];
    r.res = a;
    r.target = 0;
    @synchronized (self) { [_pendingResidentRemove addObject:r]; }
}
// Residency is applied in bulk once per submit batch (ng_residency_sync).
- (void)flushResidency { }
- (void)activateResidents:(NSSet *)set { (void)set; }
- (void)deactivateResidents { }
@end

@interface NGMemory : NSObject
@property (nonatomic, strong) id<MTLBuffer> mtl;
@property (nonatomic, strong) id<MTLHeap> imgHeap;
@property (nonatomic) uint64_t size, heapBytes;
@property (nonatomic) uint32_t typeIndex;
@property (nonatomic) BOOL mapped, usedByBuffer, usedByImage;
@property (nonatomic) uint64_t metalBytes;
@property (nonatomic) uint64_t sparseBoundPages, sparsePeakPages, sparseMapEvents, ordinaryBindCount, ordinaryBindBytes;
@property (nonatomic) uint64_t imgUsageOr, imgUsageAnd, bufBindCount, lastBufSize;
@property (nonatomic) uint32_t lastBufUsage, lastBufFlags;
@property (nonatomic, strong) NSMutableData *imgPageRefs;
@property (nonatomic) uint64_t imgPagesUsed, imgPagePeak, imgLiveCount, imgLiveBytes, imgDestroyed, imgTotalBinds, imgMaxOffsetEnd;
@property (nonatomic) uint64_t imgMipsTotal, imgMipsSeen;
@property (nonatomic) uint64_t liveBufBinds, liveBufBytes, bufDestroyed;
@property (nonatomic, strong) NSMutableData *sparseRefs;
@property (nonatomic, strong) id<MTLHeap> sparseHeap;
@property (nonatomic) void *sparseCpuBase;
@property (nonatomic) BOOL sparseSeen, sparseOverlapLogged, ordinaryOverlapLogged, sparseHeapResident, sparseUsedByMap;
- (id<MTLBuffer>)ensureBuffer;
- (id<MTLHeap>)ensureImageHeap;
@end
@implementation NGMemory
- (id<MTLBuffer>)ensureBuffer {
    if (self.mtl) return self.mtl;
    if (!g_mtl_device || !self.size) return nil;
    self.usedByBuffer = YES;
    BOOL untracked = g_hazard_untracked != 0;
    uint64_t heapSize = (self.size + NG_SPARSE_PAGE_SIZE - 1ull) & ~(NG_SPARSE_PAGE_SIZE - 1ull);
    if (heapSize < NG_SPARSE_PAGE_SIZE) heapSize = NG_SPARSE_PAGE_SIZE;
    /* P9: back every guest buffer memory block with a placement heap plus a
     * full-range placement alias buffer. The alias preserves ordinary buffer GPU
     * addresses / CPU mappings, while sparse buffers can map 64 KiB heap tiles from
     * the same physical block (alias-safe with ordinary guest allocations). */
    @try {
        if (!self.sparseHeap) {
            MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
            hd.type = MTLHeapTypePlacement;
            hd.storageMode = MTLStorageModeShared;
            hd.hazardTrackingMode = untracked ? MTLHazardTrackingModeUntracked : MTLHazardTrackingModeTracked;
            hd.size = (NSUInteger)heapSize;
            if ([hd respondsToSelector:@selector(setMaxCompatiblePlacementSparsePageSize:)])
                hd.maxCompatiblePlacementSparsePageSize = MTLSparsePageSize64;
            id<MTLHeap> h = [g_mtl_device newHeapWithDescriptor:hd];
            if (h) self.sparseHeap = h;
        }
        if (self.sparseHeap) {
            MTLResourceOptions ao = MTLResourceStorageModeShared;
            if (untracked) ao |= MTLResourceHazardTrackingModeUntracked;
            id<MTLBuffer> b = [self.sparseHeap newBufferWithLength:(NSUInteger)self.size options:ao offset:0];
            if (b) {
                self.mtl = b;
                self.sparseCpuBase = b.contents;
                self.metalBytes = (uint64_t)self.sparseHeap.size ? (uint64_t)self.sparseHeap.size : (uint64_t)b.length;
                atomic_fetch_add(&g_dbg_live_mtl_buf_bytes, self.metalBytes);
                return b;
            }
        }
    } @catch (NSException *ex) { (void)ex; }
    MTLResourceOptions o = MTLResourceStorageModeShared | MTLResourceCPUCacheModeDefaultCache;
    if (g_hazard_untracked) o |= MTLResourceHazardTrackingModeUntracked;
    id<MTLBuffer> b = [g_mtl_device newBufferWithLength:(NSUInteger)self.size options:o];
    if (!b) return nil;
    self.sparseHeap = nil; self.sparseCpuBase = NULL;
    self.mtl = b;
    self.metalBytes = b.allocatedSize ? b.allocatedSize : self.size;
    atomic_fetch_add(&g_dbg_live_mtl_buf_bytes, self.metalBytes);
    return b;
}
- (id<MTLHeap>)ensureImageHeap {
    if (self.imgHeap) return self.imgHeap;
    if (!g_mtl_device || !self.size) return nil;
    if (self.usedByBuffer) return nil;
    MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
    hd.type = MTLHeapTypePlacement;
    hd.storageMode = MTLStorageModePrivate;
    hd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    hd.size = (NSUInteger)MAX(self.size, 16384ull);
    id<MTLHeap> h = nil;
    @try { h = [g_mtl_device newHeapWithDescriptor:hd]; } @catch (NSException *ex) { h = nil; }
    if (!h) return nil;
    self.imgHeap = h;
    self.usedByImage = YES;
    self.heapBytes = (uint64_t)h.size ? (uint64_t)h.size : (uint64_t)hd.size;
    atomic_fetch_add(&g_dbg_live_img_heap_bytes, self.heapBytes);
    atomic_fetch_add(&g_dbg_live_img_heap_count, 1);
    if (g_ng_dev) [g_ng_dev addResident:(id<MTLAllocation>)h];
    return h;
}
@end

/* Optional inventory of live guest VkDeviceMemory blocks (MT8_MEM_HIST=1). */
static void ng_mem_hist_dump(void) {
    static int enabled = -1;
    if (enabled < 0) { const char *v = getenv("MT8_MEM_HIST"); enabled = (v && *v) ? 1 : 0; }
    if (!enabled) return;
    pthread_mutex_lock(&g_allMemBlocksLock);
    NSArray *all = g_allMemBlocks ? [g_allMemBlocks allObjects] : @[];
    pthread_mutex_unlock(&g_allMemBlocksLock);
    uint64_t imgN = 0, imgPhys = 0, imgLive = 0, imgLiveBytes = 0, imgPagesUsed = 0, imgPagePeakSum = 0;
    uint64_t imgTotalBinds = 0, imgDestroyed = 0, imgBinds = 0, imgBindSum = 0, imgHeapUsed = 0;
    uint64_t imgMipsTotal = 0, imgMipsSeen = 0;
    uint64_t bufN = 0, bufPhys = 0, bufGuest = 0, bufBinds = 0, bufBindSum = 0, bufLiveBinds = 0, bufLiveBytes = 0;
    uint64_t bufTotalBinds = 0, bufDestroyed = 0, sparseN = 0, sparsePhys = 0, unbackedN = 0, unbackedGuest = 0;
    uint64_t bufZeroLiveN = 0, bufZeroLivePhys = 0;
    struct { uint64_t bytes; NGMemory *m; } topImg[10], topBuf[16];
    memset(topImg, 0, sizeof topImg); memset(topBuf, 0, sizeof topBuf);
    for (NGMemory *m in all) {
        if (m.imgHeap) {
            uint64_t phys = m.heapBytes ? m.heapBytes : (uint64_t)m.imgHeap.size;
            imgN++; imgPhys += phys;
            imgHeapUsed += (uint64_t)m.imgHeap.usedSize;
            imgLive += m.imgLiveCount; imgLiveBytes += m.imgLiveBytes;
            imgPagesUsed += m.imgPagesUsed; imgPagePeakSum += m.imgPagePeak;
            imgTotalBinds += m.imgTotalBinds; imgDestroyed += m.imgDestroyed;
            imgMipsTotal += m.imgMipsTotal; imgMipsSeen += m.imgMipsSeen;
            imgBinds += m.ordinaryBindCount; imgBindSum += m.ordinaryBindBytes;
            for (int t = 0; t < 10; t++) if (phys > topImg[t].bytes) {
                for (int k = 9; k > t; k--) topImg[k] = topImg[k-1];
                topImg[t].bytes = phys; topImg[t].m = m; break;
            }
        } else if (m.mtl) {
            uint64_t phys = m.metalBytes ? m.metalBytes : (uint64_t)m.mtl.allocatedSize;
            bufN++; bufPhys += phys; bufGuest += m.size;
            bufBinds += m.ordinaryBindCount; bufBindSum += m.ordinaryBindBytes;
            bufLiveBinds += m.liveBufBinds; bufLiveBytes += m.liveBufBytes;
            bufTotalBinds += m.bufBindCount; bufDestroyed += m.bufDestroyed;
            if (m.sparseBoundPages > 0) { sparseN++; sparsePhys += phys; }
            else if (m.liveBufBinds == 0) { bufZeroLiveN++; bufZeroLivePhys += phys; }
            for (int t = 0; t < 16; t++) if (phys > topBuf[t].bytes) {
                for (int k = 15; k > t; k--) topBuf[k] = topBuf[k-1];
                topBuf[t].bytes = phys; topBuf[t].m = m; break;
            }
        } else {
            unbackedN++; unbackedGuest += m.size;
        }
    }
    double occMb = (double)imgPagesUsed * 65536.0 / 1e6;
    double peakOccMb = (double)imgPagePeakSum * 65536.0 / 1e6;
    NG_LOG("MEMHIST total=%lu img_heaps=%llu img_reserved_mb=%.1f img_occupied_mb=%.1f img_util_pct=%.1f img_peak_occ_sum_mb=%.1f img_heap_used_mb=%.1f img_live_imgs=%llu img_total_binds=%llu img_destroyed=%llu img_live_bytes_mb=%.1f img_overlap=%.2f | buf_blocks=%llu buf_phys_mb=%.1f buf_guest_mb=%.1f buf_live_binds=%llu buf_live_mb=%.1f buf_zero_live=%llu/%.1f buf_total_binds=%llu buf_destroyed=%llu sparse_blocks=%llu/%.1f | unbacked=%llu guest_mb=%.1f",
           (unsigned long)all.count, (unsigned long long)imgN, (double)imgPhys / 1e6, occMb,
           imgPhys ? occMb / ((double)imgPhys / 1e6) * 100.0 : 0.0, peakOccMb, (double)imgHeapUsed / 1e6,
           (unsigned long long)imgLive, (unsigned long long)imgTotalBinds, (unsigned long long)imgDestroyed,
           (double)imgLiveBytes / 1e6, imgPagesUsed ? (double)imgLiveBytes / ((double)imgPagesUsed * 65536.0) : 0.0,
           (unsigned long long)bufN, (double)bufPhys / 1e6, (double)bufGuest / 1e6,
           (unsigned long long)bufLiveBinds, (double)bufLiveBytes / 1e6,
           (unsigned long long)bufZeroLiveN, (double)bufZeroLivePhys / 1e6,
           (unsigned long long)bufTotalBinds, (unsigned long long)bufDestroyed,
           (unsigned long long)sparseN, (double)sparsePhys / 1e6,
           (unsigned long long)unbackedN, (double)unbackedGuest / 1e6);
    NG_LOG("IMGMIP live_images=%llu mips_allocated=%llu mips_referenced=%llu referenced_pct=%.1f mips_unreferenced=%llu",
           (unsigned long long)imgLive, (unsigned long long)imgMipsTotal, (unsigned long long)imgMipsSeen,
           imgMipsTotal ? (double)imgMipsSeen * 100.0 / (double)imgMipsTotal : 0.0,
           (unsigned long long)(imgMipsTotal > imgMipsSeen ? imgMipsTotal - imgMipsSeen : 0));
    for (int t = 0; t < 10 && topImg[t].bytes; t++) {
        NGMemory *m = topImg[t].m;
        double om = (double)m.imgPagesUsed * 65536.0 / 1e6;
        double ov = m.imgPagesUsed ? (double)m.imgLiveBytes / ((double)m.imgPagesUsed * 65536.0) : 0.0;
        NG_LOG("IMGBLK #%d handle=%p reserved_mb=%.2f occupied_mb=%.2f util_pct=%.1f peak_occ_mb=%.2f heap_used_mb=%.2f live_imgs=%llu live_bytes_mb=%.2f overlap=%.2f total_binds=%llu destroyed=%llu max_off_mb=%.2f usage_or=0x%llx usage_and=0x%llx",
               t, (__bridge void *)m, (double)topImg[t].bytes / 1e6, om,
               topImg[t].bytes ? om / ((double)topImg[t].bytes / 1e6) * 100.0 : 0.0,
               (double)m.imgPagePeak * 65536.0 / 1e6, (double)m.imgHeap.usedSize / 1e6,
               (unsigned long long)m.imgLiveCount, (double)m.imgLiveBytes / 1e6, ov,
               (unsigned long long)m.imgTotalBinds, (unsigned long long)m.imgDestroyed,
               (double)m.imgMaxOffsetEnd / 1e6, (unsigned long long)m.imgUsageOr, (unsigned long long)m.imgUsageAnd);
    }
    for (int t = 0; t < 16 && topBuf[t].bytes; t++) {
        NGMemory *m = topBuf[t].m;
        NG_LOG("BUFBLK #%d handle=%p guest_mb=%.2f phys_mb=%.2f live_bufs=%llu live_buf_mb=%.2f total_binds=%llu bind_sum_mb=%.2f mapped=%d usage=0x%x flags=0x%x sparse_pages=%llu sparse_peak=%llu",
               t, (__bridge void *)m, (double)m.size / 1e6, (double)topBuf[t].bytes / 1e6,
               (unsigned long long)m.liveBufBinds, (double)m.liveBufBytes / 1e6,
               (unsigned long long)m.bufBindCount, (double)m.ordinaryBindBytes / 1e6,
               m.mapped ? 1 : 0, m.lastBufUsage, m.lastBufFlags,
               (unsigned long long)m.sparseBoundPages, (unsigned long long)m.sparsePeakPages);
    }
}

@interface NGBuffer : NSObject {
@public
    uint64_t _gpuAddress;
    BOOL _hasMtl;
    BOOL _wantResident;
    id<MTLBuffer> _mtl;
}
@property (nonatomic, strong) NGDevice *device;
@property (nonatomic, strong) id<MTLBuffer> mtl;
@property (nonatomic) uint64_t size, mtlOffset, gpuAddress, memOffset;
@property (nonatomic) VkBufferUsageFlags usage;
@property (nonatomic) VkBufferCreateFlags flags;
@property (nonatomic, strong) NGMemory *memory;
@property (nonatomic) BOOL bound;
@property (nonatomic) uint64_t address;
@property (nonatomic) BOOL wantResident;
@property (nonatomic) NGSparseBufTrack *sparse;
- (void)setMtl:(id<MTLBuffer>)mtl;
@end
@implementation NGBuffer
- (void)setMtl:(id<MTLBuffer>)mtl { _mtl = mtl; _hasMtl = (mtl != nil); }
- (void)setGpuAddress:(uint64_t)gpuAddress { _gpuAddress = gpuAddress; }
- (void)dealloc {
    if (_sparse) { free(_sparse->pages); free(_sparse); _sparse = NULL; }
}
@end

typedef struct NGSparseCallStats {
    uint64_t mapRanges, unmapRanges, mapPages, unmapPages, replacePages, dupPages, rangeBytes;
} NGSparseCallStats;

static void ng_sparse_note_overlap_locked(NGMemory *m, const char *kind, BOOL sparseSide) {
    if (!m) return;
    if (sparseSide) { if (m.sparseOverlapLogged) return; m.sparseOverlapLogged = YES; }
    else { if (m.ordinaryOverlapLogged) return; m.ordinaryOverlapLogged = YES; }
    atomic_fetch_add(&g_sparseOverlapEvents, 1);
    NG_LOG("SPARSEOVERLAP kind=%s side=%s mem=%p msize=%llu mtype=%u sparse_pages=%llu sparse_peak=%llu ordinary_binds=%llu ordinary_bytes=%llu mapped=%d usedBuf=%d usedImg=%d mtl=%d imgHeap=%d",
           kind, sparseSide ? "sparse" : "ordinary", (__bridge void *)m, (unsigned long long)m.size, m.typeIndex,
           (unsigned long long)m.sparseBoundPages, (unsigned long long)m.sparsePeakPages,
           (unsigned long long)m.ordinaryBindCount, (unsigned long long)m.ordinaryBindBytes,
           m.mapped ? 1 : 0, m.usedByBuffer ? 1 : 0, m.usedByImage ? 1 : 0, m.mtl ? 1 : 0, m.imgHeap ? 1 : 0);
}
static void ng_sparse_created(NGBuffer *b, const VkBufferCreateInfo *bi, int logIndex, BOOL placement) {
    if (!b || !bi) return;
    NGSparseBufTrack *trk = (NGSparseBufTrack *)calloc(1, sizeof *trk);
    if (!trk) return;
    trk->size = bi->size; trk->flags = bi->flags; trk->usage = bi->usage; trk->placement = placement ? 1u : 0u;
    trk->pageCount = (uint32_t)((bi->size + NG_SPARSE_PAGE_SIZE - 1ull) / NG_SPARSE_PAGE_SIZE);
    trk->pages = (NGSparsePageRef *)calloc(trk->pageCount ? trk->pageCount : 1u, sizeof(NGSparsePageRef));
    if (!trk->pages) { free(trk); return; }
    trk->createMs = (double)(ng_now_ns() / 1000000ull);
    b.sparse = trk;
    pthread_mutex_lock(&g_sparseLock);
    if (!g_sparseLiveBufs) g_sparseLiveBufs = [NSHashTable weakObjectsHashTable];
    [g_sparseLiveBufs addObject:b];
    atomic_fetch_add(&g_sparseLiveCount, 1);
    atomic_fetch_add(&g_sparseCreated, 1);
    uint64_t lv = atomic_fetch_add(&g_sparseLiveVirtBytes, bi->size) + bi->size;
    uint64_t pk = atomic_load(&g_sparsePeakVirtBytes);
    while (lv > pk && !atomic_compare_exchange_weak(&g_sparsePeakVirtBytes, &pk, lv)) {}
    pthread_mutex_unlock(&g_sparseLock);
    if (logIndex < 24)
        NG_LOG("SPARSEBUF #%d buf=%p size=%llu pages=%u page_sz=%llu mode=%s actual_alloc_mb=%.2f flags=0x%x usage=0x%x",
               logIndex, (__bridge void *)b, (unsigned long long)bi->size, trk->pageCount, (unsigned long long)NG_SPARSE_PAGE_SIZE,
               placement ? "placement" : "full", placement ? 0.0 : (double)bi->size / 1e6, bi->flags, bi->usage);
}
static void ng_sparse_apply_binds(NGBuffer *b, const VkSparseMemoryBind *binds, uint32_t bindCount, NGSparseCallStats *cs) {
    if (!b || !b.sparse || !binds || !bindCount) return;
    NGSparseBufTrack *trk = b.sparse;
    NGSparseCallStats local; if (!cs) cs = &local; memset(cs, 0, sizeof *cs);
    pthread_mutex_lock(&g_sparseLock);
    trk->bindCalls++;
    for (uint32_t k = 0; k < bindCount; k++) {
        const VkSparseMemoryBind *mb = &binds[k];
        uint64_t off = mb->resourceOffset, len = mb->size;
        if (len == 0 || len == VK_WHOLE_SIZE) len = off < trk->size ? trk->size - off : 0;
        if (!len) continue;
        uint64_t p0 = off / NG_SPARSE_PAGE_SIZE, p1 = (off + len + NG_SPARSE_PAGE_SIZE - 1ull) / NG_SPARSE_PAGE_SIZE;
        if (p1 > trk->pageCount) { p1 = trk->pageCount; atomic_fetch_add(&g_sparseBoundsErrors, 1); }
        if (p0 >= p1) { atomic_fetch_add(&g_sparseBoundsErrors, 1); continue; }
        uint64_t nPages = p1 - p0;
        if (mb->memory == 0) {
            trk->unmapEvents++; cs->unmapRanges++; atomic_fetch_add(&g_sparseUnmapRanges, 1);
            for (uint64_t p = p0; p < p1; p++) {
                NGSparsePageRef ref = trk->pages[p];
                if (!ref.mem) continue;
                NGMemory *om = (__bridge NGMemory *)ref.mem;
                if (om) {
                    uint64_t rcPages = om.sparseRefs.length / 2u;
                    uint16_t *rc = (uint16_t *)om.sparseRefs.mutableBytes;
                    if (ref.memPage < rcPages && rc[ref.memPage] > 0) rc[ref.memPage]--;
                    if (om.sparseBoundPages) om.sparseBoundPages--;
                }
                trk->pages[p].mem = NULL; trk->pages[p].memPage = 0;
                trk->mappedPages--; trk->unmapPagesCum++;
                atomic_fetch_sub(&g_sparseMappedBytes, NG_SPARSE_PAGE_SIZE);
                if (atomic_load(&g_sparseMappedPages)) atomic_fetch_sub(&g_sparseMappedPages, 1);
                atomic_fetch_add(&g_sparseUnmapPagesTotal, 1);
                cs->unmapPages++; cs->unmapRanges = cs->unmapRanges;
            }
            cs->unmapRanges = cs->unmapRanges; // one range event counted above
            continue;
        }
        NGMemory *m = (__bridge NGMemory *)(void *)(uintptr_t)mb->memory;
        if (!m) {
            atomic_fetch_add(&g_sparseBadMem, 1);
            static _Atomic int bmlog; int n = atomic_fetch_add(&bmlog, 1);
            if (n < 8) NG_LOG("SPARSEBADMEM #%d buf=%p bsize=%llu mem=%p off=%llu len=%llu", n, (__bridge void *)b,
                              (unsigned long long)trk->size, (void *)(uintptr_t)mb->memory, (unsigned long long)off, (unsigned long long)len);
            continue;
        }
        uint64_t memOff = mb->memoryOffset;
        uint64_t memPages = (m.size + NG_SPARSE_PAGE_SIZE - 1ull) / NG_SPARSE_PAGE_SIZE;
        if (!m.sparseRefs) m.sparseRefs = [NSMutableData dataWithLength:(NSUInteger)(memPages ? memPages : 1u) * 2u];
        uint64_t rcPages = m.sparseRefs.length / 2u;
        uint16_t *rc = (uint16_t *)m.sparseRefs.mutableBytes;
        uint64_t memPage0 = memOff / NG_SPARSE_PAGE_SIZE;
        trk->mapEvents++; cs->mapRanges++; atomic_fetch_add(&g_sparseMapRanges, 1);
        if (!m.sparseSeen) {
            m.sparseSeen = YES;
            static _Atomic int smlog; int sn = atomic_fetch_add(&smlog, 1);
            if (sn < 24) NG_LOG("SPARSEBINDMEM #%d mem=%p msize=%llu mtype=%u mapped=%d usedBuf=%d usedImg=%d ordinary_binds=%llu ordinary_bytes=%llu mtl=%d imgHeap=%d",
                                sn, (__bridge void *)m, (unsigned long long)m.size, m.typeIndex, m.mapped ? 1 : 0,
                                m.usedByBuffer ? 1 : 0, m.usedByImage ? 1 : 0, (unsigned long long)m.ordinaryBindCount,
                                (unsigned long long)m.ordinaryBindBytes, m.mtl ? 1 : 0, m.imgHeap ? 1 : 0);
        }
        if (!m.sparseUsedByMap) {
            m.sparseUsedByMap = YES;
            uint64_t hs = m.sparseHeap ? (uint64_t)m.sparseHeap.size : 0;
            if (hs) {
                uint64_t hb = atomic_fetch_add(&g_sparseBackingHeapBytes, hs) + hs;
                uint64_t hp = atomic_load(&g_sparseBackingHeapPeakBytes);
                while (hb > hp && !atomic_compare_exchange_weak(&g_sparseBackingHeapPeakBytes, &hp, hb)) {}
            }
        }
        if (m.ordinaryBindCount > 0 || m.usedByImage || m.imgHeap || m.mapped)
            ng_sparse_note_overlap_locked(m, "sparse-bind", YES);
        for (uint64_t i = 0; i < nPages; i++) {
            uint64_t p = p0 + i;
            NGSparsePageRef old = trk->pages[p];
            if (old.mem) {
                NGMemory *om = (__bridge NGMemory *)old.mem;
                if (om) {
                    uint64_t orcPages = om.sparseRefs.length / 2u;
                    uint16_t *orc = (uint16_t *)om.sparseRefs.mutableBytes;
                    if (old.memPage < orcPages && orc[old.memPage] > 0) orc[old.memPage]--;
                    if (om.sparseBoundPages) om.sparseBoundPages--;
                }
                trk->replacePages++; atomic_fetch_add(&g_sparseReplacePages, 1); cs->replacePages++;
            } else {
                trk->mappedPages++;
                atomic_fetch_add(&g_sparseMappedBytes, NG_SPARSE_PAGE_SIZE);
                atomic_fetch_add(&g_sparseMappedPages, 1);
            }
            uint64_t mp = memPage0 + i;
            trk->pages[p].mem = (__bridge void *)m;
            trk->pages[p].memPage = mp;
            if (mp < rcPages) {
                if (rc[mp] > 0) { trk->duplicatePages++; atomic_fetch_add(&g_sparseDupPages, 1); cs->dupPages++; }
                if (rc[mp] < 65535u) rc[mp]++;
            } else {
                atomic_fetch_add(&g_sparseBoundsErrors, 1);
            }
            m.sparseBoundPages++;
            if (m.sparseBoundPages > m.sparsePeakPages) m.sparsePeakPages = m.sparseBoundPages;
            m.sparseMapEvents++;
            atomic_fetch_add(&g_sparseMapPagesTotal, 1);
            cs->mapPages++; cs->rangeBytes += NG_SPARSE_PAGE_SIZE;
        }
        trk->lastMem = (__bridge void *)m; trk->lastMemOff = memOff;
    }
    if (trk->mappedPages > trk->peakMappedPages) {
        trk->peakMappedPages = trk->mappedPages;
        trk->peakMappedMs = (uint64_t)(ng_now_ns() / 1000000ull);
    }
    uint64_t cur = atomic_load(&g_sparseMappedBytes);
    uint64_t pk = atomic_load(&g_sparsePeakMappedBytes);
    while (cur > pk && !atomic_compare_exchange_weak(&g_sparsePeakMappedBytes, &pk, cur)) {}
    pthread_mutex_unlock(&g_sparseLock);
}
static void ng_sparse_metal_flush_op(NGBuffer *b, id<MTLHeap> heap, BOOL unmap, uint64_t startPage, uint64_t pageCount, uint64_t heapStartPage) {
    if (!b || !b.mtl || !pageCount) return;
    MTL4UpdateSparseBufferMappingOperation op;
    op.mode = unmap ? MTLSparseTextureMappingModeUnmap : MTLSparseTextureMappingModeMap;
    op.bufferRange = NSMakeRange((NSUInteger)startPage, (NSUInteger)pageCount);
    op.heapOffset = unmap ? 0 : (NSUInteger)heapStartPage;
    @try {
        [g_ng_dev.queue updateBufferMappings:b.mtl heap:(unmap ? nil : heap) operations:&op count:1];
        atomic_fetch_add(unmap ? &g_sparseMetalUnmapOps : &g_sparseMetalMapOps, 1);
    } @catch (NSException *ex) {
        atomic_fetch_add(&g_sparseMetalFail, 1);
        static _Atomic int mflog; int n = atomic_fetch_add(&mflog, 1);
        if (n < 8) NG_LOG("SPARSEMETALFAIL #%d buf=%p %s start_page=%llu pages=%llu heap=%p: %s", n, (__bridge void *)b,
                          unmap ? "unmap" : "map", (unsigned long long)startPage, (unsigned long long)pageCount,
                          unmap ? NULL : (__bridge void *)heap, ex.reason.UTF8String ?: "exception");
    }
}
static void ng_sparse_metal_apply_locked(NGBuffer *b, const VkSparseMemoryBind *binds, uint32_t count) {
    if (!b || !b.sparse || !b.sparse->placement || !b.mtl || !binds || !count) return;
    BOOL have = NO, runUnmap = NO;
    uint64_t runStart = 0, runPages = 0, runHeapStart = 0;
    id<MTLHeap> runHeap = nil;
    static _Atomic int unalignLog;
    for (uint32_t k = 0; k < count; k++) {
        const VkSparseMemoryBind *mb = &binds[k];
        uint64_t off = mb->resourceOffset, len = mb->size;
        if (len == 0 || len == VK_WHOLE_SIZE) len = off < b.size ? b.size - off : 0;
        if (!len) continue;
        if (mb->memory == 0) {
            uint64_t p0 = off / NG_SPARSE_PAGE_SIZE, p1 = (off + len + NG_SPARSE_PAGE_SIZE - 1ull) / NG_SPARSE_PAGE_SIZE;
            if (p1 > b.sparse->pageCount) p1 = b.sparse->pageCount;
            if (p0 >= p1) continue;
            uint64_t np = p1 - p0;
            if (have && runUnmap && runStart + runPages == p0) { runPages += np; continue; }
            if (have) ng_sparse_metal_flush_op(b, runHeap, runUnmap, runStart, runPages, runHeapStart);
            have = YES; runUnmap = YES; runStart = p0; runPages = np; runHeapStart = 0; runHeap = nil;
        } else {
            NGMemory *m = (__bridge NGMemory *)(void *)(uintptr_t)mb->memory;
            if (!m) continue;
            if (!m.mtl || !m.sparseHeap) (void)[m ensureBuffer];
            id<MTLHeap> heap = m.sparseHeap;
            if (!heap) {
                static _Atomic int nhlog; int n = atomic_fetch_add(&nhlog, 1);
                if (n < 8) NG_LOG("SPARSENOHEAP #%d buf=%p mem=%p msize=%llu", n, (__bridge void *)b, (__bridge void *)m, (unsigned long long)m.size);
                continue;
            }
            if (!m.sparseHeapResident) {
                m.sparseHeapResident = YES;
                [g_ng_dev useResident:(id<MTLAllocation>)heap];
            }
            if ((off & (NG_SPARSE_PAGE_SIZE - 1ull)) || (len & (NG_SPARSE_PAGE_SIZE - 1ull)) || (mb->memoryOffset & (NG_SPARSE_PAGE_SIZE - 1ull))) {
                int un = atomic_fetch_add(&unalignLog, 1);
                if (un < 8) NG_LOG("SPARSEUNALIGNED #%d buf=%p off=%llu len=%llu memoff=%llu", un, (__bridge void *)b,
                                   (unsigned long long)off, (unsigned long long)len, (unsigned long long)mb->memoryOffset);
            }
            uint64_t p0 = off / NG_SPARSE_PAGE_SIZE, p1 = (off + len + NG_SPARSE_PAGE_SIZE - 1ull) / NG_SPARSE_PAGE_SIZE;
            if (p1 > b.sparse->pageCount) p1 = b.sparse->pageCount;
            if (p0 >= p1) continue;
            uint64_t np = p1 - p0, hp = mb->memoryOffset / NG_SPARSE_PAGE_SIZE;
            if (have && !runUnmap && runHeap == heap && runStart + runPages == p0 && runHeapStart + runPages == hp) { runPages += np; continue; }
            if (have) ng_sparse_metal_flush_op(b, runHeap, runUnmap, runStart, runPages, runHeapStart);
            have = YES; runUnmap = NO; runStart = p0; runPages = np; runHeapStart = hp; runHeap = heap;
        }
    }
    if (have) ng_sparse_metal_flush_op(b, runHeap, runUnmap, runStart, runPages, runHeapStart);
}
static void ng_sparse_handle_binds(NGBuffer *b, const VkSparseMemoryBind *binds, uint32_t count, NGSparseCallStats *cs) {
    if (!b || !b.sparse || !binds || !count) { if (cs) memset(cs, 0, sizeof *cs); return; }
    if (b.sparse->placement) {
        ng_locks_init();
        [g_ngSubmitLock lock];
        ng_sparse_metal_apply_locked(b, binds, count);
        ng_sparse_apply_binds(b, binds, count, cs);
        [g_ngSubmitLock unlock];
    } else {
        ng_sparse_apply_binds(b, binds, count, cs);
    }
}
static void ng_sparse_destroyed(NGBuffer *b) {
    NGSparseBufTrack *trk = b ? b.sparse : NULL;
    if (!trk) return;
    uint64_t nowMs = (uint64_t)(ng_now_ns() / 1000000ull);
    pthread_mutex_lock(&g_sparseLock);
    uint64_t unmappedNow = 0;
    for (uint32_t p = 0; p < trk->pageCount; p++) {
        NGSparsePageRef ref = trk->pages[p];
        if (!ref.mem) continue;
        NGMemory *om = (__bridge NGMemory *)ref.mem;
        if (om) {
            uint64_t rcPages = om.sparseRefs.length / 2u;
            uint16_t *rc = (uint16_t *)om.sparseRefs.mutableBytes;
            if (ref.memPage < rcPages && rc[ref.memPage] > 0) rc[ref.memPage]--;
            if (om.sparseBoundPages) om.sparseBoundPages--;
        }
        trk->pages[p].mem = NULL; trk->pages[p].memPage = 0;
        unmappedNow++;
    }
    if (trk->mappedPages >= unmappedNow) trk->mappedPages -= unmappedNow; else trk->mappedPages = 0;
    for (uint64_t i = 0; i < unmappedNow; i++) {
        uint64_t cur = atomic_load(&g_sparseMappedBytes);
        if (cur >= NG_SPARSE_PAGE_SIZE) atomic_fetch_sub(&g_sparseMappedBytes, NG_SPARSE_PAGE_SIZE); else atomic_store(&g_sparseMappedBytes, 0);
        if (atomic_load(&g_sparseMappedPages)) atomic_fetch_sub(&g_sparseMappedPages, 1);
    }
    trk->destroyMs = (double)nowMs;
    if (g_sparseLiveBufs) [g_sparseLiveBufs removeObject:b];
    if (atomic_load(&g_sparseLiveCount)) atomic_fetch_sub(&g_sparseLiveCount, 1);
    atomic_fetch_add(&g_sparseFreed, 1);
    uint64_t lv = atomic_load(&g_sparseLiveVirtBytes);
    if (lv >= trk->size) atomic_fetch_sub(&g_sparseLiveVirtBytes, trk->size); else atomic_store(&g_sparseLiveVirtBytes, 0);
    pthread_mutex_unlock(&g_sparseLock);
    NG_LOG("SPARSEFREE buf=%p size=%llu pages=%u lifetime_ms=%.0f mapped_pages=%llu mapped_mb=%.2f peak_pages=%llu peak_mb=%.2f map_events=%llu unmap_events=%llu bind_calls=%llu map_pages=%llu unmap_pages=%llu replace_pages=%llu dup_pages=%llu",
           (__bridge void *)b, (unsigned long long)trk->size, trk->pageCount, (double)nowMs - trk->createMs,
           (unsigned long long)trk->mappedPages, (double)trk->mappedPages * (double)NG_SPARSE_PAGE_SIZE / 1e6,
           (unsigned long long)trk->peakMappedPages, (double)trk->peakMappedPages * (double)NG_SPARSE_PAGE_SIZE / 1e6,
           (unsigned long long)trk->mapEvents, (unsigned long long)trk->unmapEvents, (unsigned long long)trk->bindCalls,
           (unsigned long long)trk->mapPagesCum, (unsigned long long)trk->unmapPagesCum,
           (unsigned long long)trk->replacePages, (unsigned long long)trk->duplicatePages);
    b.sparse = NULL;
    free(trk->pages); free(trk);
}
static void ng_sparse_detach_memory(NGMemory *m) {
    if (!m) return;
    uint64_t detached = 0;
    pthread_mutex_lock(&g_sparseLock);
    NSArray *live = g_sparseLiveBufs ? [g_sparseLiveBufs allObjects] : @[];
    for (NGBuffer *b in live) {
        NGSparseBufTrack *t = b.sparse;
        if (!t) continue;
        for (uint32_t p = 0; p < t->pageCount; p++) {
            if (t->pages[p].mem != (__bridge void *)m) continue;
            t->pages[p].mem = NULL; t->pages[p].memPage = 0;
            if (t->mappedPages) t->mappedPages--;
            t->unmapPagesCum++;
            uint64_t cur = atomic_load(&g_sparseMappedBytes);
            if (cur >= NG_SPARSE_PAGE_SIZE) atomic_fetch_sub(&g_sparseMappedBytes, NG_SPARSE_PAGE_SIZE); else atomic_store(&g_sparseMappedBytes, 0);
            if (atomic_load(&g_sparseMappedPages)) atomic_fetch_sub(&g_sparseMappedPages, 1);
            atomic_fetch_add(&g_sparseUnmapPagesTotal, 1);
            detached++;
        }
    }
    pthread_mutex_unlock(&g_sparseLock);
    if (detached) NG_LOG("SPARSEOVERLAP kind=free-while-mapped mem=%p msize=%llu detached_pages=%llu", (__bridge void *)m, (unsigned long long)m.size, (unsigned long long)detached);
}
static const void *ng_sparse_lookup(NGBuffer *b, uint64_t addr, uint64_t *avail) {
    if (!b) return NULL;
    uint64_t base = b.gpuAddress, size = b.size;
    if (addr < base || addr - base >= size) return NULL;
    pthread_mutex_lock(&g_sparseLock);
    NGSparseBufTrack *trk = b.sparse;
    const void *res = NULL; uint64_t av = 0;
    if (trk) {
        uint64_t off = addr - base;
        uint64_t p = off / NG_SPARSE_PAGE_SIZE;
        if (p < trk->pageCount) {
            NGSparsePageRef ref = trk->pages[p];
            NGMemory *m = ref.mem ? (__bridge NGMemory *)ref.mem : nil;
            uint8_t *basePtr = m ? (uint8_t *)m.sparseCpuBase : NULL;
            uint64_t memLimit = NG_SPARSE_PAGE_SIZE * (ref.memPage + 1ull);
            if (m && basePtr && memLimit <= m.size + NG_SPARSE_PAGE_SIZE) {
                uint64_t pageOff = off % NG_SPARSE_PAGE_SIZE;
                uint64_t pEnd = p + 1, lastMemPage = ref.memPage;
                while (pEnd < trk->pageCount) {
                    NGSparsePageRef nr = trk->pages[pEnd];
                    if (nr.mem != ref.mem || nr.memPage != lastMemPage + 1ull) break;
                    lastMemPage++; pEnd++;
                }
                uint64_t availBytes = (pEnd - p) * NG_SPARSE_PAGE_SIZE - pageOff;
                uint64_t rem = size - off;
                if (availBytes > rem) availBytes = rem;
                uint64_t memPos = ref.memPage * NG_SPARSE_PAGE_SIZE + pageOff;
                if (memPos >= m.size) availBytes = 0;
                else if (availBytes > m.size - memPos) availBytes = m.size - memPos;
                if (availBytes) { res = basePtr + memPos; av = availBytes; }
            }
        }
    }
    pthread_mutex_unlock(&g_sparseLock);
    if (avail) *avail = av;
    return res;
}
static void ng_sparse_stat_dump(void) {
    char detail[768]; detail[0] = 0; size_t dlen = 0;
    pthread_mutex_lock(&g_sparseLock);
    NSArray *live = g_sparseLiveBufs ? [g_sparseLiveBufs allObjects] : @[];
    uint64_t liveVirt = 0, liveMapped = 0;
    int nlive = 0, nplacement = 0;
    for (NGBuffer *b in live) {
        NGSparseBufTrack *t = b.sparse; if (!t) continue;
        nlive++; liveVirt += t->size; liveMapped += t->mappedPages * NG_SPARSE_PAGE_SIZE;
        if (t->placement) nplacement++;
        if (dlen < sizeof(detail) - 160) {
            int w = snprintf(detail + dlen, sizeof(detail) - dlen, "%s%p:%.0f/%.0fMB(pk%.0f)",
                             dlen ? " " : "", (__bridge void *)b, (double)t->size / 1e6,
                             (double)t->mappedPages * (double)NG_SPARSE_PAGE_SIZE / 1e6,
                             (double)t->peakMappedPages * (double)NG_SPARSE_PAGE_SIZE / 1e6);
            if (w > 0) dlen += (size_t)w;
        }
    }
    pthread_mutex_unlock(&g_sparseLock);
    NG_LOG("SPARSESTAT live=%d placement=%d virt_mb=%.1f mapped_mb=%.1f peak_simul_mb=%.1f backing_heap_mb=%.1f backing_heap_peak_mb=%.1f mapped_pages=%llu peak_pages=%llu calls=%llu ranges=%llu map_ranges=%llu unmap_ranges=%llu map_pages=%llu unmap_pages=%llu metal_map_ops=%llu metal_unmap_ops=%llu metal_fail=%llu replace_pages=%llu dup_pages=%llu overlap=%llu badmem=%llu bounds=%llu created=%llu freed=%llu bufs=[%s]",
           nlive, nplacement, (double)liveVirt / 1e6, (double)liveMapped / 1e6,
           (double)atomic_load(&g_sparsePeakMappedBytes) / 1e6,
           (double)atomic_load(&g_sparseBackingHeapBytes) / 1e6,
           (double)atomic_load(&g_sparseBackingHeapPeakBytes) / 1e6,
           (unsigned long long)atomic_load(&g_sparseMappedPages), (unsigned long long)(atomic_load(&g_sparsePeakMappedBytes) / NG_SPARSE_PAGE_SIZE),
           (unsigned long long)atomic_load(&g_sparseQueueCalls), (unsigned long long)atomic_load(&g_sparseRanges),
           (unsigned long long)atomic_load(&g_sparseMapRanges), (unsigned long long)atomic_load(&g_sparseUnmapRanges),
           (unsigned long long)atomic_load(&g_sparseMapPagesTotal), (unsigned long long)atomic_load(&g_sparseUnmapPagesTotal),
           (unsigned long long)atomic_load(&g_sparseMetalMapOps), (unsigned long long)atomic_load(&g_sparseMetalUnmapOps),
           (unsigned long long)atomic_load(&g_sparseMetalFail),
           (unsigned long long)atomic_load(&g_sparseReplacePages), (unsigned long long)atomic_load(&g_sparseDupPages),
           (unsigned long long)atomic_load(&g_sparseOverlapEvents), (unsigned long long)atomic_load(&g_sparseBadMem),
           (unsigned long long)atomic_load(&g_sparseBoundsErrors),
           (unsigned long long)atomic_load(&g_sparseCreated), (unsigned long long)atomic_load(&g_sparseFreed), detail);
}
static void ng_proc_mem_snapshot(uint64_t *footprint_mb, uint64_t *internal_mb, uint64_t *external_mb, uint64_t *compressed_mb) {
    uint64_t f = 0, i = 0, e = 0, c = 0;
    task_vm_info_data_t ti; mach_msg_type_number_t cnt = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&ti, &cnt) == KERN_SUCCESS) {
        f = (uint64_t)ti.phys_footprint / 1000000ull;
        i = (uint64_t)ti.internal / 1000000ull;
        e = (uint64_t)ti.external / 1000000ull;
        c = (uint64_t)ti.compressed / 1000000ull;
    }
    if (footprint_mb) *footprint_mb = f;
    if (internal_mb) *internal_mb = i;
    if (external_mb) *external_mb = e;
    if (compressed_mb) *compressed_mb = c;
}

@interface NGImage : NSObject {
@public
    id<MTLTexture> _mtl;
}
@property (nonatomic, strong) NGDevice *device;
@property (nonatomic) VkImageCreateInfo ci;
@property (nonatomic, strong) id<MTLTexture> mtl;
@property (nonatomic) uint64_t size, alignment;
@property (nonatomic) NSUInteger allocBytes, logicalBytes;
@property (nonatomic, strong) id<MTLHeap> heap;
@property (nonatomic, weak) NGMemory *bindMemory;
@property (nonatomic) uint64_t bindPageStart, bindPageEnd, bindOffset, bindSize;
@property (nonatomic) uint64_t mipSeenMask;
@property (nonatomic) uint32_t mipCount;
@property (nonatomic) BOOL bound, swapchainOwned, swapchainViewAdded;
@property (nonatomic, strong) NSMutableArray<NGImageView *> *views;
@property (nonatomic, strong) id<CAMetalDrawable> drawable;
@end
@implementation NGImage
- (instancetype)init { self = [super init]; if (self) _views = [NSMutableArray new]; return self; }
@end

@interface NGImageView : NSObject {
@public
    uint64_t _gpuResourceID;
    BOOL _hasMtl;
    id<MTLTexture> _mtl;
    NGImage *_image;
}
@property (nonatomic, strong) NGImage *image;
@property (nonatomic, strong) id<MTLTexture> mtl;
@property (nonatomic) uint64_t gpuResourceID;
@property (nonatomic) VkImageViewCreateInfo ci;
@property (nonatomic) uint64_t imageHandle;
@property (nonatomic) BOOL dynamic;
@end
@implementation NGImageView
- (void)setMtl:(id<MTLTexture>)mtl { if (_mtl && mtl != _mtl && _image && !_image.swapchainOwned) atomic_fetch_add(&g_ngViewEpoch, 1); _mtl = mtl; _gpuResourceID = mtl ? mtl.gpuResourceID._impl : 0; _hasMtl = (mtl != nil); }
@end

@interface NGSampler : NSObject {
@public
    uint64_t _gpuResourceID;
    BOOL _hasState;
}
@property (nonatomic, strong) id<MTLSamplerState> state;
@property (nonatomic) uint64_t gpuResourceID;
@property (nonatomic, strong) NGDevice *device;
@end
@implementation NGSampler
- (void)setState:(id<MTLSamplerState>)state { _state = state; _gpuResourceID = state ? state.gpuResourceID._impl : 0; _hasState = (state != nil); }
@end

@interface NGShader : NSObject
@property (nonatomic) uint64_t hash64;
@property (nonatomic, copy) NSString *name;
@end
@implementation NGShader
@end

@interface NGRenderPass : NSObject
@property (nonatomic, strong) NSData *infoData; // deep copied create info blob
@property (nonatomic) VkRenderPassCreateInfo info;
@property (nonatomic, strong) NSMutableArray *attachments; // NSValue VkAttachmentDescription
@property (nonatomic, strong) NSMutableArray *colorRefs;  // per subpass NSMutableArray<NSValue VkAttachmentReference>
@property (nonatomic, strong) NSMutableArray *colorRefCounts; // NSNumber
@property (nonatomic, strong) NSMutableData *depthRefs; // VkAttachmentReference per subpass
@property (nonatomic) uint32_t subpassCount;
@end
@implementation NGRenderPass
@end

@interface NGFramebuffer : NSObject
@property (nonatomic) uint64_t renderPass;
@property (nonatomic) uint32_t width, height, layers;
@property (nonatomic, strong) NSMutableArray<NSNumber *> *attachments; // handles
@end
@implementation NGFramebuffer
@end

@interface NGDescriptorLayout : NSObject
@property (nonatomic, strong) NSMutableArray *bindings; // NSValue VkDescriptorSetLayoutBinding sorted by binding
@property (nonatomic, strong) NSMutableArray *flags; // NSNumber VkDescriptorBindingFlags per binding
@property (nonatomic) uint32_t dynamicCount;
@end
@implementation NGDescriptorLayout
@end

@interface NGPipelineLayout : NSObject
@property (nonatomic, strong) NSMutableArray<NGDescriptorLayout *> *sets;
@property (nonatomic, strong) NSData *pushRanges; // VkPushConstantRange array
@property (nonatomic) uint32_t pushCount;
@end
@implementation NGPipelineLayout
@end

@interface NGDescriptorPool : NSObject
@property (nonatomic) uint32_t maxSets;
@property (nonatomic, strong) NSMutableArray<NGDescriptorSet *> *sets;
@property (nonatomic, strong) NSMutableArray<NGDescriptorSet *> *freeSets;
@property (nonatomic, strong) NSMutableDictionary<NSNumber *, NSMutableArray<NGDescriptorSet *> *> *freeByLayout;
@property (nonatomic, strong) NGDevice *device;
@end
@implementation NGDescriptorPool
@end

@interface NGDescriptorUpdateTemplate : NSObject
@property (nonatomic) uint32_t templateType, descriptorType;
@property (nonatomic) uint64_t layout;
@property (nonatomic, strong) NSData *entries;
@property (nonatomic) uint32_t entryCount;
@end
@implementation NGDescriptorUpdateTemplate
@end

@interface NGSetBindingInfo : NSObject {
@public
    uint64_t bh1, bh2, fcH1, fcH2;
    void *fcData;
    uint32_t fcCount, fcKind, fcOff;
    BOOL hasSwapView;
}
@property (nonatomic) uint32_t binding, type, count, base;
@end
@implementation NGSetBindingInfo
- (void)dealloc { free(fcData); }
@end

@interface NGCacheEntry : NSObject
@property (nonatomic) uint64_t version, sig;
@property (nonatomic) uint32_t size;
@property (nonatomic, strong) id<MTLBuffer> buf;
@property (nonatomic) CFArrayRef resStrong;
@end
@implementation NGCacheEntry
- (void)dealloc { if (_resStrong) CFRelease(_resStrong); }
@end

typedef struct NGCacheRec {
    uint64_t sig;
    uint64_t accelEpoch;
    uint64_t resEpoch;
    uint32_t version;
    uint32_t size;
    uint32_t asz;
    uint32_t usedEpoch;
    int32_t setBuf;
    void *buf;        // retained id<MTLBuffer>
    void *resStrong;  // retained CFArrayRef
} NGCacheRec;

@interface NGDescriptorSet : NSObject {
@public
    uint64_t resEpoch;
    uint64_t serial;
    NGSetBindingInfo * __unsafe_unretained *bindMap;
    uint32_t maxBinding;
    NGCacheRec *recs;
    uint32_t recCount;
    uint32_t recCap;
}
@property (nonatomic, strong) NGDescriptorLayout *layout;
@property (nonatomic, strong) NSMutableArray<NGSetBindingInfo *> *infos;
@property (nonatomic, strong) NSMutableData *slots;
@property (nonatomic) uint32_t version;
@property (nonatomic) BOOL freed;
@property (nonatomic, weak) NGDescriptorPool *pool;
@property (nonatomic) uint64_t contentH1, contentH2;
@property (nonatomic) uint64_t token;
@property (nonatomic) BOOL hasSwapView;
@end
@implementation NGDescriptorSet
- (void)dealloc {
    if (recs) {
        for (uint32_t i = 0; i < recCount; i++) {
            if (recs[i].buf) { id<MTLBuffer> b = (__bridge_transfer id<MTLBuffer>)recs[i].buf; (void)b; recs[i].buf = NULL; }
            if (recs[i].resStrong) { CFRelease(recs[i].resStrong); recs[i].resStrong = NULL; }
        }
        free(recs);
    }
    free(bindMap);
}
@end

@interface NGPipeline : NSObject
@property (nonatomic, strong) NGDevice *device;
@property (nonatomic) uint32_t kind; // 1 compute, 2 graphics
@property (nonatomic, strong) id<MTLComputePipelineState> compute;
@property (nonatomic, strong) id<MTLRenderPipelineState> render;
@property (nonatomic, strong) NGShaderInfo *vsi, *fsi, *csi;
@property (nonatomic) MTLPrimitiveType prim;
@property (nonatomic) MTLCullMode cull;
@property (nonatomic) MTLWinding winding;
@property (nonatomic) MTLDepthClipMode clip;
@property (nonatomic) MTLTriangleFillMode fill;
@property (nonatomic) BOOL depthBiasEnable, depthBoundsEnable;
@property (nonatomic) float depthBiasConst, depthBiasSlope, depthBiasClamp, depthMin, depthMax;
@property (nonatomic) float blendR, blendG, blendB, blendA;
@property (nonatomic) BOOL hasBlendConst;
@property (nonatomic) uint32_t stencilRefDefault, compareMaskDefault, writeMaskDefault;
@property (nonatomic, strong) MTLDepthStencilDescriptor *dsDesc;
@property (nonatomic, strong) NSMutableDictionary<NSNumber *, id<MTLDepthStencilState>> *dssCache;
@property (nonatomic) uint32_t dssLastKey;
@property (nonatomic, strong) id<MTLDepthStencilState> dssLast;
@property (nonatomic) BOOL discard;
@property (nonatomic) uint32_t colorCount;
@property (nonatomic, strong) NGShaderInfo *rtRaygen;
@property (nonatomic, strong) NSMutableArray *rtStageInfos;
@property (nonatomic, strong) NSMutableDictionary<NSNumber *, id<MTLComputePipelineState>> *rtRaygenStates;
@property (nonatomic) uint32_t rtFirstRaygenStage;
@property (nonatomic, strong) NSData *rtGroups;
@property (nonatomic) uint32_t rtGroupCount;
@property (nonatomic) uint32_t rtPipelineFlags;
@property (nonatomic, strong) id<MTLVisibleFunctionTable> rtFunctionsTable;
@property (nonatomic, strong) id<MTLVisibleFunctionTable> rtCallablesTable;
@property (nonatomic, strong) NSMutableArray *rtFuncHandles;
- (id<MTLDepthStencilState>)dssWithCompare:(uint8_t)cmp write:(uint8_t)wrm;
@end
@implementation NGPipeline
- (instancetype)init { self = [super init]; if (self) { _dssCache = [NSMutableDictionary new]; _dssLastKey = 0xffffffffu; } return self; }
- (id<MTLDepthStencilState>)dssWithCompare:(uint8_t)cmp write:(uint8_t)wrm {
    if (!self.dsDesc) return self.device.defaultDSS;
    uint32_t lk = ((uint32_t)cmp << 8) | wrm;
    /* Parallel render recording threads share one NGPipeline; the last-entry cache
     * and dictionary must be synchronized (concurrent NSMutableDictionary mutation
     * was corrupting objects and crashing in objc_release/setObject). */
    @synchronized (self) {
        if (lk == self.dssLastKey && self.dssLast) return self.dssLast;
        NSNumber *key = @(lk);
        id<MTLDepthStencilState> s = self.dssCache[key];
        if (s) { self.dssLastKey = lk; self.dssLast = s; return s; }
        MTLDepthStencilDescriptor *d = [self.dsDesc copy];
        if (d.frontFaceStencil) { MTLStencilDescriptor *f = [d.frontFaceStencil copy]; f.readMask = cmp; f.writeMask = wrm; d.frontFaceStencil = f; }
        if (d.backFaceStencil) { MTLStencilDescriptor *b = [d.backFaceStencil copy]; b.readMask = cmp; b.writeMask = wrm; d.backFaceStencil = b; }
        s = [self.device.dev newDepthStencilStateWithDescriptor:d];
        if (s) self.dssCache[key] = s;
        id<MTLDepthStencilState> res = s ?: self.device.defaultDSS;
        self.dssLastKey = lk; self.dssLast = res;
        return res;
    }
}
@end

@interface NGFence : NSObject
@property (nonatomic, strong) NSCondition *cond;
@property (nonatomic) BOOL signaled;
@end
@implementation NGFence
- (instancetype)init { self = [super init]; if (self) { _cond = [NSCondition new]; } return self; }
@end

@interface NGSemaphore : NSObject
@property (nonatomic, strong) NSCondition *cond;
@property (nonatomic) uint64_t value;
@property (nonatomic) BOOL timeline;
@property (nonatomic) BOOL binarySignaled;
@end
@implementation NGSemaphore
- (instancetype)init { self = [super init]; if (self) { _cond = [NSCondition new]; } return self; }
@end

@interface NGSwapchain : NSObject
@property (nonatomic, strong) NGDevice *device;
@property (nonatomic, strong) CAMetalLayer *layer;
@property (nonatomic) uint32_t width, height, minImageCount, imageCount;
@property (nonatomic) VkFormat format;
@property (nonatomic, strong) NSMutableArray<NGImage *> *images;
@property (nonatomic) int acquiredIndex;
@property (nonatomic) uint32_t nextIndex;
@property (nonatomic) BOOL presentedPending;
@property (nonatomic) VkColorSpaceKHR colorSpace;
@property (nonatomic) BOOL hdrEDR;
@property (nonatomic) BOOL hdrLinear;
@property (nonatomic) float hdrMinLuminance;
@property (nonatomic) float hdrMaxLuminance;
@property (nonatomic) float hdrMaxCLL;
@property (nonatomic) float hdrMaxFALL;
@end
@implementation NGSwapchain
@end

// ---------------------------------------------------------------------------
// Native HDR / EDR presentation helpers
// ---------------------------------------------------------------------------
static BOOL ng_is_hdr_colorspace(VkColorSpaceKHR cs) {
    switch (cs) {
        case VK_COLOR_SPACE_DISPLAY_P3_NONLINEAR_EXT:
        case VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT:
        case VK_COLOR_SPACE_DISPLAY_P3_LINEAR_EXT:
        case VK_COLOR_SPACE_DCI_P3_NONLINEAR_EXT:
        case VK_COLOR_SPACE_BT709_NONLINEAR_EXT:
        case VK_COLOR_SPACE_BT2020_LINEAR_EXT:
        case VK_COLOR_SPACE_HDR10_ST2084_EXT:
        case VK_COLOR_SPACE_HDR10_HLG_EXT:
        case VK_COLOR_SPACE_EXTENDED_SRGB_NONLINEAR_EXT:
            return YES;
        default:
            return NO;
    }
}

static NSScreen *ng_layer_screen(CAMetalLayer *layer) {
    if (!layer) return [NSScreen mainScreen];
    if ([layer.delegate isKindOfClass:[NSView class]]) {
        NSWindow *w = ((NSView *)layer.delegate).window;
        if (w.screen) return w.screen;
    }
    for (NSWindow *w in NSApp.windows) {
        if (w.contentView.layer == layer) { if (w.screen) return w.screen; }
    }
    return [NSScreen mainScreen];
}

static BOOL ng_layer_edr_capable(CAMetalLayer *layer) {
    const char *v = getenv("MT8_HDR");
    if (v && v[0] == '0') return NO;
    if (v && v[0] == '1') return YES;
    NSScreen *screen = ng_layer_screen(layer);
    if (!screen) return NO;
    return screen.maximumPotentialExtendedDynamicRangeColorComponentValue > 1.001 ? YES : NO;
}

static uint32_t ng_surface_formats_for_layer(CAMetalLayer *layer, VkSurfaceFormatKHR *out, uint32_t cap) {
    VkSurfaceFormatKHR fmts[12];
    uint32_t n = 0;
    fmts[n++] = (VkSurfaceFormatKHR){ VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR };
    fmts[n++] = (VkSurfaceFormatKHR){ VK_FORMAT_B8G8R8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR };
    fmts[n++] = (VkSurfaceFormatKHR){ VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR };
    if (ng_layer_edr_capable(layer)) {
        // The engine's Vulkan HDR swapchain negotiation requires an HDR10 ST2084 color space with one of the
        // packed 10-bit RGB formats. CAMetalLayer accepts RGB10A2Unorm / BGR10A2Unorm directly, and macOS'
        // ITU-R BT.2100 PQ color space + CAEDRMetadata present the engine's existing HDR10 tone-mapped/calibrated
        // output via EDR without any extra rendering pass.
        fmts[n++] = (VkSurfaceFormatKHR){ VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_COLOR_SPACE_HDR10_ST2084_EXT };
        fmts[n++] = (VkSurfaceFormatKHR){ VK_FORMAT_A2R10G10B10_UNORM_PACK32, VK_COLOR_SPACE_HDR10_ST2084_EXT };
    }
    if (out) {
        uint32_t k = cap < n ? cap : n;
        for (uint32_t i = 0; i < k; i++) out[i] = fmts[i];
    }
    return n;
}

@interface NGExtent : NSObject
@end
@implementation NGExtent
@end

typedef struct { uint32_t binding, start, count, pad; } NGDynInfo;
@interface NGSetBinding : NSObject {
@public
    NGDynInfo dynInfo[8];
    uint32_t dynInfoCount;
    uint32_t *dynValues;
    uint32_t dynValueCount;
}
@property (nonatomic, strong) NGDescriptorSet *set;
- (void)setDynValues:(const uint32_t *)vals count:(uint32_t)n;
@end
@implementation NGSetBinding
- (void)dealloc { free(dynValues); }
- (void)setDynValues:(const uint32_t *)vals count:(uint32_t)n {
    free(dynValues); dynValues = NULL; dynValueCount = n;
    if (n) { dynValues = (uint32_t *)malloc(n * sizeof(uint32_t)); memcpy(dynValues, vals, n * sizeof(uint32_t)); }
}
@end
static inline uint32_t ng_sb_dyn(NGSetBinding *sb, uint32_t binding, uint32_t idx) {
    if (!sb || !sb->dynInfoCount) return 0;
    for (uint32_t k = 0; k < sb->dynInfoCount; k++) if (sb->dynInfo[k].binding == binding) {
        uint32_t j = sb->dynInfo[k].start + idx;
        return j < sb->dynValueCount ? sb->dynValues[j] : 0;
    }
    return 0;
}

typedef struct NGBindCacheEntry {
    uint64_t setPtr, sig, accel, addr;
    uint32_t version, valid;
} NGBindCacheEntry;
typedef struct NGDescCacheEnt {
    uint64_t serial, sig, accel, addr;
    uint32_t version, setBuf, size, gen;
} NGDescCacheEnt;
@interface NGCommand : NSObject {
@public
    NGPtrSet usedSet;
    CFMutableArrayRef usedStrong;
    NGBindCacheEntry bindCacheV[NG_SETS], bindCacheF[NG_SETS], bindCacheC[NG_SETS];
    uint64_t tabAddrV[32], tabAddrF[32], tabAddrC[32];
    void *vbBuf[32];
    uint64_t vbOff[32];
    uint64_t lastVBAddr[32];
    uint32_t vbMask;
    uint64_t pushKeyVerV, pushKeyVerF, pushKeyVerC;
    int32_t pushKeyIdxV, pushKeyIdxF, pushKeyIdxC;
    uint64_t pushKeyAddrV, pushKeyAddrF, pushKeyAddrC;
    NGDescCacheEnt *descCache;
    uint32_t descCacheCap, descGen;
    uint64_t pushArenaVer, pushArenaAddr;
    uint64_t profTags[NG_PROF_MAX_ENTRIES];
    uint32_t profBase;
    int profHasSlice;
    BOOL asDirty, asBlasDirty, encWritesDirty;
    uint32_t lastEncStages;
    int32_t inFlight;
    uint64_t lastBegunSerial, lastDoneSerial;
    BOOL heavyRegistered;
    BOOL lockedBusy;
    uint32_t icbPurgeEpoch;
}
@property (nonatomic, strong) NGDevice *device;
@property (nonatomic, strong) id<MTL4CommandAllocator> allocator;
@property (nonatomic, strong) id<MTL4CommandBuffer> cb;
@property (nonatomic) BOOL recording, ended, everBegan;
@property (nonatomic, strong) id<MTL4RenderCommandEncoder> renderEnc;
@property (nonatomic, strong) id<MTL4ComputeCommandEncoder> computeEnc;
@property (nonatomic, strong) MTL4RenderPassDescriptor *pass;
@property (nonatomic) BOOL passOpen, passHasDepth, passHasStencil;
@property (nonatomic) uint32_t passW, passH, areaX, areaY, areaW, areaH;
@property (nonatomic, strong) id<MTL4ArgumentTable> vtable, ftable, ctable;
@property (nonatomic, strong) NGPipeline *gfxPipeline, *compPipeline, *rtPipeline;
@property (nonatomic, strong) NSMutableArray *gfxSets, *compSets, *rtSets; // NGSetBinding or NSNull
@property (nonatomic, strong) NSMutableData *pushData;
@property (nonatomic) BOOL hasViewport, hasScissor;
@property (nonatomic) MTLViewport viewport;
@property (nonatomic) MTLScissorRect scissor;
@property (nonatomic) float dbConst, dbClamp, dbSlope;
@property (nonatomic) BOOL hasDepthBias;
@property (nonatomic) uint8_t cmpMask, writeMask, stencilRef;
@property (nonatomic) BOOL hasStencilCmp, hasStencilWrite, hasStencilRef;
@property (nonatomic, strong) NSMutableArray *tempBuffers;
@property (nonatomic) float lineWidth;
@property (nonatomic, strong) NSMutableDictionary<NSNumber *, NSArray *> *vb; // binding -> @[buf, offset]
@property (nonatomic, strong) NGBuffer *ib;
@property (nonatomic) uint64_t ibOffset;
@property (nonatomic) VkIndexType ibType;
@property (nonatomic, strong) NSMutableArray<id<MTLBuffer>> *arenaChunks;
@property (nonatomic) NSUInteger arenaIdx, arenaCursor;
@property (nonatomic, strong) id<MTLBuffer> arenaCurrent;
@property (nonatomic, strong) NSMutableArray *icbChunks, *icbCaps, *icbNexts;
@property (nonatomic) NSUInteger icbChunkIdx, icbNext, icbMaxChunkIdx, icbMaxNext, icbColdKeep;
@property (nonatomic) uint64_t icbRecordSeq, icbColdObservedSeq, icbColdSinceMs;
@property (nonatomic) uint32_t icbColdStreak;
@property (nonatomic) BOOL icbUsedThisRecord;
@property (nonatomic, strong) NSMutableArray *pendingDC;
// encoder state cache
@property (nonatomic, strong) id<MTLRenderPipelineState> encPipe;
@property (nonatomic, strong) id<MTLDepthStencilState> encDSS;
@property (nonatomic) uint32_t encStencilKey;
@property (nonatomic) uint64_t encVpKey, encScKey;
@property (nonatomic) uint32_t encRasterKey;
@property (nonatomic) uint64_t encPushBoundV, encPushBoundF, encPushBoundC;
@property (nonatomic) uint64_t encPushAddrV, encPushAddrF, encPushAddrC;
@property (nonatomic) uint32_t pushVersion, pushHigh, pushScanVersion;
@property (nonatomic) BOOL encCullValid, encWindValid, encClipValid, encFillValid, encBlendValid, encBiasValid, encVpValid, encScValid, encSrefValid, encBoundsValid;
@property (nonatomic) MTLCullMode encCull;
@property (nonatomic) MTLWinding encWind;
@property (nonatomic) MTLDepthClipMode encClip;
@property (nonatomic) MTLTriangleFillMode encFill;
@property (nonatomic) float encBlendR, encBlendG, encBlendB, encBlendA;
@property (nonatomic) float encBiasConst, encBiasSlope, encBiasClamp;
@property (nonatomic) float encDepthMin, encDepthMax;
@property (nonatomic) MTLViewport encVp;
@property (nonatomic) MTLScissorRect encSc;
@property (nonatomic) uint32_t encSref;
@property (nonatomic, strong) id<MTLComputePipelineState> encCompPipe;
@property (nonatomic, strong) NSMutableArray *compactQueryJobs, *compactCopyJobs;
@property (nonatomic, strong) NSMutableArray *queryGpuWrites;
@property (nonatomic) uint32_t profN;
@property (nonatomic) uint64_t profCurTag, profCompTag, profPassTag;
@property (nonatomic, strong) id<MTL4CounterHeap> profHeap;
- (void)resetRecord;
- (void)profResolve;
- (void)invalidateRenderEncoderState;
- (void)invalidateComputeEncoderState;
- (void)invalidateArgTableCaches;
- (void)invalidateComputeTableCaches;
- (uint64_t)arenaAlloc:(NSUInteger)size cpu:(uint8_t **)cpu;
- (void)endActiveEncoders;
- (BOOL)ensureMetalObjects;
- (void)releaseMetalObjects;
- (uint64_t)purgeCachedChunks;
- (uint64_t)cachedChunkBytes;
- (uint64_t)icbUsedBytes;
- (uint64_t)trimICBChunksBeyond:(NSUInteger)keep;
@end
static void ng_icb_diag_dump(void);
static NSMutableSet *g_heavyCmds = nil;
/* P3: weak registry of every live NGCommand generation, including commands that
 * released their Metal objects but still own cached ICB/arena/temp chunks. Protected
 * by g_heavyCmdLock. Weak references avoid dangling pointers when commands dealloc. */
static NSHashTable *g_cacheCmds = nil;
static pthread_mutex_t g_heavyCmdLock = PTHREAD_RECURSIVE_MUTEX_INITIALIZER;
static _Atomic int g_heavyCmdCount = 0;
#define NG_HEAVY_CMD_LIMIT 64
static NSUInteger ng_heavy_cmd_limit(void) {
    static _Atomic uint64_t cached = 0;
    uint64_t v = atomic_load(&cached);
    if (!v) {
        const char *e = getenv("MT8_HEAVY_CMD_LIMIT");
        long n = (e && *e) ? atol(e) : NG_HEAVY_CMD_LIMIT;
        if (n < 8) n = 8;
        if (n > 128) n = 128;
        v = (uint64_t)n;
        atomic_store(&cached, v);
    }
    return (NSUInteger)v;
}
static void ng_trim_command_metal_cache(void);
static void ng_dc_flush(NGCommand *cmd);
@implementation NGCommand
- (instancetype)init {
    self = [super init];
    if (self) {
        _gfxSets = [NSMutableArray new]; _compSets = [NSMutableArray new]; _rtSets = [NSMutableArray new];
        for (int i = 0; i < 16; i++) { [_gfxSets addObject:NSNull.null]; [_compSets addObject:NSNull.null]; [_rtSets addObject:NSNull.null]; }
        _pushData = [NSMutableData dataWithLength:4096];
        _vb = [NSMutableDictionary new];
        _arenaChunks = [NSMutableArray new]; _tempBuffers = [NSMutableArray new];
        _icbChunks = [NSMutableArray new]; _icbCaps = [NSMutableArray new]; _icbNexts = [NSMutableArray new];
        _pendingDC = [NSMutableArray new];
        _queryGpuWrites = [NSMutableArray new];
        ng_ps_init(&usedSet);
        usedStrong = CFArrayCreateMutable(NULL, 0, &kCFTypeArrayCallBacks);
        _profCompTag = 2; _profCurTag = 0; _profPassTag = 0; _profN = 0; profBase = 0; profHasSlice = 0;
        descCache = NULL; descCacheCap = 0; descGen = 1;
        icbPurgeEpoch = 1;
    }
    return self;
}
- (void)dealloc {
    if (self.compactQueryJobs.count || self.compactCopyJobs.count) ng_compact_cancel_cmd_jobs(self);
    NGDevice *dev = _device;
    atomic_fetch_add(&g_dbg_cmd_freed, 1);
    if (atomic_load(&g_dbg_cmd_live)) atomic_fetch_sub(&g_dbg_cmd_live, 1);
    if (usedStrong) { CFRelease(usedStrong); usedStrong = NULL; }
    if (descCache) { free(descCache); descCache = NULL; }
    if (profHasSlice) { ng_prof_slice_release((int)profHasSlice - 1); profHasSlice = 0; }
    _profHeap = nil;
    if (heavyRegistered) {
        pthread_mutex_lock(&g_heavyCmdLock);
        [g_heavyCmds removeObject:[NSValue valueWithPointer:(__bridge void *)self]];
        atomic_fetch_sub(&g_heavyCmdCount, 1);
        pthread_mutex_unlock(&g_heavyCmdLock);
        heavyRegistered = NO;
    }
    if (_arenaChunks.count || _tempBuffers.count || _icbChunks.count) [self purgeCachedChunks];
    ng_ps_free(&usedSet);
}
- (BOOL)ensureMetalObjects {
    if (self.cb && self.allocator && self.vtable && self.ftable && self.ctable) return YES;
    NGDevice *dev = self.device;
    if (!dev || !dev.dev) return NO;
    MTL4ArgumentTableDescriptor *td = [MTL4ArgumentTableDescriptor new];
    td.maxBufferBindCount = 31; td.maxTextureBindCount = 4; td.maxSamplerStateBindCount = 4;
    td.initializeBindings = NO;
    NSError *e = nil;
    BOOL didAlloc = (!self.allocator || !self.cb || !self.vtable || !self.ftable || !self.ctable);
    uint64_t mBefore = g_mtl_device ? g_mtl_device.currentAllocatedSize : 0;
    if (!self.allocator) self.allocator = [dev.dev newCommandAllocator];
    if (!self.cb) self.cb = [dev.dev newCommandBuffer];
    if (!self.vtable) self.vtable = [dev.dev newArgumentTableWithDescriptor:td error:&e];
    if (!self.ftable) self.ftable = [dev.dev newArgumentTableWithDescriptor:td error:&e];
    if (!self.ctable) self.ctable = [dev.dev newArgumentTableWithDescriptor:td error:&e];
    uint64_t mAfter = g_mtl_device ? g_mtl_device.currentAllocatedSize : 0;
    if (didAlloc) {
        static _Atomic int cmlog; int n = atomic_fetch_add(&cmlog, 1);
        if (n < 6 || (n % 200) == 0)
            NG_LOG("CMDMEM alloc #%d cmd=%p mtl_after_mb=%.0f delta_mb=%+.1f heavy=%d", n, (__bridge void *)self,
                   (double)mAfter / 1e6, ((double)mAfter - (double)mBefore) / 1e6, (int)atomic_load(&g_heavyCmdCount));
    }
    if (!self.allocator || !self.cb || !self.vtable || !self.ftable || !self.ctable) {
        NG_LOG("FATAL command objects: %s", e.localizedDescription.UTF8String ?: "?");
        return NO;
    }
    if (!heavyRegistered) {
        pthread_mutex_lock(&g_heavyCmdLock);
        if (!g_heavyCmds) g_heavyCmds = [NSMutableSet new];
        [g_heavyCmds addObject:[NSValue valueWithPointer:(__bridge void *)self]];
        atomic_fetch_add(&g_heavyCmdCount, 1);
        pthread_mutex_unlock(&g_heavyCmdLock);
        heavyRegistered = YES;
    }
    return YES;
}
- (void)releaseMetalObjects {
    if (self.recording || inFlight > 0) return;
    /* Keep per-command ICB/arena chunks and descriptor cache attached: engines
     * cycle through a large command-buffer pool, and freeing/recreating those
     * chunks causes massive churn. Only the per-begin Metal 4 allocator, command
     * buffer and argument tables are reclaimed. */
    BOOL hadObjs = (self.allocator || self.cb || self.vtable || self.ftable || self.ctable);
    uint64_t mBefore = g_mtl_device ? g_mtl_device.currentAllocatedSize : 0;
    self.renderEnc = nil; self.computeEnc = nil; self.pass = nil; self.passOpen = NO;
    self.encPipe = nil; self.encDSS = nil; self.encCompPipe = nil; self.profHeap = nil;
    self.allocator = nil; self.cb = nil; self.vtable = nil; self.ftable = nil; self.ctable = nil;
    self.gfxPipeline = nil; self.compPipeline = nil; self.rtPipeline = nil;
    uint64_t mAfter = g_mtl_device ? g_mtl_device.currentAllocatedSize : 0;
    if (heavyRegistered) {
        pthread_mutex_lock(&g_heavyCmdLock);
        [g_heavyCmds removeObject:[NSValue valueWithPointer:(__bridge void *)self]];
        atomic_fetch_sub(&g_heavyCmdCount, 1);
        pthread_mutex_unlock(&g_heavyCmdLock);
        heavyRegistered = NO;
    }
    if (hadObjs) {
        static _Atomic int rmlog; int n = atomic_fetch_add(&rmlog, 1);
        if (n < 8 || (n % 200) == 0)
            NG_LOG("CMDMEM release #%d cmd=%p mtl_before_mb=%.0f mtl_after_mb=%.0f delta_mb=%+.1f heavy=%d", n, (__bridge void *)self,
                   (double)mBefore / 1e6, (double)mAfter / 1e6, ((double)mAfter - (double)mBefore) / 1e6, (int)atomic_load(&g_heavyCmdCount));
    }
}
- (void)useResident:(id<MTLAllocation>)a { [self.device useResident:a]; }

// Drop cached ICB/arena/temp allocations attached to this command buffer. Caller
// must guarantee the command is idle (not recording and not in flight).
- (uint64_t)purgeCachedChunks {
    uint64_t freed = 0;
    NGDevice *dev = self.device;
    if (self.icbChunks.count) {
        for (NSUInteger i = 0; i < self.icbChunks.count; i++) {
            id<MTLAllocation> icb = self.icbChunks[i];
            uint64_t sz = [(id)icb allocatedSize];
            freed += sz;
            if (sz) {
                uint64_t cur = atomic_load(&g_dbg_live_icb_bytes);
                if (cur >= sz) atomic_fetch_sub(&g_dbg_live_icb_bytes, sz); else atomic_store(&g_dbg_live_icb_bytes, 0);
            }
            NSUInteger cap = i < self.icbCaps.count ? [self.icbCaps[i] unsignedIntegerValue] : 0;
            if (cap) {
                uint64_t cur = atomic_load(&g_dbg_icb_cmds);
                if (cur >= cap) atomic_fetch_sub(&g_dbg_icb_cmds, cap); else atomic_store(&g_dbg_icb_cmds, 0);
            }
            if (atomic_load(&g_dbg_icb_chunks)) atomic_fetch_sub(&g_dbg_icb_chunks, 1);
            if (dev) [dev removeResidentDone:icb];
        }
        [self.icbChunks removeAllObjects];
        [self.icbCaps removeAllObjects];
        [self.icbNexts removeAllObjects];
    }
    self.icbChunkIdx = 0; self.icbNext = 0; self.icbMaxChunkIdx = 0; self.icbMaxNext = 0;
    if (self.arenaChunks.count) {
        for (id<MTLBuffer> b in self.arenaChunks) {
            uint64_t sz = b.length ? (uint64_t)b.length : 0;
            uint64_t asz = b.allocatedSize ? (uint64_t)b.allocatedSize : sz;
            freed += asz;
            uint64_t cur = atomic_load(&g_dbg_arena_bytes);
            if (cur >= sz) atomic_fetch_sub(&g_dbg_arena_bytes, sz); else atomic_store(&g_dbg_arena_bytes, 0);
            if (dev) [dev removeResidentDone:(id<MTLAllocation>)b];
        }
        [self.arenaChunks removeAllObjects];
    }
    self.arenaIdx = 0; self.arenaCursor = 0; self.arenaCurrent = nil;
    if (self.tempBuffers.count) {
        for (id<MTLAllocation> b in self.tempBuffers) {
            uint64_t sz = [(id)b allocatedSize];
            freed += sz;
            if (dev) [dev removeResidentDone:b];
        }
        [self.tempBuffers removeAllObjects];
    }
    return freed;
}
- (uint64_t)cachedChunkBytes {
    uint64_t bytes = 0;
    for (id icb in self.icbChunks) bytes += [(id)icb allocatedSize];
    for (id b in self.arenaChunks) {
        uint64_t al = [(id)b allocatedSize];
        bytes += al ? al : (uint64_t)[(id<MTLBuffer>)b length];
    }
    for (id b in self.tempBuffers) bytes += [(id)b allocatedSize];
    return bytes;
}
- (uint64_t)trimICBChunksBeyond:(NSUInteger)keep {
    NSUInteger n = self.icbChunks.count;
    if (keep >= n) return 0;
    uint64_t freed = 0;
    NGDevice *dev = self.device;
    for (NSUInteger i = keep; i < n; i++) {
        id<MTLAllocation> icb = self.icbChunks[i];
        uint64_t sz = [(id)icb allocatedSize];
        freed += sz;
        uint64_t cur = atomic_load(&g_dbg_live_icb_bytes);
        if (cur >= sz) atomic_fetch_sub(&g_dbg_live_icb_bytes, sz); else atomic_store(&g_dbg_live_icb_bytes, 0);
        NSUInteger cap = i < self.icbCaps.count ? [self.icbCaps[i] unsignedIntegerValue] : 0;
        if (cap) {
            uint64_t cc = atomic_load(&g_dbg_icb_cmds);
            if (cc >= cap) atomic_fetch_sub(&g_dbg_icb_cmds, cap); else atomic_store(&g_dbg_icb_cmds, 0);
        }
        if (atomic_load(&g_dbg_icb_chunks)) atomic_fetch_sub(&g_dbg_icb_chunks, 1);
        if (dev) [dev removeResidentLater:icb];
    }
    [self.icbChunks removeObjectsInRange:NSMakeRange(keep, n - keep)];
    [self.icbCaps removeObjectsInRange:NSMakeRange(keep, n - keep)];
    if (self.icbNexts.count > keep) [self.icbNexts removeObjectsInRange:NSMakeRange(keep, self.icbNexts.count - keep)];
    if (self.icbChunkIdx > keep) self.icbChunkIdx = keep;
    return freed;
}
- (uint64_t)icbUsedBytes {
    NSUInteger n = self.icbChunks.count;
    if (!n || !self.icbUsedThisRecord) return 0;
    uint64_t bytes = 0;
    for (NSUInteger i = 0; i < n; i++) {
        NSUInteger cap = i < self.icbCaps.count ? [self.icbCaps[i] unsignedIntegerValue] : 0;
        NSUInteger used = i < self.icbNexts.count ? [self.icbNexts[i] unsignedIntegerValue] : 0;
        if (!cap) continue;
        uint64_t asz = (uint64_t)[(id)self.icbChunks[i] allocatedSize];
        used = MIN(used, cap);
        bytes += asz * (uint64_t)used / (uint64_t)cap;
    }
    return bytes;
}

- (uint64_t)arenaAlloc:(NSUInteger)size cpu:(uint8_t **)cpu {
    size = (size + 255) & ~(NSUInteger)255;
    if (size == 0) size = 256;
    if (!self.arenaCurrent || self.arenaCursor + size > self.arenaCurrent.length) {
        /* P3: cached arena chunks may have been created for an earlier, smaller request.
         * Skip any chunk shorter than this allocation instead of writing past its end. */
        while (self.arenaIdx < self.arenaChunks.count &&
               [(id<MTLBuffer>)self.arenaChunks[self.arenaIdx] length] < size) {
            self.arenaIdx++;
        }
        if (self.arenaIdx < self.arenaChunks.count) {
            self.arenaCurrent = self.arenaChunks[self.arenaIdx++];
            [self useResident:self.arenaCurrent];
        } else {
            NSUInteger chunk = MAX((NSUInteger)(1u << 20), size);
            id<MTLBuffer> b = [self.device.dev newBufferWithLength:chunk options:MTLResourceStorageModeShared | MTLResourceCPUCacheModeWriteCombined | MTLResourceHazardTrackingModeUntracked];
            if (!b) { [NSException raise:@"NG" format:@"arena alloc failed"]; }
            atomic_fetch_add(&g_dbg_arena_bytes, chunk);
            [self.arenaChunks addObject:b];
            [self useResident:b];
            self.arenaCurrent = b;
            self.arenaIdx = self.arenaChunks.count;
        }
        self.arenaCursor = 0;
    }
    NSUInteger off = self.arenaCursor;
    self.arenaCursor += size;
    if (cpu) *cpu = (uint8_t *)self.arenaCurrent.contents + off;
    return self.arenaCurrent.gpuAddress + off;
}

- (void)invalidateRenderEncoderState {
    self.encPipe = nil; self.encDSS = nil;
    self.encCullValid = self.encWindValid = self.encClipValid = self.encFillValid = NO;
    self.encBlendValid = self.encBiasValid = self.encVpValid = self.encScValid = self.encSrefValid = self.encBoundsValid = NO;
    self.encCull = MTLCullModeNone; self.encWind = MTLWindingClockwise; self.encClip = MTLDepthClipModeClip; self.encFill = MTLTriangleFillModeFill;
    self.encBlendR = self.encBlendG = self.encBlendB = self.encBlendA = 0; self.encBiasConst = self.encBiasSlope = self.encBiasClamp = 0;
    self.encSref = 0; self.encDepthMin = 0; self.encDepthMax = 1;
    pushKeyVerV = pushKeyVerF = 0; pushKeyIdxV = pushKeyIdxF = -1;
    pushKeyAddrV = pushKeyAddrF = 0;
}
- (void)invalidateComputeEncoderState {
    self.encCompPipe = nil;
    pushKeyVerC = 0; pushKeyIdxC = -1; pushKeyAddrC = 0;
}
- (void)invalidateArgTableCaches {
    memset(tabAddrV, 0, sizeof tabAddrV); memset(tabAddrF, 0, sizeof tabAddrF); memset(tabAddrC, 0, sizeof tabAddrC);
    memset(lastVBAddr, 0, sizeof lastVBAddr);
    for (int i = 0; i < NG_SETS; i++) { bindCacheV[i].valid = 0; bindCacheF[i].valid = 0; bindCacheC[i].valid = 0; }
    [self invalidateRenderEncoderState];
    [self invalidateComputeEncoderState];
}
- (void)profResolve {
    id<MTL4CounterHeap> heap = self.profHeap;
    if (!heap || !profHasSlice) { self.profN = 0; return; }
    if (self.profN < 2) { ng_prof_slice_release(profHasSlice - 1); profHasSlice = 0; self.profHeap = nil; self.profN = 0; return; }
    NSData *d = [heap resolveCounterRange:NSMakeRange(profBase, self.profN)];
    if (!d || d.length < (NSUInteger)self.profN * sizeof(MTL4TimestampHeapEntry)) { self.profN = 0; return; }
    const MTL4TimestampHeapEntry *ts = (const MTL4TimestampHeapEntry *)d.bytes;
    static _Atomic int once;
    if (atomic_fetch_add(&once, 1) == 0) NG_LOG("GPUPROF raw sample n=%u ts0=%llu ts1=%llu dt=%llu", self.profN, (unsigned long long)ts[0].timestamp, (unsigned long long)ts[1].timestamp, (unsigned long long)(ts[1].timestamp - ts[0].timestamp));
    atomic_fetch_add(&g_profResolves, 1);
    if ((uint64_t)self.profN > g_profEntriesMax) g_profEntriesMax = self.profN;
    atomic_fetch_add(&g_profEntriesSum, self.profN);
    static _Atomic int dbgcnt;
    for (uint32_t i = 1; i < self.profN; i++) {
        uint64_t a = ts[i-1].timestamp, b = ts[i].timestamp;
        if (!a || !b || b < a || (b - a) > 24000000ull) {
            atomic_fetch_add(&g_profBadTs, 1);
            if (atomic_fetch_add(&dbgcnt, 1) < 12) {
                NG_LOG("PROFDBG cmd=%p profN=%u i=%u a=%llu b=%llu tagPrev=0x%llx tagCur=0x%llx prev2=%llu cur2=%llu", self, self.profN, i, (unsigned long long)a, (unsigned long long)b, (unsigned long long)profTags[i-1], (unsigned long long)profTags[i], (unsigned long long)(i >= 2 ? ts[i-2].timestamp : 0), (unsigned long long)(i + 1 < self.profN ? ts[i+1].timestamp : 0));
                uint32_t lo = i > 6 ? i - 6 : 0, hi = MIN(self.profN, i + 6);
                for (uint32_t k = lo; k < hi; k++) NG_LOG("PROFDBG   k=%u ts=%llu tag=0x%llx", k, (unsigned long long)ts[k].timestamp, (unsigned long long)profTags[k]);
            }
            continue;
        }
        ng_gp_add(profTags[i], b - a);
    }
    [heap invalidateCounterRange:NSMakeRange(profBase, self.profN)];
    ng_prof_slice_release(profHasSlice - 1); profHasSlice = 0;
    self.profHeap = nil;
    self.profN = 0;
}
- (void)invalidateComputeTableCaches {
    memset(tabAddrC, 0, sizeof tabAddrC);
    for (int i = 0; i < NG_SETS; i++) bindCacheC[i].valid = 0;
    pushKeyVerC = 0; pushKeyIdxC = -1; pushKeyAddrC = 0;
    self.encCompPipe = nil;
}
- (void)resetRecord {
    if (self.compactQueryJobs.count || self.compactCopyJobs.count) ng_compact_cancel_cmd_jobs(self);
    self.recording = YES; self.ended = NO;
    [self.pendingDC removeAllObjects];
    [self.queryGpuWrites removeAllObjects];
    asDirty = NO; asBlasDirty = NO; encWritesDirty = NO;
    self.renderEnc = nil; self.computeEnc = nil; self.pass = nil; self.passOpen = NO;
    self.gfxPipeline = nil; self.compPipeline = nil; self.rtPipeline = nil;
    for (int i = 0; i < 16; i++) { self.gfxSets[i] = NSNull.null; self.compSets[i] = NSNull.null; self.rtSets[i] = NSNull.null; }
    memset(self.pushData.mutableBytes, 0, 4096);
    self.hasViewport = NO; self.hasScissor = NO;
    self.dbConst = self.dbClamp = self.dbSlope = 0; self.hasDepthBias = NO;
    self.cmpMask = 0xff; self.writeMask = 0xff; self.stencilRef = 0; self.lineWidth = 1.0f;
    self.hasStencilCmp = NO; self.hasStencilWrite = NO; self.hasStencilRef = NO;
    if (self.tempBuffers.count) {
        /* These fill-staging buffers were made resident by ng_fill_pattern; dropping the
         * owner reference alone leaves them in the residency set. Retire through the
         * completion-aware path before clearing the recording list. */
        if (self.device) for (id b in self.tempBuffers) [self.device removeResidentLater:b];
        [self.tempBuffers removeAllObjects];
    }
    if (descCache) { descGen++; if (!descGen) { memset(descCache, 0, (size_t)descCacheCap * sizeof(NGDescCacheEnt)); descGen = 1; } }
    ng_ps_clear(&usedSet);
    if (usedStrong) CFArrayRemoveAllValues(usedStrong);
    self.ib = nil; self.ibOffset = 0; self.ibType = VK_INDEX_TYPE_UINT16;
    {
        // Under memory pressure, re-pack ICB/arena chunks once at the new pressure epoch so stale
        // over-sized chunks from earlier heavy sections stop pinning the GPU working set.
        uint32_t ep = atomic_load_explicit(&g_icbPurgeEpoch, memory_order_relaxed);
        if (ep != icbPurgeEpoch && inFlight <= 0) {
            (void)[self purgeCachedChunks];
            icbPurgeEpoch = ep;
        }
    }
    self.arenaIdx = 0; self.arenaCursor = 0; self.arenaCurrent = nil;
    self.icbChunkIdx = 0; self.icbNext = 0; self.icbMaxChunkIdx = 0; self.icbMaxNext = 0;
    for (NSUInteger i = 0; i < self.icbNexts.count; i++) self.icbNexts[i] = @(0);
    self.icbUsedThisRecord = NO;
    self.icbRecordSeq++;
    self.pushVersion = 0; self.pushHigh = 0; self.pushScanVersion = 0xffffffffu;
    pushArenaVer = 0; pushArenaAddr = 0; lastEncStages = 0;
    memset(tabAddrV, 0, sizeof tabAddrV); memset(tabAddrF, 0, sizeof tabAddrF); memset(tabAddrC, 0, sizeof tabAddrC);
    memset(vbBuf, 0, sizeof vbBuf); memset(vbOff, 0, sizeof vbOff); memset(lastVBAddr, 0, sizeof lastVBAddr); vbMask = 0;
    for (int i = 0; i < NG_SETS; i++) { bindCacheV[i].valid = 0; bindCacheF[i].valid = 0; bindCacheC[i].valid = 0; }
    [self invalidateRenderEncoderState];
    [self invalidateComputeEncoderState];
    self.profN = 0; self.profCurTag = 0; self.profCompTag = 2; self.profPassTag = 0;
    if (profHasSlice) { ng_prof_slice_release(profHasSlice - 1); profHasSlice = 0; self.profHeap = nil; }
    if (g_gpu_prof && g_profHeapN > 0) {
        int sl = ng_prof_slice_acquire();
        if (sl >= 0) {
            profBase = (uint32_t)(sl % NG_PROF_SLICES_PER_HEAP) * NG_PROF_MAX_ENTRIES;
            profHasSlice = (int)(sl + 1);
            self.profHeap = g_profHeaps[sl / NG_PROF_SLICES_PER_HEAP];
        } else atomic_fetch_add(&g_profNoSlice, 1);
    }
}
- (void)endActiveEncoders {
    if (self.pendingDC.count) ng_dc_flush(self);
    if (self.renderEnc) { [self.renderEnc endEncoding]; self.renderEnc = nil; }
    if (self.computeEnc) { [self.computeEnc endEncoding]; self.computeEnc = nil; }
    self.passOpen = NO; self.pass = nil;
}

@end
static void ng_icb_diag_dump(void) {
    uint64_t totalIcb = 0, totalUsed = 0, totalCache = 0, totalChunks = 0, totalCold = 0, cmds = 0;
    uint64_t bucketBytes[5] = {0}, bucketN[5] = {0};
    struct { uintptr_t key; uint64_t icb, used, cache, chunks; } top[5];
    memset(top, 0, sizeof top);
    pthread_mutex_lock(&g_heavyCmdLock);
    NSArray *all = g_cacheCmds ? [g_cacheCmds allObjects] : @[];
    for (NGCommand *c in all) {
        NSUInteger n = c.icbChunks.count;
        if (!n) continue;
        uint64_t icb = 0, cache = [c cachedChunkBytes], used = [c icbUsedBytes];
        for (NSUInteger i = 0; i < n; i++) {
            uint64_t asz = (uint64_t)[(id)c.icbChunks[i] allocatedSize];
            icb += asz;
            NSUInteger cap = i < c.icbCaps.count ? [c.icbCaps[i] unsignedIntegerValue] : 0;
            NSUInteger nxt = i < c.icbNexts.count ? [c.icbNexts[i] unsignedIntegerValue] : 0;
            if (nxt == 0) totalCold++;
            int bi = cap <= 1024 ? 0 : (cap <= 4096 ? 1 : (cap <= 16384 ? 2 : (cap <= 65536 ? 3 : 4)));
            bucketBytes[bi] += asz; bucketN[bi]++;
        }
        cmds++; totalIcb += icb; totalCache += cache; totalUsed += used; totalChunks += n;
        for (int t = 0; t < 5; t++) {
            if (icb > top[t].icb) {
                for (int s = 4; s > t; s--) top[s] = top[s - 1];
                top[t].key = (uintptr_t)(__bridge void *)c; top[t].icb = icb; top[t].used = used; top[t].cache = cache; top[t].chunks = n;
                break;
            }
        }
    }
    pthread_mutex_unlock(&g_heavyCmdLock);
    char topstr[512]; size_t tl = 0; topstr[0] = 0;
    for (int t = 0; t < 5 && top[t].key; t++) {
        int w = snprintf(topstr + tl, sizeof(topstr) - tl, "%s%p:icb%.1f/used%.1f/cache%.1fMB/%luch",
                         tl ? " " : "", (void *)top[t].key, (double)top[t].icb / 1e6, (double)top[t].used / 1e6,
                         (double)top[t].cache / 1e6, (unsigned long)top[t].chunks);
        if (w > 0) tl += (size_t)w;
        if (tl >= sizeof(topstr) - 1) break;
    }
    NG_LOG("ICBSTAT icb_alloc_mb=%.1f used_mb=%.1f retention_waste_mb=%.1f cache_alloc_mb=%.1f chunks=%llu cmds=%llu cold_chunks=%llu coldtrim_mb=%.1f coldtrim_events=%llu bucket_mb=[<=1k:%.1f <=4k:%.1f <=16k:%.1f <=64k:%.1f >64k:%.1f] bucket_n=[%llu,%llu,%llu,%llu,%llu] top=[%s]",
           (double)totalIcb / 1e6, (double)totalUsed / 1e6, (double)(totalIcb > totalUsed ? totalIcb - totalUsed : 0) / 1e6,
           (double)totalCache / 1e6, (unsigned long long)totalChunks, (unsigned long long)cmds, (unsigned long long)totalCold,
           (double)atomic_load(&g_icbColdTrimBytes) / 1e6, (unsigned long long)atomic_load(&g_icbColdTrimEvents),
           (double)bucketBytes[0] / 1e6, (double)bucketBytes[1] / 1e6, (double)bucketBytes[2] / 1e6, (double)bucketBytes[3] / 1e6, (double)bucketBytes[4] / 1e6,
           (unsigned long long)bucketN[0], (unsigned long long)bucketN[1], (unsigned long long)bucketN[2], (unsigned long long)bucketN[3], (unsigned long long)bucketN[4], topstr);
}
static void ng_prof_boundary(NGCommand *cmd, uint64_t nextTag) {
    if (!cmd || !g_gpu_prof || !cmd.profHeap || !cmd->profHasSlice) return;
    if (cmd.profN >= NG_PROF_MAX_ENTRIES) { atomic_fetch_add(&g_profOverflow, 1); return; }
    uint32_t i = cmd.profN;
    [cmd.cb writeTimestampIntoHeap:cmd.profHeap atIndex:(NSUInteger)(cmd->profBase + i)];
    cmd->profTags[i] = cmd.profCurTag;
    cmd.profN = i + 1;
    cmd.profCurTag = nextTag;
}
static void ng_prof_begin(NGCommand *cmd) {
    if (!cmd || !g_gpu_prof || !cmd.profHeap || !cmd->profHasSlice) return;
    [cmd.cb writeTimestampIntoHeap:cmd.profHeap atIndex:(NSUInteger)cmd->profBase];
    cmd->profTags[0] = 0; cmd.profN = 1; cmd.profCurTag = 0;
}
static void ng_prof_stamp_enc(NGCommand *cmd, uint64_t nextTag) {
    if (!cmd || !g_gpu_prof || !cmd.profHeap || !cmd->profHasSlice) return;
    if (cmd.profN >= NG_PROF_MAX_ENTRIES) { atomic_fetch_add(&g_profOverflow, 1); return; }
    uint32_t i = cmd.profN;
    id<MTL4CounterHeap> heap = cmd.profHeap;
    if (cmd.computeEnc) {
        [cmd.computeEnc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:heap atIndex:(NSUInteger)(cmd->profBase + i)];
    } else if (cmd.renderEnc) {
        [cmd.renderEnc writeTimestampWithGranularity:MTL4TimestampGranularityPrecise afterStage:(MTLRenderStages)MTLStageFragment intoHeap:heap atIndex:(NSUInteger)(cmd->profBase + i)];
    } else {
        [cmd.cb writeTimestampIntoHeap:heap atIndex:(NSUInteger)(cmd->profBase + i)];
    }
    cmd->profTags[i] = cmd.profCurTag;
    cmd.profN = i + 1;
    cmd.profCurTag = nextTag;
}
static NGDevice *ng_new_device(void) {
    ng_locks_init();
    { const char *v = getenv("MT8_MAX_INFLIGHT"); if (v && *v) g_maxInflight = atoi(v); if (g_maxInflight < 1) g_maxInflight = 1; if (g_maxInflight > 32) g_maxInflight = 32; }
    { const char *v = getenv("MT8_ADAPTIVE_INFLIGHT"); atomic_store(&g_adaptiveInflight, (v && *v && strcmp(v, "0")) ? 1 : 0); }
    { const char *v = getenv("MT8_DISPLAY_SYNC"); if (v && *v) g_displaySync = atoi(v) ? 1 : 0; }
    { const char *v = getenv("MT8_SWAP_IMAGES"); if (v && *v) g_swapImages = atoi(v); }
    { const char *v = getenv("MT8_GPU_SPLIT"); if (v && *v) g_gpu_split = 1; }
    { const char *v = getenv("MT8_GPU_INENC"); if (v && *v) g_gpu_inenc = 1; }
    { const char *v = getenv("MT8_HAZARD_UNTRACKED"); if (v && *v) g_hazard_untracked = atoi(v) ? 1 : 0; }
    { const char *a = getenv("MT8_PROFILE_OPS"), *b = getenv("MT8_DEBUG_TIMING"), *c = getenv("MT8_TRACE_HEAVY"); if ((a && *a) || (b && *b) || (c && *c)) g_op_timing = 1; }
    { const char *v = getenv("MT8_DEBUG_TIMING"); if (v && *v) g_dbg_timers = atoi(v) ? 1 : 0; }
    { const char *v = getenv("MT8_LOW_LATENCY"); if (!v || !*v) v = getenv("MT8_REFLEX");
      if (v && *v) { if (!strcmp(v, "2") || !strcmp(v, "boost")) g_lowLatency = 2; else if (strcmp(v, "0") && strcmp(v, "off") && strcmp(v, "false")) g_lowLatency = 1; } }
    { const char *v = getenv("MT8_LATENCY_STATS"); if (v && *v) g_latencyStats = (strcmp(v, "0") && strcmp(v, "off") && strcmp(v, "false")) ? 1 : 0; if (g_lowLatency) g_latencyStats = 1; }
    if (g_lowLatency) {
        /* Bound queued commit batches without blocking the CPU for GPU completion after every
         * commit: the old max_inflight=1 path waited synchronously after each of the 8-10
         * passes a frame, serializing CPU encoding and GPU execution and collapsing in-game
         * rendered throughput (17 fps rendered -> 35 fps displayed instead of nearly 2x).
         * Frame generation needs enough async batch depth to keep the GPU fed; non-FG keeps a
         * tighter queue plus two swapchain images, display sync and the 1 ms input pump. */
        int cap = ng_fg_enabled() ? 8 : 4;
        if (g_maxInflight > cap) g_maxInflight = cap;
        if (g_maxInflight < 2) g_maxInflight = 2;
        if (!ng_fg_enabled() && g_swapImages > 2) g_swapImages = 2;
        if (!getenv("MT8_DISPLAY_SYNC")) g_displaySync = 1;
    } else if (g_maxInflight < 2) {
        g_maxInflight = 2;
    }
    atomic_store(&g_maxInflightCur, g_maxInflight);
    NG_LOG("submit config max_inflight=%d adaptive_inflight=%d display_sync=%d swap_images=%d low_latency=%d latency_stats=%d fg=%d",
           g_maxInflight, atomic_load(&g_adaptiveInflight), g_displaySync, g_swapImages, g_lowLatency, g_latencyStats, ng_fg_enabled() ? 1 : 0);
    NGDevice *d = [NGDevice new];
    if (!g_ngAccelByToken) g_ngAccelByToken = [NSMutableDictionary new];
    if (!g_ngRtAuxRetire) g_ngRtAuxRetire = [NSMutableArray new];
    d.dev = MTLCreateSystemDefaultDevice();
    if (!d.dev || ![d.dev supportsFamily:MTLGPUFamilyMetal4]) { NG_LOG("FATAL Metal 4 device unavailable"); abort(); }
    g_mtl_device = d.dev;
    ng_load_manifest();
    if (g_gpu_prof && g_profHeapN == 0) {
        NSError *e = nil;
        for (int h = 0; h < NG_PROF_HEAPS; h++) {
            MTL4CounterHeapDescriptor *hd = [MTL4CounterHeapDescriptor new];
            hd.type = MTL4CounterHeapTypeTimestamp; hd.count = NG_PROF_SLICES_PER_HEAP * NG_PROF_MAX_ENTRIES;
            NSError *he = nil;
            g_profHeaps[h] = [d.dev newCounterHeapWithDescriptor:hd error:&he];
            if (!g_profHeaps[h]) { NG_LOG("GPUPROF heap[%d] failed err=%s", h, he ? he.localizedDescription.UTF8String : "nil"); break; }
            g_profHeapN = h + 1;
        }
        NG_LOG("GPUPROF heaps=%d slices=%d entries_per_slice=%d", g_profHeapN, g_profHeapN * NG_PROF_SLICES_PER_HEAP, NG_PROF_MAX_ENTRIES);
        ng_gp_reg_desc(0x1full, @"DRAWCOUNT_EXEC");
        ng_gp_reg_desc(0x11ull, @"ICB_ENCODE");
        ng_gp_reg_desc(0x20ull, @"TRACE_RAYS");
        ng_gp_reg_desc(0x21ull, @"AS_BUILD");
        ng_gp_reg_desc(0x23ull, @"COPY_BLIT");
        ng_gp_reg_desc(0x24ull, @"AS_COPY");
        ng_gp_reg_desc(0x22ull, @"TLAS_CONVERT");
        ng_gp_reg_desc(0x25ull, @"SCALER");
        ng_gp_reg_desc(0x2ull, @"MISC");
        ng_gp_reg_desc(0x0ull, @"GAP");
    }
    d.queue = [d.dev newMTL4CommandQueue];
    NSError *e = nil;
    MTLResidencySetDescriptor *rd = [MTLResidencySetDescriptor new];
    d.residency = [d.dev newResidencySetWithDescriptor:rd error:&e];
    if (!d.queue || !d.residency) { NG_LOG("FATAL queue/residency: %s", e.localizedDescription.UTF8String ?: "?"); abort(); }
    [d.queue addResidencySet:d.residency];
    [d.residency commit];
    d.idleEvent = [d.dev newSharedEvent];
    MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
    dd.depthCompareFunction = MTLCompareFunctionAlways; dd.depthWriteEnabled = NO;
    d.defaultDSS = [d.dev newDepthStencilStateWithDescriptor:dd];
    MTLTextureDescriptor *td = [MTLTextureDescriptor new]; (void)td;
    d.dummyMetaBuffer = [d.dev newBufferWithLength:65536 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    memset(d.dummyMetaBuffer.contents, 0, 65536);
    d.dummyMetaAddress = d.dummyMetaBuffer.gpuAddress;
    [d addResident:d.dummyMetaBuffer];
    d.rtLockTable = [d.dev newBufferWithLength:65536u * 4u options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    if (!d.rtLockTable) { NG_LOG("FATAL RT lock table allocation failed"); abort(); }
    memset(d.rtLockTable.contents, 0, 65536u * 4u);
    [d addResident:d.rtLockTable];
    d.rtCompiler = [d.dev newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&e];
    if (!d.rtCompiler) { NG_LOG("FATAL RT compiler: %s", e.localizedDescription.UTF8String ?: "?"); abort(); }
    MT8RTContextDesc rcd; memset(&rcd, 0, sizeof rcd);
    rcd.struct_size = sizeof rcd;
    rcd.flags = MT8_RT_CONTEXT_ATTACH_DEVICE | MT8_RT_CONTEXT_ATTACH_QUEUE | MT8_RT_CONTEXT_SHARED_RESIDENCY | MT8_RT_CONTEXT_DEFER_RESIDENCY_COMMITS;
    rcd.device = (__bridge void *)d.dev;
    rcd.queue = (__bridge void *)d.queue;
    rcd.residency_set = (__bridge void *)d.residency;
    rcd.label = "mt8-guest-rt";
    char rerr[512] = {0};
    MT8RTContext rtctx = NULL;
    int rrc = mt8_rt_context_create(&rtctx, &rcd, rerr, sizeof rerr);
    if (rrc != MT8_RT_OK) { NG_LOG("FATAL RT context create rc=%d: %s", rrc, rerr); abort(); }
    d.rtCtx = rtctx;
    d.rtCtxRaw = mt8_rt_context_raw(rtctx);
    ng_watchdog_start();
    return d;
}
static uint64_t g_next_serial = 0x1000;
#define NG_ACCEL_TOKEN_BASE 0x4d54384100010000ull
#define NG_RID_SNAP_SLOTS 8
static uint64_t g_ngNextAccelToken = NG_ACCEL_TOKEN_BASE;
static uint64_t *g_ridMaster = NULL; static uint32_t g_ridCap = 0, g_ridCount = 0;
static pthread_mutex_t g_ridLock = PTHREAD_MUTEX_INITIALIZER;
static id<MTLBuffer> g_ridBufs[NG_RID_SNAP_SLOTS]; static uint64_t g_ridGpuAddrs[NG_RID_SNAP_SLOTS]; static NSUInteger g_ridBufCaps[NG_RID_SNAP_SLOTS];
static NSMutableArray *g_ridRetiredBufs = nil; static _Atomic uint32_t g_ridSnapCursor = 0;
@interface NGRangeObj : NSObject
@property (nonatomic) uint64_t gpu, size;
@property (nonatomic) uintptr_t cpu;
@property (nonatomic, strong) id<MTLBuffer> mtl;
@property (nonatomic, strong) NGBuffer *sparseBuf;
@end
@implementation NGRangeObj
@end
typedef struct NGRangeC { uint64_t gpu, size; uintptr_t cpu; void *obj; } NGRangeC;
static NSMutableArray<NGRangeObj *> *g_ngMemRanges;
static NGRangeC *g_ngRangesC;
static uint32_t g_ngRangesCN;
static BOOL g_ngMemRangesDirty = YES;
static _Atomic uint64_t g_gpuAddrLo = ~0ull, g_gpuAddrHi = 0ull;
static int ng_range_cmp(const void *a, const void *b) {
    const NGRangeC *ra = (const NGRangeC *)a, *rb = (const NGRangeC *)b;
    return ra->gpu < rb->gpu ? -1 : (ra->gpu > rb->gpu ? 1 : 0);
}
static void ng_register_range_ex(uint64_t gpu, uint64_t size, const void *cpu, id<MTLBuffer> mtl, NGBuffer *sparseBuf) {
    if (!gpu || !size) return;
    ng_locks_init();
    [g_ngRangeLock lock];
    if (!g_ngMemRanges) g_ngMemRanges = [NSMutableArray new];
    NGRangeObj *r = [NGRangeObj new];
    r.gpu = gpu; r.size = size; r.cpu = (uintptr_t)cpu; r.mtl = mtl; r.sparseBuf = sparseBuf;
    [g_ngMemRanges addObject:r];
    g_ngMemRangesDirty = YES;
    [g_ngRangeLock unlock];
    uint64_t end = gpu + size;
    uint64_t old = atomic_load_explicit(&g_gpuAddrLo, memory_order_relaxed);
    while (gpu < old && !atomic_compare_exchange_weak_explicit(&g_gpuAddrLo, &old, gpu, memory_order_relaxed, memory_order_relaxed)) {}
    old = atomic_load_explicit(&g_gpuAddrHi, memory_order_relaxed);
    while (end > old && !atomic_compare_exchange_weak_explicit(&g_gpuAddrHi, &old, end, memory_order_relaxed, memory_order_relaxed)) {}
    static _Atomic int rrlog;
    if (atomic_fetch_add(&rrlog, 1) < 2) NG_LOG("range gpu=0x%llx size=%llu", (unsigned long long)gpu, (unsigned long long)size);
}
static void ng_register_range(uint64_t gpu, uint64_t size, const void *cpu, id<MTLBuffer> mtl) {
    ng_register_range_ex(gpu, size, cpu, mtl, nil);
}
static void ng_unregister_range(uint64_t gpu, uint64_t size) {
    if (!gpu || !size) return;
    ng_locks_init();
    [g_ngRangeLock lock];
    if (g_ngMemRanges) {
        for (NSInteger i = (NSInteger)g_ngMemRanges.count - 1; i >= 0; i--) {
            NGRangeObj *r = g_ngMemRanges[i];
            if (r.gpu == gpu && r.size == size) { [g_ngMemRanges removeObjectAtIndex:(NSUInteger)i]; g_ngMemRangesDirty = YES; break; }
        }
    }
    [g_ngRangeLock unlock];
}
static void ng_ranges_rebuild_locked(void) {
    NSUInteger n = g_ngMemRanges.count;
    if (n > g_ngRangesCN || !g_ngRangesC) {
        free(g_ngRangesC);
        g_ngRangesC = (NGRangeC *)malloc(MAX(n, (NSUInteger)16) * sizeof(NGRangeC));
        if (!g_ngRangesC) abort();
    }
    g_ngRangesCN = (uint32_t)n;
    for (NSUInteger i = 0; i < n; i++) {
        NGRangeObj *r = g_ngMemRanges[i];
        g_ngRangesC[i].gpu = r.gpu; g_ngRangesC[i].size = r.size; g_ngRangesC[i].cpu = r.cpu;
        g_ngRangesC[i].obj = (__bridge void *)r;
    }
    qsort(g_ngRangesC, n, sizeof(NGRangeC), ng_range_cmp);
    g_ngMemRangesDirty = NO;
}
static inline int ng_range_find_idx_locked(uint64_t addr) {
    if (!g_ngRangesCN) return -1;
    int lo = 0, hi = (int)g_ngRangesCN - 1, idx = -1;
    while (lo <= hi) { int mid = (lo + hi) >> 1; if (g_ngRangesC[mid].gpu <= addr) { idx = mid; lo = mid + 1; } else hi = mid - 1; }
    for (int i = idx; i >= 0 && i >= idx - 32; i--) {
        const NGRangeC *r = &g_ngRangesC[i];
        if (addr >= r->gpu && addr - r->gpu < r->size) return i;
        if (idx >= 0 && r->gpu + r->size <= addr && i < idx) break;
    }
    return -1;
}
static id<MTLBuffer> ng_range_mtl_for_addr(uint64_t addr) {
    if (!addr) return nil;
    ng_locks_init();
    [g_ngRangeLock lock];
    if (!g_ngMemRanges.count) { [g_ngRangeLock unlock]; return nil; }
    if (g_ngMemRangesDirty) ng_ranges_rebuild_locked();
    int idx = ng_range_find_idx_locked(addr);
    id<MTLBuffer> res = nil;
    if (idx >= 0) { NGRangeObj *r = (__bridge NGRangeObj *)g_ngRangesC[idx].obj; res = r.mtl; }
    [g_ngRangeLock unlock];
    return res;
}
static const void *ng_lookup_gpu_range(uint64_t addr, uint64_t *avail) {
    if (!addr) return NULL;
    ng_locks_init();
    [g_ngRangeLock lock];
    if (!g_ngMemRanges.count) { [g_ngRangeLock unlock]; return NULL; }
    if (g_ngMemRangesDirty) ng_ranges_rebuild_locked();
    int idx = ng_range_find_idx_locked(addr);
    const void *res = NULL;
    if (idx >= 0) {
        const NGRangeC *r = &g_ngRangesC[idx];
        NGRangeObj *ro = (__bridge NGRangeObj *)r->obj;
        if (r->cpu || !ro.sparseBuf) {
            if (avail) *avail = r->size - (addr - r->gpu);
            res = (const void *)(r->cpu + (uintptr_t)(addr - r->gpu));
        } else {
            uint64_t sav = 0;
            res = ng_sparse_lookup(ro.sparseBuf, addr, &sav);
            if (avail) *avail = sav;
        }
    }
    [g_ngRangeLock unlock];
    return res;
}

@interface NGCommandPool : NSObject
@property (nonatomic, strong) NSMutableArray *commands;
@end
@implementation NGCommandPool
@end
static NGCommand *ng_new_command(NGDevice *dev) {
    NGCommand *c = [NGCommand new];
    atomic_fetch_add(&g_dbg_cmd_created, 1);
    atomic_fetch_add(&g_dbg_cmd_live, 1);
    c.device = dev;
    /* Every command generation that can own cached chunks is tracked weakly, even after
     * releaseMetalObjects removes it from the active heavy/Metal registry. */
    pthread_mutex_lock(&g_heavyCmdLock);
    if (!g_cacheCmds) g_cacheCmds = [NSHashTable weakObjectsHashTable];
    [g_cacheCmds addObject:c];
    pthread_mutex_unlock(&g_heavyCmdLock);
    /* Metal 4 allocator/command-buffer/argument tables are created lazily on first
     * vkBeginCommandBuffer and trimmed by an LRU cache once batches complete. */
    return c;
}
static uint64_t ng_command_cache_budget_bytes(void) {
    static _Atomic uint64_t cached = 0;
    uint64_t v = atomic_load(&cached);
    if (!v) {
        const char *e = getenv("MT8_CACHE_BUDGET_MB");
        int mb = (e && *e) ? atoi(e) : 800;
        if (mb < 64) mb = 64;
        if (mb > 4096) mb = 4096;
        v = (uint64_t)mb << 20;
        atomic_store(&cached, v);
    }
    return v;
}
static void ng_command_cache_trim(NSUInteger keepLimit, BOOL purgeIdleChunks) {
    uint32_t epoch = atomic_load_explicit(&g_icbPurgeEpoch, memory_order_relaxed);
    uint64_t mtlBefore = g_mtl_device ? g_mtl_device.currentAllocatedSize : 0;
    uint64_t budget = ng_command_cache_budget_bytes();
    pthread_mutex_lock(&g_heavyCmdLock);
    if (!g_heavyCmds && !g_cacheCmds) { pthread_mutex_unlock(&g_heavyCmdLock); return; }
    /* P3: all live command generations that can own cached chunks, not only commands
     * currently registered as heavy/Metal-active. */
    NSArray<NGCommand *> *cacheAll = g_cacheCmds ? [g_cacheCmds allObjects] : @[];
    NSMutableArray<NGCommand *> *idleCache = [NSMutableArray arrayWithCapacity:cacheAll.count];
    uint64_t cacheBefore = 0, attachedBefore = 0, detachedBefore = 0;
    NSUInteger cmdBefore = 0, attachedCmds = 0, detachedCmds = 0;
    for (NGCommand *c in cacheAll) {
        uint64_t cb = [c cachedChunkBytes];
        if (!cb) continue;
        cmdBefore++;
        cacheBefore += cb;
        if (c->heavyRegistered) { attachedBefore += cb; attachedCmds++; }
        else { detachedBefore += cb; detachedCmds++; }
        if (c->lockedBusy || c.recording || c->inFlight > 0) continue;
        if (c->lastDoneSerial == 0 || c->lastBegunSerial > c->lastDoneSerial) continue;
        [idleCache addObject:c];
    }
    [idleCache sortUsingComparator:^NSComparisonResult(NGCommand *a, NGCommand *b) {
        if (a->lastDoneSerial < b->lastDoneSerial) return NSOrderedAscending;
        if (a->lastDoneSerial > b->lastDoneSerial) return NSOrderedDescending;
        return NSOrderedSame;
    }];
    NSMutableArray *cand = [NSMutableArray arrayWithCapacity:g_heavyCmds.count];
    if (g_heavyCmds) for (NSValue *v in g_heavyCmds) {
        NGCommand *c = (__bridge NGCommand *)[v pointerValue];
        if (!c) continue;
        if (c->lockedBusy || c.recording || c->inFlight > 0) continue;
        if (c->lastDoneSerial == 0 || c->lastBegunSerial > c->lastDoneSerial) continue;
        [cand addObject:v];
    }
    [cand sortUsingComparator:^NSComparisonResult(NSValue *va, NSValue *vb) {
        NGCommand *a = (__bridge NGCommand *)[va pointerValue];
        NGCommand *b = (__bridge NGCommand *)[vb pointerValue];
        if (a->lastDoneSerial < b->lastDoneSerial) return NSOrderedAscending;
        if (a->lastDoneSerial > b->lastDoneSerial) return NSOrderedDescending;
        return NSOrderedSame;
    }];
    uint64_t freedTotal = 0; NSUInteger purged = 0, released = 0;
    if (purgeIdleChunks) {
        /* Emergency/pressure epoch: purge idle cached chunks from every command generation,
         * including detached commands that released their Metal objects. */
        for (NGCommand *c in idleCache) {
            if (c->icbPurgeEpoch == epoch) continue;
            if ([c cachedChunkBytes] == 0) { c->icbPurgeEpoch = epoch; continue; }
            freedTotal += [c purgeCachedChunks];
            c->icbPurgeEpoch = epoch;
            purged++;
        }
    } else if (cacheBefore > budget) {
        /* Normal LRU byte budget with 25% hysteresis: purge the oldest idle cached chunks
         * until total drops to the low-water mark, avoiding allocate/purge thrash every
         * batch. Active/recording/in-flight chunks are never touched. */
        uint64_t remaining = cacheBefore;
        uint64_t lowWater = budget - (budget >> 2);
        for (NGCommand *c in idleCache) {
            if (remaining <= lowWater) break;
            uint64_t cb = [c cachedChunkBytes];
            if (!cb) continue;
            freedTotal += [c purgeCachedChunks];
            remaining = remaining > cb ? remaining - cb : 0;
            c->icbPurgeEpoch = epoch;
            purged++;
        }
    }
    NSUInteger heavy = (NSUInteger)atomic_load(&g_heavyCmdCount);
    if (heavy > keepLimit) {
        NSUInteger over = heavy - keepLimit;
        NSUInteger nn = MIN(over, cand.count);
        for (NSUInteger i = 0; i < nn; i++) {
            NGCommand *c = (__bridge NGCommand *)[cand[i] pointerValue];
            if (purgeIdleChunks && c->icbPurgeEpoch != epoch) {
                freedTotal += [c purgeCachedChunks];
                c->icbPurgeEpoch = epoch;
                purged++;
            }
            [c releaseMetalObjects];
            released++;
        }
    }
    /* Recompute post-trim totals from the actual attached arrays/counters. */
    uint64_t cacheAfter = 0, attachedAfter = 0, detachedAfter = 0;
    NSUInteger cmdAfter = 0;
    for (NGCommand *c in cacheAll) {
        uint64_t cb = [c cachedChunkBytes];
        if (!cb) continue;
        cmdAfter++;
        cacheAfter += cb;
        if (c->heavyRegistered) attachedAfter += cb; else detachedAfter += cb;
    }
    /* P11 cold-tail trim attempt was reverted: under the heavier first gameplay frames
     * it perturbed the active ICB working set and coincided with budget-trim thrash and
     * a wedged GPU queue. Kept diagnostics only; see archive patch uncommitted_p11.patch. */
    pthread_mutex_unlock(&g_heavyCmdLock);
    uint64_t mtlAfter = g_mtl_device ? g_mtl_device.currentAllocatedSize : 0;
    BOOL pressureTrim = keepLimit < ng_heavy_cmd_limit();
    if (freedTotal > (8ull << 20) || (released > 0 && pressureTrim) || (purgeIdleChunks && (purged > 0 || released > 0)))
        NG_LOG("MEMGOV command caches released=%lu purged=%lu freed_mb=%.1f mtl_before_mb=%.0f mtl_after_mb=%.0f heavy=%d keep=%lu icb_live_mb=%.1f cache_budget_mb=%.0f cache_before_mb=%.1f cache_after_mb=%.1f cache_cmds_before=%lu cache_cmds_after=%lu attached_cmds=%lu detached_cmds=%lu attached_before_mb=%.1f detached_before_mb=%.1f attached_after_mb=%.1f detached_after_mb=%.1f idle_cache=%lu",
               (unsigned long)released, (unsigned long)purged, (double)freedTotal / 1e6,
               (double)mtlBefore / 1e6, (double)mtlAfter / 1e6,
               (int)atomic_load(&g_heavyCmdCount), (unsigned long)keepLimit,
               (double)atomic_load(&g_dbg_live_icb_bytes) / 1e6,
               (double)budget / 1e6, (double)cacheBefore / 1e6, (double)cacheAfter / 1e6,
               (unsigned long)cmdBefore, (unsigned long)cmdAfter, (unsigned long)attachedCmds, (unsigned long)detachedCmds,
               (double)attachedBefore / 1e6, (double)detachedBefore / 1e6,
               (double)attachedAfter / 1e6, (double)detachedAfter / 1e6, (unsigned long)idleCache.count);
}
static void ng_trim_command_metal_cache(void) {
    /* Completion-path trim stays on the normal cache limit; throttle to 10 Hz so
     * feedback handlers do not scan hundreds of commands or churn allocators on every
     * batch, while the pressure governor still trims on its own 500 ms cadence. */
    static _Atomic uint64_t lastMs;
    uint64_t now = ng_now_ns() / 1000000ull;
    uint64_t prev = atomic_load(&lastMs);
    if (prev && now - prev < 100ull) return;
    if (!atomic_compare_exchange_strong(&lastMs, &prev, now)) return;
    ng_command_cache_trim(ng_heavy_cmd_limit(), NO);
}

// ---------------------------------------------------------------------------
// Helpers: formats, handles, resources
// ---------------------------------------------------------------------------
static id ng_id(uint64_t h) { return h ? (__bridge id)(void *)(uintptr_t)h : nil; }
#define NG_OBJ(t, h) ((__bridge t *)(void *)(uintptr_t)(h))
#define NG_TAKE(t, h) ((__bridge_transfer t *)(void *)(uintptr_t)(h))
static uint64_t ng_tok(id obj) { return obj ? (uint64_t)(uintptr_t)(__bridge_retained void *)obj : 0; }
static uint64_t ng_tok_unretained(id obj) { return obj ? (uint64_t)(uintptr_t)(__bridge void *)obj : 0; }

static MTLPixelFormat ng_pf(VkFormat f) {
    switch (f) {
    case VK_FORMAT_R8_UNORM: return MTLPixelFormatR8Unorm;
    case VK_FORMAT_R8_SNORM: return MTLPixelFormatR8Snorm;
    case VK_FORMAT_R8_UINT: return MTLPixelFormatR8Uint;
    case VK_FORMAT_R8_SINT: return MTLPixelFormatR8Sint;
    case VK_FORMAT_R8G8_UNORM: return MTLPixelFormatRG8Unorm;
    case VK_FORMAT_R8G8_SNORM: return MTLPixelFormatRG8Snorm;
    case VK_FORMAT_R8G8_UINT: return MTLPixelFormatRG8Uint;
    case VK_FORMAT_R8G8_SINT: return MTLPixelFormatRG8Sint;
    case VK_FORMAT_R8G8B8A8_UNORM: return MTLPixelFormatRGBA8Unorm;
    case VK_FORMAT_R8G8B8A8_SNORM: return MTLPixelFormatRGBA8Snorm;
    case VK_FORMAT_R8G8B8A8_UINT: return MTLPixelFormatRGBA8Uint;
    case VK_FORMAT_R8G8B8A8_SINT: return MTLPixelFormatRGBA8Sint;
    case VK_FORMAT_R8G8B8A8_SRGB: return MTLPixelFormatRGBA8Unorm_sRGB;
    case VK_FORMAT_B8G8R8A8_UNORM: return MTLPixelFormatBGRA8Unorm;
    case VK_FORMAT_B8G8R8A8_SRGB: return MTLPixelFormatBGRA8Unorm_sRGB;
    case VK_FORMAT_R16_UNORM: return MTLPixelFormatR16Unorm;
    case VK_FORMAT_R16_SNORM: return MTLPixelFormatR16Snorm;
    case VK_FORMAT_R16_UINT: return MTLPixelFormatR16Uint;
    case VK_FORMAT_R16_SINT: return MTLPixelFormatR16Sint;
    case VK_FORMAT_R16_SFLOAT: return MTLPixelFormatR16Float;
    case VK_FORMAT_R16G16_UNORM: return MTLPixelFormatRG16Unorm;
    case VK_FORMAT_R16G16_SNORM: return MTLPixelFormatRG16Snorm;
    case VK_FORMAT_R16G16_UINT: return MTLPixelFormatRG16Uint;
    case VK_FORMAT_R16G16_SINT: return MTLPixelFormatRG16Sint;
    case VK_FORMAT_R16G16_SFLOAT: return MTLPixelFormatRG16Float;
    case VK_FORMAT_R16G16B16A16_UNORM: return MTLPixelFormatRGBA16Unorm;
    case VK_FORMAT_R16G16B16A16_SNORM: return MTLPixelFormatRGBA16Snorm;
    case VK_FORMAT_R16G16B16A16_UINT: return MTLPixelFormatRGBA16Uint;
    case VK_FORMAT_R16G16B16A16_SINT: return MTLPixelFormatRGBA16Sint;
    case VK_FORMAT_R16G16B16A16_SFLOAT: return MTLPixelFormatRGBA16Float;
    case VK_FORMAT_R32_UINT: return MTLPixelFormatR32Uint;
    case VK_FORMAT_R32_SINT: return MTLPixelFormatR32Sint;
    case VK_FORMAT_R32_SFLOAT: return MTLPixelFormatR32Float;
    case VK_FORMAT_R32G32_UINT: return MTLPixelFormatRG32Uint;
    case VK_FORMAT_R32G32_SINT: return MTLPixelFormatRG32Sint;
    case VK_FORMAT_R32G32_SFLOAT: return MTLPixelFormatRG32Float;
    case VK_FORMAT_R32G32B32A32_UINT: return MTLPixelFormatRGBA32Uint;
    case VK_FORMAT_R32G32B32A32_SINT: return MTLPixelFormatRGBA32Sint;
    case VK_FORMAT_R32G32B32A32_SFLOAT: return MTLPixelFormatRGBA32Float;
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32: return MTLPixelFormatRGB10A2Unorm;
    case VK_FORMAT_A2R10G10B10_UNORM_PACK32: return MTLPixelFormatBGR10A2Unorm;
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32: return MTLPixelFormatRG11B10Float;
    case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32: return MTLPixelFormatRGB9E5Float;
    case VK_FORMAT_BC1_RGB_UNORM_BLOCK: case VK_FORMAT_BC1_RGBA_UNORM_BLOCK: return MTLPixelFormatBC1_RGBA;
    case VK_FORMAT_BC1_RGB_SRGB_BLOCK: case VK_FORMAT_BC1_RGBA_SRGB_BLOCK: return MTLPixelFormatBC1_RGBA_sRGB;
    case VK_FORMAT_BC2_UNORM_BLOCK: return MTLPixelFormatBC2_RGBA;
    case VK_FORMAT_BC2_SRGB_BLOCK: return MTLPixelFormatBC2_RGBA_sRGB;
    case VK_FORMAT_BC3_UNORM_BLOCK: return MTLPixelFormatBC3_RGBA;
    case VK_FORMAT_BC3_SRGB_BLOCK: return MTLPixelFormatBC3_RGBA_sRGB;
    case VK_FORMAT_BC4_UNORM_BLOCK: return MTLPixelFormatBC4_RUnorm;
    case VK_FORMAT_BC4_SNORM_BLOCK: return MTLPixelFormatBC4_RSnorm;
    case VK_FORMAT_BC5_UNORM_BLOCK: return MTLPixelFormatBC5_RGUnorm;
    case VK_FORMAT_BC5_SNORM_BLOCK: return MTLPixelFormatBC5_RGSnorm;
    case VK_FORMAT_BC6H_UFLOAT_BLOCK: return MTLPixelFormatBC6H_RGBUfloat;
    case VK_FORMAT_BC6H_SFLOAT_BLOCK: return MTLPixelFormatBC6H_RGBFloat;
    case VK_FORMAT_BC7_UNORM_BLOCK: return MTLPixelFormatBC7_RGBAUnorm;
    case VK_FORMAT_BC7_SRGB_BLOCK: return MTLPixelFormatBC7_RGBAUnorm_sRGB;
    case VK_FORMAT_D16_UNORM: return MTLPixelFormatDepth16Unorm;
    case VK_FORMAT_X8_D24_UNORM_PACK32: return MTLPixelFormatDepth32Float;
    case VK_FORMAT_D24_UNORM_S8_UINT: return MTLPixelFormatDepth32Float_Stencil8;
    case VK_FORMAT_D32_SFLOAT: return MTLPixelFormatDepth32Float;
    case VK_FORMAT_D32_SFLOAT_S8_UINT: return MTLPixelFormatDepth32Float_Stencil8;
    case VK_FORMAT_S8_UINT: return MTLPixelFormatStencil8;
    case VK_FORMAT_A2B10G10R10_UINT_PACK32: return MTLPixelFormatRGB10A2Uint;
    case VK_FORMAT_UNDEFINED: return MTLPixelFormatInvalid;
    default: return MTLPixelFormatInvalid;
    }
}
static MTLVertexFormat ng_vf(VkFormat f) {
    switch (f) {
    case VK_FORMAT_R32_SFLOAT: return MTLVertexFormatFloat;
    case VK_FORMAT_R32G32_SFLOAT: return MTLVertexFormatFloat2;
    case VK_FORMAT_R32G32B32_SFLOAT: return MTLVertexFormatFloat3;
    case VK_FORMAT_R32G32B32A32_SFLOAT: return MTLVertexFormatFloat4;
    case VK_FORMAT_R32_UINT: return MTLVertexFormatUInt;
    case VK_FORMAT_R32G32_UINT: return MTLVertexFormatUInt2;
    case VK_FORMAT_R32G32B32_UINT: return MTLVertexFormatUInt3;
    case VK_FORMAT_R32G32B32A32_UINT: return MTLVertexFormatUInt4;
    case VK_FORMAT_R32_SINT: return MTLVertexFormatInt;
    case VK_FORMAT_R16G16_SFLOAT: return MTLVertexFormatHalf2;
    case VK_FORMAT_R16G16B16A16_SFLOAT: return MTLVertexFormatHalf4;
    case VK_FORMAT_R16G16_UNORM: return MTLVertexFormatUShort2Normalized;
    case VK_FORMAT_R16G16_SNORM: return MTLVertexFormatShort2Normalized;
    case VK_FORMAT_R16G16B16A16_UNORM: return MTLVertexFormatUShort4Normalized;
    case VK_FORMAT_R16G16B16A16_SNORM: return MTLVertexFormatShort4Normalized;
    case VK_FORMAT_R16G16_UINT: return MTLVertexFormatUShort2;
    case VK_FORMAT_R16G16B16A16_UINT: return MTLVertexFormatUShort4;
    case VK_FORMAT_R16G16_SINT: return MTLVertexFormatShort2;
    case VK_FORMAT_R16G16B16A16_SINT: return MTLVertexFormatShort4;
    case VK_FORMAT_R8G8B8A8_UNORM: return MTLVertexFormatUChar4Normalized;
    case VK_FORMAT_R8G8B8A8_SNORM: return MTLVertexFormatChar4Normalized;
    case VK_FORMAT_R8G8B8A8_UINT: return MTLVertexFormatUChar4;
    case VK_FORMAT_R8G8B8A8_SINT: return MTLVertexFormatChar4;
    case VK_FORMAT_B8G8R8A8_UNORM: return MTLVertexFormatUChar4Normalized_BGRA;
    case VK_FORMAT_R8G8_UNORM: return MTLVertexFormatUChar2Normalized;
    case VK_FORMAT_R8G8_UINT: return MTLVertexFormatUChar2;
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32: return MTLVertexFormatUInt1010102Normalized;
    case VK_FORMAT_A2R10G10B10_UNORM_PACK32: return MTLVertexFormatInt1010102Normalized;
    default: return MTLVertexFormatInvalid;
    }
}
static MTLBlendFactor ng_bf(VkBlendFactor f) {
    static const MTLBlendFactor t[] = {MTLBlendFactorZero, MTLBlendFactorOne, MTLBlendFactorSourceColor,
        MTLBlendFactorOneMinusSourceColor, MTLBlendFactorDestinationColor, MTLBlendFactorOneMinusDestinationColor,
        MTLBlendFactorSourceAlpha, MTLBlendFactorOneMinusSourceAlpha, MTLBlendFactorDestinationAlpha,
        MTLBlendFactorOneMinusDestinationAlpha, MTLBlendFactorBlendColor, MTLBlendFactorOneMinusBlendColor,
        MTLBlendFactorBlendAlpha, MTLBlendFactorOneMinusBlendAlpha, MTLBlendFactorSourceAlphaSaturated,
        MTLBlendFactorSource1Color, MTLBlendFactorOneMinusSource1Color, MTLBlendFactorSource1Alpha,
        MTLBlendFactorOneMinusSource1Alpha};
    return (unsigned)f < sizeof t / sizeof *t ? t[f] : MTLBlendFactorOne;
}
static MTLBlendOperation ng_bo(VkBlendOp o) {
    static const MTLBlendOperation t[] = {MTLBlendOperationAdd, MTLBlendOperationSubtract, MTLBlendOperationReverseSubtract,
        MTLBlendOperationMin, MTLBlendOperationMax};
    return (unsigned)o < 5 ? t[o] : MTLBlendOperationAdd;
}
static MTLCompareFunction ng_cmp(VkCompareOp o) {
    static const MTLCompareFunction t[] = {MTLCompareFunctionNever, MTLCompareFunctionLess, MTLCompareFunctionEqual,
        MTLCompareFunctionLessEqual, MTLCompareFunctionGreater, MTLCompareFunctionNotEqual,
        MTLCompareFunctionGreaterEqual, MTLCompareFunctionAlways};
    return (unsigned)o < 8 ? t[o] : MTLCompareFunctionAlways;
}
static MTLStencilOperation ng_sop(VkStencilOp o) {
    static const MTLStencilOperation t[] = {MTLStencilOperationKeep, MTLStencilOperationZero, MTLStencilOperationReplace,
        MTLStencilOperationIncrementClamp, MTLStencilOperationDecrementClamp, MTLStencilOperationInvert,
        MTLStencilOperationIncrementWrap, MTLStencilOperationDecrementWrap};
    return (unsigned)o < 8 ? t[o] : MTLStencilOperationKeep;
}
static uint32_t ng_format_bpp(VkFormat f) {
    switch (f) {
    case VK_FORMAT_R8_UNORM: case VK_FORMAT_R8_SNORM: case VK_FORMAT_R8_UINT: case VK_FORMAT_R8_SINT: case VK_FORMAT_S8_UINT: return 1;
    case VK_FORMAT_R16_UNORM: case VK_FORMAT_R16_SNORM: case VK_FORMAT_R16_UINT: case VK_FORMAT_R16_SINT: case VK_FORMAT_R16_SFLOAT:
    case VK_FORMAT_R8G8_UNORM: case VK_FORMAT_R8G8_SNORM: case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8_SINT: case VK_FORMAT_R16G16_UNORM: case VK_FORMAT_R16G16_SNORM: case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R16G16_SINT: case VK_FORMAT_R16G16_SFLOAT: return 2;
    case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_R8G8B8A8_SNORM: case VK_FORMAT_R8G8B8A8_UINT: case VK_FORMAT_R8G8B8A8_SINT:
    case VK_FORMAT_R8G8B8A8_SRGB: case VK_FORMAT_B8G8R8A8_UNORM: case VK_FORMAT_B8G8R8A8_SRGB:
    case VK_FORMAT_R16G16B16A16_UNORM: case VK_FORMAT_R16G16B16A16_SNORM: case VK_FORMAT_R16G16B16A16_UINT: case VK_FORMAT_R16G16B16A16_SINT: case VK_FORMAT_R16G16B16A16_SFLOAT:
    case VK_FORMAT_R32_UINT: case VK_FORMAT_R32_SINT: case VK_FORMAT_R32_SFLOAT: case VK_FORMAT_R32G32_UINT: case VK_FORMAT_R32G32_SINT: case VK_FORMAT_R32G32_SFLOAT:
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32: case VK_FORMAT_A2R10G10B10_UNORM_PACK32: case VK_FORMAT_B10G11R11_UFLOAT_PACK32: case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
    case VK_FORMAT_R32G32B32A32_UINT: case VK_FORMAT_R32G32B32A32_SINT: case VK_FORMAT_R32G32B32A32_SFLOAT: return (f == VK_FORMAT_R32G32B32A32_UINT || f == VK_FORMAT_R32G32B32A32_SINT || f == VK_FORMAT_R32G32B32A32_SFLOAT) ? 16 : 4;
    case VK_FORMAT_D16_UNORM: return 2;
    case VK_FORMAT_D32_SFLOAT: case VK_FORMAT_D32_SFLOAT_S8_UINT: return 4;
    default: return 4;
    }
}
static BOOL ng_is_bc(VkFormat f) { return f >= VK_FORMAT_BC1_RGB_UNORM_BLOCK && f <= VK_FORMAT_BC7_SRGB_BLOCK; }
static BOOL ng_is_depth_fmt(VkFormat f) { return f == VK_FORMAT_D16_UNORM || f == VK_FORMAT_X8_D24_UNORM_PACK32 || f == VK_FORMAT_D24_UNORM_S8_UINT || f == VK_FORMAT_D32_SFLOAT || f == VK_FORMAT_D32_SFLOAT_S8_UINT || f == VK_FORMAT_S8_UINT; }
static BOOL ng_has_stencil_fmt(VkFormat f) { return f == VK_FORMAT_D24_UNORM_S8_UINT || f == VK_FORMAT_D32_SFLOAT_S8_UINT || f == VK_FORMAT_S8_UINT; }

static MTLTextureDescriptor *ng_texture_desc(const VkImageCreateInfo *ci) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor new];
    if (ci->imageType == VK_IMAGE_TYPE_3D) d.textureType = MTLTextureType3D;
    else if (ci->arrayLayers > 1) d.textureType = MTLTextureType2DArray;
    else if (ci->imageType == VK_IMAGE_TYPE_1D) d.textureType = MTLTextureType1D;
    else d.textureType = MTLTextureType2D;
    d.pixelFormat = ng_pf(ci->format);
    d.width = ci->extent.width ? ci->extent.width : 1;
    d.height = ci->extent.height ? ci->extent.height : 1;
    d.depth = ci->extent.depth ? ci->extent.depth : 1;
    d.mipmapLevelCount = ci->mipLevels ? ci->mipLevels : 1;
    d.arrayLength = ci->arrayLayers ? ci->arrayLayers : 1;
    d.sampleCount = ci->samples ? (NSUInteger)ci->samples : 1;
    d.storageMode = MTLStorageModePrivate;
    if (g_hazard_untracked) d.hazardTrackingMode = (MTLHazardTrackingMode)MTLResourceHazardTrackingModeUntracked;
    MTLTextureUsage u = MTLTextureUsagePixelFormatView;
    if (ci->usage & VK_IMAGE_USAGE_SAMPLED_BIT) u |= MTLTextureUsageShaderRead;
    if (ci->usage & VK_IMAGE_USAGE_STORAGE_BIT) u |= MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    if (ci->usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT)) u |= MTLTextureUsageRenderTarget;
    if (!ng_is_bc(ci->format)) u |= MTLTextureUsageRenderTarget; // native clear paths use render passes
    if (ng_is_depth_fmt(ci->format)) u |= MTLTextureUsageShaderRead;
    if (u == MTLTextureUsagePixelFormatView) u |= MTLTextureUsageShaderRead;
    d.usage = u;
    if (ci->flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) d.usage |= MTLTextureUsagePixelFormatView;
    return d;
}

@interface NGAccel : NSObject
@property (nonatomic, strong) NGDevice *device;
@property (nonatomic, strong) id<MTLAccelerationStructure> mtl;
@property (nonatomic, strong) id<MTLBuffer> meta;
@property (nonatomic, strong) NSMutableArray *aux;
@property (nonatomic, strong) NSMutableArray *tlasAuxSlots;
@property (nonatomic) uint32_t tlasSlotNext;
@property (nonatomic) uint64_t rid, size, nativeSize, token;
@property (nonatomic) BOOL reusedNative;
@property (nonatomic) BOOL rawNative;
@property (nonatomic) void *native;
@property (nonatomic) VkAccelerationStructureTypeKHR type;
@property (nonatomic) BOOL built;
@property (nonatomic) uint64_t blasDiagKey;
@property (nonatomic) uint64_t blasDiagContent;
@property (nonatomic) uint64_t blasDiagLastP;
@property (nonatomic) BOOL blasDiagValid;
@property (nonatomic) uint64_t blasCacheKey, blasCacheH1, blasCacheH2;
@property (nonatomic) BOOL blasCacheValid;
@property (nonatomic) uint64_t buildSeq, lastBuildFrame, compactRetryFrame, compactPendingSeq;
@property (nonatomic) BOOL compactPending, compactDisabled, compactCompleted;
/* P0 ASLEDGER provenance: 0=unbuilt/empty, 1=build, 2=clone, 3=compact */
@property (nonatomic) int buildOrigin;
@property (nonatomic) uint64_t contentEpoch, compactSwapCount, copyCount;
@end
@implementation NGAccel
@end

// ---------------------------------------------------------------------------
// Automatic static-BLAS compaction (memory-pressure prevention)
//
// Every newly created BLAS gets one GPU compacted-size query encoded after its
// build. When that frame's feedback completes, the size is read on the CPU and
// the BLAS is compacted asynchronously: allocate a smaller destination, encode
// copyAndCompactAccelerationStructure into a later command buffer, then swap the
// native handle behind the engine's stable token/resource-ID mapping. Cold
// (once-built) acceleration structures shrink without touching engine state or
// rendering quality; rapidly rebuilt dynamic BLAS are skipped.
// ---------------------------------------------------------------------------
typedef NS_ENUM(int, NGCompactJobState) {
    NGCS_QUERY_ENCODED = 0,
    NGCS_QUERY_RESULT = 1,
    NGCS_COPY_READY = 2,
    NGCS_COPY_ENCODED = 3,
};
@interface NGCompactJob : NSObject
@property (nonatomic) uint64_t token, buildSeq, fullSize, compactSize;
@property (nonatomic) void *sourceNative, *dstNative;
@property (nonatomic) int kind; // 0 = compacted-size query, 1 = copy/compact
@property (nonatomic) int state;
@property (nonatomic) int querySlot;
@property (atomic) int queryDone, queryErr, copyDone, copyErr;
@end
@implementation NGCompactJob
- (instancetype)init { self = [super init]; if (self) { _querySlot = -1; } return self; }
@end

#define NG_COMPACT_QUERY_SLOTS 8192u
#define NG_COMPACT_MIN_FULL (64ull * 1024ull)
#define NG_COMPACT_COPY_PER_CMD 32u
static pthread_mutex_t g_compactLock = PTHREAD_RECURSIVE_MUTEX_INITIALIZER;
static NSMutableArray<NGCompactJob *> *g_compactJobs = nil;
static NSMutableArray<NGCompactJob *> *g_compactReady = nil;
static uint8_t g_compactSlotUsed[NG_COMPACT_QUERY_SLOTS];
static _Atomic uint64_t g_compactFrame = 0;
static _Atomic uint64_t g_compactQueries, g_compactCopies, g_compactAllocs, g_compactCancels, g_compactActiveQueries;
static _Atomic uint64_t g_compactReason[12]; /* 0 reset/encfail,1 qInvalid,2 qErr,3 noSave,4 allocFail,5 readyInvalid,6 copyChanged,7 copyMissing,8 copyErr,9 copyOther */
static _Atomic int g_asDiagBigBuild, g_asDiagBigQ, g_asDiagBigCopy;
static int g_compactMaxInflightMB = 128;
static int g_compactDisabled = -1;
static void ng_as_diag_dump(const char *tag);

static int ng_compact_is_disabled(void) {
    if (g_compactDisabled < 0) {
        const char *v = getenv("MT8_AS_COMPACT");
        g_compactDisabled = (v && !strcmp(v, "0")) ? 1 : 0;
        const char *m = getenv("MT8_AS_COMPACT_MB");
        if (m && *m) { int x = atoi(m); if (x >= 16 && x <= 512) g_compactMaxInflightMB = x; }
        if (g_compactDisabled) NG_LOG("ASCOMPACT disabled by MT8_AS_COMPACT=0");
        else NG_LOG("ASCOMPACT enabled max_inflight_mb=%d", g_compactMaxInflightMB);
    }
    return g_compactDisabled;
}
static void ng_as_diag_dump(const char *tag) {
    static _Atomic uint64_t lastMs;
    uint64_t now = ng_now_ns() / 1000000ull;
    uint64_t prev = atomic_load(&lastMs);
    if (prev && now - prev < 1000ull) return;
    if (!atomic_compare_exchange_strong(&lastMs, &prev, now)) return;
    uint64_t frm = atomic_load_explicit(&g_compactFrame, memory_order_relaxed);
    uint64_t clsN[5] = {0}, clsB[5] = {0};
    uint64_t stN[5] = {0}, stB[5] = {0}; /* pending, completed, hot, retry, eligible */
    uint64_t tlas = 0, blasTotal = 0, blasBytes = 0;
    uint64_t rawBlasN = 0, rawBlasBytes = 0, regBlasN = 0, regBlasBytes = 0, otherN = 0, otherBytes = 0;
    uint64_t topTok[6] = {0}, topSz[6] = {0}, topSeq[6] = {0};
    int64_t topAge[6] = {0}, topRetry[6] = {0};
    int topFlag[6] = {0};
    for (int i = 0; i < 6; i++) topSz[i] = 0;
    int jc[4] = {0}; uint64_t jb[4] = {0}; uint64_t readyList = 0;
    pthread_mutex_lock(&g_compactLock);
    if (g_compactJobs) for (NGCompactJob *j in [g_compactJobs copy]) {
        if (j.state >= 0 && j.state < 4) { jc[j.state]++; jb[j.state] += (j.state <= 1 ? j.fullSize : j.compactSize); }
    }
    readyList = g_compactReady ? (uint64_t)g_compactReady.count : 0;
    pthread_mutex_unlock(&g_compactLock);
    [g_ngResLock lock];
    for (id o in g_ngAccelByToken.allValues) {
        if (![o isKindOfClass:[NGAccel class]]) continue;
        NGAccel *a = (NGAccel *)o;
        if (!a.native) continue;
        /* P0: partition by true Vulkan AS type first; rawNative is only a lifetime
         * representation (raw RT context allocation vs registered backend allocation). */
        BOOL isTlas = (a.type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR);
        BOOL isBlas = (a.type == VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR);
        if (isTlas) { tlas++; continue; }
        if (!isBlas) { otherN++; otherBytes += a.nativeSize; continue; }
        uint64_t sz = a.nativeSize;
        uint64_t bytes = sz;
        if (a.rawNative) { rawBlasN++; rawBlasBytes += bytes; }
        else { regBlasN++; regBlasBytes += bytes; }
        int c = sz < 65536ull ? 0 : (sz < 1000000ull ? 1 : (sz < 8000000ull ? 2 : (sz < 32000000ull ? 3 : 4)));
        clsN[c]++; clsB[c] += bytes; blasTotal++; blasBytes += bytes;
        if (sz >= 65536ull) {
            int64_t age = (int64_t)frm - (int64_t)a.lastBuildFrame;
            int st;
            if (!a.rawNative) st = 2; /* registered clone/compact dest: not runtime-eligible */
            else if (a.compactPending) st = 0;
            else if (a.compactCompleted) st = 1;
            else if (a.buildSeq == 0 || frm <= a.lastBuildFrame + 24ull) st = 2;
            else if (frm < a.compactRetryFrame) st = 3;
            else st = 4;
            if (a.rawNative) { stN[st]++; stB[st] += bytes; }
            if (sz >= 1000000ull) {
                for (int k = 0; k < 6; k++) if (bytes > topSz[k]) {
                    for (int j = 5; j > k; j--) { topSz[j] = topSz[j-1]; topTok[j] = topTok[j-1]; topSeq[j] = topSeq[j-1]; topAge[j] = topAge[j-1]; topRetry[j] = topRetry[j-1]; topFlag[j] = topFlag[j-1]; }
                    topSz[k] = bytes; topTok[k] = a.token; topSeq[k] = a.buildSeq; topAge[k] = age;
                    topRetry[k] = (int64_t)a.compactRetryFrame - (int64_t)frm;
                    topFlag[k] = (a.compactPending ? 1 : 0) | (a.compactCompleted ? 2 : 0) | (a.compactDisabled ? 32 : 0) | (st == 2 ? 4 : 0) | (st == 3 ? 8 : 0) | (st == 4 ? 16 : 0);
                    break;
                }
            }
        }
    }
    [g_ngResLock unlock];
    NG_LOG("ASDIAG %s frame=%llu blas=%llu/%.0fMB tlas=%llu other=%llu/%.0fMB raw_blas=%llu/%.0fMB reg_blas=%llu/%.0fMB cls tiny=%llu/%.0f sm=%llu/%.0f med=%llu/%.0f big=%llu/%.0f huge=%llu/%.0f st pend=%llu/%.0f comp=%llu/%.0f hot=%llu/%.0f retry=%llu/%.0f elig=%llu/%.0f jobs q=%d/%.0f qr=%d/%.0f rdy=%d/%.0f cpy=%d/%.0f readyList=%llu inflight=%.1fMB cancel cmd=%llu qInv=%llu qErr=%llu noSave=%llu aFail=%llu rInv=%llu cChg=%llu cMiss=%llu cErr=%llu cOth=%llu",
        tag ? tag : "?", (unsigned long long)frm, (unsigned long long)blasTotal, (double)blasBytes / 1e6, (unsigned long long)tlas,
        (unsigned long long)otherN, (double)otherBytes / 1e6, (unsigned long long)rawBlasN, (double)rawBlasBytes / 1e6, (unsigned long long)regBlasN, (double)regBlasBytes / 1e6,
        (unsigned long long)clsN[0], (double)clsB[0] / 1e6, (unsigned long long)clsN[1], (double)clsB[1] / 1e6, (unsigned long long)clsN[2], (double)clsB[2] / 1e6, (unsigned long long)clsN[3], (double)clsB[3] / 1e6, (unsigned long long)clsN[4], (double)clsB[4] / 1e6,
        (unsigned long long)stN[0], (double)stB[0] / 1e6, (unsigned long long)stN[1], (double)stB[1] / 1e6, (unsigned long long)stN[2], (double)stB[2] / 1e6, (unsigned long long)stN[3], (double)stB[3] / 1e6, (unsigned long long)stN[4], (double)stB[4] / 1e6,
        jc[0], (double)jb[0] / 1e6, jc[1], (double)jb[1] / 1e6, jc[2], (double)jb[2] / 1e6, jc[3], (double)jb[3] / 1e6, (unsigned long long)readyList, (double)atomic_load(&g_compactInflightBytes) / 1e6,
        (unsigned long long)atomic_load(&g_compactReason[0]), (unsigned long long)atomic_load(&g_compactReason[1]), (unsigned long long)atomic_load(&g_compactReason[2]), (unsigned long long)atomic_load(&g_compactReason[3]), (unsigned long long)atomic_load(&g_compactReason[4]), (unsigned long long)atomic_load(&g_compactReason[5]), (unsigned long long)atomic_load(&g_compactReason[6]), (unsigned long long)atomic_load(&g_compactReason[7]), (unsigned long long)atomic_load(&g_compactReason[8]), (unsigned long long)atomic_load(&g_compactReason[9]));
    for (int k = 0; k < 4 && topSz[k] > 0; k++)
        NG_LOG("ASDIAG %s top%d tok=0x%llx mb=%.1f seq=%llu age=%lld retryLeft=%lld flags=%d(pend=1 comp=2 hot=4 retry=8 elig=16 dis=32)",
               tag ? tag : "?", k, (unsigned long long)topTok[k], (double)topSz[k] / 1e6, (unsigned long long)topSeq[k],
               (long long)topAge[k], (long long)topRetry[k], topFlag[k]);
}
/* P0 ASLEDGER: one consistent snapshot (compact lock -> registry lock) of the live
 * acceleration-structure population, partitioned by true Vulkan type first and raw vs
 * registered lifetime representation second. Emits aggregate cohort lines and top-20
 * by native bytes at most once every 5 s (never per draw/frame). */
typedef struct {
    uint64_t token, nativeSize, declaredSize, buildSeq, lastBuildFrame, contentEpoch, compactSwapCount;
    uint64_t nativePtr;
    int type, origin, raw, compPending, compCompleted, compDisabled;
    uint64_t retryFrame;
} NGAccelLedgerEnt;
typedef struct {
    uint64_t count, uniqueNative, nativeBytes, declaredBytes, origin[4], compactSwaps;
    uint64_t hotBytes, stableBytes, queryableBytes, unbuiltBytes;
    uint64_t exclTlas, exclReg, exclSmall, exclHot, exclPend, exclComp, exclDis, exclRetry, exclOther;
} NGAccelLedgerPart;
typedef struct {
    uint64_t size, declared, token, seq, epoch, age;
    int type, raw, origin, flags;
} NGAccelLedgerTop;
static int ng_ledger_cmp_uptr(const void *a, const void *b) {
    uintptr_t x = *(const uintptr_t *)a, y = *(const uintptr_t *)b;
    return x < y ? -1 : (x > y ? 1 : 0);
}
static const char *ng_ledger_origin_name(int o) {
    return o == 1 ? "build" : (o == 2 ? "clone" : (o == 3 ? "compact" : "unbuilt"));
}
static void ng_as_ledger_dump(const char *tag) {
    uint64_t frm = atomic_load_explicit(&g_compactFrame, memory_order_relaxed);
    NGAccelLedgerEnt *ents = NULL;
    size_t n = 0, cap = 0;
    uint64_t qCount[4] = {0}, qBytes[4] = {0}, readyList = 0;
    /* Lock order: g_compactLock -> g_ngResLock (same order used by ng_compact_process). */
    pthread_mutex_lock(&g_compactLock);
    if (g_compactJobs) for (NGCompactJob *j in g_compactJobs) {
        if (j.state >= 0 && j.state < 4) { qCount[j.state]++; qBytes[j.state] += (j.state <= 1 ? j.fullSize : j.compactSize); }
    }
    readyList = g_compactReady ? (uint64_t)g_compactReady.count : 0;
    [g_ngResLock lock];
    for (id o in g_ngAccelByToken.allValues) {
        if (![o isKindOfClass:[NGAccel class]]) continue;
        NGAccel *a = (NGAccel *)o;
        if (n == cap) {
            size_t ncap = cap ? cap * 2 : 256;
            NGAccelLedgerEnt *ne = realloc(ents, ncap * sizeof(*ents));
            if (!ne) { break; }
            ents = ne; cap = ncap;
        }
        NGAccelLedgerEnt *e = &ents[n++];
        memset(e, 0, sizeof(*e));
        e->token = a.token;
        e->nativeSize = a.native ? a.nativeSize : 0;
        e->declaredSize = a.size;
        e->buildSeq = a.buildSeq;
        e->lastBuildFrame = a.lastBuildFrame;
        e->contentEpoch = a.contentEpoch;
        e->compactSwapCount = a.compactSwapCount;
        e->nativePtr = (uint64_t)(uintptr_t)a.native;
        e->type = (int)a.type;
        e->origin = a.buildOrigin;
        e->raw = a.rawNative ? 1 : 0;
        e->compPending = a.compactPending ? 1 : 0;
        e->compCompleted = a.compactCompleted ? 1 : 0;
        e->compDisabled = a.compactDisabled ? 1 : 0;
        e->retryFrame = a.compactRetryFrame;
    }
    [g_ngResLock unlock];
    pthread_mutex_unlock(&g_compactLock);
    MT8RTStats rst; memset(&rst, 0, sizeof rst);
    if (g_ng_dev && g_ng_dev.rtCtx) mt8_rt_context_stats(g_ng_dev.rtCtx, &rst);
    NGAccelLedgerPart p[5]; memset(p, 0, sizeof p);
    NGAccelLedgerTop top[20]; memset(top, 0, sizeof top);
    uintptr_t *ptrs = n ? malloc(n * sizeof(uintptr_t)) : NULL;
    for (size_t i = 0; i < n; i++) {
        NGAccelLedgerEnt *e = &ents[i];
        int pi;
        if (e->type == VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR) pi = e->raw ? 0 : 1;
        else if (e->type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR) pi = e->raw ? 2 : 3;
        else pi = 4;
        NGAccelLedgerPart *q = &p[pi];
        q->count++;
        q->nativeBytes += e->nativeSize;
        q->declaredBytes += e->declaredSize;
        int oi = (e->origin >= 1 && e->origin <= 3) ? e->origin : 0;
        q->origin[oi]++;
        q->compactSwaps += e->compactSwapCount;
        if (e->nativeSize == 0) { q->unbuiltBytes += e->declaredSize; continue; }
        BOOL hot = (frm <= e->lastBuildFrame + 24ull);
        if (hot) q->hotBytes += e->nativeSize; else q->stableBytes += e->nativeSize;
        if (pi == 0) {
            BOOL qable = (e->nativeSize >= NG_COMPACT_MIN_FULL && e->buildSeq > 0 && !e->compPending &&
                          !e->compCompleted && !e->compDisabled && frm >= e->retryFrame);
            if (qable) q->queryableBytes += e->nativeSize;
            if (e->nativeSize < NG_COMPACT_MIN_FULL) q->exclSmall += e->nativeSize;
            if (hot) q->exclHot += e->nativeSize;
            if (e->compPending) q->exclPend += e->nativeSize;
            if (!e->compPending && e->compCompleted) q->exclComp += e->nativeSize;
            if (e->compDisabled) q->exclDis += e->nativeSize;
            if (!e->compPending && !e->compCompleted && frm < e->retryFrame) q->exclRetry += e->nativeSize;
        } else if (pi == 1) q->exclReg += e->nativeSize;
        else if (pi == 2 || pi == 3) q->exclTlas += e->nativeSize;
        else q->exclOther += e->nativeSize;
        if (e->nativeSize > top[19].size) {
            NGAccelLedgerTop t;
            memset(&t, 0, sizeof t);
            t.size = e->nativeSize; t.declared = e->declaredSize; t.token = e->token;
            t.seq = e->buildSeq; t.epoch = e->contentEpoch;
            t.age = (uint64_t)((int64_t)frm - (int64_t)e->lastBuildFrame);
            t.type = e->type; t.raw = e->raw; t.origin = e->origin;
            t.flags = (e->compPending ? 1 : 0) | (e->compCompleted ? 2 : 0) | (e->compDisabled ? 32 : 0);
            int k = 19;
            while (k > 0 && top[k - 1].size < t.size) { top[k] = top[k - 1]; k--; }
            top[k] = t;
        }
    }
    if (ptrs) {
        for (int pi = 0; pi < 5; pi++) {
            size_t m = 0;
            for (size_t i = 0; i < n; i++) {
                NGAccelLedgerEnt *e = &ents[i];
                int epi;
                if (e->type == VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR) epi = e->raw ? 0 : 1;
                else if (e->type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR) epi = e->raw ? 2 : 3;
                else epi = 4;
                if (epi == pi && e->nativePtr) ptrs[m++] = (uintptr_t)e->nativePtr;
            }
            if (m > 1) qsort(ptrs, m, sizeof(*ptrs), ng_ledger_cmp_uptr);
            uint64_t uniq = 0;
            for (size_t k = 0; k < m; k++) if (k == 0 || ptrs[k] != ptrs[k - 1]) uniq++;
            p[pi].uniqueNative = uniq;
        }
        free(ptrs);
    }
    uint64_t qBefore = atomic_load(&g_ledgerQueryBeforeBytes), qAfter = atomic_load(&g_ledgerQueryAfterBytes);
    static const char *typeName[5] = { "BLAS", "BLAS", "TLAS", "TLAS", "OTHER" };
    static const char *wrapName[5] = { "raw", "registered", "raw", "registered", "other" };
    for (int pi = 0; pi < 5; pi++) {
        NGAccelLedgerPart *q = &p[pi];
        if (!q->count && pi == 4) continue;
        uint64_t retired = 0, pool = rst.accel_recycle_bytes;
        if (pi == 0) retired = rst.retired_raw_blas_bytes;
        else if (pi == 1) retired = rst.retired_reg_blas_bytes;
        else if (pi == 2) retired = rst.retired_raw_tlas_bytes;
        else if (pi == 3) retired = rst.retired_reg_tlas_bytes;
        NG_LOG("ASLEDGER %s frame=%llu type=%s wrapper=%s live_count=%llu current_native_bytes=%.1fMB guest_declared_bytes=%.1fMB built_from=build:%llu,clone:%llu,compact:%llu,unbuilt:%llu completed_compact_count=%llu unique_native_count=%llu retired_bytes=%.1fMB pool_bytes=%.1fMB pool_scope=global hot_bytes=%.1fMB stable_bytes=%.1fMB queryable_bytes=%.1fMB unbuilt_bytes=%.1fMB excluded_bytes_by_reason=tlas:%.1f,reg:%.1f,small:%.1f,hot:%.1f,pend:%.1f,comp:%.1f,dis:%.1f,retry:%.1f,other:%.1f query_bytes_before=%.1fMB query_bytes_after=%.1fMB storage_buffer_exclusive_bytes=unmeasured",
               tag ? tag : "?", (unsigned long long)frm, typeName[pi], wrapName[pi],
               (unsigned long long)q->count, (double)q->nativeBytes / 1e6, (double)q->declaredBytes / 1e6,
               (unsigned long long)q->origin[1], (unsigned long long)q->origin[2], (unsigned long long)q->origin[3], (unsigned long long)q->origin[0],
               (unsigned long long)q->compactSwaps, (unsigned long long)q->uniqueNative,
               (double)retired / 1e6, (double)pool / 1e6,
               (double)q->hotBytes / 1e6, (double)q->stableBytes / 1e6, (double)q->queryableBytes / 1e6, (double)q->unbuiltBytes / 1e6,
               (double)q->exclTlas / 1e6, (double)q->exclReg / 1e6, (double)q->exclSmall / 1e6, (double)q->exclHot / 1e6,
               (double)q->exclPend / 1e6, (double)q->exclComp / 1e6, (double)q->exclDis / 1e6, (double)q->exclRetry / 1e6, (double)q->exclOther / 1e6,
               (double)qBefore / 1e6, (double)qAfter / 1e6);
    }
    NG_LOG("ASLEDGER %s jobs q=%llu/%.1fMB qr=%llu/%.1fMB rdy=%llu/%.1fMB cpy=%llu/%.1fMB readyList=%llu query_cumulative_before=%.1fMB after=%.1fMB rt_retired_pending=%llu rt_live_accel_bytes=%.1fMB rt_recycle_bytes=%.1fMB",
           tag ? tag : "?", (unsigned long long)qCount[0], (double)qBytes[0] / 1e6,
           (unsigned long long)qCount[1], (double)qBytes[1] / 1e6, (unsigned long long)qCount[2], (double)qBytes[2] / 1e6,
           (unsigned long long)qCount[3], (double)qBytes[3] / 1e6, (unsigned long long)readyList,
           (double)qBefore / 1e6, (double)qAfter / 1e6,
           (unsigned long long)rst.retired_pending, (double)rst.live_accel_bytes / 1e6, (double)rst.accel_recycle_bytes / 1e6);
    NG_LOG("ASLEDGER %s copysum calls=%llu mode0=%llu new=%llu/%.1fMB decl=%.1fMB nat=%.1fMB mode1=%llu new=%llu/%.1fMB decl=%.1fMB nat=%.1fMB mode2=%llu mode3=%llu clone_undersized=%llu compact_zero=%llu qpool_writes=%llu reads=%llu drains=%llu",
           tag ? tag : "?", (unsigned long long)atomic_load(&g_copyAuditCalls),
           (unsigned long long)atomic_load(&g_copyModeCalls[0]), (unsigned long long)atomic_load(&g_copyModeNewCount[0]),
           (double)atomic_load(&g_copyModeNewBytes[0]) / 1e6, (double)atomic_load(&g_copyModeDeclaredBytes[0]) / 1e6,
           (double)atomic_load(&g_copyModeNativeAfterBytes[0]) / 1e6,
           (unsigned long long)atomic_load(&g_copyModeCalls[1]), (unsigned long long)atomic_load(&g_copyModeNewCount[1]),
           (double)atomic_load(&g_copyModeNewBytes[1]) / 1e6, (double)atomic_load(&g_copyModeDeclaredBytes[1]) / 1e6,
           (double)atomic_load(&g_copyModeNativeAfterBytes[1]) / 1e6,
           (unsigned long long)atomic_load(&g_copyModeCalls[2]), (unsigned long long)atomic_load(&g_copyModeCalls[3]),
           (unsigned long long)atomic_load(&g_copyCloneUndersized), (unsigned long long)atomic_load(&g_copyCompactZero),
           (unsigned long long)atomic_load(&g_qpoolGpuWriteOps), (unsigned long long)atomic_load(&g_qpoolGpuReadOps),
           (unsigned long long)atomic_load(&g_qpoolDrains));
    for (int k = 0; k < 20 && top[k].size > 0; k++) {
        NG_LOG("ASLEDGER %s top%d tok=0x%llx type=%s wrapper=%s native_mb=%.2f declared_mb=%.2f origin=%s seq=%llu epoch=%llu age=%lld flags=%d(pend=1 comp=2 dis=32)",
               tag ? tag : "?", k, (unsigned long long)top[k].token,
               top[k].type == VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR ? "BLAS" : (top[k].type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR ? "TLAS" : "OTHER"),
               top[k].raw ? "raw" : "registered", (double)top[k].size / 1e6, (double)top[k].declared / 1e6,
               ng_ledger_origin_name(top[k].origin), (unsigned long long)top[k].seq, (unsigned long long)top[k].epoch,
               (long long)top[k].age, top[k].flags);
    }
    free(ents);
}
static void ng_as_ledger_try_dump(const char *tag) {
    static _Atomic uint64_t lastMs;
    uint64_t now = ng_now_ns() / 1000000ull;
    uint64_t prev = atomic_load(&lastMs);
    if (prev && now - prev < 5000ull) return;
    if (!atomic_compare_exchange_strong(&lastMs, &prev, now)) return;
    ng_as_ledger_dump(tag);
}
static int ng_compact_slot_alloc(void) {
    for (uint32_t i = 0; i < NG_COMPACT_QUERY_SLOTS; i++)
        if (!g_compactSlotUsed[i]) { g_compactSlotUsed[i] = 1; return (int)i; }
    return -1;
}
static void ng_compact_slot_free(int slot) {
    if (slot >= 0 && (uint32_t)slot < NG_COMPACT_QUERY_SLOTS) g_compactSlotUsed[slot] = 0;
}
static id<MTLBuffer> ng_compact_query_buffer(void) {
    NGDevice *dev = g_ng_dev;
    if (!dev || !dev.dev) return nil;
    if (!dev.compactQueryBuf) {
        id<MTLBuffer> qb = [dev.dev newBufferWithLength:(NSUInteger)NG_COMPACT_QUERY_SLOTS * 8u
                                                options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        if (!qb) return nil;
        memset(qb.contents, 0, (size_t)NG_COMPACT_QUERY_SLOTS * 8u);
        dev.compactQueryBuf = qb;
        [dev addResident:(id<MTLAllocation>)qb];
    }
    return dev.compactQueryBuf;
}
static NGAccel *ng_compact_lookup_locked(uint64_t token) {
    if (!token || !g_ngAccelByToken) return nil;
    id o = g_ngAccelByToken[@(token)];
    return [o isKindOfClass:[NGAccel class]] ? (NGAccel *)o : nil;
}
static void ng_compact_schedule_query(NGCommand *cmd, NGAccel *dst, MT8RTAccel na,
                                      id<MTL4ComputeCommandEncoder> enc) {
    if (ng_compact_is_disabled() || !cmd || !dst || !na || !enc || !dst.token) return;
    uint64_t full = mt8_rt_accel_size_raw(na);
    if (full < NG_COMPACT_MIN_FULL) return;
    id<MTLBuffer> qb = ng_compact_query_buffer();
    if (!qb) return;
    pthread_mutex_lock(&g_compactLock);
    uint64_t frame = atomic_load_explicit(&g_compactFrame, memory_order_relaxed);
    if (dst.compactPending || dst.compactDisabled || frame < dst.compactRetryFrame) {
        pthread_mutex_unlock(&g_compactLock); return;
    }
    int slot = ng_compact_slot_alloc();
    if (slot < 0) { pthread_mutex_unlock(&g_compactLock); return; }
    [enc barrierAfterEncoderStages:(MTLStageAccelerationStructure | MTLStageDispatch | MTLStageBlit)
                beforeEncoderStages:MTLStageAccelerationStructure visibilityOptions:MTL4VisibilityOptionDevice];
    char err[256] = {0};
    int rc = mt8_rt_cmd_write_compacted_size_raw((__bridge void *)enc, na,
                                                qb.gpuAddress + (uint64_t)slot * 8ull, 8ull, err, sizeof err);
    if (rc != MT8_RT_OK) {
        ng_compact_slot_free(slot);
        static _Atomic int qfail; if (atomic_fetch_add(&qfail, 1) < 4) NG_LOG("ASCOMPACT query encode failed: %s", err);
        pthread_mutex_unlock(&g_compactLock); return;
    }
    [enc barrierAfterEncoderStages:MTLStageAccelerationStructure
                beforeEncoderStages:(MTLStageAccelerationStructure | MTLStageDispatch | MTLStageBlit)
                  visibilityOptions:MTL4VisibilityOptionDevice];
    NGCompactJob *job = [NGCompactJob new];
    job.kind = 0; job.token = dst.token; job.buildSeq = dst.buildSeq; job.fullSize = full;
    job.sourceNative = na; job.querySlot = slot; job.state = NGCS_QUERY_ENCODED;
    dst.compactPending = YES; dst.compactPendingSeq = dst.buildSeq;
    if (!g_compactJobs) g_compactJobs = [NSMutableArray new];
    [g_compactJobs addObject:job];
    if (!cmd.compactQueryJobs) cmd.compactQueryJobs = [NSMutableArray new];
    [cmd.compactQueryJobs addObject:job];
    uint64_t qn = atomic_fetch_add(&g_compactQueries, 1) + 1;
    atomic_fetch_add(&g_compactActiveQueries, 1);
    if (qn <= 4 || (qn % 1000) == 0)
        NG_LOG("ASCOMPACT query sched n=%llu token=0x%llx full_mb=%.2f slot=%d cmd=%p",
               (unsigned long long)qn, (unsigned long long)dst.token, (double)full / 1e6, slot, cmd);
    pthread_mutex_unlock(&g_compactLock);
}
static void ng_compact_on_blas_built(NGCommand *cmd, NGAccel *dst, MT8RTAccel na,
                                     id<MTL4ComputeCommandEncoder> enc) {
    if (!dst || !na) return;
    uint64_t frame = atomic_load_explicit(&g_compactFrame, memory_order_relaxed);
    uint64_t prev = dst.lastBuildFrame;
    dst.buildSeq++;
    dst.lastBuildFrame = frame;
    dst.compactCompleted = NO;
    if (ng_compact_is_disabled()) return;
    BOOL first = (dst.buildSeq == 1);
    BOOL coldRebuild = (prev != 0 && frame > prev + 30ull);
    uint64_t bsz = mt8_rt_accel_size_raw(na);
    if (bsz >= 16000000ull) { int bl = atomic_fetch_add(&g_asDiagBigBuild, 1); if (bl < 48) NG_LOG("ASDIAG bigbuild tok=0x%llx full_mb=%.1f seq=%llu frame=%llu gap=%llu first=%d cold=%d pend=%d comp=%d", (unsigned long long)dst.token, (double)bsz / 1e6, (unsigned long long)dst.buildSeq, (unsigned long long)frame, (unsigned long long)(prev ? (frame > prev ? frame - prev : 0) : 0), first ? 1 : 0, coldRebuild ? 1 : 0, dst.compactPending ? 1 : 0, dst.compactCompleted ? 1 : 0); }
    if (!first && !coldRebuild) return;
    if (bsz < NG_COMPACT_MIN_FULL) return;
    ng_compact_schedule_query(cmd, dst, na, enc);
}
static void ng_compact_remove_arrays_locked(NGCompactJob *job) {
    if (g_compactJobs) [g_compactJobs removeObjectIdenticalTo:job];
    if (g_compactReady) [g_compactReady removeObjectIdenticalTo:job];
}
static void ng_compact_cancel_job_locked(NGCompactJob *job, BOOL sourceChanged, BOOL gpuMayHold, int reason) {
    if (!job || job.state < 0) return;
    if (reason >= 0 && reason < 12) atomic_fetch_add(&g_compactReason[reason], 1);
    if (job.querySlot >= 0) {
        ng_compact_slot_free(job.querySlot); job.querySlot = -1;
        uint64_t aq = atomic_load(&g_compactActiveQueries);
        if (aq) atomic_fetch_sub(&g_compactActiveQueries, 1);
    }
    int oldState = job.state;
    if (job.dstNative) {
        void *dst = job.dstNative;
        job.dstNative = NULL;
        if (gpuMayHold && oldState == NGCS_COPY_ENCODED) (void)mt8_rt_accel_retire_raw(dst);
        else mt8_rt_accel_destroy_raw(dst);
        uint64_t charged = job.compactSize;
        uint64_t cur = atomic_load(&g_compactInflightBytes);
        if (charged <= cur) atomic_fetch_sub(&g_compactInflightBytes, charged); else atomic_store(&g_compactInflightBytes, 0);
    }
    job.state = -1;
    job.sourceNative = NULL;
    ng_compact_remove_arrays_locked(job);
    uint64_t cn = atomic_fetch_add(&g_compactCancels, 1) + 1;
    if (cn <= 8) NG_LOG("ASCOMPACT cancel n=%llu token=0x%llx old_state=%d src_changed=%d gpu_hold=%d inflight_mb=%.2f",
                         (unsigned long long)cn, (unsigned long long)job.token, oldState, sourceChanged ? 1 : 0,
                         gpuMayHold ? 1 : 0, (double)atomic_load(&g_compactInflightBytes) / 1e6);
    if (job.token) {
        [g_ngResLock lock];
        NGAccel *a = ng_compact_lookup_locked(job.token);
        if (a) {
            if (a.compactPending && a.compactPendingSeq == job.buildSeq) a.compactPending = NO;
            if (sourceChanged) a.compactRetryFrame = atomic_load_explicit(&g_compactFrame, memory_order_relaxed) + 120ull;
        }
        [g_ngResLock unlock];
    }
}
static void ng_compact_cancel_cmd_jobs(NGCommand *cmd) {
    if (!cmd) return;
    NSArray *qs = cmd.compactQueryJobs.count ? [cmd.compactQueryJobs copy] : nil;
    NSArray *cs = cmd.compactCopyJobs.count ? [cmd.compactCopyJobs copy] : nil;
    if (!qs && !cs) return;
    cmd.compactQueryJobs = nil; cmd.compactCopyJobs = nil;
    pthread_mutex_lock(&g_compactLock);
    for (NGCompactJob *j in qs) ng_compact_cancel_job_locked(j, NO, NO, 0);
    for (NGCompactJob *j in cs) ng_compact_cancel_job_locked(j, NO, NO, 0);
    pthread_mutex_unlock(&g_compactLock);
}
static void ng_compact_batch_finished(NSArray *jobs, BOOL failed) {
    if (!jobs.count) return;
    static _Atomic int bflog;
    if (atomic_fetch_add(&bflog, 1) < 8) NG_LOG("ASCOMPACT batch finish jobs=%lu failed=%d", (unsigned long)jobs.count, failed ? 1 : 0);
    for (NGCompactJob *j in jobs) {
        if (![j isKindOfClass:[NGCompactJob class]]) continue;
        if (j.kind == 0) { j.queryErr = failed ? 1 : 0; j.queryDone = 1; }
        else { j.copyErr = failed ? 1 : 0; j.copyDone = 1; }
    }
}
static void ng_compact_process(NGDevice *dev) {
    if (!dev || !g_mtl_device) return;
    if (ng_compact_is_disabled()) return;
    atomic_fetch_add_explicit(&g_compactFrame, 1, memory_order_relaxed);
    pthread_mutex_lock(&g_compactLock);
    if (!g_compactJobs || !g_compactJobs.count) { pthread_mutex_unlock(&g_compactLock); return; }
    NSArray<NGCompactJob *> *snap = [g_compactJobs copy];
    uint64_t maxws = dev.dev.recommendedMaxWorkingSetSize ? dev.dev.recommendedMaxWorkingSetSize : (16ull << 30);
    uint64_t budget = (uint64_t)g_compactMaxInflightMB << 20;
    for (NGCompactJob *job in snap) {
        if (job.state < 0) continue;
        if (job.state == NGCS_QUERY_ENCODED) {
            if (!job.queryDone) continue;
            int qerr = job.queryErr;
            int slot = job.querySlot;
            uint64_t compacted = 0;
            if (!qerr && slot >= 0 && dev.compactQueryBuf)
                compacted = __atomic_load_n((const uint64_t *)((const uint8_t *)dev.compactQueryBuf.contents + (size_t)slot * 8u), __ATOMIC_ACQUIRE);
            if (slot >= 0) {
                ng_compact_slot_free(slot); job.querySlot = -1;
                uint64_t aq = atomic_load(&g_compactActiveQueries);
                if (aq) atomic_fetch_sub(&g_compactActiveQueries, 1);
            }
            job.queryDone = 0;
            [g_ngResLock lock];
            NGAccel *a = ng_compact_lookup_locked(job.token);
            BOOL valid = a && a.native == job.sourceNative && a.buildSeq == job.buildSeq;
            [g_ngResLock unlock];
            static _Atomic int qrlog;
            if (atomic_fetch_add(&qrlog, 1) < 12)
                NG_LOG("ASCOMPACT query result token=0x%llx full_mb=%.2f compacted_mb=%.2f qerr=%d valid=%d", (unsigned long long)job.token,
                       (double)job.fullSize / 1e6, (double)compacted / 1e6, qerr, valid ? 1 : 0);
            if (job.fullSize >= 16000000ull) { int bl = atomic_fetch_add(&g_asDiagBigQ, 1); if (bl < 24) NG_LOG("ASDIAG bigq tok=0x%llx full_mb=%.1f compacted_mb=%.1f qerr=%d valid=%d", (unsigned long long)job.token, (double)job.fullSize / 1e6, (double)compacted / 1e6, qerr, valid ? 1 : 0); }
            if (!valid) { ng_compact_cancel_job_locked(job, YES, NO, 1); continue; }
            uint64_t minSave = MAX(16ull * 1024ull, job.fullSize / 100ull);
            if (qerr) {
                ng_compact_cancel_job_locked(job, NO, NO, 2);
                [g_ngResLock lock]; NGAccel *qa = ng_compact_lookup_locked(job.token); if (qa) qa.compactRetryFrame = atomic_load_explicit(&g_compactFrame, memory_order_relaxed) + 120ull; [g_ngResLock unlock];
                continue;
            }
            if (compacted < 1024ull || compacted > job.fullSize || compacted + minSave > job.fullSize) {
                [g_ngResLock lock]; NGAccel *qa = ng_compact_lookup_locked(job.token); if (qa) qa.compactCompleted = YES; [g_ngResLock unlock];
                ng_compact_cancel_job_locked(job, NO, NO, 3); continue;
            }
            atomic_fetch_add(&g_ledgerQueryBeforeBytes, job.fullSize);
            atomic_fetch_add(&g_ledgerQueryAfterBytes, compacted);
            job.compactSize = compacted;
            job.state = NGCS_QUERY_RESULT;
        }
        if (job.state == NGCS_QUERY_RESULT) {
            [g_ngResLock lock];
            NGAccel *a = ng_compact_lookup_locked(job.token);
            BOOL valid = a && a.native == job.sourceNative && a.buildSeq == job.buildSeq;
            [g_ngResLock unlock];
            if (!valid) { ng_compact_cancel_job_locked(job, YES, NO, 1); continue; }
            uint64_t infl = atomic_load(&g_compactInflightBytes);
            if (infl > 0 && infl + job.compactSize > budget) continue;
            uint64_t mtl = dev.dev.currentAllocatedSize;
            if (mtl && mtl + job.compactSize + (32ull << 20) > maxws) continue;
            char err[256] = {0};
            MT8RTAccel dst = NULL;
            [g_ngResLock lock];
            int rc = mt8_rt_accel_create_compact_raw(job.sourceNative, job.compactSize, &dst, err, sizeof err);
            [g_ngResLock unlock];
            if (rc != MT8_RT_OK || !dst) {
                static _Atomic int afail; if (atomic_fetch_add(&afail, 1) < 4) NG_LOG("ASCOMPACT destination alloc failed: %s", err);
                ng_compact_cancel_job_locked(job, NO, NO, 4); continue;
            }
            job.dstNative = dst;
            atomic_fetch_add(&g_compactInflightBytes, job.compactSize);
            uint64_t an = atomic_fetch_add(&g_compactAllocs, 1) + 1;
            if (an <= 8) NG_LOG("ASCOMPACT dst alloc n=%llu token=0x%llx compact_mb=%.2f infl_mb=%.2f",
                                 (unsigned long long)an, (unsigned long long)job.token, (double)job.compactSize / 1e6,
                                 (double)atomic_load(&g_compactInflightBytes) / 1e6);
            job.state = NGCS_COPY_READY;
            if (!g_compactReady) g_compactReady = [NSMutableArray new];
            [g_compactReady addObject:job];
        }
        if (job.state == NGCS_COPY_ENCODED) {
            if (!job.copyDone) continue;
            int cerr = job.copyErr;
            job.copyDone = 0;
            void *oldDst = job.dstNative;
            job.dstNative = NULL;
            uint64_t charged = job.compactSize;
            BOOL swapped = NO, srcChanged = NO, srcMissing = NO;
            if (!cerr) {
                [g_ngResLock lock];
                NGAccel *a = ng_compact_lookup_locked(job.token);
                if (a && a.native == job.sourceNative && a.buildSeq == job.buildSeq) {
                    void *old = a.native;
                    a.native = oldDst;
                    a.nativeSize = mt8_rt_accel_size_raw(oldDst);
                    a.rid = mt8_rt_accel_gpu_resource_id_raw(oldDst);
                    if (a.token) ng_rid_master_set(a.token, a.rid);
                    a.compactPending = NO; a.compactPendingSeq = 0; a.compactCompleted = YES;
                    a.buildOrigin = 3; /* current backing is a compact copy */
                    a.compactSwapCount++;
                    a.contentEpoch = atomic_fetch_add(&g_accelContentEpoch, 1) + 1;
                    oldDst = NULL;
                    atomic_fetch_add(&g_ngAccelEpoch, 1);
                    if (old) (void)mt8_rt_accel_retire_raw(old);
                    swapped = YES;
                } else if (a) { srcChanged = YES; } else { srcMissing = YES; }
                [g_ngResLock unlock];
            }
            if (swapped) {
                uint64_t cur = atomic_load(&g_compactInflightBytes);
                if (charged <= cur) atomic_fetch_sub(&g_compactInflightBytes, charged); else atomic_store(&g_compactInflightBytes, 0);
                uint64_t saved = job.fullSize > job.compactSize ? job.fullSize - job.compactSize : 0;
                atomic_fetch_add(&g_compactSavedBytes, saved);
                uint64_t sw = atomic_fetch_add(&g_compactSwaps, 1) + 1;
                if (sw <= 8 || (sw % 200) == 0)
                    NG_LOG("ASCOMPACT swapped=%llu token=0x%llx full_mb=%.1f compact_mb=%.1f saved_mb=%.1f total_saved_gb=%.2f inflight_mb=%.1f",
                           (unsigned long long)sw, (unsigned long long)job.token,
                           (double)job.fullSize / 1e6, (double)job.compactSize / 1e6,
                           (double)saved / 1e6, (double)atomic_load(&g_compactSavedBytes) / 1e9,
                           (double)atomic_load(&g_compactInflightBytes) / 1e6);
            } else {
                if (oldDst) {
                    if (cerr) (void)mt8_rt_accel_retire_raw(oldDst);
                    else mt8_rt_accel_destroy_raw(oldDst);
                }
                uint64_t cur = atomic_load(&g_compactInflightBytes);
                if (charged <= cur) atomic_fetch_sub(&g_compactInflightBytes, charged); else atomic_store(&g_compactInflightBytes, 0);
                if (srcChanged) {
                    [g_ngResLock lock];
                    NGAccel *a = ng_compact_lookup_locked(job.token);
                    if (a) {
                        if (a.compactPending && a.compactPendingSeq == job.buildSeq) a.compactPending = NO;
                        a.compactRetryFrame = atomic_load_explicit(&g_compactFrame, memory_order_relaxed) + 120ull;
                    }
                    [g_ngResLock unlock];
                } else if (srcMissing) {
                    // token disappeared: nothing to clear
                } else if (cerr) {
                    [g_ngResLock lock];
                    NGAccel *a = ng_compact_lookup_locked(job.token);
                    if (a && a.compactPending && a.compactPendingSeq == job.buildSeq) a.compactPending = NO;
                    [g_ngResLock unlock];
                } else {
                    [g_ngResLock lock];
                    NGAccel *a = ng_compact_lookup_locked(job.token);
                    if (a && a.compactPending && a.compactPendingSeq == job.buildSeq) a.compactPending = NO;
                    [g_ngResLock unlock];
                }
                atomic_fetch_add(&g_compactCancels, 1);
                int rsn = srcChanged ? 6 : (srcMissing ? 7 : (cerr ? 8 : 9));
                atomic_fetch_add(&g_compactReason[rsn], 1);
                if (job.fullSize >= 16000000ull) { int bl = atomic_fetch_add(&g_asDiagBigCopy, 1); if (bl < 32) NG_LOG("ASDIAG bigdrop tok=0x%llx full_mb=%.1f compact_mb=%.1f srcChanged=%d srcMissing=%d copyErr=%d frame=%llu", (unsigned long long)job.token, (double)job.fullSize / 1e6, (double)job.compactSize / 1e6, srcChanged ? 1 : 0, srcMissing ? 1 : 0, cerr, (unsigned long long)atomic_load_explicit(&g_compactFrame, memory_order_relaxed)); }
            }
            if (swapped && job.fullSize >= 16000000ull) { int bl = atomic_fetch_add(&g_asDiagBigCopy, 1); if (bl < 32) NG_LOG("ASDIAG bigswap tok=0x%llx full_mb=%.1f compact_mb=%.1f frame=%llu", (unsigned long long)job.token, (double)job.fullSize / 1e6, (double)job.compactSize / 1e6, (unsigned long long)atomic_load_explicit(&g_compactFrame, memory_order_relaxed)); }
            job.state = -1;
            job.sourceNative = NULL;
            ng_compact_remove_arrays_locked(job);
        }
    }
    pthread_mutex_unlock(&g_compactLock);
}
static void ng_compact_inject(NGCommand *cmd) {
    if (!cmd || !cmd.cb) return;
    if (atomic_load(&g_gpuFault)) return;
    if (ng_compact_is_disabled()) return;
    pthread_mutex_lock(&g_compactLock);
    NSMutableArray<NGCompactJob *> *cand = [NSMutableArray new];
    if (g_compactReady.count) {
        NSArray<NGCompactJob *> *readySnap = [g_compactReady copy];
        for (NGCompactJob *job in readySnap) {
            if (cand.count >= NG_COMPACT_COPY_PER_CMD) break;
            if (job.state != NGCS_COPY_READY) continue;
            [g_ngResLock lock];
            NGAccel *a = ng_compact_lookup_locked(job.token);
            BOOL valid = a && a.native == job.sourceNative && a.buildSeq == job.buildSeq;
            [g_ngResLock unlock];
            if (!valid) { ng_compact_cancel_job_locked(job, YES, NO, 5); continue; }
            [cand addObject:job];
        }
    }
    /* Cold sweep: BLAS rebuilt during loading may not have a valid first-build query; periodically
     * query any large settled BLAS that has not been compacted yet (bounded per submit). */
    uint64_t frame = atomic_load_explicit(&g_compactFrame, memory_order_relaxed);
    static uint64_t g_lastSweepFrame = UINT64_MAX;
    NSMutableArray<NGCompactJob *> *sweep = nil;
    uint64_t activeQ = atomic_load(&g_compactActiveQueries);
    id<MTLBuffer> qb = nil;
    if (g_lastSweepFrame != frame && activeQ < 128 && cand.count < NG_COMPACT_COPY_PER_CMD && g_ngAccelByToken.count) {
        g_lastSweepFrame = frame;
        qb = ng_compact_query_buffer();
        if (qb) {
            [g_ngResLock lock];
            for (id o in g_ngAccelByToken.allValues) {
                if (sweep.count >= 32) break;
                if (![o isKindOfClass:[NGAccel class]]) continue;
                NGAccel *a = (NGAccel *)o;
                if (!a.native || !a.rawNative || !a.token) continue;
                if (a.compactPending || a.compactDisabled || a.compactCompleted) continue;
                if (a.buildSeq == 0 || frame <= a.lastBuildFrame + 24ull) continue;
                if (frame < a.compactRetryFrame) continue;
                if (a.nativeSize < NG_COMPACT_MIN_FULL) continue;
                int slot = ng_compact_slot_alloc();
                if (slot < 0) break;
                NGCompactJob *job = [NGCompactJob new];
                job.kind = 0; job.token = a.token; job.buildSeq = a.buildSeq; job.fullSize = a.nativeSize;
                job.sourceNative = a.native; job.querySlot = slot; job.state = NGCS_QUERY_ENCODED;
                a.compactPending = YES; a.compactPendingSeq = a.buildSeq;
                if (!sweep) sweep = [NSMutableArray new];
                [sweep addObject:job];
                atomic_fetch_add(&g_compactActiveQueries, 1);
            }
            if (sweep.count) {
                static _Atomic int swlog;
                if (atomic_fetch_add(&swlog, 1) < 4)
                    NG_LOG("ASCOMPACT sweep batch queries=%lu frame=%llu", (unsigned long)sweep.count, (unsigned long long)frame);
            }
            [g_ngResLock unlock];
        }
    }
    if (!cand.count && !sweep.count) { pthread_mutex_unlock(&g_compactLock); return; }
    id<MTL4ComputeCommandEncoder> ce = nil;
    @try { ce = [cmd.cb computeCommandEncoder]; } @catch (NSException *ex) { ce = nil; }
    if (!ce) {
        for (NGCompactJob *job in sweep) ng_compact_cancel_job_locked(job, NO, NO, 0);
        pthread_mutex_unlock(&g_compactLock); return;
    }
    BOOL anyCopy = NO, anyQuery = NO;
    if (sweep.count) {
        [ce barrierAfterEncoderStages:(MTLStageAccelerationStructure | MTLStageDispatch | MTLStageBlit)
                    beforeEncoderStages:MTLStageAccelerationStructure visibilityOptions:MTL4VisibilityOptionDevice];
        for (NGCompactJob *job in sweep) {
            char err[256] = {0};
            id<MTLBuffer> qbuf = g_ng_dev.compactQueryBuf ?: qb;
            int rc = qbuf ? mt8_rt_cmd_write_compacted_size_raw((__bridge void *)ce, job.sourceNative,
                                                               qbuf.gpuAddress + (uint64_t)job.querySlot * 8ull, 8ull, err, sizeof err)
                          : -999;
            if (rc != MT8_RT_OK) {
                static _Atomic int sqfail; if (atomic_fetch_add(&sqfail, 1) < 4) NG_LOG("ASCOMPACT sweep query encode failed: %s", err);
                ng_compact_cancel_job_locked(job, NO, NO, 0);
                continue;
            }
            if (!g_compactJobs) g_compactJobs = [NSMutableArray new];
            [g_compactJobs addObject:job];
            if (!cmd.compactQueryJobs) cmd.compactQueryJobs = [NSMutableArray new];
            [cmd.compactQueryJobs addObject:job];
            uint64_t qn = atomic_fetch_add(&g_compactQueries, 1) + 1;
            if (qn <= 4 || (qn % 1000) == 0)
                NG_LOG("ASCOMPACT query sched sweep n=%llu token=0x%llx full_mb=%.2f slot=%d cmd=%p",
                       (unsigned long long)qn, (unsigned long long)job.token, (double)job.fullSize / 1e6, job.querySlot, cmd);
            anyQuery = YES;
        }
        if (anyQuery) {
            [ce barrierAfterEncoderStages:MTLStageAccelerationStructure
                        beforeEncoderStages:(MTLStageAccelerationStructure | MTLStageDispatch | MTLStageBlit)
                          visibilityOptions:MTL4VisibilityOptionDevice];
        }
    }
    for (NGCompactJob *job in cand) {
        if (job.state != NGCS_COPY_READY) continue;
        char err[256] = {0};
        int rc = mt8_rt_cmd_copy_raw((__bridge void *)ce, job.sourceNative, job.dstNative, 1, err, sizeof err);
        if (rc != MT8_RT_OK) {
            static _Atomic int cfail; if (atomic_fetch_add(&cfail, 1) < 4) NG_LOG("ASCOMPACT copy encode failed: %s", err);
            ng_compact_cancel_job_locked(job, NO, NO, 0);
            continue;
        }
        job.kind = 1;
        job.state = NGCS_COPY_ENCODED;
        job.copyDone = 0; job.copyErr = 0;
        if (!cmd.compactCopyJobs) cmd.compactCopyJobs = [NSMutableArray new];
        [cmd.compactCopyJobs addObject:job];
        [g_compactReady removeObjectIdenticalTo:job];
        uint64_t cp = atomic_fetch_add(&g_compactCopies, 1) + 1;
        if (cp <= 8) NG_LOG("ASCOMPACT copy encoded n=%llu token=0x%llx compact_mb=%.2f cmd=%p",
                             (unsigned long long)cp, (unsigned long long)job.token, (double)job.compactSize / 1e6, cmd);
        anyCopy = YES;
    }
    if (anyCopy) {
        [ce barrierAfterEncoderStages:MTLStageAccelerationStructure
                    beforeEncoderStages:MTLStageAccelerationStructure
                      visibilityOptions:MTL4VisibilityOptionDevice];
    }
    [ce endEncoding];
    pthread_mutex_unlock(&g_compactLock);
}

static uint32_t ng_mask_from_flags(VkColorComponentFlags m) {
    uint32_t r = 0;
    if (m & VK_COLOR_COMPONENT_R_BIT) r |= MTLColorWriteMaskRed;
    if (m & VK_COLOR_COMPONENT_G_BIT) r |= MTLColorWriteMaskGreen;
    if (m & VK_COLOR_COMPONENT_B_BIT) r |= MTLColorWriteMaskBlue;
    if (m & VK_COLOR_COMPONENT_A_BIT) r |= MTLColorWriteMaskAlpha;
    return r;
}
static void ng_load_store(uint32_t load, uint32_t store, MTLLoadAction *la, MTLStoreAction *sa) {
    *la = load == VK_ATTACHMENT_LOAD_OP_CLEAR ? MTLLoadActionClear : (load == VK_ATTACHMENT_LOAD_OP_DONT_CARE ? MTLLoadActionDontCare : MTLLoadActionLoad);
    *sa = store == VK_ATTACHMENT_STORE_OP_DONT_CARE ? MTLStoreActionDontCare : MTLStoreActionStore;
}
static MTLTextureType ng_view_type(VkImageViewType t) {
    switch (t) {
    case VK_IMAGE_VIEW_TYPE_1D: return MTLTextureType1D;
    case VK_IMAGE_VIEW_TYPE_1D_ARRAY: return MTLTextureType1DArray;
    case VK_IMAGE_VIEW_TYPE_2D: return MTLTextureType2D;
    case VK_IMAGE_VIEW_TYPE_2D_ARRAY: return MTLTextureType2DArray;
    case VK_IMAGE_VIEW_TYPE_CUBE: return MTLTextureTypeCube;
    case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY: return MTLTextureTypeCubeArray;
    case VK_IMAGE_VIEW_TYPE_3D: return MTLTextureType3D;
    default: return MTLTextureType2D;
    }
}
static MTLTextureSwizzle ng_swz(VkComponentSwizzle s, MTLTextureSwizzle id) {
    switch (s) {
    case VK_COMPONENT_SWIZZLE_ZERO: return MTLTextureSwizzleZero;
    case VK_COMPONENT_SWIZZLE_ONE: return MTLTextureSwizzleOne;
    case VK_COMPONENT_SWIZZLE_R: return MTLTextureSwizzleRed;
    case VK_COMPONENT_SWIZZLE_G: return MTLTextureSwizzleGreen;
    case VK_COMPONENT_SWIZZLE_B: return MTLTextureSwizzleBlue;
    case VK_COMPONENT_SWIZZLE_A: return MTLTextureSwizzleAlpha;
    default: return id;
    }
}
static id<MTLTexture> ng_make_view_texture(NGImageView *v) {
    NGImage *img = v.image;
    if (!img || !img.mtl) return nil;
    id<MTLTexture> base = img.mtl;
    VkImageViewCreateInfo ci = v.ci;
    VkImageSubresourceRange range = ci.subresourceRange;
    MTLPixelFormat pf = ci.format == VK_FORMAT_UNDEFINED ? base.pixelFormat : ng_pf(ci.format);
    if (pf == MTLPixelFormatInvalid) pf = base.pixelFormat;
    // stencil plane of packed depth/stencil
    if (base.pixelFormat == MTLPixelFormatDepth32Float_Stencil8 && (range.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) && !(range.aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT))
        pf = MTLPixelFormatX32_Stencil8;
    uint32_t mips = (uint32_t)base.mipmapLevelCount, layers = (uint32_t)base.arrayLength;
    if (range.baseMipLevel >= mips || range.baseArrayLayer >= layers) {
        NG_LOG("FATAL image view subresource out of range baseMip=%u/%u baseLayer=%u/%u hash", range.baseMipLevel, mips, range.baseArrayLayer, layers);
        return nil;
    }
    mips -= range.baseMipLevel; layers -= range.baseArrayLayer;
    if (range.levelCount != VK_REMAINING_MIP_LEVELS) {
        if (!range.levelCount || range.levelCount > mips) { NG_LOG("FATAL image view levelCount=%u", range.levelCount); return nil; }
        mips = range.levelCount;
    }
    if (range.layerCount != VK_REMAINING_ARRAY_LAYERS) {
        if (!range.layerCount || range.layerCount > layers) { NG_LOG("FATAL image view layerCount=%u", range.layerCount); return nil; }
        layers = range.layerCount;
    }
    MTLTextureSwizzleChannels sw = MTLTextureSwizzleChannelsMake(
        ng_swz(ci.components.r, MTLTextureSwizzleRed), ng_swz(ci.components.g, MTLTextureSwizzleGreen),
        ng_swz(ci.components.b, MTLTextureSwizzleBlue), ng_swz(ci.components.a, MTLTextureSwizzleAlpha));
    BOOL opaqueBC1 = ci.format == VK_FORMAT_BC1_RGB_UNORM_BLOCK || ci.format == VK_FORMAT_BC1_RGB_SRGB_BLOCK;
    if (opaqueBC1) {
        if (sw.red == MTLTextureSwizzleAlpha) sw.red = MTLTextureSwizzleOne;
        if (sw.green == MTLTextureSwizzleAlpha) sw.green = MTLTextureSwizzleOne;
        if (sw.blue == MTLTextureSwizzleAlpha) sw.blue = MTLTextureSwizzleOne;
        if (sw.alpha == MTLTextureSwizzleAlpha) sw.alpha = MTLTextureSwizzleOne;
    }
    MTLTextureType tt = ng_view_type(ci.viewType);
    if (img.ci.imageType == VK_IMAGE_TYPE_3D) tt = MTLTextureType3D;
    if (ci.viewType == VK_IMAGE_VIEW_TYPE_1D && img.ci.imageType == VK_IMAGE_TYPE_2D) tt = MTLTextureType2D; // tolerate
    BOOL identitySw = !opaqueBC1 && ci.components.r == VK_COMPONENT_SWIZZLE_IDENTITY && ci.components.g == VK_COMPONENT_SWIZZLE_IDENTITY &&
                      ci.components.b == VK_COMPONENT_SWIZZLE_IDENTITY && ci.components.a == VK_COMPONENT_SWIZZLE_IDENTITY;
    if (identitySw && pf == base.pixelFormat && mips == base.mipmapLevelCount && layers == base.arrayLength &&
        tt == base.textureType && range.baseMipLevel == 0 && range.baseArrayLayer == 0)
        return base;
    return [base newTextureViewWithPixelFormat:pf textureType:tt
                                        levels:NSMakeRange(range.baseMipLevel, mips)
                                        slices:NSMakeRange(range.baseArrayLayer, layers)
                                       swizzle:sw];
}
static inline NGSetBindingInfo *ng_find_info(NGDescriptorSet *set, uint32_t binding) {
    if (!set || !set->bindMap || binding > set->maxBinding) return nil;
    return set->bindMap[binding];
}
static NGSlot *ng_slot_at(NGDescriptorSet *set, uint32_t binding, uint32_t idx) {
    NGSetBindingInfo *bi = ng_find_info(set, binding);
    if (!bi || idx >= bi.count) return nil;
    NGSlot *base = (NGSlot *)set.slots.mutableBytes;
    return &base[bi.base + idx];
}
static NGBuffer *ng_buf(uint64_t h) { return h ? (__bridge NGBuffer *)(void *)(uintptr_t)h : nil; }
static NGImage *ng_img(uint64_t h) { return h ? (__bridge NGImage *)(void *)(uintptr_t)h : nil; }
static NGImageView *ng_view(uint64_t h) { return h ? (__bridge NGImageView *)(void *)(uintptr_t)h : nil; }
static NGSampler *ng_smp(uint64_t h) { return h ? (__bridge NGSampler *)(void *)(uintptr_t)h : nil; }

static void ng_mark_image_resident(NGCommand *cmd, NGImage *im) {
    if (!cmd || !im) return;
    if (im.heap) [cmd useResident:(id<MTLAllocation>)im.heap];
    else if (im.mtl) [cmd useResident:(id<MTLAllocation>)im.mtl];
}
static void ng_image_note_mips(NGImage *im, uint32_t base, uint32_t count) {
    if (!im) return;
    uint32_t total = im.ci.mipLevels ? im.ci.mipLevels : 1u;
    if (base >= total) return;
    if (count == 0 || count == VK_REMAINING_MIP_LEVELS || base + count > total) count = total - base;
    uint64_t mask = 0;
    for (uint32_t i = 0; i < count && base + i < 64u; i++) mask |= 1ull << (base + i);
    uint64_t newly = mask & ~im.mipSeenMask;
    if (!newly) return;
    im.mipSeenMask |= newly;
    NGMemory *bm = im.bindMemory;
    if (bm) { @synchronized(bm) { bm.imgMipsSeen += (uint64_t)__builtin_popcountll(newly); } }
}
/* P18_ARMORY: heap-backed images are made resident through their owning MTLHeap.
 * Adding individual textures suballocated from a placement heap to the residency set
 * leaves orphaned entries on vkDestroyImage (which intentionally skips removing im.mtl
 * for heap images), eventually overflowing the Metal residency set. */
static void ng_dev_use_view_alloc(NGDevice *dev, NGImageView *v) {
    if (!dev || !v) return;
    if (v.image && v.image.heap) { [dev useResident:(id<MTLAllocation>)v.image.heap]; return; }
    if (v.mtl) [dev useResident:v.mtl];
    if (v.image && v.image.mtl) [dev useResident:v.image.mtl];
}
static void ng_mark_view_resident(NGCommand *cmd, NGImageView *v) {
    if (!cmd || !v) return;
    if (v.image) ng_image_note_mips(v.image, v.ci.subresourceRange.baseMipLevel, v.ci.subresourceRange.levelCount);
    if (v.image && v.image.heap) { [cmd useResident:(id<MTLAllocation>)v.image.heap]; return; }
    [cmd useResident:v.mtl];
    if (v.image) [cmd useResident:v.image.mtl];
}
static void ng_mark_buffer_resident(NGCommand *cmd, NGBuffer *b) {
    if (cmd && b) [cmd useResident:b.mtl];
}
static void ng_mark_set_resident(NGCommand *cmd, NGDescriptorSet *set) {
    if (!cmd || !set) return;
    NGSlot *base = (NGSlot *)set.slots.bytes;
    NSUInteger n = set.slots.length / sizeof(NGSlot);
    for (NSUInteger i = 0; i < n; i++) {
        NGSlot *sl = &base[i];
        switch (sl->type) {
        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC: case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
            NGBuffer *b = NG_OBJ(NGBuffer, sl->buffer);
            if (b) [cmd useResident:b.mtl];
            break;
        }
        case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
        case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
        case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: {
            NGImageView *v = NG_OBJ(NGImageView, sl->imageView);
            if (v) ng_mark_view_resident(cmd, v);
            break;
        }
        case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR: {
            NGAccel *a = sl->accel ? NG_OBJ(NGAccel, sl->accel) : nil;
            if (a && a.meta) [cmd useResident:a.meta];
            break;
        }
        default: break;
        }
    }
}
static void ng_mark_addr_resident(NGCommand *cmd, uint64_t addr) {
    if (!cmd || !addr) return;
    id<MTLBuffer> m = ng_range_mtl_for_addr(addr);
    if (m) [cmd useResident:(id<MTLAllocation>)m];
}
static void ng_write_encoded_fields(NGCommand *cmd, NGDescriptorSet *set, NGSetBinding *sb, NGShaderInfo *si, uint32_t setIdx, uint8_t *cpu, uint32_t size) {
    memset(cpu, 0, size);
    if (!set || !si || setIdx >= NG_SETS) return;
    NGSlot *slotBase = (NGSlot *)set.slots.bytes;
    const NGFieldC *fields = si->_fieldsC[setIdx];
    uint32_t fcount = si->_fieldCount[setIdx];
    if (!slotBase || !fields) return;
    for (uint32_t fi = 0; fi < fcount; fi++) {
        const NGFieldC *f = &fields[fi];
        NGSetBindingInfo *bi = ng_find_info(set, f->binding);
        if (!bi) continue;
        uint32_t count = bi.count;
        if ((uint64_t)f->offset + (uint64_t)count * 8ull > size) {
            static _Atomic int ow;
            if (atomic_fetch_add(&ow, 1) < 4) NG_LOG("WARN arg buffer field overflow set=%u bind=%u off=%u count=%u size=%u", setIdx, f->binding, f->offset, count, size);
            count = size > f->offset ? (size - f->offset) / 8 : 0;
        }
        if (!count) continue;
        if (count >= 256) {
            static _Atomic int biglog;
            if (atomic_fetch_add(&biglog, 1) < 12) NG_LOG("BIGFIELD sh=%016llx set=%u bind=%u off=%u cnt=%u kind=%c", (unsigned long long)si.hash64, setIdx, f->binding, f->offset, count, (char)f->kind);
        }
        if (count >= 4096) {
            atomic_fetch_add(&g_bigenc_calls, 1); atomic_fetch_add(&g_bigenc_elems, count); atomic_fetch_add(&g_bigenc_bytes, (uint64_t)count * 8ull);
            static _Atomic int biglog2;
            if (atomic_fetch_add(&biglog2, 1) < 8) NG_LOG("BIGENC sh=%016llx set=%u bind=%u cnt=%u kind=%c hasSwap=%d setp=%p serial=%llu ver=%u", (unsigned long long)si.hash64, setIdx, f->binding, count, (char)f->kind, (int)bi->hasSwapView, set, (unsigned long long)set->serial, set.version);
        }
        uint64_t *out = (uint64_t *)(cpu + f->offset);
        NGSlot *sl = &slotBase[bi.base];
        atomic_fetch_add_explicit(&g_dbg_encodeelems, count, memory_order_relaxed);
        BOOL fcacheCand = (count >= 1024 && (f->kind == 't' || f->kind == 's' || f->kind == 'b') && (!sb || sb->dynInfoCount == 0));
        uint64_t fh1 = 0, fh2 = 0;
        if (fcacheCand) {
            fh1 = ng_mix64(bi->bh1, ((uint64_t)(unsigned char)f->kind << 56) | ((uint64_t)count << 8) | (f->offset & 0xff));
            fh1 = ng_mix64(fh1, bi->bh2);
            fh1 = ng_mix64(fh1, f->offset);
            fh2 = ng_mix64(0x9e3779b97f4a7c15ull ^ ((uint64_t)count << 32) ^ f->offset, bi->bh1 ^ bi->bh2);
            if (f->kind == 'b') fh1 = ng_mix64(fh1, atomic_load_explicit(&g_ngBufEpoch, memory_order_relaxed));
            else if (!bi->hasSwapView) fh1 = ng_mix64(fh1, atomic_load_explicit(&g_ngViewEpoch, memory_order_relaxed));
            BOOL canCache = (f->kind == 'b') || !bi->hasSwapView;
            if (canCache && bi->fcData && bi->fcCount == count && bi->fcKind == (uint32_t)(unsigned char)f->kind && bi->fcOff == f->offset && bi->fcH1 == fh1 && bi->fcH2 == fh2) {
                memcpy(out, bi->fcData, (size_t)count * 8u);
                atomic_fetch_add(&g_arg_hits, 1); atomic_fetch_add(&g_arg_bytes_enc, (uint64_t)count * 8ull);
                continue;
            }
            if (!canCache) fcacheCand = NO;
        }
        switch (f->kind) {
        case 't': {
            for (uint32_t i = 0; i < count; i++) {
                uint64_t vh = sl[i].imageView;
                if (!vh) continue;
                NGImageView *v = (__bridge NGImageView *)(void *)(uintptr_t)vh;
                if (!v->_hasMtl) continue;
                out[i] = v->_gpuResourceID;
            }
            break;
        }
        case 's': {
            for (uint32_t i = 0; i < count; i++) {
                uint64_t sh = sl[i].sampler;
                if (!sh) continue;
                NGSampler *sm = (__bridge NGSampler *)(void *)(uintptr_t)sh;
                if (!sm->_hasState) continue;
                out[i] = sm->_gpuResourceID;
            }
            break;
        }
        case 'b': {
            /* If this shader binding is a StorageBuffer (SSBO), the buffer may be
             * written on the GPU; mark its range so static BLAS content caching never
             * reads stale host-visible data for GPU-written geometry. */
            BOOL maybeWritable = NO;
            if (f->binding < 64) maybeWritable = ((si->_ssboLo[setIdx] >> f->binding) & 1ull) != 0;
            else if (f->binding < 128) maybeWritable = ((si->_ssboHi[setIdx] >> (f->binding - 64)) & 1ull) != 0;
            int32_t dynStart = -1;
            if (sb && sb->dynInfoCount) {
                for (uint32_t k = 0; k < sb->dynInfoCount; k++) if (sb->dynInfo[k].binding == f->binding) { dynStart = (int32_t)sb->dynInfo[k].start; break; }
            }
            if (dynStart >= 0) {
                for (uint32_t i = 0; i < count; i++) {
                    uint64_t bh = sl[i].buffer;
                    if (!bh) continue;
                    NGBuffer *b = (__bridge NGBuffer *)(void *)(uintptr_t)bh;
                    if (!b->_hasMtl) continue;
                    uint64_t doff = sl[i].offset;
                    uint32_t j = (uint32_t)dynStart + i;
                    if (j < sb->dynValueCount) doff += sb->dynValues[j];
                    if (maybeWritable) {
                        uint64_t rlen = sl[i].range;
                        if (!rlen || rlen == VK_WHOLE_SIZE || doff > b.size || rlen > b.size - doff) rlen = doff < b.size ? b.size - doff : 0;
                        if (rlen) {
                            static _Atomic int wt; const char *ev = getenv("MT8_WRITE_TRACE");
                            if (ev && *ev && rlen >= (1ull << 20) && atomic_fetch_add(&wt, 1) < 24)
                                NG_LOG("PERSISTWRITE sh=%016llx set=%u bind=%u gpu=0x%llx off=%llu len=%llu bufSize=%llu cnt=%u", (unsigned long long)si.hash64, setIdx, f->binding, (unsigned long long)b->_gpuAddress, (unsigned long long)doff, (unsigned long long)rlen, (unsigned long long)b.size, count);
                            ng_mark_gpu_write_range_persistent(b->_gpuAddress + doff, rlen);
                        }
                    }
                    out[i] = b->_gpuAddress + doff;
                }
            } else {
                for (uint32_t i = 0; i < count; i++) {
                    uint64_t bh = sl[i].buffer;
                    if (!bh) continue;
                    NGBuffer *b = (__bridge NGBuffer *)(void *)(uintptr_t)bh;
                    if (!b->_hasMtl) continue;
                    if (maybeWritable) {
                        uint64_t doff = sl[i].offset;
                        uint64_t rlen = sl[i].range;
                        if (!rlen || rlen == VK_WHOLE_SIZE || doff > b.size || rlen > b.size - doff) rlen = doff < b.size ? b.size - doff : 0;
                        if (rlen) {
                            static _Atomic int wt2; const char *ev = getenv("MT8_WRITE_TRACE");
                            if (ev && *ev && rlen >= (1ull << 20) && atomic_fetch_add(&wt2, 1) < 24)
                                NG_LOG("PERSISTWRITE sh=%016llx set=%u bind=%u gpu=0x%llx off=%llu len=%llu bufSize=%llu cnt=%u", (unsigned long long)si.hash64, setIdx, f->binding, (unsigned long long)b->_gpuAddress, (unsigned long long)doff, (unsigned long long)rlen, (unsigned long long)b.size, count);
                            ng_mark_gpu_write_range_persistent(b->_gpuAddress + doff, rlen);
                        }
                    }
                    out[i] = b->_gpuAddress + sl[i].offset;
                }
            }
            break;
        }
        case 'a': {
            for (uint32_t i = 0; i < count; i++) {
                uint64_t ah = sl[i].accel;
                if (!ah) continue;
                [g_ngResLock lock];
                if (ng_ps_has(&g_liveAccels, (uintptr_t)ah)) {
                    NGAccel *a = (__bridge NGAccel *)(void *)(uintptr_t)ah;
                    uint64_t rid = a.rid ? a.rid : (a.native ? mt8_rt_accel_gpu_resource_id_raw(a.native) : 0);
                    out[i] = rid;
                } else {
                    static _Atomic int bl; if (atomic_fetch_add(&bl, 1) < 8) NG_LOG("BADACCEL kind=a bind=%u handle=%p", f->binding, (void *)(uintptr_t)ah);
                }
                [g_ngResLock unlock];
            }
            break;
        }
        case 'x': {
            for (uint32_t i = 0; i < count; i++) {
                uint64_t ah = sl[i].accel;
                if (!ah) { out[i] = cmd.device.dummyMetaAddress; continue; }
                [g_ngResLock lock];
                if (ng_ps_has(&g_liveAccels, (uintptr_t)ah)) {
                    NGAccel *a = (__bridge NGAccel *)(void *)(uintptr_t)ah;
                    out[i] = a.meta ? a.meta.gpuAddress : cmd.device.dummyMetaAddress;
                } else {
                    static _Atomic int bl2; if (atomic_fetch_add(&bl2, 1) < 8) NG_LOG("BADACCEL kind=x bind=%u handle=%p", f->binding, (void *)(uintptr_t)ah);
                    out[i] = cmd.device.dummyMetaAddress;
                }
                [g_ngResLock unlock];
            }
            break;
        }
        default: break;
        }
        if (fcacheCand) {
            if (!bi->fcData || bi->fcCount < count) {
                void *np = realloc(bi->fcData, (size_t)count * 8u);
                if (np) bi->fcData = np;
            }
            if (bi->fcData) {
                memcpy(bi->fcData, out, (size_t)count * 8u);
                bi->fcCount = count; bi->fcKind = (uint32_t)(unsigned char)f->kind; bi->fcOff = f->offset; bi->fcH1 = fh1; bi->fcH2 = fh2;
            }
            atomic_fetch_add(&g_arg_miss, 1); atomic_fetch_add(&g_arg_bytes_enc, (uint64_t)count * 8ull);
        }
    }
}
static inline void ng_set_hash_slot(NGSetBindingInfo *bi, uint32_t idx, const NGSlot *sl) {
    if (!bi) return;
    uint64_t h1 = bi->bh1, h2 = bi->bh2;
    h1 = ng_mix64(h1, idx);
    h1 = ng_mix64(h1, ((uint64_t)sl->type << 1) | sl->initialized);
    h2 = ng_mix64(h2, ((uint64_t)idx << 32) | (uint32_t)bi.binding);
    h2 = ng_mix64(h2, ((uint64_t)sl->initialized << 32) | sl->type);
    switch (sl->type) {
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC: case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
        h1 = ng_mix64(h1, sl->buffer); h1 = ng_mix64(h1, sl->offset); h1 = ng_mix64(h1, sl->range);
        h2 = ng_mix64(h2, sl->offset ^ 0x9e3779b97f4a7c15ull); h2 = ng_mix64(h2, sl->range); h2 = ng_mix64(h2, sl->buffer);
        break;
    case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
        h1 = ng_mix64(h1, sl->imageView); h1 = ng_mix64(h1, sl->sampler);
        h2 = ng_mix64(h2, sl->sampler); h2 = ng_mix64(h2, sl->imageView);
        break;
    case VK_DESCRIPTOR_TYPE_SAMPLER:
        h1 = ng_mix64(h1, sl->sampler); h2 = ng_mix64(h2, sl->sampler);
        break;
    case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
        h1 = ng_mix64(h1, sl->imageView); h2 = ng_mix64(h2, sl->imageView);
        break;
    case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER: case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
        h1 = ng_mix64(h1, sl->texel); h2 = ng_mix64(h2, sl->texel);
        break;
    case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
        h1 = ng_mix64(h1, sl->accel); h2 = ng_mix64(h2, sl->accel);
        break;
    default: break;
    }
    bi->bh1 = h1; bi->bh2 = h2;
}
static void ng_drop_set_cache(NGDescriptorSet *set) {
    if (!set) return;
    __atomic_store_n(&set->resEpoch, 0, __ATOMIC_RELAXED);
}
static uint32_t ng_set_size_for_shader(NGDescriptorSet *set, NGShaderInfo *si, uint32_t setIdx) {
    uint32_t size = si->_setSize[setIdx];
    const NGFieldC *fields = si->_fieldsC[setIdx];
    uint32_t fcount = si->_fieldCount[setIdx];
    for (uint32_t k = 0; k < fcount; k++) {
        NGSetBindingInfo *bi = ng_find_info(set, fields[k].binding);
        uint32_t count = bi ? bi.count : fields[k].count;
        uint64_t end = (uint64_t)fields[k].offset + (uint64_t)count * 8ull;
        if (end > size) size = (uint32_t)end;
    }
    return size;
}
static inline uint32_t ng_desc_hash(uint64_t a, uint64_t b, uint64_t c, uint32_t d, uint32_t e) {
    uint64_t h = a * 0x9e3779b97f4a7c15ull ^ b * 0xbf58476d1ce4e5b9ull ^ c * 0x94d049bb133111ebull ^ ((uint64_t)d << 17) ^ (uint64_t)e;
    h ^= h >> 33; h *= 0xff51afd7ed558ccdull; h ^= h >> 33;
    return (uint32_t)h;
}
static id<MTLBuffer> ng_arg_chunk_alloc_locked(uint32_t asz, NSUInteger *outOff) {
    if (g_argBytesTotal > (64ull << 20)) return nil;
    if (!g_argChunkCur || g_argChunkOff + asz > g_argChunkCur.length) {
        NSUInteger chunkLen = 16u << 20;
        if (chunkLen < asz) chunkLen = (asz + 65535u) & ~65535u;
        id<MTLBuffer> b = [g_ng_dev.dev newBufferWithLength:chunkLen options:MTLResourceStorageModeShared | MTLResourceCPUCacheModeWriteCombined | MTLResourceHazardTrackingModeUntracked];
        if (!b) return nil;
        if (!g_argChunks) g_argChunks = [NSMutableArray new];
        [g_argChunks addObject:b];
        [g_ng_dev useResident:(id<MTLAllocation>)b];
        g_argChunkCur = b; g_argChunkOff = 0; g_argBytesTotal += chunkLen;
    }
    *outOff = g_argChunkOff;
    g_argChunkOff += asz;
    return g_argChunkCur;
}
static void ng_argcache_key(NGDescriptorSet *set, uint64_t sig, int32_t setBuf, uint64_t epoch, uint32_t size, uint32_t asz, uint64_t *h1o, uint64_t *h2o) {
    uint64_t h1 = ng_mix64(set.contentH1, sig);
    h1 = ng_mix64(h1, (uint64_t)(uint32_t)setBuf);
    h1 = ng_mix64(h1, atomic_load_explicit(&g_ngViewEpoch, memory_order_relaxed));
    uint64_t h2 = ng_mix64(set.contentH2, sig ^ 0x9e3779b97f4a7c15ull);
    h2 = ng_mix64(h2, (uint64_t)size);
    h2 = ng_mix64(h2, epoch);
    h2 = ng_mix64(h2, (uint64_t)asz);
    *h1o = h1; *h2o = h2;
}
// returns 0 = skip, 1 = caller encode into outChunk/outOff and publish with matching h1/h2, >=0x1000 = existing cached gpu addr (actual addresses are page-aligned so low bit trick not needed: use outAddr)
static int ng_argcache_lookup(NGDescriptorSet *set, uint64_t sig, int32_t setBuf, uint64_t epoch, uint32_t size, uint32_t asz, uint64_t *outAddr, uint64_t *outH1, uint64_t *outH2, id<MTLBuffer> *outChunk, NSUInteger *outOff) {
    uint64_t h1 = 0, h2 = 0;
    ng_argcache_key(set, sig, setBuf, epoch, size, asz, &h1, &h2);
    if (!g_argCache) {
        pthread_mutex_lock(&g_argCacheLock);
        if (!g_argCache) g_argCache = (NGArgCacheEnt *)calloc(NG_ARG_CACHE_CAP, sizeof(NGArgCacheEnt));
        pthread_mutex_unlock(&g_argCacheLock);
        if (!g_argCache) return 0;
    }
    uint32_t start = (uint32_t)(h1 & (NG_ARG_CACHE_CAP - 1));
    pthread_mutex_lock(&g_argCacheLock);
    for (uint32_t probe = 0; probe < 128; probe++) {
        uint32_t idx = (start + probe) & (NG_ARG_CACHE_CAP - 1);
        NGArgCacheEnt *e = &g_argCache[idx];
        if (!e->addr) break;
        if (e->h1 == h1 && e->h2 == h2 && e->sig == sig && e->setBuf == (uint32_t)setBuf && e->size == size && e->epoch == epoch) {
            uint64_t addr = e->addr;
            pthread_mutex_unlock(&g_argCacheLock);
            *outAddr = addr;
            atomic_fetch_add(&g_arg_hits, 1);
            return 2;
        }
    }
    // find insert slot: simple linear scan from start (first empty or beyond 128)
    uint32_t ins = NG_ARG_CACHE_CAP;
    for (uint32_t probe = 0; probe < 256; probe++) {
        uint32_t idx = (start + probe) & (NG_ARG_CACHE_CAP - 1);
        if (!g_argCache[idx].addr) { ins = idx; break; }
    }
    if (ins == NG_ARG_CACHE_CAP) { pthread_mutex_unlock(&g_argCacheLock); atomic_fetch_add(&g_arg_skips, 1); return 0; }
    NSUInteger off = 0;
    id<MTLBuffer> chunk = ng_arg_chunk_alloc_locked(asz, &off);
    if (!chunk) { pthread_mutex_unlock(&g_argCacheLock); atomic_fetch_add(&g_arg_skips, 1); return 0; }
    pthread_mutex_unlock(&g_argCacheLock);
    *outH1 = h1; *outH2 = h2; *outChunk = chunk; *outOff = off;
    return 1;
}
static void ng_argcache_publish(uint64_t h1, uint64_t h2, uint64_t sig, int32_t setBuf, uint64_t epoch, uint32_t size, uint64_t addr) {
    uint32_t start = (uint32_t)(h1 & (NG_ARG_CACHE_CAP - 1));
    pthread_mutex_lock(&g_argCacheLock);
    uint32_t ins = NG_ARG_CACHE_CAP;
    for (uint32_t probe = 0; probe < 256; probe++) {
        uint32_t idx = (start + probe) & (NG_ARG_CACHE_CAP - 1);
        NGArgCacheEnt *ce = &g_argCache[idx];
        if (!ce->addr) { ins = idx; break; }
        if (ce->h1 == h1 && ce->h2 == h2 && ce->sig == sig && ce->setBuf == (uint32_t)setBuf && ce->size == size && ce->epoch == epoch) { pthread_mutex_unlock(&g_argCacheLock); return; }
    }
    if (ins < NG_ARG_CACHE_CAP) {
        NGArgCacheEnt *ce = &g_argCache[ins];
        ce->h1 = h1; ce->h2 = h2; ce->sig = sig; ce->epoch = epoch; ce->setBuf = (uint32_t)setBuf; ce->size = size; ce->addr = addr;
    }
    pthread_mutex_unlock(&g_argCacheLock);
}
static uint64_t ng_bind_set_stage(NGCommand *cmd, NGSetBinding *sb, NGShaderInfo *si, uint32_t setIdx) {
    if (!sb || !sb.set || setIdx >= NG_SETS) return 0;
    atomic_fetch_add(&g_dbg_bindsets, 1); atomic_fetch_add(&g_dbg_bs[setIdx & 7], 1);
    NGDescriptorSet *set = sb.set;
    if (!si->_setSize[setIdx]) return 0;
    if (set.layout.dynamicCount != 0) {
        uint32_t size = ng_set_size_for_shader(set, si, setIdx);
        if (size > (64u << 20)) { NG_LOG("FATAL argument buffer size %u for set %u too large", size, setIdx); abort(); }
        uint32_t asz = (size + 255u) & ~255u;
        atomic_fetch_add(&g_dbg_dynbinds, 1); atomic_fetch_add(&g_dbg_encodebytes, asz);
        uint8_t *cpu = NULL;
        uint64_t addr = [cmd arenaAlloc:asz cpu:&cpu];
        ng_write_encoded_fields(cmd, set, sb, si, setIdx, cpu, size);
        return addr;
    }
    uint64_t sig = si->_setSig[setIdx];
    int32_t setBuf = si->_setBuf[setIdx];
    uint64_t epoch = si->_setHasAccel[setIdx] ? atomic_load(&g_ngAccelEpoch) : 0ull;
    if (!cmd->descCache) {
        cmd->descCacheCap = 2048;
        cmd->descCache = (NGDescCacheEnt *)calloc(cmd->descCacheCap, sizeof(NGDescCacheEnt));
        if (!cmd->descCache) { NG_LOG("FATAL desc cache alloc"); abort(); }
    }
    uint32_t mask = cmd->descCacheCap - 1;
    uint64_t serial = set->serial;
    uint32_t version = (uint32_t)set.version;
    uint32_t h = ng_desc_hash(serial, sig, epoch, version, (uint32_t)setBuf) & mask;
    uint32_t gen = cmd->descGen;
    NGDescCacheEnt *e = &cmd->descCache[h];
    uint32_t probes = 0;
    while (e->gen == gen) {
        if (e->serial == serial && e->sig == sig && e->accel == epoch && e->version == version && e->setBuf == (uint32_t)setBuf) {
            atomic_fetch_add(&g_dbg_cachehits, 1);
            return e->addr;
        }
        if (++probes >= cmd->descCacheCap) break;
        h = (h + 1) & mask; e = &cmd->descCache[h];
    }
    uint32_t size = ng_set_size_for_shader(set, si, setIdx);
    if (size > (64u << 20)) { NG_LOG("FATAL argument buffer size %u for set %u too large", size, setIdx); abort(); }
    uint32_t asz = (size + 255u) & ~255u;
    uint64_t addr = 0;
    if (!addr) {
        uint8_t *cpu = NULL;
        addr = [cmd arenaAlloc:asz cpu:&cpu];
        atomic_fetch_add(&g_dbg_cachemiss, 1); atomic_fetch_add(&g_dbg_encodebytes, asz);
        ng_write_encoded_fields(cmd, set, sb, si, setIdx, cpu, size);
    }
    if (probes < cmd->descCacheCap) {
        e->serial = serial; e->sig = sig; e->accel = epoch; e->addr = addr;
        e->version = version; e->setBuf = (uint32_t)setBuf; e->size = size; e->gen = gen;
    }
    return addr;
}
#define NG_LDST(obj, loadOp, storeOp) do { MTLLoadAction _ng_ld; MTLStoreAction _ng_st; ng_load_store((loadOp), (storeOp), &_ng_ld, &_ng_st); (obj).loadAction = _ng_ld; (obj).storeAction = _ng_st; } while (0)
static void ng_attach_tables(NGCommand *cmd, id enc, BOOL render) {
    if (render) {
        [(id<MTL4RenderCommandEncoder>)enc setArgumentTable:cmd.vtable atStages:MTLRenderStageVertex];
        [(id<MTL4RenderCommandEncoder>)enc setArgumentTable:cmd.ftable atStages:MTLRenderStageFragment];
    } else {
        [(id<MTL4ComputeCommandEncoder>)enc setArgumentTable:cmd.ctable];
    }
}
static void ng_begin_encoder_pass(NGCommand *cmd, MTL4RenderPassDescriptor *pass, uint32_t ax, uint32_t ay, uint32_t aw, uint32_t ah, BOOL hasDepth, BOOL hasStencil) {
    if (ng_tr()) {
        NSMutableString *ts = [NSMutableString string];
        for (NSUInteger ci = 0; ci < 8; ci++) { id<MTLTexture> t = pass.colorAttachments[ci].texture; if (!t) continue; MTLClearColor cc = pass.colorAttachments[ci].clearColor; [ts appendFormat:@" c%lu=%p fmt=%lu %lux%lu ld=%lu st=%lu clr=(%.2f,%.2f,%.2f,%.2f)", (unsigned long)ci, (__bridge void *)t, (unsigned long)t.pixelFormat, (unsigned long)t.width, (unsigned long)t.height, (unsigned long)pass.colorAttachments[ci].loadAction, (unsigned long)pass.colorAttachments[ci].storeAction, cc.red, cc.green, cc.blue, cc.alpha]; }
        id<MTLTexture> dt = pass.depthAttachment.texture; if (dt) [ts appendFormat:@" d=%p fmt=%lu %lux%lu ld=%lu dclr=%.3f", (__bridge void *)dt, (unsigned long)dt.pixelFormat, (unsigned long)dt.width, (unsigned long)dt.height, (unsigned long)pass.depthAttachment.loadAction, pass.depthAttachment.clearDepth];
        id<MTLTexture> st = pass.stencilAttachment.texture; if (st) [ts appendFormat:@" s=%p fmt=%lu ld=%lu", (__bridge void *)st, (unsigned long)st.pixelFormat, (unsigned long)pass.stencilAttachment.loadAction];
        NG_TR("PASS cmd=%p area=%u,%u %ux%u%s", cmd, ax, ay, aw, ah, ts.UTF8String);
    }
    [cmd endActiveEncoders];
    uint64_t _bct0 = ng_now_ns();
    if (g_gpu_prof) {
        id<MTLTexture> pt = pass.colorAttachments[0].texture ?: pass.depthAttachment.texture;
        uint64_t tag = ((uint64_t)(uintptr_t)(__bridge void *)pt & ~0xfull) | 1ull;
        char dsc[256]; int dn = snprintf(dsc, sizeof dsc, "R %lux%lu", (unsigned long)pass.renderTargetWidth, (unsigned long)pass.renderTargetHeight);
        for (int ci = 0; ci < 8; ci++) { id<MTLTexture> ct = pass.colorAttachments[ci].texture; if (ct && dn < 200) dn += snprintf(dsc + dn, sizeof dsc - dn, " c%d=%lu", ci, (unsigned long)ct.pixelFormat); }
        if (pass.depthAttachment.texture && dn < 220) dn += snprintf(dsc + dn, sizeof dsc - dn, " d=%lu", (unsigned long)pass.depthAttachment.texture.pixelFormat);
        if (pass.stencilAttachment.texture && dn < 230) dn += snprintf(dsc + dn, sizeof dsc - dn, " s=%lu", (unsigned long)pass.stencilAttachment.texture.pixelFormat);
        ng_gp_reg_desc(tag, @(dsc));
        cmd.profPassTag = tag;
        ng_prof_boundary(cmd, tag);
    }
    id<MTL4RenderCommandEncoder> e = [cmd.cb renderCommandEncoderWithDescriptor:pass];
    NGT_ADD(NG_T_BEGIN_CREATE, ng_now_ns() - _bct0);
    if (!e) { NG_LOG("FATAL render encoder nil"); abort(); }
    [e barrierAfterQueueStages:(MTLStageVertex|MTLStageFragment|MTLStageDispatch|MTLStageBlit|MTLStageAccelerationStructure)
                   beforeStages:(MTLStageVertex|MTLStageFragment)
              visibilityOptions:MTL4VisibilityOptionDevice];
    cmd->asDirty = NO; cmd->asBlasDirty = NO; cmd->encWritesDirty = NO;
    ng_attach_tables(cmd, e, YES);
    [cmd invalidateRenderEncoderState];
    cmd.renderEnc = e; cmd.pass = pass; cmd.passOpen = YES;
    cmd.passHasDepth = hasDepth; cmd.passHasStencil = hasStencil;
    cmd.areaX = ax; cmd.areaY = ay; cmd.areaW = aw ? aw : 1; cmd.areaH = ah ? ah : 1;
    cmd.passW = pass.renderTargetWidth; cmd.passH = pass.renderTargetHeight;
}
static id<MTL4ComputeCommandEncoder> ng_ensure_compute(NGCommand *cmd) {
    if (cmd.computeEnc) return cmd.computeEnc;
    if (cmd.pendingDC.count) ng_dc_flush(cmd);
    if (cmd.renderEnc) { [cmd.renderEnc endEncoding]; cmd.renderEnc = nil; cmd.passOpen = NO; cmd.pass = nil; }
    ng_prof_boundary(cmd, cmd.profCompTag);
    uint64_t _cct0 = ng_now_ns();
    id<MTL4ComputeCommandEncoder> e = [cmd.cb computeCommandEncoder];
    NGT_ADD(NG_T_COMP, ng_now_ns() - _cct0);
    if (!e) { NG_LOG("FATAL compute encoder nil"); abort(); }
    [e barrierAfterQueueStages:(MTLStageVertex|MTLStageFragment|MTLStageDispatch|MTLStageBlit|MTLStageAccelerationStructure)
                  beforeStages:(MTLStageDispatch|MTLStageBlit|MTLStageAccelerationStructure)
             visibilityOptions:MTL4VisibilityOptionDevice];
    cmd->asDirty = NO; cmd->asBlasDirty = NO; cmd->encWritesDirty = NO;
    ng_attach_tables(cmd, e, NO);
    cmd.encCompPipe = nil;
    cmd.computeEnc = e;
    return e;
}
static id<MTL4ComputeCommandEncoder> ng_ensure_compute_tag(NGCommand *cmd, uint64_t tag) {
    if (g_gpu_prof && g_gpu_inenc) {
        if (cmd.computeEnc) {
            if (cmd.profCompTag != tag) { ng_prof_stamp_enc(cmd, tag); cmd.profCompTag = tag; }
            return cmd.computeEnc;
        }
        cmd.profCompTag = tag;
        return ng_ensure_compute(cmd);
    }
    if (g_gpu_prof && g_gpu_split && cmd.computeEnc) {
        [cmd.computeEnc endEncoding];
        cmd.computeEnc = nil;
        cmd.encCompPipe = nil;
        cmd.profCompTag = tag;
    } else if (g_gpu_prof && !cmd.computeEnc) {
        cmd.profCompTag = tag;
    }
    return ng_ensure_compute(cmd);
}
static void ng_clear_compute_encoder(NGCommand *cmd) {
    if (cmd.computeEnc) { [cmd.computeEnc endEncoding]; cmd.computeEnc = nil; }
}

static MTLPrimitiveType ng_prim(VkPrimitiveTopology t) {
    switch (t) {
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST: return MTLPrimitiveTypeTriangle;
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP: return MTLPrimitiveTypeTriangleStrip;
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN: return MTLPrimitiveTypeTriangle;
    case VK_PRIMITIVE_TOPOLOGY_POINT_LIST: return MTLPrimitiveTypePoint;
    case VK_PRIMITIVE_TOPOLOGY_LINE_LIST: return MTLPrimitiveTypeLine;
    case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP: return MTLPrimitiveTypeLineStrip;
    default: return MTLPrimitiveTypeTriangle;
    }
}

static inline void ng_tab_set_addr(NGCommand *cmd, id tab, int kind, uint32_t idx, uint64_t addr) {
    if (idx < 32) {
        uint64_t *arr = kind == 0 ? cmd->tabAddrV : (kind == 1 ? cmd->tabAddrF : cmd->tabAddrC);
        if (arr[idx] == addr) return;
        arr[idx] = addr;
    }
    [tab setAddress:addr atIndex:(NSUInteger)idx];
}
static uint64_t ng_bind_set_for_stage(NGCommand *cmd, NGSetBinding *sb, NGShaderInfo *si, uint32_t s, id<MTL4ArgumentTable> tab, int kind) {
    int32_t buf = si->_setBuf[s];
    if (buf < 0 || buf > 30) return 0;
    if (!si->_setSize[s]) return 0;
    if (!sb || !sb.set) {
        NG_LOG("FATAL missing descriptor set %u for shader %016llx entry=%s (set buffer index=%d)", s,
               (unsigned long long)si.hash64, si.entry.UTF8String, buf);
        abort();
    }
    NGDescriptorSet *set = sb.set;
    BOOL cacheable = (sb->dynValueCount == 0 && set.layout.dynamicCount == 0);
    NGBindCacheEntry *ent = kind == 0 ? &cmd->bindCacheV[s] : (kind == 1 ? &cmd->bindCacheF[s] : &cmd->bindCacheC[s]);
    uint64_t epoch = si->_setHasAccel[s] ? atomic_load(&g_ngAccelEpoch) : 0ull;
    uint64_t addr = 0;
    uint64_t _bt0 = g_dbg_timers ? ng_now_ns() : 0;
    if (cacheable && ent->valid && ent->setPtr == (uint64_t)(uintptr_t)(__bridge void *)set &&
        ent->sig == si->_setSig[s] && ent->version == set.version && ent->accel == epoch) {
        addr = ent->addr;
        if (g_dbg_timers) NGT_ADD(NG_T_BIND_HIT, ng_now_ns() - _bt0);
    } else {
        addr = ng_bind_set_stage(cmd, sb, si, s);
        if (g_dbg_timers) NGT_ADD(NG_T_BIND_MISS, ng_now_ns() - _bt0);
        if (!addr) { NG_LOG("FATAL failed to encode descriptor set %u for shader %016llx", s, (unsigned long long)si.hash64); abort(); }
        if (cacheable) {
            ent->valid = 1; ent->setPtr = (uint64_t)(uintptr_t)(__bridge void *)set; ent->sig = si->_setSig[s];
            ent->version = set.version; ent->accel = epoch; ent->addr = addr;
        }
    }
    ng_tab_set_addr(cmd, tab, kind, (uint32_t)buf, addr);
    return addr;
}
static void ng_mark_push_constant_pointers(NGCommand *cmd) {
    if (cmd.pushScanVersion == cmd.pushVersion) return;
    cmd.pushScanVersion = cmd.pushVersion;
    uint32_t n = cmd.pushHigh;
    if (!n) return;
    if (n > 4096) n = 4096;
    uint32_t nw = (n + 7) >> 3;
    const uint64_t *pw = (const uint64_t *)cmd.pushData.bytes;
    uint64_t lo = atomic_load_explicit(&g_gpuAddrLo, memory_order_relaxed);
    uint64_t hi = atomic_load_explicit(&g_gpuAddrHi, memory_order_relaxed);
    if (lo >= hi) return;
    uint64_t cand[512]; uint32_t nc = 0;
    for (uint32_t i = 0; i < nw; i++) {
        uint64_t v = pw[i];
        if (v >= lo && v < hi) cand[nc++] = v;
    }
    if (!nc) return;
    ng_locks_init();
    void *got[512]; uint32_t ngot = 0;
    [g_ngRangeLock lock];
    if (g_ngMemRanges.count) {
        if (g_ngMemRangesDirty) ng_ranges_rebuild_locked();
        for (uint32_t ci = 0; ci < nc; ci++) {
            uint64_t v = cand[ci];
            BOOL dup = NO;
            if (nc <= 96) { for (uint32_t k = 0; k < ci; k++) if (cand[k] == v) { dup = YES; break; } }
            if (dup) continue;
            int idx = ng_range_find_idx_locked(v);
            if (idx < 0) continue;
            NGRangeObj *r = (__bridge NGRangeObj *)g_ngRangesC[idx].obj;
            id m = r.mtl;
            if (!m) continue;
            void *pm = (__bridge void *)m;
            BOOL seen = NO;
            for (uint32_t g = 0; g < ngot; g++) if (got[g] == pm) { seen = YES; break; }
            if (!seen) { CFRetain(pm); got[ngot++] = pm; }
        }
    }
    [g_ngRangeLock unlock];
    for (uint32_t g = 0; g < ngot; g++) {
        id obj = (__bridge id)got[g];
        [cmd useResident:(id<MTLAllocation>)obj];
        CFRelease(got[g]);
    }
}
static void ng_bind_push_constants(NGCommand *cmd, NGShaderInfo *si, id<MTL4ArgumentTable> tab, int kind) {
    if (si.pushIndex < 0 || si.pushIndex > 30) return;
    uint64_t *pver = kind == 0 ? &cmd->pushKeyVerV : (kind == 1 ? &cmd->pushKeyVerF : &cmd->pushKeyVerC);
    int32_t *pidx = kind == 0 ? &cmd->pushKeyIdxV : (kind == 1 ? &cmd->pushKeyIdxF : &cmd->pushKeyIdxC);
    uint64_t *paddr = kind == 0 ? &cmd->pushKeyAddrV : (kind == 1 ? &cmd->pushKeyAddrF : &cmd->pushKeyAddrC);
    if (*pver == cmd.pushVersion && *pidx == si.pushIndex && *paddr) {
        ng_tab_set_addr(cmd, tab, kind, (uint32_t)si.pushIndex, *paddr);
        return;
    }
    uint64_t _pp0 = g_dbg_timers ? ng_now_ns() : 0;
    ng_mark_push_constant_pointers(cmd);
    if (g_dbg_timers) NGT_ADD(NG_T_PUSH_PTR, ng_now_ns() - _pp0);
    uint64_t pa = cmd->pushArenaAddr;
    if (pa && cmd->pushArenaVer == cmd.pushVersion) {
        // reuse arena copy created for the other stage / earlier bind of same push version
    } else {
        uint64_t _pc0 = g_dbg_timers ? ng_now_ns() : 0;
        uint32_t n = cmd.pushHigh;
        if (n & 15u) n = (n + 15u) & ~15u;
        if (n == 0) n = 16;
        if (n > 4096) n = 4096;
        uint8_t *cpu = NULL;
        pa = [cmd arenaAlloc:n cpu:&cpu];
        memcpy(cpu, cmd.pushData.bytes, n);
        cmd->pushArenaVer = cmd.pushVersion; cmd->pushArenaAddr = pa;
        if (g_dbg_timers) NGT_ADD(NG_T_PUSH_CPY, ng_now_ns() - _pc0);
    }
    *pver = cmd.pushVersion; *pidx = si.pushIndex; *paddr = pa;
    uint64_t _ps0 = g_dbg_timers ? ng_now_ns() : 0;
    ng_tab_set_addr(cmd, tab, kind, (uint32_t)si.pushIndex, pa);
    if (g_dbg_timers) NGT_ADD(NG_T_PUSH_SET, ng_now_ns() - _ps0);
}
static BOOL ng_prepare_gfx_draw(NGCommand *cmd) {
    uint64_t _pt0 = g_dbg_timers ? ng_now_ns() : 0;
    NGPipeline *p = cmd.gfxPipeline;
    id<MTL4RenderCommandEncoder> enc = cmd.renderEnc;
    if (!p || !p.render || p.kind != 2 || !enc) return NO;
    if (p.discard) return NO;
    if (cmd.encPipe != p.render) {
        [enc setRenderPipelineState:p.render];
        [cmd useResident:(id<MTLAllocation>)p.render];
        cmd.encPipe = p.render;
    }
    uint8_t cmpMask = cmd.hasStencilCmp ? cmd.cmpMask : (uint8_t)p.compareMaskDefault;
    uint8_t writeMask = cmd.hasStencilWrite ? cmd.writeMask : (uint8_t)p.writeMaskDefault;
    uint32_t sref = cmd.hasStencilRef ? cmd.stencilRef : p.stencilRefDefault;
    id<MTLDepthStencilState> dssobj = [p dssWithCompare:cmpMask write:writeMask];
    if (cmd.encDSS != dssobj) { [enc setDepthStencilState:dssobj]; cmd.encDSS = dssobj; }
    if (!cmd.encCullValid || cmd.encCull != p.cull) { [enc setCullMode:p.cull]; cmd.encCull = p.cull; cmd.encCullValid = YES; }
    if (!cmd.encWindValid || cmd.encWind != p.winding) { [enc setFrontFacingWinding:p.winding]; cmd.encWind = p.winding; cmd.encWindValid = YES; }
    if (!cmd.encClipValid || cmd.encClip != p.clip) { [enc setDepthClipMode:p.clip]; cmd.encClip = p.clip; cmd.encClipValid = YES; }
    if (!cmd.encFillValid || cmd.encFill != p.fill) { [enc setTriangleFillMode:p.fill]; cmd.encFill = p.fill; cmd.encFillValid = YES; }
    if (p.hasBlendConst) {
        if (!cmd.encBlendValid || cmd.encBlendR != p.blendR || cmd.encBlendG != p.blendG || cmd.encBlendB != p.blendB || cmd.encBlendA != p.blendA) {
            [enc setBlendColorRed:p.blendR green:p.blendG blue:p.blendB alpha:p.blendA];
            cmd.encBlendR = p.blendR; cmd.encBlendG = p.blendG; cmd.encBlendB = p.blendB; cmd.encBlendA = p.blendA; cmd.encBlendValid = YES;
        }
    }
    float bc = p.depthBiasEnable ? (cmd.hasDepthBias ? cmd.dbConst : p.depthBiasConst) : 0.0f;
    float bs = p.depthBiasEnable ? (cmd.hasDepthBias ? cmd.dbSlope : p.depthBiasSlope) : 0.0f;
    float bcl = p.depthBiasEnable ? (cmd.hasDepthBias ? cmd.dbClamp : p.depthBiasClamp) : 0.0f;
    if (!cmd.encBiasValid || cmd.encBiasConst != bc || cmd.encBiasSlope != bs || cmd.encBiasClamp != bcl) {
        [enc setDepthBias:bc slopeScale:bs clamp:bcl];
        cmd.encBiasConst = bc; cmd.encBiasSlope = bs; cmd.encBiasClamp = bcl; cmd.encBiasValid = YES;
    }
    if (p.depthBoundsEnable) {
        if (!cmd.encBoundsValid || cmd.encDepthMin != p.depthMin || cmd.encDepthMax != p.depthMax) {
            [enc setDepthTestMinBound:p.depthMin maxBound:p.depthMax];
            cmd.encDepthMin = p.depthMin; cmd.encDepthMax = p.depthMax; cmd.encBoundsValid = YES;
        }
    }
    if (!cmd.encSrefValid || cmd.encSref != sref) { [enc setStencilReferenceValue:sref]; cmd.encSref = sref; cmd.encSrefValid = YES; }
    MTLViewport vp = cmd.hasViewport ? cmd.viewport : (MTLViewport){cmd.areaX, cmd.areaY, cmd.areaW, cmd.areaH, 0.0, 1.0};
    if (vp.width < 0) vp.width = -vp.width;
    if (vp.height < 0) vp.height = -vp.height;
    if (!cmd.encVpValid || cmd.encVp.originX != vp.originX || cmd.encVp.originY != vp.originY || cmd.encVp.width != vp.width || cmd.encVp.height != vp.height || cmd.encVp.znear != vp.znear || cmd.encVp.zfar != vp.zfar) {
        [enc setViewport:vp]; cmd.encVp = vp; cmd.encVpValid = YES;
    }
    MTLScissorRect sc = cmd.hasScissor ? cmd.scissor : (MTLScissorRect){cmd.areaX, cmd.areaY, cmd.areaW, cmd.areaH};
    int64_t sx = MAX((int64_t)sc.x, 0), sy = MAX((int64_t)sc.y, 0);
    int64_t sw = MIN((int64_t)sc.width, (int64_t)cmd.passW - sx), sh = MIN((int64_t)sc.height, (int64_t)cmd.passH - sy);
    if (sx >= (int64_t)cmd.passW) sx = cmd.passW; if (sy >= (int64_t)cmd.passH) sy = cmd.passH;
    if (sw <= 0 || sh <= 0) return NO;
    MTLScissorRect scf = {(NSUInteger)sx, (NSUInteger)sy, (NSUInteger)sw, (NSUInteger)sh};
    if (!cmd.encScValid || cmd.encSc.x != scf.x || cmd.encSc.y != scf.y || cmd.encSc.width != scf.width || cmd.encSc.height != scf.height) {
        [enc setScissorRect:scf]; cmd.encSc = scf; cmd.encScValid = YES;
    }
    uint64_t _pt1 = g_dbg_timers ? ng_now_ns() : 0; if (g_dbg_timers) NGT_ADD(NG_T_PREP_STATE, _pt1 - _pt0);
    uint32_t vmask = cmd->vbMask;
    while (vmask) {
        unsigned bind = (unsigned)__builtin_ctz(vmask); vmask &= vmask - 1;
        if (bind >= 32) continue;
        NGBuffer *b = (__bridge NGBuffer *)cmd->vbBuf[bind];
        if (!b || !b.bound) { NG_LOG("FATAL vertex buffer binding %u unbound", bind); abort(); }
        uint64_t addr = b.gpuAddress + cmd->vbOff[bind];
        if (bind <= 30 && cmd->lastVBAddr[bind] != addr) {
            [cmd.vtable setAddress:addr atIndex:NG_VB_INDEX(bind)];
            cmd->lastVBAddr[bind] = addr;
        }
    }
    uint64_t _pt2 = g_dbg_timers ? ng_now_ns() : 0; if (g_dbg_timers) NGT_ADD(NG_T_PREP_VB, _pt2 - _pt1);
    NGShaderInfo *sis[2] = {p.vsi, p.fsi};
    id<MTL4ArgumentTable> tabs[2] = {cmd.vtable, cmd.ftable};
    for (int k = 0; k < 2; k++) {
        NGShaderInfo *si = sis[k];
        if (!si) continue;
        for (uint32_t s = 0; s < NG_SETS; s++) {
            if (!si->_setSize[s]) continue;
            NGSetBinding *sb = nil;
            if (s < cmd.gfxSets.count && [cmd.gfxSets[s] isKindOfClass:[NGSetBinding class]]) sb = cmd.gfxSets[s];
            ng_bind_set_for_stage(cmd, sb, si, s, tabs[k], k);
        }
        uint64_t _push0 = g_dbg_timers ? ng_now_ns() : 0;
        ng_bind_push_constants(cmd, si, tabs[k], k);
        if (g_dbg_timers) NGT_ADD(NG_T_PUSH, ng_now_ns() - _push0);
    }
    if (g_dbg_timers) { uint64_t _pt3 = ng_now_ns(); NGT_ADD(NG_T_PREP_BIND, _pt3 - _pt2); NGT_ADD(NG_T_PREP, _pt3 - _pt0); }
    return YES;
}
static BOOL ng_prepare_compute_dispatch(NGCommand *cmd) {
    NGPipeline *p = cmd.compPipeline;
    if (!p || !p.compute || p.kind != 1 || !p.csi) {
        NG_LOG("FATAL compute dispatch without valid compute pipeline (p=%p kind=%u)", p, p ? p.kind : 0u);
        abort();
    }
    NGShaderInfo *si = p.csi;
    if (g_gpu_prof) {
        uint64_t ctag = ((si.hash64 & 0xffffffffull) << 8) | 0x3ull;
        ng_gp_reg_desc(ctag, [NSString stringWithFormat:@"C %s %08llx", si.entry.UTF8String, (unsigned long long)(si.hash64 & 0xffffffffull)]);
        if (cmd.computeEnc) {
            if (g_gpu_inenc) {
                if (cmd.profCompTag != ctag) { ng_prof_stamp_enc(cmd, ctag); cmd.profCompTag = ctag; }
            } else if (g_gpu_split && cmd.profCompTag != ctag) {
                [cmd.computeEnc endEncoding];
                cmd.computeEnc = nil;
                cmd.encCompPipe = nil;
                cmd.profCompTag = ctag;
            }
        } else {
            cmd.profCompTag = ctag;
        }
    }
    id<MTL4ComputeCommandEncoder> enc = ng_ensure_compute(cmd);
    if (cmd->asDirty) {
        [enc barrierAfterEncoderStages:MTLStageAccelerationStructure
                    beforeEncoderStages:(MTLStageDispatch | MTLStageBlit)
                      visibilityOptions:MTL4VisibilityOptionDevice];
        cmd->asDirty = NO; cmd->asBlasDirty = NO;
    }
    if (cmd.encCompPipe != p.compute) {
        [enc setComputePipelineState:p.compute];
        [cmd useResident:(id<MTLAllocation>)p.compute];
        cmd.encCompPipe = p.compute;
    }
    for (uint32_t s = 0; s < NG_SETS; s++) {
        if (!si->_setSize[s]) continue;
        NGSetBinding *sb = nil;
        if (s < cmd.compSets.count && [cmd.compSets[s] isKindOfClass:[NGSetBinding class]]) sb = cmd.compSets[s];
        ng_bind_set_for_stage(cmd, sb, si, s, cmd.ctable, 2);
    }
    ng_bind_push_constants(cmd, si, cmd.ctable, 2);
    cmd->encWritesDirty = YES;
    return YES;
}

// ---------------------------------------------------------------------------
// Pipelines, render passes, descriptor updates, submission
// ---------------------------------------------------------------------------
static void ng_dss_from_vk(NGPipeline *p, const VkPipelineDepthStencilStateCreateInfo *ds, NGDevice *dev) {
    if (!ds) { p.dsDesc = nil; return; }
    MTLDepthStencilDescriptor *d = [MTLDepthStencilDescriptor new];
    d.depthCompareFunction = ds->depthTestEnable ? ng_cmp(ds->depthCompareOp) : MTLCompareFunctionAlways;
    d.depthWriteEnabled = ds->depthWriteEnable ? YES : NO;
    if (ds->stencilTestEnable) {
        MTLStencilDescriptor *f = [MTLStencilDescriptor new];
        f.stencilCompareFunction = ng_cmp(ds->front.compareOp);
        f.stencilFailureOperation = ng_sop(ds->front.failOp);
        f.depthFailureOperation = ng_sop(ds->front.depthFailOp);
        f.depthStencilPassOperation = ng_sop(ds->front.passOp);
        f.readMask = ds->front.compareMask; f.writeMask = ds->front.writeMask;
        MTLStencilDescriptor *b = [f copy];
        b.stencilCompareFunction = ng_cmp(ds->back.compareOp);
        b.stencilFailureOperation = ng_sop(ds->back.failOp);
        b.depthFailureOperation = ng_sop(ds->back.depthFailOp);
        b.depthStencilPassOperation = ng_sop(ds->back.passOp);
        b.readMask = ds->back.compareMask; b.writeMask = ds->back.writeMask;
        d.frontFaceStencil = f; d.backFaceStencil = b;
    }
    p.dsDesc = d;
}
static NGPipeline *ng_create_gfx_pipeline(NGDevice *dev, const VkGraphicsPipelineCreateInfo *ci, NGDescriptorLayout *dummy) {
    (void)dummy;
    NGPipeline *p = [NGPipeline new]; p.device = dev; p.kind = 2;
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.rasterSampleCount = 1;
    d.supportIndirectCommandBuffers = YES;
    const VkPipelineShaderStageCreateInfo *vs = NULL, *fs = NULL;
    for (uint32_t i = 0; i < ci->stageCount; i++) {
        const VkPipelineShaderStageCreateInfo *st = &ci->pStages[i];
        NGShader *sh = (__bridge NGShader *)(void *)(uintptr_t)st->module;
        if (!sh) continue;
        NGShaderInfo *si = ng_shader_info(sh.hash64);
        if (!si) { NG_LOG("FATAL missing manifest shader hash=%016llx stage=0x%x", sh.hash64, st->stage); abort(); }
        if (st->stage == VK_SHADER_STAGE_VERTEX_BIT) { vs = st; p.vsi = si; d.vertexFunction = ng_function(si); }
        else if (st->stage == VK_SHADER_STAGE_FRAGMENT_BIT) { fs = st; p.fsi = si; d.fragmentFunction = ng_function(si); }
        else { NG_LOG("FATAL unsupported graphics stage 0x%x shader=%016llx", st->stage, sh.hash64); abort(); }
    }
    (void)vs; (void)fs;
    if (!p.vsi) { NG_LOG("FATAL graphics pipeline without vertex stage"); abort(); }
    // color formats
    uint32_t colorCount = 0;
    VkFormat colorFmts[8] = {0};
    VkFormat depthFmt = VK_FORMAT_UNDEFINED, stencilFmt = VK_FORMAT_UNDEFINED;
    if (ci->renderPass != VK_NULL_HANDLE) {
        NGRenderPass *rp = (__bridge NGRenderPass *)(void *)(uintptr_t)ci->renderPass;
        uint32_t sp = ci->subpass;
        if (sp < rp.subpassCount) {
            NSMutableArray *refs = rp.colorRefs[sp];
            colorCount = (uint32_t)refs.count;
            for (uint32_t i = 0; i < colorCount && i < 8; i++) {
                VkAttachmentReference r; [refs[i] getValue:&r];
                if (r.attachment != VK_ATTACHMENT_UNUSED && r.attachment < rp.attachments.count) {
                    VkAttachmentDescription ad; [rp.attachments[r.attachment] getValue:&ad]; colorFmts[i] = ad.format;
                }
            }
            VkAttachmentReference dr; [rp.depthRefs getBytes:&dr range:NSMakeRange(sp * sizeof(dr), sizeof(dr))];
            if (dr.attachment != VK_ATTACHMENT_UNUSED && dr.attachment < rp.attachments.count) {
                VkAttachmentDescription ad; [rp.attachments[dr.attachment] getValue:&ad];
                depthFmt = ad.format; if (ng_has_stencil_fmt(ad.format)) stencilFmt = ad.format;
            }
        }
    } else {
        for (const VkBaseInStructure *nx = ci->pNext; nx; nx = nx->pNext) {
            if (nx->sType == VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO) {
                const VkPipelineRenderingCreateInfo *ri = (const void *)nx;
                colorCount = MIN(ri->colorAttachmentCount, 8u);
                for (uint32_t i = 0; i < colorCount; i++) colorFmts[i] = ri->pColorAttachmentFormats ? ri->pColorAttachmentFormats[i] : VK_FORMAT_UNDEFINED;
                depthFmt = ri->depthAttachmentFormat; stencilFmt = ri->stencilAttachmentFormat;
                break;
            }
        }
    }
    const VkPipelineColorBlendStateCreateInfo *cb = ci->pColorBlendState;
    if (cb && cb->attachmentCount > colorCount && colorCount == 0) colorCount = MIN(cb->attachmentCount, 8u);
    p.colorCount = colorCount;
    for (uint32_t i = 0; i < colorCount; i++) {
        MTLRenderPipelineColorAttachmentDescriptor *ca = d.colorAttachments[i];
        VkFormat f = colorFmts[i];
        if (f == VK_FORMAT_UNDEFINED) { ca.pixelFormat = MTLPixelFormatInvalid; continue; }
        MTLPixelFormat pf = ng_pf(f);
        if (pf == MTLPixelFormatInvalid) { NG_LOG("FATAL pipeline color format %d unsupported", f); abort(); }
        ca.pixelFormat = pf;
        ca.writeMask = MTLColorWriteMaskAll;
        if (cb && i < cb->attachmentCount) {
            const VkPipelineColorBlendAttachmentState *b = &cb->pAttachments[i];
            ca.writeMask = ng_mask_from_flags(b->colorWriteMask);
            if (pf == MTLPixelFormatRGB9E5Float)
                ca.writeMask = b->colorWriteMask ? MTLColorWriteMaskAll : MTLColorWriteMaskNone;
            ca.blendingEnabled = b->blendEnable ? YES : NO;
            if (b->blendEnable) {
                ca.sourceRGBBlendFactor = ng_bf(b->srcColorBlendFactor); ca.destinationRGBBlendFactor = ng_bf(b->dstColorBlendFactor);
                ca.rgbBlendOperation = ng_bo(b->colorBlendOp);
                ca.sourceAlphaBlendFactor = ng_bf(b->srcAlphaBlendFactor); ca.destinationAlphaBlendFactor = ng_bf(b->dstAlphaBlendFactor);
                ca.alphaBlendOperation = ng_bo(b->alphaBlendOp);
            }
        }
    }
    if (cb && cb->logicOpEnable) { NG_LOG("WARN logicOp enabled ignored"); }
    if (cb) {
        p.blendR = cb->blendConstants[0]; p.blendG = cb->blendConstants[1]; p.blendB = cb->blendConstants[2]; p.blendA = cb->blendConstants[3];
        p.hasBlendConst = 1;
    }
    if (depthFmt != VK_FORMAT_UNDEFINED) d.depthAttachmentPixelFormat = ng_pf(depthFmt);
    if (stencilFmt != VK_FORMAT_UNDEFINED) d.stencilAttachmentPixelFormat = ng_pf(stencilFmt);
    // vertex input
    const VkPipelineVertexInputStateCreateInfo *vi = ci->pVertexInputState;
    if (vi && (vi->vertexAttributeDescriptionCount || vi->vertexBindingDescriptionCount)) {
        MTLVertexDescriptor *vd = [MTLVertexDescriptor vertexDescriptor];
        for (uint32_t i = 0; i < vi->vertexAttributeDescriptionCount; i++) {
            const VkVertexInputAttributeDescription *a = &vi->pVertexAttributeDescriptions[i];
            MTLVertexFormat f = ng_vf(a->format);
            if (f == MTLVertexFormatInvalid) { NG_LOG("FATAL vertex format %d unsupported", a->format); abort(); }
            vd.attributes[a->location].format = f;
            vd.attributes[a->location].offset = a->offset;
            vd.attributes[a->location].bufferIndex = NG_VB_INDEX(a->binding);
        }
        for (uint32_t i = 0; i < vi->vertexBindingDescriptionCount; i++) {
            const VkVertexInputBindingDescription *b = &vi->pVertexBindingDescriptions[i];
            MTLVertexBufferLayoutDescriptor *l = vd.layouts[NG_VB_INDEX(b->binding)];
            l.stride = b->stride ? b->stride : 4;
            l.stepFunction = b->inputRate == VK_VERTEX_INPUT_RATE_INSTANCE ? MTLVertexStepFunctionPerInstance : MTLVertexStepFunctionPerVertex;
            l.stepRate = 1;
        }
        d.vertexDescriptor = vd;
    }
    const VkPipelineInputAssemblyStateCreateInfo *ia = ci->pInputAssemblyState;
    p.prim = ng_prim(ia ? ia->topology : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
    const VkPipelineRasterizationStateCreateInfo *rs = ci->pRasterizationState;
    if (rs) {
        p.discard = rs->rasterizerDiscardEnable ? YES : NO;
        p.cull = rs->cullMode == VK_CULL_MODE_FRONT_BIT ? MTLCullModeFront : (rs->cullMode == VK_CULL_MODE_BACK_BIT ? MTLCullModeBack : MTLCullModeNone);
        p.winding = rs->frontFace == VK_FRONT_FACE_COUNTER_CLOCKWISE ? MTLWindingCounterClockwise : MTLWindingClockwise;
        p.clip = rs->depthClampEnable ? MTLDepthClipModeClamp : MTLDepthClipModeClip;
        p.fill = rs->polygonMode == VK_POLYGON_MODE_LINE ? MTLTriangleFillModeLines : MTLTriangleFillModeFill;
        p.depthBiasEnable = rs->depthBiasEnable ? YES : NO;
        p.depthBiasConst = rs->depthBiasConstantFactor; p.depthBiasSlope = rs->depthBiasSlopeFactor; p.depthBiasClamp = rs->depthBiasClamp;
    } else { p.cull = MTLCullModeNone; p.winding = MTLWindingClockwise; p.clip = MTLDepthClipModeClip; p.fill = MTLTriangleFillModeFill; }
    const VkPipelineMultisampleStateCreateInfo *ms = ci->pMultisampleState;
    if (ms && ms->rasterizationSamples > 1) { NG_LOG("FATAL pipeline MSAA samples=%u not supported", (unsigned)ms->rasterizationSamples); abort(); }
    const VkPipelineDepthStencilStateCreateInfo *ds = ci->pDepthStencilState;
    ng_dss_from_vk(p, ds, dev);
    if (ds) {
        p.depthBoundsEnable = NO; // Apple Metal device reports depthBounds feature false; Vulkan pipeline state ignored
        p.depthMin = ds->minDepthBounds; p.depthMax = ds->maxDepthBounds;
        p.compareMaskDefault = ds->front.compareMask; p.writeMaskDefault = ds->front.writeMask; p.stencilRefDefault = ds->front.reference;
    }
    static _Atomic int vilog;
    if (vi && atomic_fetch_add(&vilog, 1) < 4) {
        NG_LOG("GFX vertex input: %u attrs, %u bindings", vi->vertexAttributeDescriptionCount, vi->vertexBindingDescriptionCount);
        for (uint32_t i = 0; i < vi->vertexAttributeDescriptionCount; i++) {
            const VkVertexInputAttributeDescription *a = &vi->pVertexAttributeDescriptions[i];
            NG_LOG("  attr loc=%u bind=%u fmt=%d off=%u", a->location, a->binding, (int)a->format, a->offset);
        }
        for (uint32_t i = 0; i < vi->vertexBindingDescriptionCount; i++) {
            const VkVertexInputBindingDescription *b = &vi->pVertexBindingDescriptions[i];
            NG_LOG("  vbind bind=%u stride=%u rate=%d", b->binding, b->stride, (int)b->inputRate);
        }
    }
    NSError *e = nil;
    p.render = [dev.dev newRenderPipelineStateWithDescriptor:d error:&e];
    if (!p.render) { NG_LOG("FATAL graphics pipeline create: %s", e.localizedDescription.UTF8String ?: "error"); abort(); }
    static _Atomic int plog;
    if (atomic_fetch_add(&plog, 1) < 16) {
        uint32_t wm = 0; BOOL be = NO;
        if (cb && cb->attachmentCount) { wm = cb->pAttachments[0].colorWriteMask; be = cb->pAttachments[0].blendEnable; }
        const VkPipelineColorBlendAttachmentState *ba = (cb && cb->attachmentCount) ? &cb->pAttachments[0] : NULL;
        NG_LOG("GFX pipeline #%d ptr=%p vs=%016llx fs=%016llx colors=%u fmt0=%d depthFmt=%d stencilFmt=%d cull=%d winding=%d prim=%d depthTest=%d depthWrite=%d writeMask=0x%x blend=%d src=(%d,%d,%d) dst=(%d,%d,%d) ops=(%d,%d) sampleCount=%u pass=%llx",
            atomic_load(&plog), p, p.vsi ? (unsigned long long)p.vsi.hash64 : 0ull, p.fsi ? (unsigned long long)p.fsi.hash64 : 0ull, colorCount, (int)colorFmts[0], (int)depthFmt, (int)stencilFmt,
            (int)p.cull, (int)p.winding, (int)p.prim, ds ? (int)ds->depthTestEnable : -1, ds ? (int)ds->depthWriteEnable : -1, wm, (int)be,
            ba?ba->srcColorBlendFactor:0, ba?ba->dstColorBlendFactor:0, ba?ba->srcAlphaBlendFactor:0, ba?ba->dstColorBlendFactor:0, ba?ba->srcAlphaBlendFactor:0, ba?ba->dstAlphaBlendFactor:0,
            ba?ba->colorBlendOp:0, ba?ba->alphaBlendOp:0, ms ? ms->rasterizationSamples : 1, (unsigned long long)(uintptr_t)ci->renderPass);
    }
    atomic_fetch_add(&g_st_bind_pipe, 0);
    [dev addResident:(id<MTLAllocation>)p.render];
    return p;
}
static NGPipeline *ng_create_compute_pipeline(NGDevice *dev, const VkComputePipelineCreateInfo *ci) {
    NGPipeline *p = [NGPipeline new]; p.device = dev; p.kind = 1;
    NGShader *sh = (__bridge NGShader *)(void *)(uintptr_t)ci->stage.module;
    NGShaderInfo *si = sh ? ng_shader_info(sh.hash64) : nil;
    if (!si) { NG_LOG("FATAL compute shader missing manifest hash=%016llx", sh ? sh.hash64 : 0ull); abort(); }
    p.csi = si;
    id<MTLFunction> fn = ng_function(si);
    @synchronized (dev.computeStates) {
        id<MTLComputePipelineState> st = dev.computeStates[@(si.hash64)];
        if (!st) {
            NSError *e = nil;
            st = [dev.dev newComputePipelineStateWithFunction:fn error:&e];
            if (!st) { NG_LOG("FATAL compute pipeline create: %s", e.localizedDescription.UTF8String ?: "error"); abort(); }
            dev.computeStates[@(si.hash64)] = st;
            [dev addResident:(id<MTLAllocation>)st];
        }
        p.compute = st;
    }
    return p;
}
static void ng_begin_dynamic_rendering(NGCommand *cmd, const VkRenderingInfo *ri) {
    MTL4RenderPassDescriptor *pass = [MTL4RenderPassDescriptor new];
    uint32_t w = 0, h = 0;
    for (uint32_t i = 0; i < ri->colorAttachmentCount && i < 8; i++) {
        const VkRenderingAttachmentInfo *ai = &ri->pColorAttachments[i];
        if (!ai->imageView) continue; // unused dynamic-rendering attachment slot
        NGImageView *v = ng_view((uint64_t)(uintptr_t)ai->imageView);
        if (!v || !v.mtl) {
            static _Atomic int vwarn;
            if (atomic_fetch_add(&vwarn, 1) < 8) NG_LOG("WARN beginRendering invalid color view %u handle=0x%llx colorCount=%u", i, (unsigned long long)(uintptr_t)ai->imageView, ri->colorAttachmentCount);
            continue;
        }
        ng_mark_view_resident(cmd, v);
        MTLRenderPassColorAttachmentDescriptor *a = pass.colorAttachments[i];
        a.texture = v.mtl;
        NG_LDST(a, ai->loadOp, ai->storeOp);
        if (ai->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) a.clearColor = MTLClearColorMake(ai->clearValue.color.float32[0], ai->clearValue.color.float32[1], ai->clearValue.color.float32[2], ai->clearValue.color.float32[3]);
        if (ai->resolveMode != VK_RESOLVE_MODE_NONE && ai->resolveImageView) { NG_LOG("WARN dynamic rendering resolve unsupported"); }
        if (!w) { w = (uint32_t)v.mtl.width; h = (uint32_t)v.mtl.height; }
    }
    BOOL hasDepth = NO, hasStencil = NO;
    if (ri->pDepthAttachment && ri->pDepthAttachment->imageView) {
        NGImageView *v = ng_view((uint64_t)(uintptr_t)ri->pDepthAttachment->imageView);
        if (!v || !v.mtl) { NG_LOG("FATAL beginRendering missing depth view"); abort(); }
        ng_mark_view_resident(cmd, v);
        MTLRenderPassDepthAttachmentDescriptor *a = pass.depthAttachment;
        a.texture = v.mtl; NG_LDST(a, ri->pDepthAttachment->loadOp, ri->pDepthAttachment->storeOp);
        if (ri->pDepthAttachment->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) a.clearDepth = ri->pDepthAttachment->clearValue.depthStencil.depth;
        if (!w) { w = (uint32_t)v.mtl.width; h = (uint32_t)v.mtl.height; }
        hasDepth = YES;
        if (ng_has_stencil_fmt(v.image.ci.format)) {
            MTLRenderPassStencilAttachmentDescriptor *sa = pass.stencilAttachment;
            sa.texture = v.mtl;
            const VkRenderingAttachmentInfo *si = ri->pStencilAttachment && ri->pStencilAttachment->imageView ? ri->pStencilAttachment : ri->pDepthAttachment;
            NG_LDST(sa, si->loadOp, si->storeOp);
            if (si->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) sa.clearStencil = si->clearValue.depthStencil.stencil & 0xff;
            hasStencil = YES;
        }
    } else if (ri->pStencilAttachment && ri->pStencilAttachment->imageView) {
        NGImageView *v = ng_view((uint64_t)(uintptr_t)ri->pStencilAttachment->imageView);
        if (v && v.mtl) {
            ng_mark_view_resident(cmd, v);
            MTLRenderPassStencilAttachmentDescriptor *sa = pass.stencilAttachment; sa.texture = v.mtl;
            NG_LDST(sa, ri->pStencilAttachment->loadOp, ri->pStencilAttachment->storeOp);
            if (ri->pStencilAttachment->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) sa.clearStencil = ri->pStencilAttachment->clearValue.depthStencil.stencil & 0xff;
            hasStencil = YES;
        }
    }
    if (!w || !h) { w = ri->renderArea.extent.width; h = ri->renderArea.extent.height; }
    pass.renderTargetWidth = w; pass.renderTargetHeight = h; pass.defaultRasterSampleCount = 1;
    if (ri->layerCount > 1) pass.renderTargetArrayLength = ri->layerCount - 1;
    ng_begin_encoder_pass(cmd, pass, ri->renderArea.offset.x, ri->renderArea.offset.y,
                          ri->renderArea.extent.width, ri->renderArea.extent.height, hasDepth, hasStencil);
}
static void ng_begin_legacy_renderpass(NGCommand *cmd, const VkRenderPassBeginInfo *bi) {
    NGRenderPass *rp = (__bridge NGRenderPass *)(void *)(uintptr_t)bi->renderPass;
    NGFramebuffer *fb = (__bridge NGFramebuffer *)(void *)(uintptr_t)bi->framebuffer;
    if (!rp || !fb) { NG_LOG("FATAL beginRenderPass missing objects"); abort(); }
    MTL4RenderPassDescriptor *pass = [MTL4RenderPassDescriptor new];
    VkRenderPassCreateInfo rpi = rp.info;
    uint32_t sp = 0;
    NSMutableArray *refs = rp.colorRefs[sp];
    for (uint32_t i = 0; i < refs.count && i < 8; i++) {
        VkAttachmentReference r; [refs[i] getValue:&r];
        if (r.attachment == VK_ATTACHMENT_UNUSED) continue;
        VkAttachmentDescription ad; [rp.attachments[r.attachment] getValue:&ad];
        NGImageView *v = ng_view(fb.attachments[r.attachment].unsignedLongLongValue);
        if (!v || !v.mtl) { NG_LOG("FATAL framebuffer attachment %u missing view=%p mtl=%p swapOwned=%d imgMtl=%p bound=%d fmt=%d imgHandle=0x%llx", r.attachment, v, v ? (__bridge void *)v.mtl : NULL, v ? (int)v.image.swapchainOwned : -1, v ? (__bridge void *)v.image.mtl : NULL, v ? (int)v.image.bound : -1, v ? (int)v.ci.format : -1, v ? (unsigned long long)v.imageHandle : 0ull); abort(); }
        ng_mark_view_resident(cmd, v);
        MTLRenderPassColorAttachmentDescriptor *a = pass.colorAttachments[i];
        a.texture = v.mtl;
        NG_LDST(a, ad.loadOp, ad.storeOp);
        if (ad.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) {
            VkClearValue cv = {{0}};
            if (r.attachment < bi->clearValueCount && bi->pClearValues) cv = bi->pClearValues[r.attachment];
            a.clearColor = MTLClearColorMake(cv.color.float32[0], cv.color.float32[1], cv.color.float32[2], cv.color.float32[3]);
        }
    }
    BOOL hasDepth = NO, hasStencil = NO;
    VkAttachmentReference dr; [rp.depthRefs getBytes:&dr range:NSMakeRange(sp * sizeof(dr), sizeof(dr))];
    if (dr.attachment != VK_ATTACHMENT_UNUSED && dr.attachment < fb.attachments.count) {
        VkAttachmentDescription ad; [rp.attachments[dr.attachment] getValue:&ad];
        NGImageView *v = ng_view(fb.attachments[dr.attachment].unsignedLongLongValue);
        if (v && v.mtl) {
            ng_mark_view_resident(cmd, v);
            MTLRenderPassDepthAttachmentDescriptor *a = pass.depthAttachment;
            a.texture = v.mtl; NG_LDST(a, ad.loadOp, ad.storeOp);
            VkClearValue cv = {{0}};
            if (dr.attachment < bi->clearValueCount && bi->pClearValues) cv = bi->pClearValues[dr.attachment];
            if (ad.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) a.clearDepth = cv.depthStencil.depth;
            hasDepth = YES;
            if (ng_has_stencil_fmt(ad.format)) {
                MTLRenderPassStencilAttachmentDescriptor *sa = pass.stencilAttachment;
                sa.texture = v.mtl; NG_LDST(sa, ad.stencilLoadOp, ad.stencilStoreOp);
                if (ad.stencilLoadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) sa.clearStencil = cv.depthStencil.stencil & 0xff;
                hasStencil = YES;
            }
        }
    }
    pass.renderTargetWidth = fb.width; pass.renderTargetHeight = fb.height; pass.defaultRasterSampleCount = 1;
    if (fb.layers > 1) pass.renderTargetArrayLength = fb.layers - 1;
    ng_begin_encoder_pass(cmd, pass, bi->renderArea.offset.x, bi->renderArea.offset.y,
                          bi->renderArea.extent.width, bi->renderArea.extent.height, hasDepth, hasStencil);
}
static void ng_destroy_obj(id obj, NGDevice *dev) {
    if (!obj) return;
    if ([obj isKindOfClass:[NGMemory class]]) {
        NGMemory *m = obj;
        if (m.mtl) {
            if (m.metalBytes) atomic_fetch_sub(&g_dbg_live_mtl_buf_bytes, m.metalBytes);
            [dev removeResidentLater:m.mtl];
            m.mtl = nil; m.metalBytes = 0;
        }
    } else if ([obj isKindOfClass:[NGImage class]]) {
        NGImage *im = obj;
        if (im.mtl && !im.swapchainOwned && !im.heap) [dev removeResidentLater:im.mtl];
        if (im.logicalBytes) {
            uint32_t fi = (uint32_t)im.ci.format;
            if (fi < NG_IMG_HIST_N) { uint64_t hv = atomic_load(&g_img_hist_bytes[fi]); uint64_t sub = MIN(hv, (uint64_t)im.logicalBytes); if (sub) atomic_fetch_sub(&g_img_hist_bytes[fi], sub); if (atomic_load(&g_img_hist_count[fi])) atomic_fetch_sub(&g_img_hist_count[fi], 1); }
            atomic_fetch_sub(&g_dbg_img_logical_live_bytes, im.logicalBytes);
            im.logicalBytes = 0;
        }
        if (im.allocBytes) {
            atomic_fetch_sub(&g_dbg_live_img_bytes, im.allocBytes);
            atomic_fetch_sub(&g_dbg_live_img_standalone_bytes, im.allocBytes);
            atomic_fetch_sub(&g_dbg_live_img_count, 1);
            atomic_fetch_add(&g_dbg_img_destroyed, 1);
            im.allocBytes = 0;
        } else if (im.heap) {
            atomic_fetch_sub(&g_dbg_live_img_count, 1);
            atomic_fetch_add(&g_dbg_img_destroyed, 1);
        }
        im.heap = nil; im.mtl = nil;
    }
}

// ---------------------------------------------------------------------------
// Descriptor / pipeline / render-pass helpers
// ---------------------------------------------------------------------------
static NGDescriptorLayout *ng_dl(uint64_t h) { return h ? (__bridge NGDescriptorLayout *)(void *)(uintptr_t)h : nil; }
static NGPipelineLayout *ng_pl(uint64_t h) { return h ? (__bridge NGPipelineLayout *)(void *)(uintptr_t)h : nil; }
static NGShaderInfo *ng_si_from_module(uint64_t mod) {
    NGShader *sh = mod ? (__bridge NGShader *)(void *)(uintptr_t)mod : nil;
    return sh ? ng_shader_info(sh.hash64) : nil;
}
static void ng_slot_mark_resident(NGSlot *sl) {
    if (!sl || !g_ng_dev) return;
    switch (sl->type) {
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC: case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
        NGBuffer *b = NG_OBJ(NGBuffer, sl->buffer);
        if (b) { if (b.mtl) [g_ng_dev useResident:b.mtl]; else b.wantResident = YES; }
        break;
    }
    case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
    case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
    case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: {
        NGImageView *v = NG_OBJ(NGImageView, sl->imageView);
        if (v) ng_dev_use_view_alloc(g_ng_dev, v);
        break;
    }
    case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR: {
        uint64_t ah = sl->accel;
        if (ah) {
            [g_ngResLock lock];
            if (ng_ps_has(&g_liveAccels, (uintptr_t)ah)) {
                NGAccel *a = (__bridge NGAccel *)(void *)(uintptr_t)ah;
                id<MTLBuffer> meta = a.meta;
                if (meta) [g_ng_dev useResident:(id<MTLAllocation>)meta];
            }
            [g_ngResLock unlock];
        }
        break;
    }
    default: break;
    }
}
static void ng_batch_append_alloc(id __unsafe_unretained **objs, NSUInteger *on, NSUInteger *oc,
                                  id __unsafe_unretained *stackObjs, id __unsafe_unretained o) {
    if (!o) return;
    if (*on == *oc) {
        NSUInteger nc = *oc * 2;
        id __unsafe_unretained *nb = (id __unsafe_unretained *)malloc(nc * sizeof(id));
        if (!nb) abort();
        memcpy(nb, *objs, *on * sizeof(id));
        if (*objs != stackObjs) free((void *)*objs);
        *objs = nb; *oc = nc;
    }
    (*objs)[(*on)++] = o;
}
static void ng_batch_append_view_alloc(id __unsafe_unretained **objs, NSUInteger *on, NSUInteger *oc,
                                       id __unsafe_unretained *stackObjs, NGImageView *v) {
    if (!v) return;
    NGImage *im = v.image;
    if (im && im.heap) { ng_batch_append_alloc(objs, on, oc, stackObjs, im.heap); return; }
    ng_batch_append_alloc(objs, on, oc, stackObjs, v.mtl);
    if (im) ng_batch_append_alloc(objs, on, oc, stackObjs, im.mtl);
}
static void ng_apply_set_slot(CPU *c, NGDescriptorSet *set, const VkWriteDescriptorSet *w, uint32_t i, const VkAccelerationStructureKHR *asList) {
    NGSlot *sl = ng_slot_at(set, w->dstBinding, w->dstArrayElement + i);
    if (!sl) return;
    sl->type = w->descriptorType;
    sl->initialized = 1;
    switch (w->descriptorType) {
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC: case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
        if (w->pBufferInfo) { VkDescriptorBufferInfo bi = w->pBufferInfo[i]; sl->buffer = (uint64_t)(uintptr_t)bi.buffer; sl->offset = bi.offset; sl->range = bi.range; }
        break;
    case VK_DESCRIPTOR_TYPE_SAMPLER:
        if (w->pImageInfo) sl->sampler = (uint64_t)(uintptr_t)w->pImageInfo[i].sampler;
        break;
    case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
        if (w->pImageInfo) { sl->imageView = (uint64_t)(uintptr_t)w->pImageInfo[i].imageView; sl->sampler = (uint64_t)(uintptr_t)w->pImageInfo[i].sampler; }
        break;
    case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
        if (w->pImageInfo) sl->imageView = (uint64_t)(uintptr_t)w->pImageInfo[i].imageView;
        break;
    case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER: case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
        if (w->pTexelBufferView) sl->texel = (uint64_t)(uintptr_t)w->pTexelBufferView[i];
        break;
    case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
        if (asList) sl->accel = (uint64_t)(uintptr_t)asList[i];
        break;
    default: break;
    }
    ng_slot_mark_resident(sl);
    (void)c;
}
static VkResult ng_alloc_sets(NGDescriptorPool *pool, NGDescriptorLayout *layout, const VkDescriptorSetVariableDescriptorCountAllocateInfo *var, uint32_t varIndex, VkDescriptorSet *out) {
    if (pool.sets.count >= pool.maxSets) return VK_ERROR_OUT_OF_POOL_MEMORY;
    NGDescriptorSet *set = nil;
    if (!var && pool.freeByLayout) {
        NSNumber *lk = @((uintptr_t)(__bridge void *)layout);
        NSMutableArray<NGDescriptorSet *> *lst = pool.freeByLayout[lk];
        if (lst.count) { set = lst.lastObject; [lst removeLastObject]; if (!lst.count) [pool.freeByLayout removeObjectForKey:lk]; }
    }
    if (set) {
        set.pool = pool;
        set.freed = NO;
        set.version++;
        set->serial = atomic_fetch_add(&g_descSetSerial, 1);
        ng_drop_set_cache(set);
        set.hasSwapView = NO;
        if (set.slots.length) memset(set.slots.mutableBytes, 0, set.slots.length);
        set.contentH1 = ng_mix64(0xcbf29ce484222325ull, (uint64_t)(uintptr_t)(__bridge void *)layout);
        set.contentH2 = ng_mix64(0x84222325cbf29ce4ull, (uint64_t)(uintptr_t)(__bridge void *)layout);
        for (NGSetBindingInfo *bi2 in set.infos) {
            bi2->bh1 = ng_mix64(0xcbf29ce484222325ull, bi2.binding); bi2->bh2 = ng_mix64(0x84222325cbf29ce4ull, bi2.binding);
            bi2->hasSwapView = NO;
        }
        [pool.sets addObject:set];
        if (!set.token) set.token = ng_tok(set);
        *out = (VkDescriptorSet)(uintptr_t)set.token;
        return VK_SUCCESS;
    }
    set = [NGDescriptorSet new];
    set->serial = atomic_fetch_add(&g_descSetSerial, 1);
    set.pool = pool; set.layout = layout; set.infos = [NSMutableArray new];
    uint32_t base = 0, maxB = 0;
    NSArray *bindings = layout.bindings;
    for (uint32_t i = 0; i < bindings.count; i++) {
        VkDescriptorSetLayoutBinding b; [bindings[i] getValue:&b];
        NSNumber *fl = layout.flags[i];
        uint32_t count = b.descriptorCount;
        if ((fl.unsignedIntValue & VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) && var && varIndex < var->descriptorSetCount) count = var->pDescriptorCounts[varIndex];
        NGSetBindingInfo *bi = [NGSetBindingInfo new]; bi.binding = b.binding; bi.type = b.descriptorType; bi.count = count; bi.base = base;
        [set.infos addObject:bi];
        if (b.binding > maxB) maxB = b.binding;
        base += count;
    }
    set->maxBinding = maxB;
    set->bindMap = (__unsafe_unretained NGSetBindingInfo **)calloc((size_t)maxB + 1, sizeof(NGSetBindingInfo *));
    if (set->bindMap) for (NGSetBindingInfo *bi in set.infos) if (bi.binding <= maxB) set->bindMap[bi.binding] = bi;
    set.slots = [NSMutableData dataWithLength:(NSUInteger)MAX(base, 1u) * sizeof(NGSlot)];
    set.hasSwapView = NO;
    set.contentH1 = ng_mix64(0xcbf29ce484222325ull, (uint64_t)(uintptr_t)(__bridge void *)layout);
    set.contentH2 = ng_mix64(0x84222325cbf29ce4ull, (uint64_t)(uintptr_t)(__bridge void *)layout);
    for (NGSetBindingInfo *bi2 in set.infos) {
        bi2->bh1 = ng_mix64(0xcbf29ce484222325ull, bi2.binding); bi2->bh2 = ng_mix64(0x84222325cbf29ce4ull, bi2.binding);
        bi2->hasSwapView = NO;
    }
    [pool.sets addObject:set];
    set.token = ng_tok(set);
    *out = (VkDescriptorSet)(uintptr_t)set.token;
    return VK_SUCCESS;
}
static void ng_residency_sync(NGDevice *dev) {
    if (atomic_load(&g_gpuFault)) return;
    uint64_t _rt0 = ng_now_ns();
    [g_ngResLock lock];
    uint64_t batch = ++g_resBatch;
    uintptr_t *adds = NULL, *rems = NULL; size_t an = 0, ac = 0, rn = 0, rc = 0;
    NSArray *pa = nil;
    NSMutableArray *eligible = nil;
    uint64_t completed = atomic_load_explicit(&g_submitCompletedSerial, memory_order_relaxed);
    @synchronized (dev) {
        if (dev.pendingResidentAdd.count) { pa = [dev.pendingResidentAdd copy]; [dev.pendingResidentAdd removeAllObjects]; }
        if (dev.pendingResidentRemove.count || dev.deferredResidentRemove.count) {
            eligible = [NSMutableArray new];
            NSMutableArray *keep = [NSMutableArray new];
            for (NGResRem *r in dev.deferredResidentRemove) { if (r.target <= completed) [eligible addObject:r]; else [keep addObject:r]; }
            [dev.deferredResidentRemove removeAllObjects];
            [dev.deferredResidentRemove addObjectsFromArray:keep];
            for (NGResRem *r in dev.pendingResidentRemove) { if (r.target <= completed) [eligible addObject:r]; else [dev.deferredResidentRemove addObject:r]; }
            [dev.pendingResidentRemove removeAllObjects];
        }
    }
    NGPtrSet remSet; ng_ps_init(&remSet);
    for (NGResRem *r in eligible) {
        id<MTLAllocation> a = r.res; if (!a) continue;
        uintptr_t k = (uintptr_t)(__bridge void *)a; if (!k) continue;
        ng_ps_add(&remSet, k);
        { os_unfair_lock_lock(&g_activeResLock); ng_ps_remove(&g_activeRes, k); os_unfair_lock_unlock(&g_activeResLock); }
        if (ng_rm_remove(&g_resMap, k)) { if (rn == rc) { rc = rc ? rc * 2 : 256; rems = (uintptr_t *)realloc(rems, rc * sizeof(uintptr_t)); } rems[rn++] = k; }
    }
    for (id<MTLAllocation> a in pa) {
        uintptr_t k = (uintptr_t)(__bridge void *)a; if (!k || ng_ps_has(&remSet, k)) continue;
        if (ng_rm_touch(&g_resMap, k, batch)) { if (an == ac) { ac = ac ? ac * 2 : 256; adds = (uintptr_t *)realloc(adds, ac * sizeof(uintptr_t)); } adds[an++] = k; }
    }
    ng_ps_free(&remSet);
    if (rn) {
        __unsafe_unretained id<MTLAllocation> *arr = (__unsafe_unretained id<MTLAllocation> *)malloc(rn * sizeof(id));
        for (size_t i = 0; i < rn; i++) arr[i] = (__bridge id<MTLAllocation>)(void *)rems[i];
        [dev.residency removeAllocations:arr count:rn];
        free(arr);
    }
    if (an) {
        __unsafe_unretained id<MTLAllocation> *arr = (__unsafe_unretained id<MTLAllocation> *)malloc(an * sizeof(id));
        for (size_t i = 0; i < an; i++) arr[i] = (__bridge id<MTLAllocation>)(void *)adds[i];
        [dev.residency addAllocations:arr count:an];
        free(arr);
    }
    if (an || rn) [dev.residency commit];
    free(adds); free(rems);
    [g_ngResLock unlock];
    atomic_fetch_add(&g_t_res_ns, ng_now_ns() - _rt0);
}
/* P18: completion-path removal-only pass. Called from the commit feedback handler after
 * completedSerial advances; returns immediately if no dead resources are pending. Avoids the
 * full add/commit work of ng_residency_sync during loading while releasing dead textures,
 * buffers and purged ICB chunks as soon as their last GPU use is complete. */
static void ng_residency_reap_removed(NGDevice *dev) {
    if (!dev || atomic_load(&g_gpuFault)) return;
    uint64_t completed = atomic_load_explicit(&g_submitCompletedSerial, memory_order_relaxed);
    NSMutableArray<NGResRem *> *eligible = nil;
    [g_ngResLock lock];
    @synchronized (dev) {
        if (!dev.pendingResidentRemove.count && !dev.deferredResidentRemove.count) {
            [g_ngResLock unlock];
            return;
        }
        if (dev.deferredResidentRemove.count || dev.pendingResidentRemove.count) {
            NSMutableArray *keep = [NSMutableArray new];
            for (NGResRem *r in dev.deferredResidentRemove) {
                if (r.target <= completed) { if (!eligible) eligible = [NSMutableArray new]; [eligible addObject:r]; }
                else [keep addObject:r];
            }
            [dev.deferredResidentRemove removeAllObjects];
            [dev.deferredResidentRemove addObjectsFromArray:keep];
            [keep removeAllObjects];
            for (NGResRem *r in dev.pendingResidentRemove) {
                if (r.target <= completed) { if (!eligible) eligible = [NSMutableArray new]; [eligible addObject:r]; }
                else [keep addObject:r];
            }
            [dev.pendingResidentRemove removeAllObjects];
            if (keep.count) [dev.deferredResidentRemove addObjectsFromArray:keep];
        }
    }
    if (!eligible.count) { [g_ngResLock unlock]; return; }
    uintptr_t *rems = NULL; size_t rn = 0, rc = 0;
    NSMutableArray<NGResRem *> *notAddedYet = nil;
    for (NGResRem *r in eligible) {
        id<MTLAllocation> a = r.res; if (!a) continue;
        uintptr_t k = (uintptr_t)(__bridge void *)a; if (!k) continue;
        { os_unfair_lock_lock(&g_activeResLock); ng_ps_remove(&g_activeRes, k); os_unfair_lock_unlock(&g_activeResLock); }
        if (ng_rm_remove(&g_resMap, k)) {
            if (rn == rc) { rc = rc ? rc * 2 : 128; rems = (uintptr_t *)realloc(rems, rc * sizeof(uintptr_t)); }
            rems[rn++] = k;
        } else {
            /* The allocation may still be waiting in pendingResidentAdd (never committed to the
             * residency set yet). Keep the removal pending so ng_residency_sync's remSet filters
             * that add out; otherwise the next sync would re-add a dead resource and leave an
             * orphaned residency entry. */
            if (!notAddedYet) notAddedYet = [NSMutableArray new];
            [notAddedYet addObject:r];
        }
    }
    if (notAddedYet.count) {
        @synchronized (dev) { [dev.deferredResidentRemove addObjectsFromArray:notAddedYet]; }
    }
    if (rn) {
        __unsafe_unretained id<MTLAllocation> *arr = (__unsafe_unretained id<MTLAllocation> *)malloc(rn * sizeof(id));
        for (size_t i = 0; i < rn; i++) arr[i] = (__bridge id<MTLAllocation>)(void *)rems[i];
        [dev.residency removeAllocations:arr count:rn];
        [dev.residency commit];
        free(arr);
    }
    free(rems);
    [g_ngResLock unlock];
}
/* P18: one bounded prior-frame drain per frame when ICB allocation crosses its budget.
 * Normal gameplay stays below budget; load/reload bursts can otherwise overlap two full
 * frames of ICB chunks (peak >1,000 MB). Wait only for already-submitted batches (the
 * current frame is still recording), reclaim completed idle chunks, then let the frame
 * proceed without stalling again. */
static _Atomic uint64_t g_icbWaitEpoch = 0;
static void ng_icb_wait_prior_frame(NGDevice *dev) {
    if (!dev) return;
    NSDate *deadline = [NSDate dateWithTimeIntervalSinceNow:0.120];
    for (int tries = 0; tries < 8; tries++) {
        [dev.inflightCond lock];
        NSUInteger n = dev.pendingBatches.count;
        if (n) {
            NSDate *slice = [NSDate dateWithTimeIntervalSinceNow:0.015];
            if ([slice compare:deadline] == NSOrderedDescending) slice = deadline;
            [dev.inflightCond waitUntilDate:slice];
            n = dev.pendingBatches.count;
        }
        [dev.inflightCond unlock];
        ng_command_cache_trim(ng_heavy_cmd_limit(), NO);
        ng_residency_reap_removed(dev);
        if (n == 0) break;
        if ([deadline timeIntervalSinceNow] <= 0) break;
    }
    /* Let a feedback handler that just woke us finish marking lastDoneSerial. */
    usleep(1000);
    ng_command_cache_trim(ng_heavy_cmd_limit(), NO);
    ng_residency_reap_removed(dev);
}
static void ng_drain_submits(NGDevice *dev, double timeoutSec) {
    if (!dev) return;
    NSDate *deadline = [NSDate dateWithTimeIntervalSinceNow:timeoutSec];
    [dev.inflightCond lock];
    while (dev.pendingBatches.count > 0) {
        if (![dev.inflightCond waitUntilDate:deadline]) break;
    }
    NSUInteger left = dev.pendingBatches.count;
    [dev.inflightCond unlock];
    if (left) NG_LOG("WARN drain timeout: %lu submits still pending", (unsigned long)left);
}
static void ng_signal_sem(NGSemaphore *s, uint64_t val, BOOL timeline);
static void ng_signal_signals(NSArray *fences, NSArray *sems, NSData *semVals) {
    static _Atomic int tlslog;
    int pn_ok_sync = ng_synctrace_on(ng_present_count());
    if (sems.count) {
        const uint64_t *vals = (const uint64_t *)semVals.bytes;
        NSUInteger vn = semVals.length / sizeof(uint64_t);
        for (NSUInteger i = 0; i < sems.count; i++) {
            NGSemaphore *sem = sems[i];
            uint64_t v = i < vn ? vals[i] : 0;
            if (sem && sem.timeline) { if (pn_ok_sync) NG_LOG("SYNC signal timeline sem=%p val=%llu tid=%p pn=%llu t=%llums", sem, (unsigned long long)v, (void*)pthread_self(), (unsigned long long)ng_present_count(), (unsigned long long)ng_sync_tms()); else if (atomic_fetch_add(&tlslog, 1) < 40) NG_LOG("signal timeline sem=%p val=%llu tid=%p", sem, (unsigned long long)v, (void*)pthread_self()); }
            if (sem) ng_signal_sem(sem, v, sem.timeline);
        }
    }
    for (NGFence *f in fences) if (f) { [f.cond lock]; f.signaled = YES; [f.cond broadcast]; [f.cond unlock]; }
}
static void ng_latch_gpu_fault(NGDevice *dev, NSError *err, uint64_t serial, const char *where);
/* Working-set safety ceiling and clean-stop path. The old fatal path either dropped every
 * submit and spun forever (published 1.0.2 Build 4) or aborted while GPU work was still in
 * flight; both leave the user needing to force-quit a wedged Metal process, which can strand
 * wired GPU pages until reboot. Instead, stop accepting submits before the queue times out,
 * let already-committed batches finish for a bounded time, then exit normally so Metal/AGX
 * can release the device's wired memory. MT8_SAFE_STOP_PCT overrides the ceiling (60..100);
 * MT8_NO_SAFE_STOP=1 disables the safety stop for diagnostics. */
static BOOL ng_safe_stop_disabled(void) {
    static _Atomic int disabled = -1;
    int v = atomic_load_explicit(&disabled, memory_order_relaxed);
    if (v < 0) {
        v = (getenv("MT8_NO_SAFE_STOP") && *getenv("MT8_NO_SAFE_STOP")) ? 1 : 0;
        atomic_store_explicit(&disabled, v, memory_order_relaxed);
    }
    return v != 0;
}
static int ng_safe_stop_pct(void) {
    static _Atomic int cached = 0;
    int p = atomic_load_explicit(&cached, memory_order_relaxed);
    if (p == 0) {
        p = 90;
        const char *v = getenv("MT8_SAFE_STOP_PCT");
        if (v && *v) {
            int x = atoi(v);
            if (x >= 60 && x <= 100) p = x;
        }
        atomic_store_explicit(&cached, p, memory_order_relaxed);
    }
    return p;
}
static BOOL ng_gpu_memory_at_wall(void) {
    if (ng_safe_stop_disabled() || !g_mtl_device) return NO;
    uint64_t maxws = g_mtl_device.recommendedMaxWorkingSetSize ? g_mtl_device.recommendedMaxWorkingSetSize : (16ull << 30);
    uint64_t mtl = g_mtl_device.currentAllocatedSize;
    uint64_t sw = 0, fm = 0, am = 0;
    ng_sys_mem_snapshot(&sw, &fm, &am);
    if (mtl > maxws * (uint64_t)ng_safe_stop_pct() / 100ull) return YES;
    if (am < 192ull && mtl > maxws * 70ull / 100ull) return YES;
    return NO;
}
static void *ng_safe_stop_thread(void *arg) {
    int code = (int)(intptr_t)arg;
    NGDevice *dev = g_ng_dev;
    NSUInteger left = 0;
    if (dev) {
        /* No new batches are accepted once g_gpuFault is set. Give already committed GPU work
         * a short bounded window to complete before process exit so the driver is not torn down
         * mid-command while it is still healthy. If the queue is already wedged, the timeout
         * caps how long we wait before exiting. */
        NSDate *deadline = [NSDate dateWithTimeIntervalSinceNow:3.0];
        [dev.inflightCond lock];
        while (dev.pendingBatches.count > 0) {
            if (![dev.inflightCond waitUntilDate:deadline]) break;
        }
        left = dev.pendingBatches.count;
        [dev.inflightCond unlock];
    }
    NG_LOG("SAFE_STOP drain %s pending=%lu high_water_mb=%llu - exiting code=%d for clean Metal teardown",
           left ? "timed out" : "complete", (unsigned long)left,
           (unsigned long long)atomic_load(&g_mtlHighWaterMb), code);
    ng_log_mem_snapshot("SAFE_STOP");
    fflush(NULL);
    _exit(code);
    return NULL;
}
static void ng_request_safe_stop(const char *reason, int code) {
    int expected = 0;
    if (!atomic_compare_exchange_strong(&g_safeStop, &expected, 1)) return;
    atomic_store(&g_gpuFault, 1);
    NG_LOG("SAFE_STOP requested (code=%d): %s - blocking new submits and draining committed GPU work before exit",
           code, reason ? reason : "?");
    ng_log_mem_snapshot("SAFE_STOP-REQ");
    fflush(NULL);
    pthread_t th;
    pthread_attr_t at;
    if (pthread_attr_init(&at) == 0) {
        pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
        if (pthread_create(&th, &at, ng_safe_stop_thread, (void *)(intptr_t)code) != 0)
            ng_safe_stop_thread((void *)(intptr_t)code);
        pthread_attr_destroy(&at);
    } else {
        ng_safe_stop_thread((void *)(intptr_t)code);
    }
}
static void ng_update_high_water(void) {
    if (!g_mtl_device) return;
    uint64_t mb = (g_mtl_device.currentAllocatedSize + 999999ull) / 1000000ull;
    uint64_t hw = atomic_load_explicit(&g_mtlHighWaterMb, memory_order_relaxed);
    while (mb > hw && !atomic_compare_exchange_weak_explicit(&g_mtlHighWaterMb, &hw, mb, memory_order_relaxed, memory_order_relaxed)) {}
    if (mb > hw) {
        static _Atomic uint64_t lastPeak;
        uint64_t lp = atomic_load(&lastPeak);
        if (mb >= lp + 32 && atomic_compare_exchange_strong(&lastPeak, &lp, mb)) {
            uint64_t imgMb = (atomic_load(&g_dbg_live_img_bytes) + atomic_load(&g_dbg_live_img_heap_bytes)) / 1000000ull;
            uint64_t bufMb = atomic_load(&g_dbg_live_mtl_buf_bytes) / 1000000ull;
            uint64_t icbMb = atomic_load(&g_dbg_live_icb_bytes) / 1000000ull;
            uint64_t arenaMb = atomic_load(&g_dbg_arena_bytes) / 1000000ull;
            uint64_t auxMb = atomic_load(&g_dbg_live_tlas_aux_bytes) / 1000000ull;
            MT8RTStats rst; memset(&rst, 0, sizeof rst);
            if (g_ng_dev && g_ng_dev.rtCtx) mt8_rt_context_stats(g_ng_dev.rtCtx, &rst);
            uint64_t accelMb = rst.live_accel_bytes / 1000000ull;
            uint64_t retiredMb = (rst.retired_raw_blas_bytes + rst.retired_raw_tlas_bytes + rst.retired_reg_blas_bytes + rst.retired_reg_tlas_bytes) / 1000000ull;
            uint64_t recycleMb = rst.accel_recycle_bytes / 1000000ull;
            NG_LOG("HWPEAK mtl_mb=%llu prev_hw_mb=%llu img_mb=%llu buf_mb=%llu icb_mb=%llu arena_mb=%llu tlasaux_mb=%llu accel_mb=%llu retired_mb=%llu/%llu recycle_mb=%llu",
                   (unsigned long long)mb, (unsigned long long)hw, (unsigned long long)imgMb,
                   (unsigned long long)bufMb, (unsigned long long)icbMb, (unsigned long long)arenaMb, (unsigned long long)auxMb,
                   (unsigned long long)accelMb, (unsigned long long)retiredMb, (unsigned long long)rst.retired_pending, (unsigned long long)recycleMb);
        }
    }
}
static uint64_t ng_timeout_count_window(uint64_t nowMs, uint64_t winMs) {
    uint32_t pos = atomic_load_explicit(&g_timeoutHistPos, memory_order_relaxed);
    uint32_t n = pos < 64u ? pos : 64u;
    uint64_t cnt = 0;
    for (uint32_t i = 0; i < n; i++) {
        uint64_t ts = atomic_load_explicit(&g_timeoutHist[(pos - 1u - i) & 63u], memory_order_relaxed);
        if (ts && ts <= nowMs && nowMs - ts <= winMs) cnt++;
    }
    return cnt;
}
/* P4 independent monotonic watchdog: runs on its own thread, so it still detects a prolonged
 * present stall when the guest render thread is blocked and no queue feedback callbacks arrive.
 * It only acts while the game window is visible and non-minimized (loading/startup/minimized
 * windows are skipped), and only when memory pressure, recent queue timeouts or loss of queue
 * progress corroborate the stall. It uses the existing stop/drain/exit path. */
static void *ng_watchdog_thread(void *arg) {
    (void)arg;
    uint64_t stallSinceMs = 0, lastRateLogMs = 0;
    for (;;) {
        usleep(1000000);
        if (!g_ng_dev || !g_mtl_device) continue;
        if (atomic_load(&g_safeStop) || atomic_load(&g_gpuFault)) continue;
        uint64_t lastP = atomic_load_explicit(&g_lastPresentMs, memory_order_relaxed);
        if (!lastP) continue;
        uint64_t hwnd = rt_last_surface_hwnd;
        if (!hwnd || !rt_window_visible_active(hwnd)) { stallSinceMs = 0; continue; }
        uint64_t now = ng_now_ns() / 1000000ull;
        uint64_t idle = now > lastP ? now - lastP : 0;
        uint64_t maxws = g_mtl_device.recommendedMaxWorkingSetSize ? g_mtl_device.recommendedMaxWorkingSetSize : (16ull << 30);
        uint64_t mtl = g_mtl_device.currentAllocatedSize;
        uint64_t sw = 0, fm = 0, am = 0;
        ng_sys_mem_snapshot(&sw, &fm, &am);
        uint64_t t30 = ng_timeout_count_window(now, 30000ull);
        uint64_t t60 = ng_timeout_count_window(now, 60000ull);
        uint64_t lastC = atomic_load_explicit(&g_lastCommitMs, memory_order_relaxed);
        uint64_t noCommit = lastC ? (now > lastC ? now - lastC : 0) : idle;
        if ((t30 || t60) && now - lastRateLogMs >= 5000ull) {
            lastRateLogMs = now;
            NG_LOG("WATCHDOG timeout_rate last30=%llu last60=%llu queue_errors=%llu high_water_mb=%llu mtl_mb=%.0f idle_ms=%llu no_commit_ms=%llu",
                   (unsigned long long)t30, (unsigned long long)t60,
                   (unsigned long long)atomic_load(&g_gpuQueueErrorCount),
                   (unsigned long long)atomic_load(&g_mtlHighWaterMb),
                   (double)mtl / 1e6, (unsigned long long)idle, (unsigned long long)noCommit);
        }
        BOOL pressure = (mtl > maxws * 68ull / 100ull) || (am < 1024ull) || (t60 > 0);
        BOOL queueStalled = (noCommit >= 10000ull);
        if (idle >= 20000ull && (pressure || queueStalled)) {
            if (!stallSinceMs) stallSinceMs = now;
            if (now - stallSinceMs >= 5000ull) {
                char why[224];
                snprintf(why, sizeof why,
                         "present-stall watchdog: %llums since last present (MTL %.0f/%.0f MB, avail %.0f MB, swap %.0f MB, timeouts30=%llu timeouts60=%llu, no-commit=%llums)",
                         (unsigned long long)idle, (double)mtl / 1e6, (double)maxws / 1e6, (double)am,
                         (double)sw / (1024.0 * 1024.0), (unsigned long long)t30, (unsigned long long)t60,
                         (unsigned long long)noCommit);
                NG_LOG("WATCHDOG stall_detected idle_ms=%llu no_commit_ms=%llu mtl_mb=%.0f maxws_mb=%.0f avail_mb=%.0f timeouts30=%llu timeouts60=%llu - requesting clean SAFE_STOP",
                       (unsigned long long)idle, (unsigned long long)noCommit, (double)mtl / 1e6,
                       (double)maxws / 1e6, (double)am, (unsigned long long)t30, (unsigned long long)t60);
                ng_request_safe_stop(why, 134);
                return NULL;
            }
        } else {
            stallSinceMs = 0;
        }
    }
    return NULL;
}
static void ng_watchdog_start(void) {
    if (atomic_exchange(&g_watchdogStarted, 1)) return;
    pthread_t th;
    if (pthread_create(&th, NULL, ng_watchdog_thread, NULL) == 0) pthread_detach(th);
}
static void ng_latch_gpu_fault(NGDevice *dev, NSError *err, uint64_t serial, const char *where) {
    long code = err ? (long)err.code : 0;
    const char *dom = err && err.domain ? err.domain.UTF8String : "?";
    const char *desc = err && err.localizedDescription ? err.localizedDescription.UTF8String : "?";
    uint64_t qe = atomic_fetch_add(&g_gpuQueueErrorCount, 1) + 1;
    if (qe <= 16) NG_LOG("QUEUEERR where=%s serial=%llu domain=%s code=%ld desc=%s count=%llu", where, (unsigned long long)serial, dom, code, desc, (unsigned long long)qe);
    BOOL queueDomain = dom && strcmp(dom, "MTL4CommandQueueErrorDomain") == 0;
    BOOL recoverable = queueDomain && (code == 1 /* timeout */ || (code == 3 /* out of memory */ && where && strcmp(where, "feedback") == 0));
    if (queueDomain) {
        uint64_t ringMs = ng_now_ns() / 1000000ull;
        uint32_t slot = atomic_fetch_add(&g_timeoutHistPos, 1);
        atomic_store(&g_timeoutHist[slot & 63u], ringMs);
    }
    if (recoverable) {
        int streak = atomic_fetch_add(&g_gpuTimeoutStreak, 1) + 1;
        uint64_t nowMs = ng_now_ns() / 1000000ull;
        uint64_t lastP = atomic_load_explicit(&g_lastPresentMs, memory_order_relaxed);
        BOOL presentStalled = (lastP != 0 && nowMs > lastP + 20000ull);
        BOOL atWall = ng_gpu_memory_at_wall();
        /* One long GPU frame can make every queued commit (up to max_inflight) time out its
         * feedback, so the streak cap exceeds the in-flight depth. But if the GPU working set
         * is already at the safety ceiling, or no frame has presented for 20 s, retrying only
         * risks wedging the driver and stranding wired GPU memory on teardown. Stop draining
         * traffic gracefully instead of retrying into the wall. */
        if (streak <= 32 && !presentStalled && !atWall) {
            uint32_t ep = atomic_fetch_add(&g_icbPurgeEpoch, 1) + 1;
            if (streak == 1 || streak == 2 || (streak % 4) == 0)
                NG_LOG("GPUTIMEOUT recoverable serial=%llu code=%ld where=%s streak=%d icb_epoch=%u - reclaiming caches and resuming submissions",
                       (unsigned long long)serial, code, where ? where : "?", streak, ep);
            ng_log_mem_snapshot("GPUTIMEOUT");
            atomic_store(&g_forceMemReclaim, 1);
            ng_memory_governor_tick();
            return;
        }
        if (presentStalled)
            NG_LOG("GPUTIMEOUT no frame presented for %llums (last_present_ms=%llu now_ms=%llu) - initiating clean SAFE_STOP instead of retrying",
                   (unsigned long long)(nowMs - lastP), (unsigned long long)lastP, (unsigned long long)nowMs);
        else if (atWall)
            NG_LOG("GPUTIMEOUT serial=%llu code=%ld where=%s streak=%d at GPU working-set safety ceiling - initiating clean SAFE_STOP instead of retrying into a wedged queue",
                   (unsigned long long)serial, code, where ? where : "?", streak);
        else
            NG_LOG("GPUTIMEOUT streak=%d exceeded recovery limit - initiating clean SAFE_STOP", streak);
    }
    int expected = 0;
    if (atomic_compare_exchange_strong(&g_gpuFault, &expected, 1)) {
        atomic_store(&g_gpuFaultCode, (uint64_t)code);
        atomic_store(&g_gpuFaultSerial, serial);
        NG_LOG("GPUFAULT latched where=%s serial=%llu domain=%s code=%ld (%s) - stopping new submissions and draining pending work safely", where, (unsigned long long)serial, dom, code, desc);
        ng_log_mem_snapshot("GPUFAULT");
        /* Do not spin dropping submits or abort mid-command; the safe-stop watchdog blocks new
         * work, drains committed batches for a bounded window, then exits so Metal can release
         * the device's wired allocations. */
        NG_LOG("FATAL unrecoverable GPU fault (serial=%llu code=%ld) - clean SAFE_STOP exit instead of hanging",
               (unsigned long long)serial, code);
        ng_request_safe_stop("unrecoverable GPU fault", 134);
    }
}
static void ng_submit_batch(NGDevice *dev, NGCommand *__unsafe_unretained *cmds, NSUInteger n, NSError *__strong *outErr, NSArray *fences, NSArray *sems, const uint64_t *semVals, NSUInteger semCount) {
    uint64_t _st0 = ng_now_ns();
    ng_locks_init();
    ng_update_high_water();
    (void)outErr;
    ng_compact_process(dev);
    ng_memory_governor_tick();
    [g_ngSubmitLock lock];
    if (atomic_load(&g_gpuFault)) {
        static _Atomic int skipLogs; if (atomic_fetch_add(&skipLogs, 1) < 8) NG_LOG("GPUFAULT dropping submit batch count=%lu fences=%lu sems=%lu (fault latched)", (unsigned long)n, (unsigned long)fences.count, (unsigned long)sems.count);
        for (NSUInteger i = 0; i < n; i++) { NGCommand *c = cmds[i]; if (c) { ng_compact_cancel_cmd_jobs(c); [c endActiveEncoders]; c.recording = NO; } }
        pthread_mutex_lock(&g_heavyCmdLock);
        for (NSUInteger i = 0; i < n; i++) if (cmds[i]) cmds[i]->lockedBusy = NO;
        pthread_mutex_unlock(&g_heavyCmdLock);
        NSData *sv = (semCount && semVals) ? [NSData dataWithBytes:semVals length:semCount * sizeof(uint64_t)] : [NSData data];
        ng_signal_signals(fences ?: @[], sems ?: @[], sv);
        [g_ngSubmitLock unlock];
        return;
    }
    if (g_maxInflight > 1) {
        uint64_t _iw0 = ng_now_ns();
        [dev.inflightCond lock];
        for (;;) {
            int curMax = atomic_load(&g_maxInflightCur);
            if (curMax < 1) curMax = 1;
            if (dev.pendingBatches.count < (NSUInteger)curMax) break;
            NSDate *deadline = [NSDate dateWithTimeIntervalSinceNow:30.0];
            if (![dev.inflightCond waitUntilDate:deadline]) { NG_LOG("WARN inflight wait timeout pending=%lu", (unsigned long)dev.pendingBatches.count); break; }
        }
        [dev.inflightCond unlock];
        atomic_fetch_add(&g_t_inflight_wait_ns, ng_now_ns() - _iw0);
    }
    if (dev.rtCtx) { [g_ngResLock lock]; mt8_rt_context_reap(dev.rtCtx, NULL); [g_ngResLock unlock]; }
    for (NSUInteger i = 0; i < n; i++) { NGCommand *c = cmds[i]; [c endActiveEncoders]; if (g_gpu_prof) ng_prof_boundary(c, 0); [c.cb endCommandBuffer]; }
    ng_residency_sync(dev);
    if (dev.rtCtx) mt8_rt_context_commit_residency(dev.rtCtx);
    NGSubmitBatch *batch = [NGSubmitBatch new];
    batch.serial = atomic_fetch_add_explicit(&g_submitIssuedSerial, 1, memory_order_acq_rel) + 1;
    NSMutableArray *cmdArr = [NSMutableArray arrayWithCapacity:n];
    for (NSUInteger i = 0; i < n; i++) if (cmds[i]) [cmdArr addObject:cmds[i]];
    batch.cmds = cmdArr;
    NSMutableArray *qrefs = nil;
    for (NGCommand *c in cmdArr) {
        if (!c.queryGpuWrites.count) continue;
        if (!qrefs) qrefs = [NSMutableArray new];
        [qrefs addObjectsFromArray:c.queryGpuWrites];
        [c.queryGpuWrites removeAllObjects];
    }
    batch.queryGpus = qrefs;
    batch.fences = fences ?: @[];
    batch.sems = sems ?: @[];
    batch.semVals = (semCount && semVals) ? [NSData dataWithBytes:semVals length:semCount * sizeof(uint64_t)] : [NSData data];
    NSMutableArray *bcompact = nil;
    for (NSUInteger i = 0; i < n; i++) {
        NGCommand *c = cmds[i]; if (!c) continue;
        if (c.compactQueryJobs.count || c.compactCopyJobs.count) {
            if (!bcompact) bcompact = [NSMutableArray new];
            if (c.compactQueryJobs.count) [bcompact addObjectsFromArray:c.compactQueryJobs];
            if (c.compactCopyJobs.count) [bcompact addObjectsFromArray:c.compactCopyJobs];
            c.compactQueryJobs = nil; c.compactCopyJobs = nil;
        }
    }
    batch.compactJobs = bcompact;
    if (bcompact.count) {
        static _Atomic int bclog;
        if (atomic_fetch_add(&bclog, 1) < 8) NG_LOG("ASCOMPACT batch collect serial=%llu jobs=%lu n=%lu", (unsigned long long)batch.serial, (unsigned long)bcompact.count, (unsigned long)n);
    }
    batch.done = NO;
    pthread_mutex_lock(&g_heavyCmdLock);
    for (NSUInteger i = 0; i < n; i++) if (cmds[i]) cmds[i]->inFlight++;
    pthread_mutex_unlock(&g_heavyCmdLock);
    [dev.inflightCond lock];
    [dev.pendingBatches addObject:batch];
    [dev.inflightCond unlock];
    MTL4CommitOptions *opt = [MTL4CommitOptions new];
    __unsafe_unretained NGDevice *udev = dev;
    [opt addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
        NSError *err = fb.error;
        atomic_store_explicit(&g_lastCommitMs, ng_now_ns() / 1000000ull, memory_order_relaxed);
        if (batch.compactJobs.count) ng_compact_batch_finished(batch.compactJobs, err != nil);
        if (!err) atomic_store_explicit(&g_gpuTimeoutStreak, 0, memory_order_relaxed);
        double gs = fb.GPUStartTime, ge = fb.GPUEndTime;
        if (ge > gs) atomic_fetch_add(&g_gpu_busy_ns, (uint64_t)((ge - gs) * 1e9));
        atomic_fetch_add(&g_gpu_commits, 1);
        /* Mark complete once; a prior fault sweep may already have released this batch. */
        [udev.inflightCond lock];
        if (batch.done) { [udev.inflightCond unlock]; return; }
        batch.done = YES;
        while (udev.pendingBatches.count) {
            NGSubmitBatch *b0 = udev.pendingBatches.firstObject;
            if (!b0.done) break;
            udev.completedSerial = b0.serial;
            atomic_store_explicit(&g_submitCompletedSerial, b0.serial, memory_order_release);
            [udev.pendingBatches removeObjectAtIndex:0];
        }
        [udev.inflightCond broadcast];
        [udev.inflightCond unlock];
        if (g_gpu_prof) for (NGCommand *c in batch.cmds) [c profResolve];
        pthread_mutex_lock(&g_heavyCmdLock);
        for (NGCommand *c in batch.cmds) {
            ng_ps_clear(&c->usedSet); if (c->usedStrong) CFArrayRemoveAllValues(c->usedStrong);
            if (c->inFlight > 0) c->inFlight--;
            c->lockedBusy = NO;
            if (err) c->lastDoneSerial = 0; else c->lastDoneSerial = batch.serial;
        }
        pthread_mutex_unlock(&g_heavyCmdLock);
        /* Reclaim idle command-buffer Metal objects before waking submitters that may
         * immediately reuse them for the next frame. */
        if (!err) {
            ng_trim_command_metal_cache();
            /* P18: dead textures/buffers are kept in the residency-removal queue until their
             * last submitted use completes. Release them here, the moment completion advances,
             * instead of waiting for a later submit; otherwise load-time dead resources overlap
             * the next frame's allocations (observed ~650 MB transient peak). Removal-only so
             * idle completions do not perform a full residency add/commit. */
            ng_residency_reap_removed(udev);
        }
        static _Atomic int semlog;
        if (batch.sems.count && !err && atomic_fetch_add(&semlog, 1) < 12) {
            const uint64_t *sv = (const uint64_t *)batch.semVals.bytes;
            for (NSUInteger si = 0; si < batch.sems.count; si++) { NGSemaphore *s = batch.sems[si]; if (s && ![s isKindOfClass:[NSNull class]]) NG_LOG("complete signal sem=%p timeline=%d val=%llu serial=%llu", s, s.timeline, (unsigned long long)(si < batch.semVals.length/8 ? sv[si] : 0), (unsigned long long)batch.serial); }
        }
        ng_query_gpu_complete_batch(batch, err == nil);
        ng_signal_signals(batch.fences, batch.sems, batch.semVals);
        if (err) ng_latch_gpu_fault(udev, err, batch.serial, "feedback");
    }];
    __unsafe_unretained id<MTL4CommandBuffer> *arr = (__unsafe_unretained id<MTL4CommandBuffer> *)malloc(MAX(n, (NSUInteger)1) * sizeof(id));
    for (NSUInteger i = 0; i < n; i++) arr[i] = cmds[i].cb;
    @try {
        [dev.queue commit:arr count:n options:opt];
    } @catch (NSException *ex) {
        free(arr);
        NG_LOG("QUEUEERR commit raised serial=%llu: %s", (unsigned long long)batch.serial, ex.reason.UTF8String ?: "exception");
        NSError *synth = [NSError errorWithDomain:@"MTL4CommandQueueErrorDomain" code:3 userInfo:@{NSLocalizedDescriptionKey: ex.reason ?: @"commit exception"}];
        if (batch.compactJobs.count) ng_compact_batch_finished(batch.compactJobs, YES);
        ng_latch_gpu_fault(dev, synth, batch.serial, "commit");
        pthread_mutex_lock(&g_heavyCmdLock);
        for (NGCommand *c in batch.cmds) { if (c->inFlight > 0) c->inFlight--; c->lockedBusy = NO; c->lastDoneSerial = 0; }
        pthread_mutex_unlock(&g_heavyCmdLock);
        [dev.inflightCond lock];
        if (!batch.done) {
            batch.done = YES;
            while (dev.pendingBatches.count) {
                NGSubmitBatch *b0 = dev.pendingBatches.firstObject;
                if (!b0.done) break;
                dev.completedSerial = b0.serial;
                atomic_store_explicit(&g_submitCompletedSerial, b0.serial, memory_order_release);
                [dev.pendingBatches removeObjectAtIndex:0];
            }
            [dev.inflightCond broadcast];
        }
        [dev.inflightCond unlock];
        ng_signal_signals(batch.fences, batch.sems, batch.semVals);
        [g_ngSubmitLock unlock];
        return;
    }
    free(arr);
    if (dev.rtCtx && !atomic_load(&g_gpuFault)) mt8_rt_context_note_commit(dev.rtCtx, NULL);
    NSArray *auxRet = nil;
    if (!atomic_load(&g_gpuFault)) {
        [g_ngResLock lock];
        if (g_ngRtAuxRetire.count) { auxRet = [g_ngRtAuxRetire copy]; [g_ngRtAuxRetire removeAllObjects]; }
        [g_ngResLock unlock];
    }
    if (auxRet) for (id b in auxRet) [dev removeResidentLater:(id<MTLAllocation>)b];
    /* Never synchronously wait for GPU completion per commit here: feedback handlers release
     * batches asynchronously and the inflight queue bound above provides backpressure without
     * serializing the CPU encoder against the GPU after every render pass. */
    uint64_t _subDone = ng_now_ns();
    atomic_fetch_add(&g_t_submit_ns, _subDone - _st0);
    atomic_fetch_add(&g_t_submit_wall_ns, _subDone - _st0);
    [g_ngSubmitLock unlock];
}
static void ng_submit_metal_buffer(NGDevice *dev, NGCommand *cmd, NSError *__strong *outErr) {
    __unsafe_unretained NGCommand *one = cmd;
    ng_submit_batch(dev, &one, 1, outErr, nil, nil, NULL, 0);
    ng_drain_submits(dev, 30.0);
}
static void ng_signal_semaphores(NGDevice *dev, CPU *c, const VkSubmitInfo *si);
static void ng_attach_event(CPU *c);

static int ng_exec_part1(int op, CPU *c);
static int ng_exec_part2(int op, CPU *c);
static void ng_exec_default(int op, CPU *c);

#define NG_ENUM_ITEM(n) NG_OP_##n,
enum { MT8_NG_OPS(NG_ENUM_ITEM) NG_OP_COUNT };
#define NG_NAME_ITEM(n) #n,
static const char *ng_op_names[] = { MT8_NG_OPS(NG_NAME_ITEM) };
static _Atomic uint64_t g_prof_ns[NG_OP_COUNT], g_prof_cnt[NG_OP_COUNT];
static uint64_t g_prof_base_ns[NG_OP_COUNT], g_prof_base_cnt[NG_OP_COUNT];
static _Atomic uint64_t g_thr_ns[32], g_thr_cnt[32];
static uint64_t g_thr_base_ns[32], g_thr_base_cnt[32];
static int g_prof_state = 0;
static uint64_t g_prof_start_pn = 3300, g_prof_end_pn = 3330;
static void ng_exec(int op, CPU *c);
#define NG_THUNK_ITEM(n) static void ng_##n(CPU *c) { ng_exec(NG_OP_##n, c); }
MT8_NG_OPS(NG_THUNK_ITEM)
typedef struct { const char *name; void (*fn)(CPU *); } NGEntry;
#define NG_ENTRY_ITEM(n) { #n, ng_##n },
static const NGEntry ng_entries[] = { MT8_NG_OPS(NG_ENTRY_ITEM) };

// ---------------------------------------------------------------------------
// Operation switch part 1: device, queries, resources, WSI, descriptors, pipelines
// ---------------------------------------------------------------------------
typedef struct { const char *name; uint32_t ver; } NGExtDesc;
static const NGExtDesc ng_instance_exts[] = {
    {"VK_KHR_get_surface_capabilities2", 1}, {"VK_KHR_get_physical_device_properties2", 2},
    {"VK_KHR_surface", 25}, {"VK_KHR_win32_surface", 6}, {"VK_EXT_swapchain_colorspace", 5},
    {"VK_KHR_device_group_creation", 1}, {"VK_KHR_external_memory_capabilities", 1},
    {"VK_KHR_external_semaphore_capabilities", 1}, {"VK_KHR_external_fence_capabilities", 1},
    {"VK_KHR_surface_protected_capabilities", 1}, {"VK_EXT_debug_utils", 2},
    {"VK_EXT_debug_report", 10}, {"VK_KHR_portability_enumeration", 1},
};
static const NGExtDesc ng_device_exts[] = {
    {"VK_EXT_shader_subgroup_ballot", 1}, {"VK_EXT_memory_budget", 1}, {"VK_EXT_subgroup_size_control", 2},
    {"VK_KHR_swapchain", 70}, {"VK_KHR_synchronization2", 1}, {"VK_KHR_get_memory_requirements2", 1},
    {"VK_KHR_acceleration_structure", 13}, {"VK_KHR_ray_query", 1}, {"VK_KHR_ray_tracing_pipeline", 1},
    {"VK_KHR_deferred_host_operations", 4}, {"VK_KHR_buffer_device_address", 1},
    {"VK_KHR_descriptor_update_template", 1}, {"VK_EXT_descriptor_indexing", 2},
    {"VK_KHR_draw_indirect_count", 1}, {"VK_KHR_spirv_1_4", 1}, {"VK_KHR_shader_float_controls", 4},
    {"VK_KHR_create_renderpass2", 1}, {"VK_KHR_depth_stencil_resolve", 1}, {"VK_KHR_dynamic_rendering", 1},
    {"VK_KHR_copy_commands2", 1}, {"VK_KHR_timeline_semaphore", 2}, {"VK_KHR_shader_subgroup_extended_types", 1},
    {"VK_KHR_pipeline_library", 1}, {"VK_KHR_ray_tracing_maintenance1", 1}, {"VK_KHR_fragment_shading_rate", 1},
    {"VK_EXT_shader_atomic_float", 1}, {"VK_KHR_shader_integer_dot_product", 1}, {"VK_KHR_shader_clock", 1},
    {"VK_KHR_shader_non_semantic_info", 1}, {"VK_EXT_robustness2", 1},
    {"VK_KHR_workgroup_memory_explicit_layout", 1}, {"VK_KHR_zero_initialize_workgroup_memory", 1},
    {"VK_KHR_maintenance4", 2}, {"VK_KHR_push_descriptor", 2}, {"VK_EXT_calibrated_timestamps", 2},
    {"VK_EXT_hdr_metadata", 3}, {"VK_EXT_swapchain_maintenance1", 1},
};
static void ng_fill_props(VkPhysicalDeviceProperties *p, const char *devname) {
    if (!g_mtl_device) g_mtl_device = MTLCreateSystemDefaultDevice();
    if (!devname && g_mtl_device) devname = g_mtl_device.name.UTF8String;
    memset(p, 0, sizeof *p);
    p->apiVersion = (uint32_t)((1u << 22) | (3u << 12) | 357u);
    p->driverVersion = 0x000028a3u; p->vendorID = 0x106bu; p->deviceID = 453116425u; p->deviceType = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    snprintf(p->deviceName, sizeof p->deviceName, "%s", devname ? devname : "Apple M4 Pro");
    p->limits.timestampPeriod = (g_mtl_device && g_mtl_device.queryTimestampFrequency) ? (float)(1e9 / (double)g_mtl_device.queryTimestampFrequency) : 41.666668f;
    p->limits.maxImageDimension1D = 16384; p->limits.maxImageDimension2D = 16384; p->limits.maxImageDimension3D = 2048;
    p->limits.maxImageDimensionCube = 16384; p->limits.maxImageArrayLayers = 2048;
    p->limits.maxTexelBufferElements = 67108864; p->limits.maxUniformBufferRange = 4294967295u; p->limits.maxStorageBufferRange = 4294967295u;
    p->limits.maxPushConstantsSize = 4096; p->limits.maxMemoryAllocationCount = 1073741824u; p->limits.maxSamplerAllocationCount = 500000;
    p->limits.bufferImageGranularity = 1; p->limits.sparseAddressSpaceSize = g_mtl_device ? g_mtl_device.recommendedMaxWorkingSetSize : 14173392076ull;
    p->limits.maxBoundDescriptorSets = 8;
    p->limits.maxPerStageDescriptorSamplers = 16; p->limits.maxPerStageDescriptorUniformBuffers = 31;
    p->limits.maxPerStageDescriptorStorageBuffers = 31; p->limits.maxPerStageDescriptorSampledImages = 256;
    p->limits.maxPerStageDescriptorStorageImages = 256; p->limits.maxPerStageDescriptorInputAttachments = 256;
    p->limits.maxPerStageResources = 287;
    p->limits.maxDescriptorSetSamplers = 80; p->limits.maxDescriptorSetUniformBuffers = 155;
    p->limits.maxDescriptorSetUniformBuffersDynamic = 155; p->limits.maxDescriptorSetStorageBuffers = 155;
    p->limits.maxDescriptorSetStorageBuffersDynamic = 155; p->limits.maxDescriptorSetSampledImages = 1280;
    p->limits.maxDescriptorSetStorageImages = 1280; p->limits.maxDescriptorSetInputAttachments = 1280;
    p->limits.maxVertexInputAttributes = 31; p->limits.maxVertexInputBindings = 31;
    p->limits.maxVertexInputAttributeOffset = 1073741823u; p->limits.maxVertexInputBindingStride = 1073741824u;
    p->limits.maxVertexOutputComponents = 124; p->limits.maxFragmentInputComponents = 124;
    p->limits.maxFragmentOutputAttachments = 8; p->limits.maxFragmentDualSrcAttachments = 1;
    p->limits.maxFragmentCombinedOutputResources = 287; p->limits.maxComputeSharedMemorySize = 32768;
    p->limits.maxComputeWorkGroupCount[0] = 1073741824u; p->limits.maxComputeWorkGroupCount[1] = 1073741824u; p->limits.maxComputeWorkGroupCount[2] = 1073741824u;
    p->limits.maxComputeWorkGroupSize[0] = 1024; p->limits.maxComputeWorkGroupSize[1] = 1024; p->limits.maxComputeWorkGroupSize[2] = 1024;
    p->limits.maxComputeWorkGroupInvocations = 1024;
    p->limits.subPixelPrecisionBits = 8; p->limits.subTexelPrecisionBits = 8; p->limits.mipmapPrecisionBits = 8;
    p->limits.maxViewportDimensions[0] = 16384; p->limits.maxViewportDimensions[1] = 16384;
    p->limits.viewportBoundsRange[0] = -32768; p->limits.viewportBoundsRange[1] = 32767; p->limits.maxViewports = 16;
    p->limits.minMemoryMapAlignment = 64; p->limits.minTexelBufferOffsetAlignment = 16; p->limits.minUniformBufferOffsetAlignment = 16;
    p->limits.minStorageBufferOffsetAlignment = 16; p->limits.minTexelOffset = -8; p->limits.maxTexelOffset = 7;
    p->limits.minTexelGatherOffset = -8; p->limits.maxTexelGatherOffset = 7; p->limits.minInterpolationOffset = -0.5f;
    p->limits.maxInterpolationOffset = 0.4375f; p->limits.subPixelInterpolationOffsetBits = 4;
    p->limits.maxFramebufferWidth = 16384; p->limits.maxFramebufferHeight = 16384; p->limits.maxFramebufferLayers = 2048;
    p->limits.framebufferColorSampleCounts = 0xf; p->limits.framebufferDepthSampleCounts = 0xf;
    p->limits.framebufferStencilSampleCounts = 0xf; p->limits.framebufferNoAttachmentsSampleCounts = 0xf;
    p->limits.maxColorAttachments = 8; p->limits.sampledImageColorSampleCounts = 0xf;
    p->limits.sampledImageIntegerSampleCounts = 0xf; p->limits.sampledImageDepthSampleCounts = 0xf;
    p->limits.sampledImageStencilSampleCounts = 0xf; p->limits.storageImageSampleCounts = 0xf;
    p->limits.standardSampleLocations = VK_TRUE; p->limits.optimalBufferCopyOffsetAlignment = 1;
    p->limits.optimalBufferCopyRowPitchAlignment = 1; p->limits.nonCoherentAtomSize = 16;
    p->limits.maxClipDistances = 8; p->limits.maxCullDistances = 8; p->limits.maxCombinedClipAndCullDistances = 8;
    p->limits.discreteQueuePriorities = 2; p->limits.pointSizeRange[0] = 1; p->limits.pointSizeRange[1] = 511;
    p->limits.lineWidthRange[0] = 1; p->limits.lineWidthRange[1] = 1; p->limits.pointSizeGranularity = 1; p->limits.lineWidthGranularity = 1;
    p->limits.strictLines = VK_FALSE; p->limits.standardSampleLocations = VK_TRUE;
    p->sparseProperties.residencyStandard2DBlockShape = VK_FALSE;
    p->sparseProperties.residencyStandard2DMultisampleBlockShape = VK_FALSE;
    p->sparseProperties.residencyStandard3DBlockShape = VK_FALSE;
    p->sparseProperties.residencyAlignedMipSize = VK_FALSE;
    p->sparseProperties.residencyNonResidentStrict = VK_FALSE;
}
static void ng_fill_core_features(VkPhysicalDeviceFeatures *f) {
    memset(f, 0, sizeof *f);
    f->robustBufferAccess = VK_TRUE; f->fullDrawIndexUint32 = VK_TRUE; f->imageCubeArray = VK_TRUE; f->independentBlend = VK_TRUE;
    f->geometryShader = VK_FALSE; f->tessellationShader = VK_TRUE; f->sampleRateShading = VK_TRUE; f->dualSrcBlend = VK_TRUE;
    f->logicOp = VK_TRUE; f->multiDrawIndirect = VK_TRUE; f->drawIndirectFirstInstance = VK_TRUE; f->depthClamp = VK_TRUE;
    f->depthBiasClamp = VK_TRUE; f->fillModeNonSolid = VK_TRUE; f->depthBounds = VK_FALSE; f->wideLines = VK_TRUE;
    f->largePoints = VK_TRUE; f->alphaToOne = VK_TRUE; f->multiViewport = VK_TRUE; f->samplerAnisotropy = VK_TRUE;
    f->textureCompressionETC2 = VK_TRUE; f->textureCompressionASTC_LDR = VK_TRUE; f->textureCompressionBC = VK_TRUE;
    f->occlusionQueryPrecise = VK_TRUE; f->pipelineStatisticsQuery = VK_FALSE; f->vertexPipelineStoresAndAtomics = VK_TRUE;
    f->fragmentStoresAndAtomics = VK_TRUE; f->shaderTessellationAndGeometryPointSize = VK_TRUE; f->shaderImageGatherExtended = VK_TRUE;
    f->shaderStorageImageExtendedFormats = VK_TRUE; f->shaderStorageImageMultisample = VK_FALSE;
    f->shaderStorageImageReadWithoutFormat = VK_TRUE; f->shaderStorageImageWriteWithoutFormat = VK_TRUE;
    f->shaderUniformBufferArrayDynamicIndexing = VK_TRUE; f->shaderSampledImageArrayDynamicIndexing = VK_TRUE;
    f->shaderStorageBufferArrayDynamicIndexing = VK_TRUE; f->shaderStorageImageArrayDynamicIndexing = VK_TRUE;
    f->shaderClipDistance = VK_TRUE; f->shaderCullDistance = VK_FALSE; f->shaderFloat64 = VK_FALSE;
    f->shaderInt64 = VK_TRUE; f->shaderInt16 = VK_TRUE; f->shaderResourceResidency = VK_FALSE; f->shaderResourceMinLod = VK_TRUE;
    f->sparseBinding = VK_TRUE; f->sparseResidencyBuffer = VK_TRUE; f->sparseResidencyImage2D = VK_TRUE; f->sparseResidencyImage3D = VK_TRUE;
    f->sparseResidency2Samples = VK_TRUE; f->sparseResidency4Samples = VK_TRUE; f->sparseResidency8Samples = VK_TRUE;
    f->sparseResidency16Samples = VK_TRUE; f->sparseResidencyAliased = VK_TRUE; f->variableMultisampleRate = VK_FALSE; f->inheritedQueries = VK_TRUE;
}
static void ng_fill_feature_chain(uint64_t q) {
    for (unsigned i = 0; q && i < 48; i++) {
        uint32_t st = rd32(q); void *ext = PTR(q);
        switch (st) {
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES: {
            VkPhysicalDeviceVulkan11Features *f = ext;
            f->storageBuffer16BitAccess = 1; f->uniformAndStorageBuffer16BitAccess = 1; f->storagePushConstant16 = 1; f->storageInputOutput16 = 1;
            f->multiview = 1; f->multiviewGeometryShader = 0; f->multiviewTessellationShader = 0;
            f->variablePointersStorageBuffer = 1; f->variablePointers = 1; f->protectedMemory = 0; f->samplerYcbcrConversion = 1; f->shaderDrawParameters = 1; break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES: {
            VkPhysicalDeviceVulkan12Features *f = ext;
            f->samplerMirrorClampToEdge = 1; f->drawIndirectCount = 1; f->storageBuffer8BitAccess = 1; f->uniformAndStorageBuffer8BitAccess = 1; f->storagePushConstant8 = 1;
            f->shaderBufferInt64Atomics = 0; f->shaderSharedInt64Atomics = 0; f->shaderFloat16 = 1; f->shaderInt8 = 1; f->descriptorIndexing = 1;
            f->shaderInputAttachmentArrayDynamicIndexing = 1; f->shaderUniformTexelBufferArrayDynamicIndexing = 1; f->shaderStorageTexelBufferArrayDynamicIndexing = 1;
            f->shaderUniformBufferArrayNonUniformIndexing = 1; f->shaderSampledImageArrayNonUniformIndexing = 1; f->shaderStorageBufferArrayNonUniformIndexing = 1;
            f->shaderStorageImageArrayNonUniformIndexing = 1; f->shaderInputAttachmentArrayNonUniformIndexing = 1;
            f->shaderUniformTexelBufferArrayNonUniformIndexing = 1; f->shaderStorageTexelBufferArrayNonUniformIndexing = 1;
            f->descriptorBindingUniformBufferUpdateAfterBind = 1; f->descriptorBindingSampledImageUpdateAfterBind = 1; f->descriptorBindingStorageImageUpdateAfterBind = 1;
            f->descriptorBindingStorageBufferUpdateAfterBind = 1; f->descriptorBindingUniformTexelBufferUpdateAfterBind = 1; f->descriptorBindingStorageTexelBufferUpdateAfterBind = 1;
            f->descriptorBindingUpdateUnusedWhilePending = 1; f->descriptorBindingPartiallyBound = 1; f->descriptorBindingVariableDescriptorCount = 1; f->runtimeDescriptorArray = 1;
            f->samplerFilterMinmax = 0; f->scalarBlockLayout = 1; f->imagelessFramebuffer = 1; f->uniformBufferStandardLayout = 1; f->shaderSubgroupExtendedTypes = 1;
            f->separateDepthStencilLayouts = 1; f->hostQueryReset = 1; f->timelineSemaphore = 1; f->bufferDeviceAddress = 1;
            f->bufferDeviceAddressCaptureReplay = 0; f->bufferDeviceAddressMultiDevice = 0;
            f->vulkanMemoryModel = 1; f->vulkanMemoryModelDeviceScope = 1; f->vulkanMemoryModelAvailabilityVisibilityChains = 0;
            f->shaderOutputViewportIndex = 1; f->shaderOutputLayer = 1; f->subgroupBroadcastDynamicId = 1; break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES: {
            VkPhysicalDeviceVulkan13Features *f = ext;
            f->robustImageAccess = 1; f->inlineUniformBlock = 1; f->descriptorBindingInlineUniformBlockUpdateAfterBind = 1;
            f->pipelineCreationCacheControl = 1; f->privateData = 1; f->shaderDemoteToHelperInvocation = 1; f->shaderTerminateInvocation = 1;
            f->subgroupSizeControl = 1; f->computeFullSubgroups = 1; f->synchronization2 = 1; f->textureCompressionASTC_HDR = 1;
            f->shaderZeroInitializeWorkgroupMemory = 1; f->dynamicRendering = 1; f->shaderIntegerDotProduct = 1; f->maintenance4 = 1; break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES: {
            VkPhysicalDeviceSubgroupSizeControlFeatures *f = ext; f->subgroupSizeControl = 1; f->computeFullSubgroups = 1; break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR: {
            VkPhysicalDeviceFragmentShadingRateFeaturesKHR *f = ext; f->pipelineFragmentShadingRate = 0; f->primitiveFragmentShadingRate = 0; f->attachmentFragmentShadingRate = 0; break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR: {
            VkPhysicalDeviceAccelerationStructureFeaturesKHR *f = ext;
            f->accelerationStructure = 1; f->accelerationStructureCaptureReplay = 0; f->accelerationStructureIndirectBuild = 0;
            f->accelerationStructureHostCommands = 0; f->descriptorBindingAccelerationStructureUpdateAfterBind = 0; break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR: {
            VkPhysicalDeviceRayQueryFeaturesKHR *f = ext; f->rayQuery = 1; break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR: {
            VkPhysicalDeviceRayTracingPipelineFeaturesKHR *f = ext;
            f->rayTracingPipeline = 1; f->rayTracingPipelineShaderGroupHandleCaptureReplay = 0; f->rayTracingPipelineShaderGroupHandleCaptureReplayMixed = 0;
            f->rayTracingPipelineTraceRaysIndirect = 1; f->rayTraversalPrimitiveCulling = 0; break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES: {
            VkPhysicalDeviceBufferDeviceAddressFeatures *f = ext;
            f->bufferDeviceAddress = 1; f->bufferDeviceAddressCaptureReplay = 0; f->bufferDeviceAddressMultiDevice = 0; break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES: {
            VkPhysicalDeviceDescriptorIndexingFeatures *f = ext;
            VkBool32 *bools = &f->shaderInputAttachmentArrayDynamicIndexing;
            uint32_t n = (uint32_t)((sizeof(*f) - offsetof(VkPhysicalDeviceDescriptorIndexingFeatures, shaderInputAttachmentArrayDynamicIndexing)) / sizeof(VkBool32));
            for (uint32_t k = 0; k < n; k++) bools[k] = 1; break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES: { VkPhysicalDeviceTimelineSemaphoreFeatures *f = ext; f->timelineSemaphore = 1; break; }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES: { VkPhysicalDeviceSynchronization2Features *f = ext; f->synchronization2 = 1; break; }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES: { VkPhysicalDeviceDynamicRenderingFeatures *f = ext; f->dynamicRendering = 1; break; }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES: {
            VkPhysicalDeviceVulkanMemoryModelFeatures *f = ext; f->vulkanMemoryModel = 1; f->vulkanMemoryModelDeviceScope = 1; f->vulkanMemoryModelAvailabilityVisibilityChains = 0; break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT: {
            VkPhysicalDeviceRobustness2FeaturesEXT *f = ext; f->robustBufferAccess2 = 0; f->robustImageAccess2 = 1; f->nullDescriptor = 0; break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT: {
            VkPhysicalDeviceShaderAtomicFloatFeaturesEXT *f = ext;
            VkBool32 *bools = &f->shaderBufferFloat32Atomics;
            uint32_t n = (uint32_t)((sizeof(*f) - offsetof(VkPhysicalDeviceShaderAtomicFloatFeaturesEXT, shaderBufferFloat32Atomics)) / sizeof(VkBool32));
            for (uint32_t k = 0; k < n; k++) bools[k] = 1; break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES: { VkPhysicalDeviceShaderIntegerDotProductFeatures *f = ext; f->shaderIntegerDotProduct = 1; break; }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR: { VkPhysicalDeviceShaderClockFeaturesKHR *f = ext; f->shaderSubgroupClock = 1; f->shaderDeviceClock = 1; break; }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR: {
            VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR *f = ext;
            f->workgroupMemoryExplicitLayout = 1; f->workgroupMemoryExplicitLayoutScalarBlockLayout = 1;
            f->workgroupMemoryExplicitLayout8BitAccess = 1; f->workgroupMemoryExplicitLayout16BitAccess = 1; break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_WORKGROUP_MEMORY_FEATURES: { VkPhysicalDeviceZeroInitializeWorkgroupMemoryFeatures *f = ext; f->shaderZeroInitializeWorkgroupMemory = 1; break; }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES: { VkPhysicalDeviceMaintenance4Features *f = ext; f->maintenance4 = 1; break; }
        default: break;
        }
        q = rd64(q + 8);
    }
}
static void ng_fill_props_chain(uint64_t q) {
    for (unsigned i = 0; q && i < 32; i++) {
        void *ext = PTR(q);
        switch (rd32(q)) {
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES: {
            VkPhysicalDeviceSubgroupProperties *p = ext; p->subgroupSize = 32; p->supportedStages = 0x33; p->supportedOperations = 0x6ff; p->quadOperationsInAllStages = VK_TRUE; break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES: {
            VkPhysicalDeviceSubgroupSizeControlProperties *p = ext;
            p->minSubgroupSize = 4; p->maxSubgroupSize = 32; p->maxComputeWorkgroupSubgroups = 256; p->requiredSubgroupSizeStages = 0x3f; break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES: {
            VkPhysicalDeviceDriverProperties *p = ext;
            p->driverID = (VkDriverId)14; strncpy(p->driverName, "MoltenVK", sizeof p->driverName - 1); strncpy(p->driverInfo, "1.4.3", sizeof p->driverInfo - 1);
            p->conformanceVersion.major = 1; p->conformanceVersion.minor = 3; p->conformanceVersion.subminor = 0; p->conformanceVersion.patch = 0; break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR: {
            VkPhysicalDeviceRayTracingPipelinePropertiesKHR *p = ext;
            p->shaderGroupHandleSize = 32; p->maxRayRecursionDepth = 2; p->maxShaderGroupStride = 4294967292u; p->shaderGroupBaseAlignment = 4;
            p->shaderGroupHandleCaptureReplaySize = 32; p->maxRayDispatchInvocationCount = 1073741824u; p->shaderGroupHandleAlignment = 4; p->maxRayHitAttributeSize = 32; break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR: {
            VkPhysicalDeviceAccelerationStructurePropertiesKHR *p = ext;
            p->maxGeometryCount = 16777215; p->maxInstanceCount = 16777215; p->maxPrimitiveCount = 536870911;
            p->maxPerStageDescriptorAccelerationStructures = 16; p->maxPerStageDescriptorUpdateAfterBindAccelerationStructures = 0;
            p->maxDescriptorSetAccelerationStructures = 16; p->maxDescriptorSetUpdateAfterBindAccelerationStructures = 0;
            p->minAccelerationStructureScratchOffsetAlignment = 256; break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES: {
            VkPhysicalDeviceDescriptorIndexingProperties *p = ext;
            p->maxUpdateAfterBindDescriptorsInAllPools = 1073741824u;
            p->shaderUniformBufferArrayNonUniformIndexingNative = 0; p->shaderSampledImageArrayNonUniformIndexingNative = 1;
            p->shaderStorageBufferArrayNonUniformIndexingNative = 0; p->shaderStorageImageArrayNonUniformIndexingNative = 1;
            p->shaderInputAttachmentArrayNonUniformIndexingNative = 1; p->robustBufferAccessUpdateAfterBind = 1; p->quadDivergentImplicitLod = 0;
            p->maxPerStageDescriptorUpdateAfterBindSamplers = 500000; p->maxPerStageDescriptorUpdateAfterBindUniformBuffers = 1000000;
            p->maxPerStageDescriptorUpdateAfterBindStorageBuffers = 1000000; p->maxPerStageDescriptorUpdateAfterBindSampledImages = 1000000;
            p->maxPerStageDescriptorUpdateAfterBindStorageImages = 1000000; p->maxPerStageDescriptorUpdateAfterBindInputAttachments = 256;
            p->maxPerStageUpdateAfterBindResources = 1000000; p->maxDescriptorSetUpdateAfterBindSamplers = 500000;
            p->maxDescriptorSetUpdateAfterBindUniformBuffers = 1000000; p->maxDescriptorSetUpdateAfterBindUniformBuffersDynamic = 1000000;
            p->maxDescriptorSetUpdateAfterBindStorageBuffers = 1000000; p->maxDescriptorSetUpdateAfterBindStorageBuffersDynamic = 1000000;
            p->maxDescriptorSetUpdateAfterBindSampledImages = 1000000; p->maxDescriptorSetUpdateAfterBindStorageImages = 1000000;
            p->maxDescriptorSetUpdateAfterBindInputAttachments = 1280; break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_PROPERTIES: { VkPhysicalDeviceTimelineSemaphoreProperties *p = ext; p->maxTimelineSemaphoreValueDifference = UINT64_MAX; break; }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES: { VkPhysicalDeviceMaintenance3Properties *p = ext; p->maxPerSetDescriptors = 1212; p->maxMemoryAllocationSize = 14302248960ull; break; }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES: { VkPhysicalDeviceMaintenance4Properties *p = ext; p->maxBufferSize = 14302248960ull; break; }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES: {
            VkPhysicalDeviceFloatControlsProperties *p = ext;
            p->denormBehaviorIndependence = 2; p->roundingModeIndependence = 2;
            p->shaderSignedZeroInfNanPreserveFloat16 = 1; p->shaderSignedZeroInfNanPreserveFloat32 = 1; p->shaderSignedZeroInfNanPreserveFloat64 = 1;
            p->shaderDenormPreserveFloat16 = 1; p->shaderDenormPreserveFloat32 = 1; p->shaderDenormPreserveFloat64 = 1;
            p->shaderDenormFlushToZeroFloat16 = 1; p->shaderDenormFlushToZeroFloat32 = 1; p->shaderDenormFlushToZeroFloat64 = 1;
            p->shaderRoundingModeRTEFloat16 = 1; p->shaderRoundingModeRTEFloat32 = 1; p->shaderRoundingModeRTEFloat64 = 1;
            p->shaderRoundingModeRTZFloat16 = 1; p->shaderRoundingModeRTZFloat32 = 1; p->shaderRoundingModeRTZFloat64 = 1; break;
        }
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_PROPERTIES_KHR: {
            VkPhysicalDeviceFragmentShadingRatePropertiesKHR *p = ext;
            p->minFragmentShadingRateAttachmentTexelSize = (VkExtent2D){0,0}; p->maxFragmentShadingRateAttachmentTexelSize = (VkExtent2D){0,0};
            p->maxFragmentSize = (VkExtent2D){0,0}; break;
        }
        default: break;
        }
        q = rd64(q + 8);
    }
}
static int ng_exec_part1(int op, CPU *c) {
    switch (op) {
    case NG_OP_vkCreateInstance: {
        const VkInstanceCreateInfo *ci = PTR(A0); VkInstance *out = PTR(A2);
        if (!ci || !out) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        *out = (VkInstance)(uintptr_t)0x4e475f494e5354ull;
        NG_LOG("instance created api=%u ext=%u", ci->pApplicationInfo ? ci->pApplicationInfo->apiVersion : 0, ci->enabledExtensionCount);
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkDestroyInstance: return RET(VK_SUCCESS), 1;
    case NG_OP_vkEnumerateInstanceExtensionProperties: {
        uint32_t *cnt = PTR(A1); VkExtensionProperties *props = PTR(A2);
        if (!cnt) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        uint32_t n = (uint32_t)(sizeof ng_instance_exts / sizeof *ng_instance_exts);
        if (!props) { *cnt = n; return RET(VK_SUCCESS), 1; }
        uint32_t k = MIN(*cnt, n);
        for (uint32_t i = 0; i < k; i++) { memset(&props[i], 0, sizeof props[i]); strncpy(props[i].extensionName, ng_instance_exts[i].name, sizeof props[i].extensionName - 1); props[i].specVersion = ng_instance_exts[i].ver; }
        *cnt = k; return RET(k < n ? VK_INCOMPLETE : VK_SUCCESS), 1;
    }
    case NG_OP_vkEnumerateInstanceLayerProperties: { if (PTR(A0)) wr32(A0, 0); return RET(VK_SUCCESS), 1; }
    case NG_OP_vkEnumerateDeviceLayerProperties: { if (PTR(A1)) wr32(A1, 0); return RET(VK_SUCCESS), 1; }
    case NG_OP_vkEnumerateInstanceVersion: { if (PTR(A0)) wr32(A0, VK_API_VERSION_1_3); return RET(VK_SUCCESS), 1; }
    case NG_OP_vkEnumeratePhysicalDevices: {
        uint32_t *cnt = PTR(A1); VkPhysicalDevice *out = PTR(A2);
        if (!cnt) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        if (!out) { *cnt = 1; return RET(VK_SUCCESS), 1; }
        if (*cnt == 0) return RET(VK_INCOMPLETE), 1;
        *out = (VkPhysicalDevice)(uintptr_t)0x4e475f50485953ull; *cnt = 1; return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkGetDeviceProcAddr: {
        const char *name = PTR(A1); uint64_t addr = name ? mt8_native_guest_lookup(name) : 0;
        if (name && !addr) NG_LOG("missing device proc %s", name);
        return RET(addr), 1;
    }
    case NG_OP_vkGetInstanceProcAddr: {
        const char *name = PTR(A1); uint64_t addr = 0;
        if (!name) return RET(0), 1;
        addr = mt8_native_guest_lookup(name);
        return RET(addr), 1;
    }
    case NG_OP_vkCreateDevice: {
        const VkDeviceCreateInfo *dci = PTR(A1); VkDevice *out = PTR(A3);
        if (dci) {
            NG_LOG("vkCreateDevice requested %u device extensions:", dci->enabledExtensionCount);
            for (uint32_t ei = 0; ei < dci->enabledExtensionCount; ei++) NG_LOG("  + %s", dci->ppEnabledExtensionNames[ei]);
            NG_LOG("vkCreateDevice pEnabledFeatures=%p pNext=%p", dci->pEnabledFeatures, dci->pNext);
            for (const VkBaseInStructure *nx = dci->pNext; nx; nx = nx->pNext) NG_LOG("  create pNext sType=%u", nx->sType);
        }
        NGDevice *d = ng_new_device(); g_ng_dev = d;
        NG_LOG("device created Metal4 device='%s' queue=%p residency=%p", d.dev.name.UTF8String, d.queue, d.residency);
        if (out) *out = (VkDevice)(uintptr_t)ng_tok(d);
        RET(VK_SUCCESS); return 1;
    }
    case NG_OP_vkDeviceWaitIdle: case NG_OP_vkQueueWaitIdle: {
        if (g_ng_dev) ng_drain_submits(g_ng_dev, 30.0);
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkDestroyDevice: {
        if (g_ng_dev) ng_drain_submits(g_ng_dev, 10.0);
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkGetDeviceQueue: { if (PTR(A3)) wr64(A3, 0x4e475f5155455545ull); return RET(VK_SUCCESS), 1; }
    case NG_OP_vkGetDeviceQueue2: { if (PTR(A2)) wr64(A2, 0x4e475f5155455545ull); return RET(VK_SUCCESS), 1; }
    case NG_OP_vkEnumerateDeviceExtensionProperties: {
        uint32_t *cnt = PTR(A2); VkExtensionProperties *props = PTR(A3);
        if (!cnt) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        uint32_t n = (uint32_t)(sizeof ng_device_exts / sizeof *ng_device_exts);
        if (!props) { *cnt = n; return RET(VK_SUCCESS), 1; }
        uint32_t k = MIN(*cnt, n);
        for (uint32_t i = 0; i < k; i++) { memset(&props[i], 0, sizeof props[i]); strncpy(props[i].extensionName, ng_device_exts[i].name, sizeof props[i].extensionName - 1); props[i].specVersion = ng_device_exts[i].ver; }
        *cnt = k; return RET(k < n ? VK_INCOMPLETE : VK_SUCCESS), 1;
    }
    case NG_OP_vkGetPhysicalDeviceFeatures: {
        VkPhysicalDeviceFeatures *f = PTR(A1); if (f) ng_fill_core_features(f);
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkGetPhysicalDeviceFeatures2: case NG_OP_vkGetPhysicalDeviceFeatures2KHR: {
        if (PTR(A1)) { VkPhysicalDeviceFeatures2 *f = PTR(A1); ng_fill_core_features(&f->features); ng_fill_feature_chain((uint64_t)(uintptr_t)f->pNext); }
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkGetPhysicalDeviceProperties: { if (PTR(A1)) { VkPhysicalDeviceProperties p; ng_fill_props(&p, g_mtl_device.name.UTF8String); memcpy(PTR(A1), &p, sizeof p); } return RET(VK_SUCCESS), 1; }
    case NG_OP_vkGetPhysicalDeviceProperties2: case NG_OP_vkGetPhysicalDeviceProperties2KHR: {
        if (PTR(A1)) { VkPhysicalDeviceProperties2 *p = PTR(A1); ng_fill_props(&p->properties, g_mtl_device.name.UTF8String); ng_fill_props_chain((uint64_t)(uintptr_t)p->pNext); }
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkGetPhysicalDeviceQueueFamilyProperties: case NG_OP_vkGetPhysicalDeviceQueueFamilyProperties2: case NG_OP_vkGetPhysicalDeviceQueueFamilyProperties2KHR: {
        uint32_t *cnt = PTR(A1); void *props = PTR(A2);
        if (!cnt) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        if (!props) { *cnt = 1; return RET(VK_SUCCESS), 1; }
        if (*cnt == 0) return RET(VK_INCOMPLETE), 1;
        if (op == NG_OP_vkGetPhysicalDeviceQueueFamilyProperties) {
            VkQueueFamilyProperties *q = props; memset(q, 0, sizeof *q);
            q->queueFlags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT | VK_QUEUE_SPARSE_BINDING_BIT;
            q->queueCount = 1; q->timestampValidBits = 64; q->minImageTransferGranularity = (VkExtent3D){1,1,1};
        } else {
            VkQueueFamilyProperties2 *q = props; memset(&q->queueFamilyProperties, 0, sizeof q->queueFamilyProperties);
            q->queueFamilyProperties.queueFlags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT | VK_QUEUE_SPARSE_BINDING_BIT;
            q->queueFamilyProperties.queueCount = 1; q->queueFamilyProperties.timestampValidBits = 64;
        }
        *cnt = 1; return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkGetPhysicalDeviceMemoryProperties: case NG_OP_vkGetPhysicalDeviceMemoryProperties2: case NG_OP_vkGetPhysicalDeviceMemoryProperties2KHR: {
        VkPhysicalDeviceMemoryProperties *mp = PTR(op == NG_OP_vkGetPhysicalDeviceMemoryProperties ? A1 : (op == NG_OP_vkGetPhysicalDeviceMemoryProperties2 ? A1 : A1));
        if (op != NG_OP_vkGetPhysicalDeviceMemoryProperties && PTR(A1)) mp = &((VkPhysicalDeviceMemoryProperties2 *)PTR(A1))->memoryProperties;
        if (mp) {
            if (!g_mtl_device) g_mtl_device = MTLCreateSystemDefaultDevice();
            memset(mp, 0, sizeof *mp);
            mp->memoryTypeCount = 3;
            mp->memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT; mp->memoryTypes[0].heapIndex = 0;
            mp->memoryTypes[1].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT; mp->memoryTypes[1].heapIndex = 0;
            mp->memoryTypes[2].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT; mp->memoryTypes[2].heapIndex = 0;
            uint64_t heapsz = g_mtl_device ? g_mtl_device.recommendedMaxWorkingSetSize : 14173392076ull;
            static int hbInit = 0; static uint64_t hbHardware = 0, hbLimit = 0;
            if (!hbInit) {
                hbHardware = heapsz;
                const char *v = getenv("MT8_HEAP_BUDGET_MB");
                if (v && *v) { long long mb = atoll(v); if (mb >= 2048) hbLimit = (uint64_t)mb * 1000000ull; }
                hbInit = 1;
                NG_LOG("HEAPBUDGET hardware_mb=%.0f override_mb=%.0f reported_mb=%.0f", (double)hbHardware / 1e6,
                       (double)hbLimit / 1e6, (double)(hbLimit && hbLimit < hbHardware ? hbLimit : hbHardware) / 1e6);
            }
            if (hbLimit && hbLimit < heapsz) heapsz = hbLimit;
            mp->memoryHeapCount = 1; mp->memoryHeaps[0].size = heapsz;
            mp->memoryHeaps[0].flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
            if (op != NG_OP_vkGetPhysicalDeviceMemoryProperties && PTR(A1)) {
                const VkPhysicalDeviceMemoryProperties2 *m2 = PTR(A1);
                for (const VkBaseInStructure *nx = m2->pNext; nx; nx = nx->pNext) {
                    if (nx->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT) {
                        VkPhysicalDeviceMemoryBudgetPropertiesEXT *bp = (VkPhysicalDeviceMemoryBudgetPropertiesEXT *)(void *)nx;
                        uint64_t usedNow = g_mtl_device ? (uint64_t)g_mtl_device.currentAllocatedSize : 0;
                        for (int i = 0; i < VK_MAX_MEMORY_HEAPS; i++) { bp->heapBudget[i] = i == 0 ? heapsz : 0; bp->heapUsage[i] = i == 0 ? MIN(usedNow, heapsz) : 0; }
                    }
                }
            }
        }
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkGetPhysicalDeviceFormatProperties: case NG_OP_vkGetPhysicalDeviceFormatProperties2: case NG_OP_vkGetPhysicalDeviceFormatProperties2KHR: {
        VkFormatProperties fp; memset(&fp, 0, sizeof fp);
        uint32_t rtmask = ~0u;
        fp.bufferFeatures = 0x3fffffffu & rtmask;
        fp.linearTilingFeatures = fp.optimalTilingFeatures = 0x3fffffffu & rtmask;
        if (op == NG_OP_vkGetPhysicalDeviceFormatProperties) { if (PTR(A2)) memcpy(PTR(A2), &fp, sizeof fp); }
        else { VkFormatProperties2 *o = PTR(A2); if (o) { memcpy(&o->formatProperties, &fp, sizeof fp);
            for (const VkBaseInStructure *nx = o->pNext; nx; nx = nx->pNext) if (nx->sType == VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3) {
                VkFormatProperties3 *f3 = (VkFormatProperties3 *)(void *)nx;
                f3->linearTilingFeatures = (VkFormatFeatureFlags2)fp.linearTilingFeatures; f3->optimalTilingFeatures = (VkFormatFeatureFlags2)fp.optimalTilingFeatures; f3->bufferFeatures = (VkFormatFeatureFlags2)fp.bufferFeatures;
            } } }
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkGetPhysicalDeviceToolProperties: { if (PTR(A1)) wr32(A1, 0); return RET(VK_SUCCESS), 1; }
    case NG_OP_vkGetPhysicalDeviceSparseImageFormatProperties: case NG_OP_vkGetPhysicalDeviceSparseImageFormatProperties2: case NG_OP_vkGetPhysicalDeviceSparseImageFormatProperties2KHR:
        return RET(VK_SUCCESS), 1;
    case NG_OP_vkGetPhysicalDeviceImageFormatProperties2: case NG_OP_vkGetPhysicalDeviceImageFormatProperties2KHR: {
        const VkPhysicalDeviceImageFormatInfo2 *fi = PTR(A1); VkImageFormatProperties2 *out = PTR(A2);
        if (!fi || !out) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        if (ng_pf(fi->format) == MTLPixelFormatInvalid) return RET(VK_ERROR_FORMAT_NOT_SUPPORTED), 1;
        VkImageFormatProperties *p = &out->imageFormatProperties;
        memset(p, 0, sizeof *p);
        p->maxExtent = (VkExtent3D){16384, 16384, 2048}; p->maxMipLevels = 15; p->maxArrayLayers = 2048;
        p->sampleCounts = VK_SAMPLE_COUNT_1_BIT; p->maxResourceSize = 0x100000000ull;
        for (const VkBaseInStructure *nx = out->pNext; nx; nx = nx->pNext) {
            if (nx->sType == VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES) {
                VkExternalImageFormatProperties *ep = (VkExternalImageFormatProperties *)(void *)nx;
                memset(&ep->externalMemoryProperties, 0, sizeof ep->externalMemoryProperties);
                ep->externalMemoryProperties.externalMemoryFeatures = 0;
            }
        }
        return RET(VK_SUCCESS), 1;
    }

    // ---------------- memory / buffers / images / samplers ----------------
    case NG_OP_vkAllocateMemory: {
        const VkMemoryAllocateInfo *ai = PTR(A1); VkDeviceMemory *out = PTR(A3);
        if (out) *out = 0;
        if (!g_ng_dev || !ai || !out) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        uint64_t size = MAX(ai->allocationSize, 1ull);
        /* Lazy backing: image-only allocations never need an MTLBuffer; creating one in
         * addition to the MTLTexture doubled renderer texture memory (46 GB observed). */
        atomic_fetch_add(&g_dbg_mem_bytes, size);
        atomic_fetch_add(&g_dbg_alloc_calls, 1);
        { uint64_t old = atomic_load(&g_dbg_mem_max); while (size > old && !atomic_compare_exchange_weak(&g_dbg_mem_max, &old, size)) {} }
        NGMemory *m = [NGMemory new]; m.size = size; m.typeIndex = ai->memoryTypeIndex;
        pthread_mutex_lock(&g_allMemBlocksLock);
        if (!g_allMemBlocks) g_allMemBlocks = [NSHashTable weakObjectsHashTable];
        [g_allMemBlocks addObject:m];
        pthread_mutex_unlock(&g_allMemBlocksLock);
        atomic_fetch_add(&g_live_mem_bytes, size);
        { static _Atomic int alog; int ai2 = atomic_fetch_add(&alog, 1); if (ai2 < 24) NG_LOG("ALLOCMEM #%d handle=%p size=%llu type=%u", ai2, m, (unsigned long long)size, ai->memoryTypeIndex); }
        *out = (VkDeviceMemory)(uintptr_t)ng_tok(m);
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkFreeMemory: {
        NGMemory *m = NG_TAKE(NGMemory, A1);
        if (m) {
            pthread_mutex_lock(&g_allMemBlocksLock);
            [g_allMemBlocks removeObject:m];
            pthread_mutex_unlock(&g_allMemBlocksLock);
            uint64_t sz = m.size; atomic_fetch_sub(&g_live_mem_bytes, sz);
            pthread_mutex_lock(&g_sparseLock);
            if (m.sparseUsedByMap) {
                uint64_t hs = m.sparseHeap ? (uint64_t)m.sparseHeap.size : 0;
                m.sparseUsedByMap = NO;
                uint64_t cur = atomic_load(&g_sparseBackingHeapBytes);
                if (cur >= hs) atomic_fetch_sub(&g_sparseBackingHeapBytes, hs); else atomic_store(&g_sparseBackingHeapBytes, 0);
            }
            pthread_mutex_unlock(&g_sparseLock);
            ng_sparse_detach_memory(m);
            if (m.mtl) {
                if (m.metalBytes) {
                    uint64_t cur = atomic_load(&g_dbg_live_mtl_buf_bytes);
                    if (cur >= m.metalBytes) atomic_fetch_sub(&g_dbg_live_mtl_buf_bytes, m.metalBytes); else atomic_store(&g_dbg_live_mtl_buf_bytes, 0);
                }
                [g_ng_dev removeResidentLater:m.mtl];
            }
            if (m.sparseHeap) {
                if (m.sparseHeapResident) [g_ng_dev removeResidentLater:(id<MTLAllocation>)m.sparseHeap];
                m.sparseHeap = nil; m.sparseHeapResident = NO; m.sparseCpuBase = NULL;
            }
            if (m.imgHeap) {
                if (m.heapBytes) atomic_fetch_sub(&g_dbg_live_img_heap_bytes, m.heapBytes);
                if (atomic_load(&g_dbg_live_img_heap_count)) atomic_fetch_sub(&g_dbg_live_img_heap_count, 1);
                [g_ng_dev removeResidentLater:(id<MTLAllocation>)m.imgHeap];
            }
            m.mtl = nil; m.metalBytes = 0; m.imgHeap = nil; m.heapBytes = 0;
        }
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkMapMemory: {
        NGMemory *m = NG_OBJ(NGMemory, A1); uint64_t off = A2, size = A3; VkMemoryMapFlags flags = (VkMemoryMapFlags)AN(4); void **out = PTR(AN(5)); (void)flags;
        if (!m || !out) return RET(VK_ERROR_MEMORY_MAP_FAILED), 1;
        if (off > m.size) return RET(VK_ERROR_MEMORY_MAP_FAILED), 1;
        if (size && size != VK_WHOLE_SIZE && size > m.size - off) return RET(VK_ERROR_MEMORY_MAP_FAILED), 1;
        { pthread_mutex_lock(&g_sparseLock); if (m.sparseBoundPages > 0) ng_sparse_note_overlap_locked(m, "map-sparse-memory", NO); pthread_mutex_unlock(&g_sparseLock); }
        id<MTLBuffer> mb = [m ensureBuffer];
        if (!mb) return RET(VK_ERROR_OUT_OF_DEVICE_MEMORY), 1;
        *out = (uint8_t *)mb.contents + off; m.mapped = YES;
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkUnmapMemory: { NGMemory *m = NG_OBJ(NGMemory, A1); if (m) m.mapped = NO; return RET(VK_SUCCESS), 1; }
    case NG_OP_vkCreateBuffer: {
        const VkBufferCreateInfo *bi = PTR(A1); VkBuffer *out = PTR(A3); if (out) *out = 0;
        if (!bi || !out || !bi->size) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        NGBuffer *b = [NGBuffer new]; b.device = g_ng_dev; b.size = bi->size; b.usage = bi->usage; b.flags = bi->flags;
        if (bi->size >= (16ull << 20)) {
            static _Atomic int blog;
            int bn = atomic_fetch_add(&blog, 1);
            if (bn < 80) NG_LOG("BIGBUF #%d handle=%p size_mb=%.2f usage=0x%x flags=0x%x", bn, (__bridge void *)b,
                                (double)bi->size / 1e6, bi->usage, bi->flags);
        }
        if (bi->flags & (VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT)) {
            static int sparseFullEnv = -1;
            if (sparseFullEnv < 0) { const char *v = getenv("MT8_SPARSE_FULL"); sparseFullEnv = (v && *v) ? 1 : 0; }
            BOOL usePlacement = NO;
            id<MTLBuffer> mtl = nil;
            if (!sparseFullEnv && [g_ng_dev.dev respondsToSelector:@selector(newBufferWithLength:options:placementSparsePageSize:)]) {
                @try {
                    mtl = [g_ng_dev.dev newBufferWithLength:(NSUInteger)bi->size options:MTLResourceStorageModePrivate placementSparsePageSize:MTLSparsePageSize64];
                } @catch (NSException *ex) { mtl = nil; (void)ex; }
                if (mtl) usePlacement = YES;
            }
            if (!mtl) {
                MTLResourceOptions spopts = MTLResourceStorageModeShared;
                if (g_hazard_untracked) spopts |= MTLResourceHazardTrackingModeUntracked;
                mtl = [g_ng_dev.dev newBufferWithLength:(NSUInteger)bi->size options:spopts];
                if (!mtl) return RET(VK_ERROR_OUT_OF_DEVICE_MEMORY), 1;
            }
            b.mtl = mtl; b.mtlOffset = 0; b.gpuAddress = mtl.gpuAddress; b.bound = YES;
            int sn = atomic_fetch_add(&g_dbg_sparse_buf_created, 1);
            if (usePlacement) {
                [g_ng_dev addResident:(id<MTLAllocation>)mtl];
                ng_sparse_created(b, bi, sn, YES);
                atomic_fetch_add(&g_ngBufEpoch, 1);
                ng_register_range_ex(b.gpuAddress, b.size, NULL, mtl, b);
            } else {
                uint64_t asz = mtl.allocatedSize ? (uint64_t)mtl.allocatedSize : (uint64_t)bi->size;
                atomic_fetch_add(&g_dbg_live_sparse_buf_bytes, asz);
                atomic_fetch_add(&g_dbg_live_sparse_buf_count, 1);
                ng_sparse_created(b, bi, sn, NO);
                atomic_fetch_add(&g_ngBufEpoch, 1);
                ng_register_range(b.gpuAddress, b.size, mtl.contents, mtl);
            }
        } else {
            // Buffers are backed from memory at BindBufferMemory; device-address buffers may be bound later.
        }
        *out = (VkBuffer)(uintptr_t)ng_tok(b); return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkDestroyBuffer: {
        NGBuffer *b = (__bridge NGBuffer *)(void *)(uintptr_t)A1;
        if (b) {
            if (b.gpuAddress) ng_unregister_range(b.gpuAddress, b.size);
            if (b.mtl && (b.flags & (VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT))) {
                BOOL placement = b.sparse ? (b.sparse->placement != 0) : NO;
                ng_sparse_destroyed(b);
                if (!placement) {
                    uint64_t asz = b.mtl.allocatedSize ? (uint64_t)b.mtl.allocatedSize : b.size;
                    uint64_t cur = atomic_load(&g_dbg_live_sparse_buf_bytes);
                    if (cur >= asz) atomic_fetch_sub(&g_dbg_live_sparse_buf_bytes, asz); else atomic_store(&g_dbg_live_sparse_buf_bytes, 0);
                    if (atomic_load(&g_dbg_live_sparse_buf_count)) atomic_fetch_sub(&g_dbg_live_sparse_buf_count, 1);
                }
                [g_ng_dev removeResidentLater:b.mtl];
            }
            // Wrapper tokens may outlive the handle (stale-handle safety), so drop
            // strong references to shared backing/memory here to avoid pinning memory.
            if (b.bound && b.memory) {
                NGMemory *bm = b.memory;
                @synchronized(bm) {
                    if (bm.liveBufBinds) bm.liveBufBinds--;
                    if (bm.liveBufBytes >= b.size) bm.liveBufBytes -= b.size; else bm.liveBufBytes = 0;
                    bm.bufDestroyed++;
                }
            }
            b.mtl = nil; b.memory = nil; b.gpuAddress = 0; b.address = 0;
            b.bound = NO; b.wantResident = NO;
        }
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkGetBufferMemoryRequirements: case NG_OP_vkGetBufferMemoryRequirements2: case NG_OP_vkGetBufferMemoryRequirements2KHR: {
        uint64_t bh = op == NG_OP_vkGetBufferMemoryRequirements ? A1 : (((const VkBufferMemoryRequirementsInfo2 *)PTR(A1)) ? (uint64_t)(uintptr_t)((const VkBufferMemoryRequirementsInfo2 *)PTR(A1))->buffer : 0);
        VkMemoryRequirements *req = PTR(op == NG_OP_vkGetBufferMemoryRequirements ? A2 : (op == NG_OP_vkGetBufferMemoryRequirements2 || op == NG_OP_vkGetBufferMemoryRequirements2KHR ? (uint64_t)(uintptr_t)&((VkMemoryRequirements2 *)PTR(A2))->memoryRequirements : 0));
        NGBuffer *b = NG_OBJ(NGBuffer, bh);
        if (req) { memset(req, 0, sizeof *req); if (b) { BOOL sp = (b.flags & (VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT)) != 0;
            req->size = sp ? ((b.size + 65535ull) & ~65535ull) : b.size; req->alignment = sp ? 65536 : 256; req->memoryTypeBits = 0x7; } }
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkBindBufferMemory: {
        NGBuffer *b = NG_OBJ(NGBuffer, A1); NGMemory *m = NG_OBJ(NGMemory, A2); uint64_t off = A3;
        if (!b) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        if (b.mtl && (b.flags & (VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT))) {
            static _Atomic int sblog; int sn = atomic_fetch_add(&sblog, 1);
            if (sn < 16) NG_LOG("SPARSEBIND #%d buf=%p bsize=%llu mem=%p msize=%llu moff=%llu flags=0x%x", sn, (__bridge void *)b,
                                 (unsigned long long)b.size, (__bridge void *)m, (unsigned long long)(m ? m.size : 0),
                                 (unsigned long long)off, b.flags);
            if (b.sparse) {
                VkSparseMemoryBind wb; memset(&wb, 0, sizeof wb);
                wb.resourceOffset = 0; wb.size = b.size; wb.memory = (VkDeviceMemory)(uintptr_t)A2; wb.memoryOffset = off;
                ng_sparse_handle_binds(b, &wb, 1, NULL);
            }
            b.memory = m; b.memOffset = off;
            return RET(VK_SUCCESS), 1;  // sparse buffer owns full backing
        }
        if (!m || b.bound) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        if (off > m.size || b.size > m.size - off) return RET(VK_ERROR_OUT_OF_DEVICE_MEMORY), 1;
        { pthread_mutex_lock(&g_sparseLock);
          m.ordinaryBindCount++; m.ordinaryBindBytes += b.size;
          m.bufBindCount++; m.liveBufBinds++; m.liveBufBytes += b.size;
          if (b.size >= m.lastBufSize) { m.lastBufSize = b.size; m.lastBufUsage = b.usage; m.lastBufFlags = b.flags; }
          if (m.sparseBoundPages > 0) ng_sparse_note_overlap_locked(m, "ordinary-buffer-bind", NO);
          pthread_mutex_unlock(&g_sparseLock); }
        /* P15: guest acceleration-structure storage buffers are pure backing for
         * VkAccelerationStructureKHR objects. The native RT path owns independent
         * Metal acceleration structures and never reads this buffer's contents;
         * skip backing the block with a full-size MTLBuffer and keep only a small
         * placeholder for a non-null device address. */
        if ((b.usage & 0x00100000u) && !(b.usage & ~(0x00100000u | 0x00020000u)) && !b.flags) {
            id<MTLBuffer> ph = [g_ng_dev.dev newBufferWithLength:65536 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
            if (ph) {
                static _Atomic int aslog;
                int an = atomic_fetch_add(&aslog, 1);
                if (an < 8) NG_LOG("ASSTORAGE_SKIP #%d buf=%p size_mb=%.2f usage=0x%x mem=%p msize_mb=%.2f", an, (__bridge void *)b,
                                   (double)b.size / 1e6, b.usage, (__bridge void *)m, (double)m.size / 1e6);
                b.memory = m; b.memOffset = off; b.mtl = ph; b.mtlOffset = 0;
                b.gpuAddress = ph.gpuAddress; b.address = b.gpuAddress; b.bound = YES;
                atomic_fetch_add(&g_ngBufEpoch, 1);
                return RET(VK_SUCCESS), 1;
            }
        }
        id<MTLBuffer> mb = [m ensureBuffer];
        if (!mb) return RET(VK_ERROR_OUT_OF_DEVICE_MEMORY), 1;
        b.memory = m; b.memOffset = off; b.mtl = mb; b.mtlOffset = off; b.gpuAddress = mb.gpuAddress + off; b.address = b.gpuAddress;
        b.bound = YES;
        atomic_fetch_add(&g_ngBufEpoch, 1);
        ng_register_range(b.gpuAddress, b.size, (const uint8_t *)mb.contents + off, mb);
        if (b.wantResident) { b.wantResident = NO; [g_ng_dev useResident:(id<MTLAllocation>)b.mtl]; }
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkGetBufferDeviceAddress: case NG_OP_vkGetBufferDeviceAddressKHR: {
        const VkBufferDeviceAddressInfo *bi = PTR(A1);
        NGBuffer *b = bi ? NG_OBJ(NGBuffer, (uint64_t)(uintptr_t)bi->buffer) : nil;
        if (!b || !b.bound) return RET(0), 1;
        return RET(b.gpuAddress), 1;
    }
    case NG_OP_vkCreateImage: {
        const VkImageCreateInfo *ci = PTR(A1); VkImage *out = PTR(A3); if (out) *out = 0;
        if (!ci || !out) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        if (ng_pf(ci->format) == MTLPixelFormatInvalid) { NG_LOG("FATAL vkCreateImage unsupported format=%d %ux%u usage=0x%x", ci->format, ci->extent.width, ci->extent.height, ci->usage); abort(); }
        NGImage *im = [NGImage new]; im.device = g_ng_dev; VkImageCreateInfo iciary = *ci; im.ci = iciary;
        MTLTextureDescriptor *td = ng_texture_desc(&iciary);
        MTLSizeAndAlign sa = [g_ng_dev.dev heapTextureSizeAndAlignWithDescriptor:td];
        im.size = sa.size ? sa.size : 256; im.alignment = sa.align ? sa.align : 256;
        *out = (VkImage)(uintptr_t)ng_tok(im); return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkDestroyImage: {
        NGImage *im = (__bridge NGImage *)(void *)(uintptr_t)A1;
        if (im) {
            if (im.logicalBytes) {
                uint32_t fi = (uint32_t)im.ci.format;
                if (fi < NG_IMG_HIST_N) { uint64_t hv = atomic_load(&g_img_hist_bytes[fi]); uint64_t sub = MIN(hv, (uint64_t)im.logicalBytes); if (sub) atomic_fetch_sub(&g_img_hist_bytes[fi], sub); if (atomic_load(&g_img_hist_count[fi])) atomic_fetch_sub(&g_img_hist_count[fi], 1); }
                atomic_fetch_sub(&g_dbg_img_logical_live_bytes, im.logicalBytes);
                im.logicalBytes = 0;
            }
            if (im.allocBytes) {
                atomic_fetch_sub(&g_dbg_live_img_bytes, im.allocBytes);
                atomic_fetch_sub(&g_dbg_live_img_standalone_bytes, im.allocBytes);
                atomic_fetch_sub(&g_dbg_live_img_count, 1);
                atomic_fetch_add(&g_dbg_img_destroyed, 1);
                im.allocBytes = 0;
            } else if (im.heap) {
                atomic_fetch_sub(&g_dbg_live_img_count, 1);
                atomic_fetch_add(&g_dbg_img_destroyed, 1);
            }
            for (NGImageView *v in im.views) {
                if (v.mtl && v.mtl != im.mtl && !im.heap) [g_ng_dev removeResidentLater:v.mtl];
                v.mtl = nil;
            }
            [im.views removeAllObjects];
            if (im.bindMemory) {
                NGMemory *bm = im.bindMemory;
                @synchronized(bm) {
                    if (bm.imgPageRefs) {
                        uint64_t np = bm.imgPageRefs.length / 2u;
                        uint16_t *rc = (uint16_t *)bm.imgPageRefs.mutableBytes;
                        uint64_t p1 = MIN(im.bindPageEnd, np);
                        for (uint64_t p = im.bindPageStart; p < p1; p++) {
                            if (rc[p] > 0) { rc[p]--; if (rc[p] == 0 && bm.imgPagesUsed) bm.imgPagesUsed--; }
                        }
                    }
                    if (bm.imgLiveCount) bm.imgLiveCount--;
                    if (bm.imgLiveBytes >= im.bindSize) bm.imgLiveBytes -= im.bindSize; else bm.imgLiveBytes = 0;
                    if (bm.imgMipsTotal >= (uint64_t)im.mipCount) bm.imgMipsTotal -= (uint64_t)im.mipCount; else bm.imgMipsTotal = 0;
                    { uint64_t sm = (uint64_t)__builtin_popcountll(im.mipSeenMask);
                      if (bm.imgMipsSeen >= sm) bm.imgMipsSeen -= sm; else bm.imgMipsSeen = 0; }
                    bm.imgDestroyed++;
                }
                im.bindMemory = nil;
            }
            if (im.mtl && !im.swapchainOwned && !im.heap) [g_ng_dev removeResidentLater:im.mtl];
            im.mtl = nil; im.heap = nil; im.bound = NO;
        }
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkGetImageMemoryRequirements: case NG_OP_vkGetImageMemoryRequirements2: case NG_OP_vkGetImageMemoryRequirements2KHR: {
        uint64_t ih = 0; VkMemoryRequirements *req = NULL;
        if (op == NG_OP_vkGetImageMemoryRequirements) { ih = A1; req = PTR(A2); }
        else { const VkImageMemoryRequirementsInfo2 *info = PTR(A1); ih = info ? (uint64_t)(uintptr_t)info->image : 0; req = PTR(A2) ? (VkMemoryRequirements *)&((VkMemoryRequirements2 *)PTR(A2))->memoryRequirements : NULL; }
        NGImage *im = NG_OBJ(NGImage, ih);
        if (req) { memset(req, 0, sizeof *req); if (im) { req->size = im.size; req->alignment = im.alignment; req->memoryTypeBits = 0x3; } }
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkBindImageMemory: {
        NGImage *im = NG_OBJ(NGImage, A1); NGMemory *m = NG_OBJ(NGMemory, A2); uint64_t boff = A3;
        if (!im || im.bound || !m) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        { pthread_mutex_lock(&g_sparseLock);
          m.ordinaryBindCount++; m.ordinaryBindBytes += im.size;
          m.imgUsageOr |= im.ci.usage;
          if (m.imgUsageAnd == 0) m.imgUsageAnd = ~0ull;
          m.imgUsageAnd &= (uint64_t)im.ci.usage;
          if (m.sparseBoundPages > 0) ng_sparse_note_overlap_locked(m, "ordinary-image-bind", NO);
          pthread_mutex_unlock(&g_sparseLock); }
        if (boff > m.size || im.size > m.size - boff) {
            NG_LOG("WARN vkBindImageMemory out of range off=%llu size=%llu mem=%llu", (unsigned long long)boff, (unsigned long long)im.size, (unsigned long long)m.size);
        }
        { static int mtr = -1; if (mtr < 0) { const char *v = getenv("MT8_IMG_TRACE"); mtr = (v && *v) ? 1 : 0; }
          if (mtr) { static _Atomic int bil; int bi2 = atomic_fetch_add(&bil, 1); if (bi2 < 30 || (bi2 % 2000) == 0) NG_LOG("BINDIMG #%d img=%p mem=%p msize=%llu off=%llu size=%llu fmt=%d %ux%ux%u mips=%u layers=%u samples=%u usage=0x%x", bi2, im, m, (unsigned long long)(m ? m.size : 0), (unsigned long long)boff, (unsigned long long)im.size, (int)im.ci.format, im.ci.extent.width, im.ci.extent.height, im.ci.extent.depth, im.ci.mipLevels, im.ci.arrayLayers, im.ci.samples, im.ci.usage); } }
        atomic_fetch_add(&g_dbg_bind_calls, 1);
        VkImageCreateInfo ci = im.ci;
        MTLTextureDescriptor *td = ng_texture_desc(&ci);
        id<MTLHeap> heap = nil;
        id<MTLTexture> tex = nil;
        /* VkDeviceMemory-backed image aliasing: the engine suballocates/aliases
         * many VkImages onto a small number of VkDeviceMemory blocks. Metal
         * placement heaps implement the same aliasing semantics (overlapping
         * placement ranges are implicitly aliased) and bound live texture
         * memory by the actual VkDeviceMemory size instead of the sum of every
         * aliased VkImage. */
        if (!m.usedByBuffer) {
            heap = [m ensureImageHeap];
            if (heap) {
                td.hazardTrackingMode = (MTLHazardTrackingMode)MTLResourceHazardTrackingModeUntracked;
                MTLSizeAndAlign sa = [g_mtl_device heapTextureSizeAndAlignWithDescriptor:td];
                NSUInteger align = sa.align ? sa.align : 1;
                if ((boff % align) == 0 && boff + im.size <= (uint64_t)heap.size) {
                    @try { tex = [heap newTextureWithDescriptor:td offset:(NSUInteger)boff]; } @catch (NSException *ex) { tex = nil; }
                }
                if (tex) {
                    atomic_fetch_add(&g_dbg_img_heap_binds, 1);
                } else {
                    atomic_fetch_add(&g_dbg_img_heap_fallbacks, 1);
                    static _Atomic int hflog; if (atomic_fetch_add(&hflog, 1) < 12)
                        NG_LOG("WARN heap texture placement failed fmt=%d %ux%u off=%llu align=%lu heapSize=%lu imgSize=%llu", ci.format, ci.extent.width, ci.extent.height, (unsigned long long)boff, (unsigned long)align, (unsigned long)heap.size, (unsigned long long)im.size);
                    heap = nil;
                }
            }
        } else {
            static _Atomic int mixlog; if (atomic_fetch_add(&mixlog, 1) < 8)
                NG_LOG("WARN memory used by both buffer and image: mem=%p size=%llu (image gets standalone texture)", m, (unsigned long long)m.size);
            atomic_fetch_add(&g_dbg_img_heap_fallbacks, 1);
        }
        if (!tex) {
            td.hazardTrackingMode = g_hazard_untracked ? (MTLHazardTrackingMode)MTLResourceHazardTrackingModeUntracked : (MTLHazardTrackingMode)MTLResourceHazardTrackingModeDefault;
            tex = [g_mtl_device newTextureWithDescriptor:td];
        }
        if (!tex) { NG_LOG("FATAL texture allocation failed fmt=%d %ux%u", ci.format, ci.extent.width, ci.extent.height); abort(); }
        im.mtl = tex;
        im.heap = heap;
        if (heap) {
            @synchronized(m) {
                uint64_t pages = (m.size + 65535ull) / 65536ull;
                if (!m.imgPageRefs) m.imgPageRefs = [NSMutableData dataWithLength:(NSUInteger)MAX(pages, 1ull) * 2u];
                uint64_t np = m.imgPageRefs.length / 2u;
                uint64_t p0 = boff / 65536ull;
                uint64_t p1 = (boff + im.size + 65535ull) / 65536ull;
                if (p1 > np) p1 = np;
                uint16_t *rc = (uint16_t *)m.imgPageRefs.mutableBytes;
                for (uint64_t p = p0; p < p1; p++) {
                    if (rc[p] == 0) m.imgPagesUsed++;
                    if (rc[p] < 65535u) rc[p]++;
                }
                if (m.imgPagesUsed > m.imgPagePeak) m.imgPagePeak = m.imgPagesUsed;
                m.imgLiveCount++; m.imgLiveBytes += im.size; m.imgTotalBinds++;
                im.mipCount = im.ci.mipLevels ? im.ci.mipLevels : 1u;
                im.mipSeenMask = 0;
                m.imgMipsTotal += (uint64_t)im.mipCount;
                if (boff + im.size > m.imgMaxOffsetEnd) m.imgMaxOffsetEnd = boff + im.size;
                im.bindMemory = m; im.bindPageStart = p0; im.bindPageEnd = p1; im.bindOffset = boff; im.bindSize = im.size;
            }
        }
        { NSUInteger asz = im.mtl.allocatedSize ? im.mtl.allocatedSize : im.size;
          im.logicalBytes = asz;
          atomic_fetch_add(&g_dbg_img_logical_live_bytes, asz);
          if (heap) {
              atomic_fetch_add(&g_dbg_live_img_count, 1);
              atomic_fetch_add(&g_dbg_img_created, 1);
          } else {
              im.allocBytes = asz;
              atomic_fetch_add(&g_dbg_img_bytes, asz);
              atomic_fetch_add(&g_dbg_live_img_bytes, asz);
              atomic_fetch_add(&g_dbg_live_img_standalone_bytes, asz);
              atomic_fetch_add(&g_dbg_live_img_count, 1);
              atomic_fetch_add(&g_dbg_img_created, 1);
          }
          { uint32_t fi = (uint32_t)ci.format; if (fi < NG_IMG_HIST_N) { atomic_fetch_add(&g_img_hist_bytes[fi], asz); atomic_fetch_add(&g_img_hist_count[fi], 1); }
            uint64_t req = (uint64_t)ci.extent.width * ci.extent.height * (ci.extent.depth ? ci.extent.depth : 1) * (uint64_t)MAX(ci.arrayLayers, 1u) * 4ull;
            if (req < (1ull<<20)) atomic_fetch_add(&g_img_req_mb_hist[0], 1);
            else if (req < (16ull<<20)) atomic_fetch_add(&g_img_req_mb_hist[1], 1);
            else if (req < (64ull<<20)) atomic_fetch_add(&g_img_req_mb_hist[2], 1);
            else if (req < (256ull<<20)) atomic_fetch_add(&g_img_req_mb_hist[3], 1);
            else if (req < (1024ull<<20)) atomic_fetch_add(&g_img_req_mb_hist[4], 1);
            else atomic_fetch_add(&g_img_req_mb_hist[5], 1); }
          uint64_t old = atomic_load(&g_dbg_img_max); while (asz > old && !atomic_compare_exchange_weak(&g_dbg_img_max, &old, asz)) {} }
        im.bound = YES;
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCreateImageView: {
        const VkImageViewCreateInfo *ci = PTR(A1); VkImageView *out = PTR(A3); if (out) *out = 0;
        if (!ci || !out) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        NGImage *im = NG_OBJ(NGImage, (uint64_t)(uintptr_t)ci->image);
        if (!im) { NG_LOG("FATAL image view missing image handle=0x%llx", (unsigned long long)(uintptr_t)ci->image); abort(); }
        if (!im.mtl && !im.swapchainOwned) { NG_LOG("FATAL image view on unbound image handle=0x%llx", (unsigned long long)(uintptr_t)ci->image); abort(); }
        NGImageView *v = [NGImageView new]; v.image = im; v.ci = *ci; v.imageHandle = (uint64_t)(uintptr_t)ci->image;
        if (im.mtl) {
            v.mtl = ng_make_view_texture(v);
            if (!v.mtl) { NG_LOG("FATAL image view creation failed fmt=%d type=%d", ci->format, ci->viewType); abort(); }
            if (im.swapchainOwned) v.dynamic = YES;
        }
        [im.views addObject:v];
        *out = (VkImageView)(uintptr_t)ng_tok(v); return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkDestroyImageView: {
        NGImageView *v = (__bridge NGImageView *)(void *)(uintptr_t)A1;
        if (v) {
            if (v.image) {
                [v.image.views removeObjectIdenticalTo:v];
                if (v.mtl && !v.image.swapchainOwned) [g_ng_dev removeResidentLater:v.mtl];
                else if (v.mtl && v.image.swapchainOwned && v.mtl != v.image.mtl) [g_ng_dev removeResidentLater:v.mtl];
            }
            v.mtl = nil; v.image = nil;
        }
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCreateSampler: {
        const VkSamplerCreateInfo *ci = PTR(A1); VkSampler *out = PTR(A3); if (out) *out = 0;
        if (!ci || !out) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        MTLSamplerDescriptor *d = [MTLSamplerDescriptor new];
        d.minFilter = ci->minFilter == VK_FILTER_LINEAR ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
        d.magFilter = ci->magFilter == VK_FILTER_LINEAR ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
        d.mipFilter = ci->mipmapMode == VK_SAMPLER_MIPMAP_MODE_LINEAR ? MTLSamplerMipFilterLinear : (ci->mipmapMode == VK_SAMPLER_MIPMAP_MODE_NEAREST ? MTLSamplerMipFilterNearest : MTLSamplerMipFilterNotMipmapped);
        d.sAddressMode = ci->addressModeU == VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT ? MTLSamplerAddressModeMirrorRepeat : ci->addressModeU == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE ? MTLSamplerAddressModeClampToEdge : ci->addressModeU == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ? MTLSamplerAddressModeClampToBorderColor : MTLSamplerAddressModeRepeat;
        d.tAddressMode = ci->addressModeV == VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT ? MTLSamplerAddressModeMirrorRepeat : ci->addressModeV == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE ? MTLSamplerAddressModeClampToEdge : ci->addressModeV == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ? MTLSamplerAddressModeClampToBorderColor : MTLSamplerAddressModeRepeat;
        d.rAddressMode = ci->addressModeW == VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT ? MTLSamplerAddressModeMirrorRepeat : ci->addressModeW == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE ? MTLSamplerAddressModeClampToEdge : ci->addressModeW == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ? MTLSamplerAddressModeClampToBorderColor : MTLSamplerAddressModeRepeat;
        d.maxAnisotropy = ci->anisotropyEnable && ci->maxAnisotropy > 1 ? MIN(ci->maxAnisotropy, 16u) : 1;
        d.lodMinClamp = ci->minLod; d.lodMaxClamp = ci->maxLod; d.lodBias = 0.0f;
        if (ci->compareEnable) { d.compareFunction = ng_cmp(ci->compareOp); d.supportArgumentBuffers = YES; }
        if (ci->addressModeU == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER || ci->addressModeV == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER || ci->addressModeW == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER)
            d.borderColor = ci->borderColor == VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE || ci->borderColor == VK_BORDER_COLOR_INT_OPAQUE_WHITE ? MTLSamplerBorderColorOpaqueWhite : MTLSamplerBorderColorOpaqueBlack;
        NGSampler *s = [NGSampler new]; s.device = g_ng_dev; s.state = [g_ng_dev.dev newSamplerStateWithDescriptor:d];
        if (!s.state) { NG_LOG("FATAL sampler create failed"); abort(); }
        *out = (VkSampler)(uintptr_t)ng_tok(s); return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkDestroySampler: { (void)A1; return RET(VK_SUCCESS), 1; }
    case NG_OP_vkCreateBufferView: { VkBufferView *out = PTR(A3); if (out) *out = 0; return RET(VK_SUCCESS), 1; }
    case NG_OP_vkDestroyBufferView: return RET(VK_SUCCESS), 1;

    // ---------------- surfaces / swapchain ----------------
    case NG_OP_vkCreateWin32SurfaceKHR: {
        uint64_t info = A1; VkSurfaceKHR *out = PTR(A3); if (out) *out = 0;
        if (!out || !info) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        uint64_t hwnd = rd64(info + 32);
        rt_last_surface_hwnd = hwnd;
        void *layerp = rt_window_metal_layer(hwnd);
        if (!layerp) { NG_LOG("FATAL rt_window_metal_layer returned NULL hwnd=0x%llx", (unsigned long long)hwnd); return RET(VK_ERROR_INITIALIZATION_FAILED), 1; }
        CAMetalLayer *layer = (__bridge CAMetalLayer *)layerp;
        layer.device = g_ng_dev.dev; layer.framebufferOnly = NO; layer.opaque = YES;
        // surface token wraps layer pointer without ownership transfer (window owns layer)
        *out = (VkSurfaceKHR)(uintptr_t)layerp;
        NG_LOG("surface created hwnd=0x%llx layer=%p", (unsigned long long)hwnd, layerp);
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkDestroySurfaceKHR: return RET(VK_SUCCESS), 1;
    case NG_OP_vkGetPhysicalDeviceSurfaceSupportKHR: { if (PTR(A3)) wr32(A3, 1); return RET(VK_SUCCESS), 1; }
    case NG_OP_vkGetPhysicalDeviceSurfaceCapabilitiesKHR: case NG_OP_vkGetPhysicalDeviceSurfaceCapabilities2KHR: {
        VkSurfaceCapabilitiesKHR *caps = NULL;
        if (op == NG_OP_vkGetPhysicalDeviceSurfaceCapabilitiesKHR) caps = PTR(A2);
        else { VkSurfaceCapabilities2KHR *c2 = PTR(A2); if (!c2) return RET(VK_ERROR_INITIALIZATION_FAILED), 1; caps = &c2->surfaceCapabilities; }
        if (!caps) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        uint64_t surf = A1;
        if (op == NG_OP_vkGetPhysicalDeviceSurfaceCapabilities2KHR) {
            const VkPhysicalDeviceSurfaceInfo2KHR *sinfo = PTR(A1);
            surf = sinfo ? (uint64_t)(uintptr_t)sinfo->surface : 0;
        }
        CAMetalLayer *layer = (__bridge CAMetalLayer *)(void *)(uintptr_t)surf;
        CGFloat sc = layer.contentsScale > 0 ? layer.contentsScale : 1.0;
        uint32_t w = (uint32_t)(layer.bounds.size.width * sc + 0.5), h = (uint32_t)(layer.bounds.size.height * sc + 0.5);
        if (!w || !h) { w = 1920; h = 1200; }
        memset(caps, 0, sizeof *caps);
        caps->minImageCount = 2; caps->maxImageCount = 3;
        caps->currentExtent = (VkExtent2D){w, h}; caps->minImageExtent = (VkExtent2D){1,1}; caps->maxImageExtent = (VkExtent2D){16384,16384};
        caps->maxImageArrayLayers = 1; caps->supportedTransforms = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR; caps->currentTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
        caps->supportedCompositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR | VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR | VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
        caps->supportedUsageFlags = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        static _Atomic int capLog;
        if (atomic_fetch_add(&capLog, 1) < 2) NG_LOG("surface caps %ux%u min=%u max=%u usage=0x%x", w, h, caps->minImageCount, caps->maxImageCount, caps->supportedUsageFlags);
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkGetPhysicalDeviceSurfaceFormatsKHR: case NG_OP_vkGetPhysicalDeviceSurfaceFormats2KHR: {
        // Args for surface formats KHR: (physDev=A0, surface=A1, pSurfaceFormatCount=A2, pSurfaceFormats=A3)
        uint32_t *cnt = PTR(A2); void *out = PTR(A3);
        if (!cnt) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        uint64_t surf = (op == NG_OP_vkGetPhysicalDeviceSurfaceFormats2KHR)
            ? (A1 ? (uint64_t)(uintptr_t)((const VkPhysicalDeviceSurfaceInfo2KHR *)PTR(A1))->surface : 0) : A1;
        CAMetalLayer *layer = surf ? (__bridge CAMetalLayer *)(void *)(uintptr_t)surf : nil;
        VkSurfaceFormatKHR fmts[12];
        uint32_t n = ng_surface_formats_for_layer(layer, fmts, 12);
        if (!out) { *cnt = n; return RET(VK_SUCCESS), 1; }
        uint32_t k = MIN(*cnt, n);
        if (op == NG_OP_vkGetPhysicalDeviceSurfaceFormatsKHR) {
            VkSurfaceFormatKHR *sf = out; for (uint32_t i = 0; i < k; i++) sf[i] = fmts[i];
        } else {
            VkSurfaceFormat2KHR *sf = out; for (uint32_t i = 0; i < k; i++) { memset(&sf[i], 0, sizeof sf[i]); sf[i].sType = VK_STRUCTURE_TYPE_SURFACE_FORMAT_2_KHR; sf[i].surfaceFormat = fmts[i]; }
        }
        static _Atomic int flog;
        if (atomic_fetch_add(&flog, 1) < 4) {
            NG_LOG("surface formats n=%u edr_capable=%d first=(fmt=%d cs=%d)%s", n, layer ? (int)ng_layer_edr_capable(layer) : -1,
                   (int)fmts[0].format, (int)fmts[0].colorSpace,
                   n > 3 ? [NSString stringWithFormat:@" hdr=(fmt=%d cs=%d)", (int)fmts[3].format, (int)fmts[3].colorSpace].UTF8String : "");
        }
        *cnt = k; return RET(k < n ? VK_INCOMPLETE : VK_SUCCESS), 1;
    }
    case NG_OP_vkGetPhysicalDeviceSurfacePresentModesKHR: {
        uint32_t *cnt = PTR(A2); VkPresentModeKHR *out = PTR(A3);
        if (!cnt) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        static const VkPresentModeKHR modes[] = {VK_PRESENT_MODE_FIFO_KHR, VK_PRESENT_MODE_IMMEDIATE_KHR, VK_PRESENT_MODE_MAILBOX_KHR};
        uint32_t n = 3;
        if (!out) { *cnt = n; return RET(VK_SUCCESS), 1; }
        uint32_t k = MIN(*cnt, n); for (uint32_t i = 0; i < k; i++) out[i] = modes[i]; *cnt = k; return RET(k < n ? VK_INCOMPLETE : VK_SUCCESS), 1;
    }
    case NG_OP_vkCreateSwapchainKHR: {
        const VkSwapchainCreateInfoKHR *si = PTR(A1); VkSwapchainKHR *out = PTR(A3); if (out) *out = 0;
        if (!si || !out) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        CAMetalLayer *layer = (__bridge CAMetalLayer *)(void *)(uintptr_t)si->surface;
        if (!layer) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        NGSwapchain *sc = [NGSwapchain new]; sc.device = g_ng_dev; sc.layer = layer;
        sc.width = si->imageExtent.width; sc.height = si->imageExtent.height;
        sc.format = si->imageFormat; sc.minImageCount = si->minImageCount; sc.imageCount = MAX(si->minImageCount, 2u);
        if (g_swapImages >= 2) sc.imageCount = MAX(sc.imageCount, (uint32_t)g_swapImages);
        if (sc.imageCount > 3) sc.imageCount = 3;
        if (g_lowLatency && !ng_fg_enabled() && sc.imageCount > 2) sc.imageCount = 2;
        if (sc.imageCount < 2) sc.imageCount = 2;
        MTLPixelFormat pf = ng_pf(si->imageFormat); if (pf == MTLPixelFormatInvalid) pf = MTLPixelFormatBGRA8Unorm;
        VkColorSpaceKHR cs = si->imageColorSpace;
        BOOL wantsHDR = ng_is_hdr_colorspace(cs);
        BOOL edrCapable = ng_layer_edr_capable(layer);
        if (wantsHDR && !edrCapable) {
            NG_LOG("swapchain HDR request rejected: display has no EDR capability (fmt=%d cs=%d)", (int)si->imageFormat, (int)cs);
            return RET(VK_ERROR_FORMAT_NOT_SUPPORTED), 1;
        }
        NSScreen *screen = ng_layer_screen(layer);
        CGFloat edrCurrent = screen ? screen.maximumExtendedDynamicRangeColorComponentValue : 1.0;
        CGFloat edrPotential = screen ? screen.maximumPotentialExtendedDynamicRangeColorComponentValue : 1.0;
        sc.colorSpace = cs;
        sc.hdrEDR = wantsHDR;
        sc.hdrLinear = (cs == VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT || cs == VK_COLOR_SPACE_DISPLAY_P3_LINEAR_EXT ||
                        cs == VK_COLOR_SPACE_BT2020_LINEAR_EXT) ? YES : NO;
        @try {
            layer.device = g_ng_dev.dev;
            layer.pixelFormat = pf;
            if (layer.pixelFormat != pf) {
                NG_LOG("swapchain pixel format rejected by CAMetalLayer: vkfmt=%d metal=%lu requested=%lu", (int)si->imageFormat, (unsigned long)layer.pixelFormat, (unsigned long)pf);
                return RET(VK_ERROR_FORMAT_NOT_SUPPORTED), 1;
            }
            layer.framebufferOnly = NO; layer.opaque = YES;
            NSUInteger maxDrawables = sc.imageCount;
            // Keep three drawables available so UI-enabled frame generation can acquire an
            // extra drawable for the interpolated frame even when low-latency mode reduces the
            // engine swapchain to two images.
            if (maxDrawables < 3) maxDrawables = 3;
            layer.drawableSize = CGSizeMake(sc.width, sc.height); layer.maximumDrawableCount = maxDrawables; layer.allowsNextDrawableTimeout = YES;
            layer.displaySyncEnabled = (g_lowLatency ? YES : (g_displaySync != 0));
            layer.wantsExtendedDynamicRangeContent = wantsHDR ? YES : NO;
            CGColorSpaceRef csref = NULL;
            if (wantsHDR) {
                if (cs == VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT) csref = CGColorSpaceCreateWithName(kCGColorSpaceExtendedLinearSRGB);
                else if (cs == VK_COLOR_SPACE_DISPLAY_P3_LINEAR_EXT) csref = CGColorSpaceCreateWithName(kCGColorSpaceExtendedLinearDisplayP3);
                else if (cs == VK_COLOR_SPACE_DISPLAY_P3_NONLINEAR_EXT) csref = CGColorSpaceCreateWithName(kCGColorSpaceDisplayP3);
                else if (cs == VK_COLOR_SPACE_HDR10_ST2084_EXT) csref = CGColorSpaceCreateWithName(kCGColorSpaceITUR_2100_PQ);
                else if (cs == VK_COLOR_SPACE_HDR10_HLG_EXT) csref = CGColorSpaceCreateWithName(kCGColorSpaceITUR_2100_HLG);
                else if (cs == VK_COLOR_SPACE_EXTENDED_SRGB_NONLINEAR_EXT) csref = CGColorSpaceCreateWithName(kCGColorSpaceExtendedSRGB);
                if (!csref) csref = CGColorSpaceCreateWithName(kCGColorSpaceExtendedLinearSRGB);
                if (csref) { layer.colorspace = csref; CGColorSpaceRelease(csref); }
                float scale = (cs == VK_COLOR_SPACE_HDR10_ST2084_EXT || cs == VK_COLOR_SPACE_HDR10_HLG_EXT) ? 10000.0f : 100.0f;
                float maxLum = sc.hdrMaxLuminance > 0.0f ? sc.hdrMaxLuminance : 1000.0f;
                float minLum = sc.hdrMinLuminance > 0.0f ? sc.hdrMinLuminance : 0.005f;
                layer.EDRMetadata = [CAEDRMetadata HDR10MetadataWithMinLuminance:minLum maxLuminance:maxLum opticalOutputScale:scale];
            } else {
                CGColorSpaceRef csref = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
                if (csref) { layer.colorspace = csref; CGColorSpaceRelease(csref); }
                layer.EDRMetadata = nil;
            }
        } @catch (NSException *ex) {
            NG_LOG("swapchain layer configuration raised: %s", ex.reason.UTF8String ?: "exception");
            return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        }
        if (@available(macOS 26.0, *)) { if (layer.residencySet) [g_ng_dev.queue addResidencySet:layer.residencySet]; }
        sc.images = [NSMutableArray new];
        for (uint32_t i = 0; i < sc.imageCount; i++) {
            NGImage *im = [NGImage new]; im.device = g_ng_dev; im.swapchainOwned = YES;
            VkImageCreateInfo sci = {0}; sci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO; sci.imageType = VK_IMAGE_TYPE_2D;
            sci.format = si->imageFormat; sci.extent = (VkExtent3D){sc.width, sc.height, 1}; sci.mipLevels = 1; sci.arrayLayers = 1;
            sci.samples = VK_SAMPLE_COUNT_1_BIT; sci.tiling = VK_IMAGE_TILING_OPTIMAL; sci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
            im.ci = sci;
            // Placeholder backing so views/framebuffers exist before the first acquire;
            // acquire replaces this with the CAMetalDrawable texture.
            MTLTextureDescriptor *ptd = ng_texture_desc(&sci);
            im.mtl = [g_ng_dev.dev newTextureWithDescriptor:ptd];
            if (!im.mtl) { NG_LOG("FATAL swapchain placeholder texture allocation"); }
            im.bound = YES;
            [sc.images addObject:im];
        }
        sc.acquiredIndex = -1;
        NG_LOG("swapchain created %ux%u fmt=%d cs=%d hdr=%d linear=%d layerFmt=%lu draws=%u layer=%p edr=%.2f/%.2f wantsEDR=%d meta=%d",
               sc.width, sc.height, (int)si->imageFormat, (int)cs, wantsHDR ? 1 : 0, sc.hdrLinear ? 1 : 0,
               (unsigned long)layer.pixelFormat, sc.imageCount, layer, edrCurrent, edrPotential,
               layer.wantsExtendedDynamicRangeContent ? 1 : 0, layer.EDRMetadata != nil ? 1 : 0);
        *out = (VkSwapchainKHR)(uintptr_t)ng_tok(sc); return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkDestroySwapchainKHR: {
        NGSwapchain *sc = NG_TAKE(NGSwapchain, A1);
        if (sc) {
            for (NGImage *im in sc.images) {
                for (NGImageView *v in [im.views copy]) { if (v.mtl) [g_ng_dev removeResidentLater:v.mtl]; v.mtl = nil; }
                if (im.mtl) [g_ng_dev removeResidentLater:im.mtl];
                im.drawable = nil; im.mtl = nil;
            }
        }
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkGetSwapchainImagesKHR: {
        NGSwapchain *sc = NG_OBJ(NGSwapchain, A1); uint32_t *cnt = PTR(A2); VkImage *out = PTR(A3);
        if (!sc || !cnt) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        if (!out) { *cnt = (uint32_t)sc.images.count; return RET(VK_SUCCESS), 1; }
        uint32_t n = MIN(*cnt, (uint32_t)sc.images.count);
        for (uint32_t i = 0; i < n; i++) out[i] = (VkImage)(uintptr_t)ng_tok_unretained(sc.images[i]);
        *cnt = n; return RET(n < sc.images.count ? VK_INCOMPLETE : VK_SUCCESS), 1;
    }
    case NG_OP_vkAcquireNextImageKHR: {
        NGSwapchain *sc = NG_OBJ(NGSwapchain, A1); uint32_t *out = PTR(AN(5));
        if (!sc || !out) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        uint64_t sem = (uint64_t)(uintptr_t)A3, fence = (uint64_t)(uintptr_t)AN(4);
        int r = VK_SUCCESS;
        uint64_t _aq0 = ng_now_ns();
        @autoreleasepool {
            atomic_fetch_add(&g_st_acq, 1);
            atomic_fetch_add(&g_st_acq, 0);
            atomic_fetch_add(&g_ngFrameEpoch, 1);
            uint64_t _nd0 = ng_now_ns();
            id<CAMetalDrawable> dr = [sc.layer nextDrawable];
            uint64_t _nd1 = ng_now_ns();
            atomic_fetch_add(&g_t_nd_ns, _nd1 - _nd0);
            atomic_fetch_add(&g_acquires, 1);
            if (!dr) { NG_LOG("nextDrawable returned nil (out of date)"); r = VK_ERROR_OUT_OF_DATE_KHR; }
            else {
                uint32_t idx = sc.nextIndex % (uint32_t)sc.images.count; sc.nextIndex++;
                NGImage *im = sc.images[idx];
                ng_latency_note_acquire();
                // Release old slot resources from our residency (drawable base textures are managed by layer.residencySet)
                if (im.mtl && im.mtl != dr.texture) { [g_ng_dev removeResidentLater:im.mtl]; }
                if (im.mtl) {
                    for (NGImageView *v in im.views) {
                        if (v.mtl && v.mtl != im.mtl) [g_ng_dev removeResidentLater:v.mtl];
                        v.mtl = nil;
                    }
                    im.swapchainViewAdded = NO;
                }
                im.drawable = dr; im.mtl = dr.texture; im.bound = YES;
                if (im.mtl) [g_ng_dev useResident:(id<MTLAllocation>)im.mtl];
                [g_ngResLock lock]; atomic_fetch_add(&g_ngAccelEpoch, 1); [g_ngResLock unlock];
                if (@available(macOS 26.0, *)) { [g_ng_dev.queue waitForDrawable:dr]; }
                for (NGImageView *v in im.views) {
                    v.mtl = ng_make_view_texture(v);
                    v.dynamic = YES;
                    if (v.mtl && v.mtl != im.mtl) { im.swapchainViewAdded = YES; [g_ng_dev useResident:(id<MTLAllocation>)v.mtl]; }
                }
                sc.acquiredIndex = (int)idx; *out = idx;
                static _Atomic int acqlog; if (atomic_fetch_add(&acqlog, 1) < 4) NG_LOG("acquire image idx=%u drawable=%p tex=%lux%lu fmt=%lu", idx, (__bridge void *)dr, (unsigned long)dr.texture.width, (unsigned long)dr.texture.height, (unsigned long)dr.texture.pixelFormat);
            }
        }
        atomic_fetch_add(&g_t_acq_ns, ng_now_ns() - _aq0);
        if (r == VK_SUCCESS) {
            if (sem) { NGSemaphore *s = NG_OBJ(NGSemaphore, sem); if (s) { [s.cond lock]; s.binarySignaled = YES; [s.cond broadcast]; [s.cond unlock]; } }
            if (fence) { NGFence *f = NG_OBJ(NGFence, fence); if (f) { [f.cond lock]; f.signaled = YES; [f.cond broadcast]; [f.cond unlock]; } }
        }
        return RET(r), 1;
    }
    case NG_OP_vkQueuePresentKHR: {
        const VkPresentInfoKHR *pi = PTR(A1);
        if (!pi) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        uint64_t pn = atomic_fetch_add(&g_st_present, 1) + 1;
        ng_latency_note_present(pn);
        if ((pn % 30) == 0) ng_memory_governor_tick();
        if (ng_synctrace_on(pn)) NG_LOG("SYNC present pn=%llu tid=%p t=%llums", (unsigned long long)pn, (void*)pthread_self(), (unsigned long long)ng_sync_tms());
        if (g_traceHeavy) {
            static uint64_t lastOps, lastTrace; uint64_t co = atomic_load(&g_op_calls), ct = atomic_load(&g_st_trace);
            int cond = (g_traceHeavy == 1) ? ((co - lastOps) > 2000) : (ct != lastTrace);
            if (cond && !g_traceArmed && atomic_load(&g_traceLines) < 40000) { g_traceArmed = 1; atomic_store(&g_traceLines, 0); }
            lastOps = co; lastTrace = ct;
        }
        if (g_prof_state == 0 && getenv("MT8_PROFILE_OPS")) {
            const char *ss = getenv("MT8_PROFILE_START"); if (ss) g_prof_start_pn = strtoull(ss, NULL, 10);
            const char *se = getenv("MT8_PROFILE_END"); if (se) g_prof_end_pn = strtoull(se, NULL, 10);
            if (!g_prof_start_pn) g_prof_start_pn = 3300;
            if (!g_prof_end_pn) g_prof_end_pn = g_prof_start_pn + 20;
            g_prof_state = 1;
        }
        if (g_prof_state == 1 && pn == g_prof_start_pn) {
            for (int i = 0; i < NG_OP_COUNT; i++) { g_prof_base_ns[i] = atomic_load(&g_prof_ns[i]); g_prof_base_cnt[i] = atomic_load(&g_prof_cnt[i]); }
            for (int i = 0; i < 32; i++) { g_thr_base_ns[i] = atomic_load(&g_thr_ns[i]); g_thr_base_cnt[i] = atomic_load(&g_thr_cnt[i]); }
            g_prof_state = 2;
        }
        if (g_prof_state == 2 && pn == g_prof_end_pn) {
            uint64_t frames = g_prof_end_pn - g_prof_start_pn;
            int top[24]; double topn[24]; for (int i = 0; i < 24; i++) topn[i] = -1;
            for (int i = 0; i < NG_OP_COUNT; i++) {
                uint64_t dn = atomic_load(&g_prof_ns[i]) - g_prof_base_ns[i];
                uint64_t dc = atomic_load(&g_prof_cnt[i]) - g_prof_base_cnt[i];
                if (!dc) continue;
                double v = (double)dn / (double)frames;
                for (int k = 0; k < 24; k++) if (v > topn[k]) { for (int j = 23; j > k; j--) { topn[j] = topn[j-1]; top[j] = top[j-1]; } topn[k] = v; top[k] = i; break; }
            }
            for (int k = 0; k < 24 && topn[k] >= 0; k++) {
                int i = top[k]; uint64_t dc = atomic_load(&g_prof_cnt[i]) - g_prof_base_cnt[i];
                NG_LOG("PROF op=%s ns_per_frame=%.0f calls_total=%llu calls_per_frame=%.1f", ng_op_names[i], topn[k], (unsigned long long)dc, (double)dc / (double)frames);
            }
            for (int t = 0; t < 32; t++) {
                uint64_t dn = atomic_load(&g_thr_ns[t]) - g_thr_base_ns[t], dc = atomic_load(&g_thr_cnt[t]) - g_thr_base_cnt[t];
                if (dc) NG_LOG("PROF thr=%d exec_ms_per_frame=%.2f calls_per_frame=%.1f", t, (double)dn / 1e6 / (double)frames, (double)dc / (double)frames);
            }
            g_prof_state = 3;
        }
        if (pn > 900 && (pn % 2) == 0) {
            static uint64_t last_ns; uint64_t now_ns = ng_now_ns(); uint64_t wall = last_ns ? now_ns - last_ns : 0; last_ns = now_ns;
            static uint64_t pts, ptr, ppo;
            uint64_t cts = atomic_load(&g_t_submit_ns), ctr = atomic_load(&g_t_res_ns), cpo = atomic_load(&g_op_calls);
            static uint64_t pb, pd, ph, pm, pe, pby, pgb, pgc;
            uint64_t cb = atomic_load(&g_dbg_bindsets), cd = atomic_load(&g_dbg_dynbinds), ch = atomic_load(&g_dbg_cachehits), cm = atomic_load(&g_dbg_cachemiss), ce = atomic_load(&g_dbg_encodeelems), cby = atomic_load(&g_dbg_encodebytes);
            uint64_t gb = atomic_load(&g_gpu_busy_ns), gc = atomic_load(&g_gpu_commits);
            NG_LOG("DIAG pn=%llu wall_ms=%.1f submit_ms=%.1f res_ms=%.1f exec_ms=%.1f gpu_ms=%.1f commits=%llu opcalls=%llu | bindsets=%llu dyn=%llu hit=%llu miss=%llu elems=%llu encbytes=%llu | bs=%llu,%llu,%llu,%llu hm=%llu,%llu,%llu,%llu el=%llu,%llu,%llu,%llu",
                (unsigned long long)pn, (double)wall/1e6, (double)(cts-pts)/1e6, (double)(ctr-ptr)/1e6, (double)(atomic_load(&g_t_exec_ns))/1e6, (double)(gb-pgb)/1e6, (unsigned long long)(gc-pgc), (unsigned long long)(cpo-ppo),
                cb-pb, cd-pd, ch-ph, cm-pm, ce-pe, cby-pby,
                (unsigned long long)atomic_load(&g_dbg_bs[0]),(unsigned long long)atomic_load(&g_dbg_bs[1]),(unsigned long long)atomic_load(&g_dbg_bs[2]),(unsigned long long)atomic_load(&g_dbg_bs[3]),
                (unsigned long long)atomic_load(&g_dbg_hm[0]),(unsigned long long)atomic_load(&g_dbg_hm[1]),(unsigned long long)atomic_load(&g_dbg_hm[2]),(unsigned long long)atomic_load(&g_dbg_hm[3]),
                (unsigned long long)atomic_load(&g_dbg_el[0]),(unsigned long long)atomic_load(&g_dbg_el[1]),(unsigned long long)atomic_load(&g_dbg_el[2]),(unsigned long long)atomic_load(&g_dbg_el[3]));
            { static uint64_t pg[NG_T_COUNT]; static const char *gn[NG_T_COUNT] = {"prep","state","vb","bind","hit","miss","renc_create","comp_create","dc_renc","dc_bar","dc_att","dc_prep","dc_exec","begin_create","push","push_ptr","push_cpy","push_set"};
              uint64_t cur[NG_T_COUNT]; uint64_t d[NG_T_COUNT]; int any=0;
              for (int i=0;i<NG_T_COUNT;i++){ cur[i]=atomic_load(&g_ngt[i]); d[i]=cur[i]-pg[i]; pg[i]=cur[i]; if (d[i]) any=1; }
              if (any) { char buf[512]; int off=0; for (int i=0;i<NG_T_COUNT;i++) if (d[i]) off += snprintf(buf+off,sizeof(buf)-off,"%s=%.1f ", gn[i], d[i]/1e6); NG_LOG("TPROF %s", buf); } }
            { static uint64_t pdc[5]; uint64_t cur[5]; for (int i=0;i<5;i++) cur[i]=atomic_load(&g_dc_ns[i]);
              if (cur[0] || cur[1] || cur[2] || cur[3] || cur[4])
                NG_LOG("DCPROF calls=%llu end_ms=%.1f alloc_ms=%.1f enc_ms=%.1f reopen_ms=%.1f exec_ms=%.1f",
                    (unsigned long long)atomic_load(&g_dc_cnt[0]), (cur[0]-pdc[0])/1e6, (cur[1]-pdc[1])/1e6, (cur[2]-pdc[2])/1e6, (cur[3]-pdc[3])/1e6, (cur[4]-pdc[4])/1e6);
              for (int i=0;i<5;i++) pdc[i]=cur[i]; }
            { static uint64_t pnd, pacq, ppr, pwf, piw, psw, pwfc, pac, pprs;
              uint64_t cnd=atomic_load(&g_t_nd_ns), cacq=atomic_load(&g_t_acq_ns), cpr=atomic_load(&g_t_present_ns), cwf=atomic_load(&g_t_waitf_ns), ciw=atomic_load(&g_t_inflight_wait_ns), csw=atomic_load(&g_t_submit_wall_ns), cwfc=atomic_load(&g_waitf_calls), cac=atomic_load(&g_acquires), cprs=atomic_load(&g_presents);
              uint64_t cws=atomic_load(&g_t_waitsem_ns), cwsc=atomic_load(&g_waitsem_calls);
              static uint64_t pws, pwsc;
              uint64_t c63=atomic_load(&g_dbg_63_disp)+atomic_load(&g_dbg_63_ind), cns=atomic_load(&g_profNoSlice), cov=atomic_load(&g_profOverflow);
              uint64_t rtb=atomic_load(&g_rt_b_blas), rtt=atomic_load(&g_rt_b_tlas), rte=atomic_load(&g_rt_b_existed);
              uint64_t rbp=atomic_load(&g_rt_b_prims), rgi=atomic_load(&g_rt_b_inst), cbb=atomic_load(&g_cp_buf_bytes), cbc=atomic_load(&g_cp_buf_calls), cip=atomic_load(&g_cp_img_pixels), cic=atomic_load(&g_cp_img_calls);
              static uint64_t p63, pns, pov, prtb, prtt, prte, prbp, prgi, pcbb, pcbc, pcip, pcic, pupd, pbc, pbe, pbb, pah, pam, pab;
              uint64_t cupd=atomic_load(&g_upd_elems), cbc2=atomic_load(&g_bigenc_calls), cbe=atomic_load(&g_bigenc_elems), cbb2=atomic_load(&g_bigenc_bytes);
              uint64_t cah=atomic_load(&g_arg_hits), cam=atomic_load(&g_arg_miss), cab=atomic_load(&g_arg_bytes_enc);
              NG_LOG("SYNCPROF nd_ms=%.2f acq_ms=%.2f present_ms=%.2f waitf_ms=%.2f(%llu) waitsem_ms=%.2f(%llu) inflight_wait_ms=%.2f submit_wall_ms=%.2f acq_n=%llu pres_n=%llu hot63=%llu pnslice=%llu povf=%llu rtblas=%llu rttlas=%llu rtex=%llu rtprims=%llu rtinst=%llu cpbuf=%lluKB(%llu) cpimg=%lluM(%llu) updelems=%llu bigenc=%llu/%llu/%lluKB arg=%llu/%llu/%lluKB",
                  (cnd-pnd)/1e6,(cacq-pacq)/1e6,(cpr-ppr)/1e6,(cwf-pwf)/1e6,(unsigned long long)(cwfc-pwfc),(cws-pws)/1e6,(unsigned long long)(cwsc-pwsc),(ciw-piw)/1e6,(csw-psw)/1e6,(unsigned long long)(cac-pac),(unsigned long long)(cprs-pprs),(unsigned long long)(c63-p63),(unsigned long long)(cns-pns),(unsigned long long)(cov-pov),(unsigned long long)(rtb-prtb),(unsigned long long)(rtt-prtt),(unsigned long long)(rte-prte),(unsigned long long)(rbp-prbp),(unsigned long long)(rgi-prgi),(unsigned long long)((cbb-pcbb)/1024),(unsigned long long)(cbc-pcbc),(unsigned long long)((cip-pcip)/1000000),(unsigned long long)(cic-pcic),
                  (unsigned long long)(cupd-pupd),(unsigned long long)(cbc2-pbc),(unsigned long long)(cbe-pbe),(unsigned long long)((cbb2-pbb)/1024),(unsigned long long)(cah-pah),(unsigned long long)(cam-pam),(unsigned long long)((cab-pab)/1024));
              p63=c63; pns=cns; pov=cov; prtb=rtb; prtt=rtt; prte=rte; prbp=rbp; prgi=rgi; pcbb=cbb; pcbc=cbc; pcip=cip; pcic=cic;
              pupd=cupd; pbc=cbc2; pbe=cbe; pbb=cbb2; pah=cah; pam=cam; pab=cab;
              pnd=cnd;pacq=cacq;ppr=cpr;pwf=cwf;piw=ciw;psw=csw;pwfc=cwfc;pac=cac;pprs=cprs;pws=cws;pwsc=cwsc; }
            if (getenv("MT8_ASCOPY_PROF")) {
                static uint64_t pac, pab, pacp;
                uint64_t cac=atomic_load(&g_ascopy_calls), cab=atomic_load(&g_ascopy_bytes), cacp=atomic_load(&g_ascopy_compact);
                NG_LOG("ASCOPYPROF calls=%llu compact=%llu KB=%llu per2f", (unsigned long long)(cac-pac), (unsigned long long)(cacp-pacp), (unsigned long long)((cab-pab)/1024));
                pac=cac; pab=cab; pacp=cacp;
            }
            if (getenv("MT8_RT_PROF")) {
                static uint64_t prt[6];
                uint64_t crt[6]; for (int i2 = 0; i2 < 6; i2++) crt[i2] = atomic_load(&g_rtp_ns[i2]);
                NG_LOG("RTPROF fill=%.2f hash=%.2f create=%.2f replace=%.2f build=%.2f tlas=%.2f ms/2f", (crt[0]-prt[0])/1e6, (crt[1]-prt[1])/1e6, (crt[2]-prt[2])/1e6, (crt[3]-prt[3])/1e6, (crt[4]-prt[4])/1e6, (crt[5]-prt[5])/1e6);
                for (int i2 = 0; i2 < 6; i2++) prt[i2] = crt[i2];
            }
            if (getenv("MT8_BLAS_DIAG")) {
                static uint64_t pB[8];
                uint64_t cB[8] = {atomic_load(&g_bd_builds), atomic_load(&g_bd_sameaccel_samekey), atomic_load(&g_bd_samekey_seen), atomic_load(&g_bd_newkey), atomic_load(&g_bd_content_same), atomic_load(&g_bd_content_changed), atomic_load(&g_bd_same_prims), atomic_load(&g_bd_changed_prims)};
                NG_LOG("BLASDIAG builds=%llu sameAccelSameKey=%llu sameKeySeen=%llu newKey=%llu contentSame=%llu contentChanged=%llu samePrims=%llu changedPrims=%llu", (unsigned long long)(cB[0]-pB[0]), (unsigned long long)(cB[1]-pB[1]), (unsigned long long)(cB[2]-pB[2]), (unsigned long long)(cB[3]-pB[3]), (unsigned long long)(cB[4]-pB[4]), (unsigned long long)(cB[5]-pB[5]), (unsigned long long)(cB[6]-pB[6]), (unsigned long long)(cB[7]-pB[7]));
                for (int bi2 = 0; bi2 < 8; bi2++) pB[bi2] = cB[bi2];
            }
            if (g_gpu_prof) ng_gp_dump(2.0);
            if (pn % 600 == 0) ng_dstat_dump();
            if (pn % 600 == 0) { ng_sparse_stat_dump(); ng_icb_diag_dump(); ng_mem_hist_dump(); }
            if (pn % 600 == 0) {
                static int ih = -1; if (ih < 0) { const char *v = getenv("MT8_IMG_HIST"); ih = (v && *v) ? 1 : 0; }
                if (ih) {
                    uint8_t used[NG_IMG_HIST_N]; memset(used, 0, sizeof used);
                    for (int r = 0; r < 10; r++) {
                        int best = -1; uint64_t bb = 0;
                        for (int i = 0; i < NG_IMG_HIST_N; i++) { if (used[i]) continue; uint64_t b = atomic_load(&g_img_hist_bytes[i]); if (b > bb) { bb = b; best = i; } }
                        if (best < 0 || !bb) break; used[best] = 1;
                        NG_LOG("IMGHIST fmt=%d live_mb=%.1f live_n=%llu", best, bb / 1e6, (unsigned long long)atomic_load(&g_img_hist_count[best]));
                    }
                    NG_LOG("IMGREQ <1MB=%llu <16=%llu <64=%llu <256=%llu <1G=%llu >=1G=%llu", (unsigned long long)atomic_load(&g_img_req_mb_hist[0]), (unsigned long long)atomic_load(&g_img_req_mb_hist[1]), (unsigned long long)atomic_load(&g_img_req_mb_hist[2]), (unsigned long long)atomic_load(&g_img_req_mb_hist[3]), (unsigned long long)atomic_load(&g_img_req_mb_hist[4]), (unsigned long long)atomic_load(&g_img_req_mb_hist[5]));
                    NG_LOG("ALLOCSTATS allocs=%llu alloc_mb=%.1f binds=%llu bind_im_mb=%.1f bind_msize_sum_mb=%.1f big_im_mb=%.1f big_mem_mb=%.1f", (unsigned long long)atomic_load(&g_dbg_alloc_calls), (double)atomic_load(&g_dbg_mem_bytes)/1e6, (unsigned long long)atomic_load(&g_dbg_bind_calls), (double)atomic_load(&g_dbg_bind_bytes)/1e6, (double)atomic_load(&g_dbg_bind_msize_sum)/1e6, (double)atomic_load(&g_dbg_bind_big_img_bytes)/1e6, (double)atomic_load(&g_dbg_bind_big_mem_bytes)/1e6);
                }
            }
            if (pn % 10 == 0) {
                NG_LOG("DIAGALLOC arena_mb=%.0f icb_chunks=%llu icb_slots=%llu icb_live_mb=%.1f desc_bufs=%llu desc_mb=%.1f tlasaux_mb=%.1f mem_mb=%.0f mem_live_mb=%.0f mem_max_mb=%.0f img_mb=%.0f img_max_mb=%.1f img_live_mb=%.1f img_live_n=%llu img_cre=%llu img_des=%llu img_logical_mb=%.1f img_heap_mb=%.1f img_heaps=%llu img_standalone_mb=%.1f img_heap_binds=%llu img_heap_fb=%llu",
                    (double)atomic_load(&g_dbg_arena_bytes)/1e6, (unsigned long long)atomic_load(&g_dbg_icb_chunks), (unsigned long long)atomic_load(&g_dbg_icb_cmds), (double)atomic_load(&g_dbg_live_icb_bytes)/1e6,
                    (unsigned long long)atomic_load(&g_dbg_desc_bufs), (double)atomic_load(&g_dbg_desc_bytes)/1e6, (double)atomic_load(&g_dbg_tlas_aux_bytes)/1e6,
                    (double)atomic_load(&g_dbg_mem_bytes)/1e6, (double)atomic_load(&g_live_mem_bytes)/1e6, (double)atomic_load(&g_dbg_mem_max)/1e6, (double)atomic_load(&g_dbg_img_bytes)/1e6, (double)atomic_load(&g_dbg_img_max)/1e6,
                    (double)(atomic_load(&g_dbg_live_img_bytes) + atomic_load(&g_dbg_live_img_heap_bytes))/1e6, (unsigned long long)atomic_load(&g_dbg_live_img_count),
                    (unsigned long long)atomic_load(&g_dbg_img_created), (unsigned long long)atomic_load(&g_dbg_img_destroyed),
                    (double)atomic_load(&g_dbg_img_logical_live_bytes)/1e6, (double)atomic_load(&g_dbg_live_img_heap_bytes)/1e6,
                    (unsigned long long)atomic_load(&g_dbg_live_img_heap_count), (double)atomic_load(&g_dbg_live_img_standalone_bytes)/1e6,
                    (unsigned long long)atomic_load(&g_dbg_img_heap_binds), (unsigned long long)atomic_load(&g_dbg_img_heap_fallbacks));
                MT8RTStats rst; memset(&rst, 0, sizeof rst);
                if (g_ng_dev.rtCtx) mt8_rt_context_stats(g_ng_dev.rtCtx, &rst);
                uint64_t procFp = 0, procInt = 0, procExt = 0, procComp = 0;
                ng_proc_mem_snapshot(&procFp, &procInt, &procExt, &procComp);
                { uint64_t pk = atomic_load(&g_procFootprintHighWaterMb);
                  while (procFp > pk && !atomic_compare_exchange_weak(&g_procFootprintHighWaterMb, &pk, procFp)) {} }
                NG_LOG("DIAGMEM mtl_mb=%.0f maxws_mb=%.0f high_water_mb=%llu sparse_buf_mb=%.1f sparse_buf_n=%llu sparse_buf_created=%llu proc_footprint_mb=%.0f proc_high_water_mb=%llu proc_internal_mb=%.0f proc_external_mb=%.0f proc_compressed_mb=%.0f accel_live=%llu accel_mb=%.1f retired=%llu accel_map=%lu pending_add=%lu pending_rem=%lu aux_ret=%lu blas=%llu tlas=%llu builds=%llu ng_img_live_mb=%.1f ng_buf_live_mb=%.1f tlas_aux_live_mb=%.1f blas_cached=%llu blas_built=%llu recycle_n=%llu recycle_mb=%.1f recycles_used=%llu ascomp_swaps=%llu ascomp_saved_mb=%.1f ascomp_q=%llu ascomp_alloc=%llu ascomp_copy=%llu ascomp_cancel=%llu ascomp_activeq=%llu res_set=%lu",
                    (double)g_mtl_device.currentAllocatedSize / 1e6, (double)g_mtl_device.recommendedMaxWorkingSetSize / 1e6,
                    (unsigned long long)atomic_load(&g_mtlHighWaterMb),
                    (double)atomic_load(&g_dbg_live_sparse_buf_bytes) / 1e6,
                    (unsigned long long)atomic_load(&g_dbg_live_sparse_buf_count),
                    (unsigned long long)atomic_load(&g_dbg_sparse_buf_created),
                    (double)procFp, (unsigned long long)atomic_load(&g_procFootprintHighWaterMb), (double)procInt, (double)procExt, (double)procComp,
                    (unsigned long long)rst.live_accels, (double)rst.live_accel_bytes / 1e6, (unsigned long long)rst.retired_pending,
                    (unsigned long)(g_ngAccelByToken ? g_ngAccelByToken.count : 0), (unsigned long)g_ng_dev.pendingResidentAdd.count, (unsigned long)(g_ng_dev.pendingResidentRemove.count + g_ng_dev.deferredResidentRemove.count),
                    (unsigned long)(g_ngRtAuxRetire ? g_ngRtAuxRetire.count : 0), (unsigned long long)rst.live_blas, (unsigned long long)rst.live_tlas, (unsigned long long)rst.builds_encoded,
                    (double)(atomic_load(&g_dbg_live_img_bytes) + atomic_load(&g_dbg_live_img_heap_bytes)) / 1e6, (double)atomic_load(&g_dbg_live_mtl_buf_bytes) / 1e6,
                    (double)atomic_load(&g_dbg_live_tlas_aux_bytes) / 1e6, (unsigned long long)atomic_load(&g_blas_cache_hits), (unsigned long long)atomic_load(&g_blas_builds_fresh),
                    (unsigned long long)rst.accel_recycle_count, (double)rst.accel_recycle_bytes / 1e6, (unsigned long long)rst.accel_recycled_uses,
                    (unsigned long long)atomic_load(&g_compactSwaps), (double)atomic_load(&g_compactSavedBytes) / 1e6,
                    (unsigned long long)atomic_load(&g_compactQueries), (unsigned long long)atomic_load(&g_compactAllocs),
                    (unsigned long long)atomic_load(&g_compactCopies), (unsigned long long)atomic_load(&g_compactCancels),
                    (unsigned long long)atomic_load(&g_compactActiveQueries), (unsigned long)(g_ng_dev.residency ? g_ng_dev.residency.allocationCount : 0));
                NG_LOG("BLASCACHE hits=%llu misses=%llu dynamic=%llu fresh=%llu written=%llu unreadable=%llu toolarge=%llu", (unsigned long long)atomic_load(&g_blas_cache_hits), (unsigned long long)atomic_load(&g_blas_cache_misses), (unsigned long long)atomic_load(&g_blas_cache_dynamic), (unsigned long long)atomic_load(&g_blas_builds_fresh), (unsigned long long)atomic_load(&g_blas_hash_written), (unsigned long long)atomic_load(&g_blas_hash_unreadable), (unsigned long long)atomic_load(&g_blas_hash_toolarge));
                NG_LOG("CMDSTAT live=%llu created=%llu freed=%llu heavy=%d heavy_limit=%lu gpu_write_ranges=%u persist_new=%llu persist_mb=%llu transient_new=%llu", (unsigned long long)atomic_load(&g_dbg_cmd_live), (unsigned long long)atomic_load(&g_dbg_cmd_created), (unsigned long long)atomic_load(&g_dbg_cmd_freed), (int)atomic_load(&g_heavyCmdCount), (unsigned long)ng_heavy_cmd_limit(), g_gpuWriteCount, (unsigned long long)atomic_load(&g_wr_persist_new), (unsigned long long)atomic_load(&g_wr_persist_mb), (unsigned long long)atomic_load(&g_wr_transient_new));
            }
            pts=cts; ptr=ctr; ppo=cpo; pb=cb; pd=cd; ph=ch; pm=cm; pe=ce; pby=cby; pgb=gb; pgc=gc;
            for (int k=0;k<8;k++){atomic_store(&g_dbg_bs[k],0);atomic_store(&g_dbg_hm[k],0);atomic_store(&g_dbg_el[k],0);}
            atomic_store(&g_t_exec_ns, 0);
        }
        if (g_traceFrame > 0 && (long)pn == g_traceFrame) NG_LOG("TR END pn=%llu lines=%d", (unsigned long long)pn, atomic_load(&g_traceLines));
        if (pn <= 3 || (pn % 120) == 0) {
            NG_LOG("STATS present=%llu draw=%llu skip=%llu drawInd=%llu dispatch=%llu clear=%llu trace=%llu blas=%llu tlas=%llu acq=%llu",
                (unsigned long long)pn, (unsigned long long)atomic_load(&g_st_draw), (unsigned long long)atomic_load(&g_st_draw_skip),
                (unsigned long long)atomic_load(&g_st_draw_ind), (unsigned long long)atomic_load(&g_st_dispatch), (unsigned long long)atomic_load(&g_st_clear),
                (unsigned long long)atomic_load(&g_st_trace), (unsigned long long)atomic_load(&g_st_blas), (unsigned long long)atomic_load(&g_st_tlas), (unsigned long long)atomic_load(&g_st_acq));
        }
        @autoreleasepool {
            for (uint32_t i = 0; i < pi->swapchainCount; i++) {
                NGSwapchain *sc = NG_OBJ(NGSwapchain, (uint64_t)(uintptr_t)pi->pSwapchains[i]);
                uint32_t idx = pi->pImageIndices ? pi->pImageIndices[i] : 0;
                if (sc && idx < sc.images.count) {
                    NGImage *im = sc.images[idx];
                    id<CAMetalDrawable> dr = im.drawable;
                    if (dr) {
                        if (im.mtl) ng_capture_pending_screenshot(g_ng_dev, im.mtl);
                        if (ng_fg_enabled()) ng_fg_present_drawable(sc, dr);
                        uint64_t _pr0 = ng_now_ns();
                        [g_ng_dev.queue signalDrawable:dr];
                        [dr present];
                        atomic_fetch_add(&g_t_present_ns, ng_now_ns() - _pr0);
                        atomic_fetch_add(&g_presents, 1);
                        atomic_store_explicit(&g_lastPresentMs, ng_now_ns() / 1000000ull, memory_order_relaxed);
                        ng_fg_note_real_present();
                        if (im.mtl) [g_ng_dev removeResidentLater:im.mtl];
                        im.drawable = nil;
                        sc.acquiredIndex = -1;
                    }
                }
            }
        }
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkGetSwapchainStatusKHR: return RET(VK_SUCCESS), 1;
    case NG_OP_vkSetHdrMetadataEXT: {
        uint32_t count = (uint32_t)A1;
        VkSwapchainKHR *scs = PTR(A2);
        const VkHdrMetadataEXT *md = PTR(A3);
        if (scs && md) {
            for (uint32_t i = 0; i < count; i++) {
                NGSwapchain *sc = scs[i] ? NG_OBJ(NGSwapchain, (uint64_t)(uintptr_t)scs[i]) : nil;
                if (!sc) continue;
                VkHdrMetadataEXT m = md[i];
                sc.hdrMinLuminance = m.minLuminance;
                sc.hdrMaxLuminance = m.maxLuminance;
                sc.hdrMaxCLL = m.maxContentLightLevel;
                sc.hdrMaxFALL = m.maxFrameAverageLightLevel;
                if (sc.hdrEDR) {
                    float scale = (sc.colorSpace == VK_COLOR_SPACE_HDR10_ST2084_EXT || sc.colorSpace == VK_COLOR_SPACE_HDR10_HLG_EXT) ? 10000.0f : 100.0f;
                    float maxLum = m.maxLuminance > 0.0f ? m.maxLuminance : 1000.0f;
                    float minLum = m.minLuminance > 0.0f ? m.minLuminance : 0.005f;
                    @try { sc.layer.EDRMetadata = [CAEDRMetadata HDR10MetadataWithMinLuminance:minLum maxLuminance:maxLum opticalOutputScale:scale]; } @catch (NSException *ex) { (void)ex; }
                }
                static _Atomic int hlog;
                if (atomic_fetch_add(&hlog, 1) < 6) {
                    NG_LOG("HDR metadata cs=%d min=%.4f max=%.1f maxCLL=%.1f maxFALL=%.1f primaries=(r %.4f,%.4f g %.4f,%.4f b %.4f,%.4f wp %.4f,%.4f) hdr=%d scale=%.0f",
                           (int)sc.colorSpace, m.minLuminance, m.maxLuminance, m.maxContentLightLevel, m.maxFrameAverageLightLevel,
                           m.displayPrimaryRed.x, m.displayPrimaryRed.y, m.displayPrimaryGreen.x, m.displayPrimaryGreen.y,
                           m.displayPrimaryBlue.x, m.displayPrimaryBlue.y, m.whitePoint.x, m.whitePoint.y,
                           sc.hdrEDR ? 1 : 0, (sc.colorSpace == VK_COLOR_SPACE_HDR10_ST2084_EXT || sc.colorSpace == VK_COLOR_SPACE_HDR10_HLG_EXT) ? 10000.0f : 100.0f);
                }
            }
        }
        return RET(VK_SUCCESS), 1;
    }

    // ---------------- descriptor pools / layouts / sets ----------------
    case NG_OP_vkCreateDescriptorSetLayout: {
        const VkDescriptorSetLayoutCreateInfo *ci = PTR(A1); VkDescriptorSetLayout *out = PTR(A3); if (out) *out = 0;
        if (!ci || !out) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        NGDescriptorLayout *dl = [NGDescriptorLayout new]; dl.bindings = [NSMutableArray new]; dl.flags = [NSMutableArray new];
        const VkDescriptorSetLayoutBindingFlagsCreateInfo *bf = NULL;
        for (const VkBaseInStructure *nx = ci->pNext; nx; nx = nx->pNext) if (nx->sType == VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO) bf = (const void *)nx;
        uint32_t n = ci->bindingCount;
        for (uint32_t i = 0; i < n; i++) {
            VkDescriptorSetLayoutBinding b = ci->pBindings[i];
            [dl.bindings addObject:[NSValue valueWithBytes:&b objCType:@encode(VkDescriptorSetLayoutBinding)]];
            uint32_t fl = (bf && bf->bindingCount == n && bf->pBindingFlags) ? bf->pBindingFlags[i] : 0;
            [dl.flags addObject:@(fl)];
            if (b.descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC || b.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) dl.dynamicCount += b.descriptorCount;
        }
        // sort bindings ascending by binding number for Vulkan dynamic-offset order
        for (uint32_t i = 0; i < n; i++) for (uint32_t j = i + 1; j < n; j++) {
            VkDescriptorSetLayoutBinding a, b; [dl.bindings[i] getValue:&a]; [dl.bindings[j] getValue:&b];
            if (a.binding > b.binding) { [dl.bindings exchangeObjectAtIndex:i withObjectAtIndex:j]; [dl.flags exchangeObjectAtIndex:i withObjectAtIndex:j]; }
        }
        *out = (VkDescriptorSetLayout)(uintptr_t)ng_tok(dl); return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkDestroyDescriptorSetLayout: return RET(VK_SUCCESS), 1;
    case NG_OP_vkCreatePipelineLayout: {
        const VkPipelineLayoutCreateInfo *ci = PTR(A1); VkPipelineLayout *out = PTR(A3); if (out) *out = 0;
        if (!ci || !out) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        NGPipelineLayout *pl = [NGPipelineLayout new]; pl.sets = [NSMutableArray new];
        for (uint32_t i = 0; i < ci->setLayoutCount; i++) { NGDescriptorLayout *dl = NG_OBJ(NGDescriptorLayout, (uint64_t)(uintptr_t)ci->pSetLayouts[i]); if (dl) [pl.sets addObject:dl]; }
        pl.pushCount = ci->pushConstantRangeCount;
        if (pl.pushCount && ci->pPushConstantRanges) pl.pushRanges = [NSData dataWithBytes:ci->pPushConstantRanges length:pl.pushCount * sizeof(VkPushConstantRange)];
        *out = (VkPipelineLayout)(uintptr_t)ng_tok(pl); return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkDestroyPipelineLayout: return RET(VK_SUCCESS), 1;
    case NG_OP_vkCreateDescriptorPool: {
        const VkDescriptorPoolCreateInfo *ci = PTR(A1); VkDescriptorPool *out = PTR(A3); if (out) *out = 0;
        if (!ci || !out) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        NGDescriptorPool *p = [NGDescriptorPool new]; p.maxSets = MAX(ci->maxSets, 1u); p.sets = [NSMutableArray new]; p.device = g_ng_dev;
        *out = (VkDescriptorPool)(uintptr_t)ng_tok(p); return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkDestroyDescriptorPool: {
        NGDescriptorPool *p = NG_TAKE(NGDescriptorPool, A1);
        if (p) {
            NSMutableArray<NGDescriptorSet *> *all = [NSMutableArray new];
            for (NGDescriptorSet *s in p.sets) [all addObject:s];
            for (NSNumber *k in p.freeByLayout) for (NGDescriptorSet *s in p.freeByLayout[k]) [all addObject:s];
            for (NGDescriptorSet *s in all) {
                ng_drop_set_cache(s);
                if (s.token) { CFRelease((CFTypeRef)(uintptr_t)s.token); s.token = 0; }
                s.freed = YES;
            }
            [p.sets removeAllObjects];
            if (p.freeByLayout) [p.freeByLayout removeAllObjects];
        }
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkResetDescriptorPool: {
        NGDescriptorPool *p = NG_OBJ(NGDescriptorPool, A1);
        if (p) {
            if (!p.freeByLayout) p.freeByLayout = [NSMutableDictionary new];
            for (NGDescriptorSet *s in p.sets) {
                ng_drop_set_cache(s); s.freed = YES;
                NSNumber *lk = @((uintptr_t)(__bridge void *)s.layout);
                NSMutableArray<NGDescriptorSet *> *lst = p.freeByLayout[lk];
                if (!lst) { lst = [NSMutableArray new]; p.freeByLayout[lk] = lst; }
                [lst addObject:s];
            }
            [p.sets removeAllObjects];
        }
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkAllocateDescriptorSets: {
        const VkDescriptorSetAllocateInfo *ai = PTR(A1); VkDescriptorSet *out = PTR(A2);
        if (!ai || !out) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        NGDescriptorPool *pool = NG_OBJ(NGDescriptorPool, (uint64_t)(uintptr_t)ai->descriptorPool);
        const VkDescriptorSetVariableDescriptorCountAllocateInfo *var = NULL;
        for (const VkBaseInStructure *nx = ai->pNext; nx; nx = nx->pNext) if (nx->sType == VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO) var = (const void *)nx;
        if (!pool) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        for (uint32_t i = 0; i < ai->descriptorSetCount; i++) {
            NGDescriptorLayout *dl = NG_OBJ(NGDescriptorLayout, (uint64_t)(uintptr_t)ai->pSetLayouts[i]);
            VkResult r = dl ? ng_alloc_sets(pool, dl, var, i, &out[i]) : VK_ERROR_INITIALIZATION_FAILED;
            if (r != VK_SUCCESS) { for (uint32_t k = 0; k < i; k++) {} return RET(r), 1; }
        }
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkFreeDescriptorSets: {
        uint32_t n = (uint32_t)A2; const VkDescriptorSet *sets = PTR(A3);
        for (uint32_t i = 0; i < n; i++) { NGDescriptorSet *s = NG_OBJ(NGDescriptorSet, (uint64_t)(uintptr_t)sets[i]); if (s) { NGDescriptorPool *pl = s.pool; ng_drop_set_cache(s); s.freed = YES; [pl.sets removeObjectIdenticalTo:s]; if (pl) { if (!pl.freeByLayout) pl.freeByLayout = [NSMutableDictionary new]; NSNumber *lk = @((uintptr_t)(__bridge void *)s.layout); NSMutableArray<NGDescriptorSet *> *lst = pl.freeByLayout[lk]; if (!lst) { lst = [NSMutableArray new]; pl.freeByLayout[lk] = lst; } [lst addObject:s]; } } }
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkUpdateDescriptorSets: {
        uint32_t wc = (uint32_t)A1, cc = (uint32_t)A3; const VkWriteDescriptorSet *writes = PTR(A2); const VkCopyDescriptorSet *copies = PTR(AN(4));
        if (wc && !writes) { NG_LOG("FATAL updateDescriptorSets null writes wc=%u", wc); abort(); }
        for (uint32_t i = 0; i < wc; i++) {
            const VkWriteDescriptorSet *w = &writes[i];
            NGDescriptorSet *set = NG_OBJ(NGDescriptorSet, (uint64_t)(uintptr_t)w->dstSet);
            if (!set) continue;
            NGSetBindingInfo *bi = ng_find_info(set, w->dstBinding);
            if (!bi) { set.version++; continue; }
            const VkAccelerationStructureKHR *asList = NULL;
            for (const VkBaseInStructure *nx = w->pNext; nx; nx = nx->pNext) if (nx->sType == VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR) asList = ((const VkWriteDescriptorSetAccelerationStructureKHR *)(const void *)nx)->pAccelerationStructures;
            uint32_t dcnt = w->descriptorCount;
            atomic_fetch_add(&g_upd_elems, dcnt);
            NGSlot *base = (NGSlot *)set.slots.mutableBytes;
            uint32_t start = w->dstArrayElement;
            id __unsafe_unretained stackObjs[64];
            id __unsafe_unretained *objs = stackObjs; NSUInteger on = 0, oc = 64;
            for (uint32_t k = 0; k < dcnt; k++) {
                uint32_t idx = start + k;
                if (idx >= bi.count) break;
                NGSlot *sl = &base[bi.base + idx];
                sl->type = w->descriptorType; sl->initialized = 1;
                switch (w->descriptorType) {
                case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
                case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC: case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
                    if (w->pBufferInfo) {
                        VkDescriptorBufferInfo bdi = w->pBufferInfo[k]; sl->buffer = (uint64_t)(uintptr_t)bdi.buffer; sl->offset = bdi.offset; sl->range = bdi.range;
                        NGBuffer *b = (__bridge NGBuffer *)(void *)(uintptr_t)sl->buffer;
                        if (b) { id mt = b->_mtl; if (mt) { if (on == oc) { NSUInteger nc = oc * 2; id __unsafe_unretained *nb = (id __unsafe_unretained *)malloc(nc * sizeof(id)); memcpy(nb, objs, on * sizeof(id)); if (objs != stackObjs) free((void *)objs); objs = nb; oc = nc; } objs[on++] = mt; } else b.wantResident = YES; }
                    }
                    break;
                case VK_DESCRIPTOR_TYPE_SAMPLER:
                    if (w->pImageInfo) sl->sampler = (uint64_t)(uintptr_t)w->pImageInfo[k].sampler;
                    break;
                case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
                    if (w->pImageInfo) {
                        sl->imageView = (uint64_t)(uintptr_t)w->pImageInfo[k].imageView; sl->sampler = (uint64_t)(uintptr_t)w->pImageInfo[k].sampler;
                        NGImageView *v = (__bridge NGImageView *)(void *)(uintptr_t)sl->imageView;
                        if (v) ng_batch_append_view_alloc(&objs, &on, &oc, stackObjs, v);
                    }
                    break;
                case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
                    if (w->pImageInfo) {
                        sl->imageView = (uint64_t)(uintptr_t)w->pImageInfo[k].imageView;
                        NGImageView *v = (__bridge NGImageView *)(void *)(uintptr_t)sl->imageView;
                        if (v) ng_batch_append_view_alloc(&objs, &on, &oc, stackObjs, v);
                    }
                    break;
                case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER: case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
                    if (w->pTexelBufferView) sl->texel = (uint64_t)(uintptr_t)w->pTexelBufferView[k];
                    break;
                case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
                    if (asList) {
                        sl->accel = (uint64_t)(uintptr_t)asList[k];
                        uint64_t ah = sl->accel;
                        if (ah) {
                            [g_ngResLock lock];
                            if (ng_ps_has(&g_liveAccels, (uintptr_t)ah)) {
                                NGAccel *a = (__bridge NGAccel *)(void *)(uintptr_t)ah;
                                id<MTLBuffer> meta = a.meta;
                                if (meta) [g_ng_dev useResident:(id<MTLAllocation>)meta];
                            }
                            [g_ngResLock unlock];
                        }
                    }
                    break;
                default: break;
                }
                ng_set_hash_slot(bi, idx, sl);
                if ((w->descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER || w->descriptorType == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE || w->descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE || w->descriptorType == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT) && sl->imageView) {
                    NGImageView *hv = (__bridge NGImageView *)(void *)(uintptr_t)sl->imageView;
                    if (hv->_hasMtl && hv->_image && hv->_image.swapchainOwned) { bi->hasSwapView = YES; set.hasSwapView = YES; }
                }
            }
            if (on) [g_ng_dev markResidentBatch:objs count:on];
            if (objs != stackObjs) free((void *)objs);
            set.version++;
        }
        for (uint32_t i = 0; i < cc; i++) {
            NGDescriptorSet *src = NG_OBJ(NGDescriptorSet, (uint64_t)(uintptr_t)copies[i].srcSet);
            NGDescriptorSet *dst = NG_OBJ(NGDescriptorSet, (uint64_t)(uintptr_t)copies[i].dstSet);
            if (!src || !dst) continue;
            NGSetBindingInfo *dbi = ng_find_info(dst, copies[i].dstBinding);
            NGSetBindingInfo *sbi = ng_find_info(src, copies[i].srcBinding);
            if (dbi && sbi && sbi->hasSwapView) dbi->hasSwapView = YES;
            for (uint32_t k = 0; k < copies[i].descriptorCount; k++) { NGSlot *s = ng_slot_at(src, copies[i].srcBinding, copies[i].srcArrayElement + k); NGSlot *d = ng_slot_at(dst, copies[i].dstBinding, copies[i].dstArrayElement + k); if (s && d) { *d = *s; ng_slot_mark_resident(d); ng_set_hash_slot(dbi, copies[i].dstArrayElement + k, d); } }
            dst.version++;
        }
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCreateDescriptorUpdateTemplate: {
        const VkDescriptorUpdateTemplateCreateInfo *ci = PTR(A1); VkDescriptorUpdateTemplate *out = PTR(A3); if (out) *out = 0;
        if (!ci || !out) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        if (ci->templateType != VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET) {
            NG_LOG("FATAL unsupported descriptor update template type=%u", ci->templateType); abort();
        }
        NGDescriptorUpdateTemplate *t = [NGDescriptorUpdateTemplate new];
        t.templateType = ci->templateType; t.layout = (uint64_t)(uintptr_t)ci->descriptorSetLayout;
        t.entryCount = ci->descriptorUpdateEntryCount;
        if (ci->descriptorUpdateEntryCount && ci->pDescriptorUpdateEntries)
            t.entries = [NSData dataWithBytes:ci->pDescriptorUpdateEntries length:(NSUInteger)ci->descriptorUpdateEntryCount * sizeof(VkDescriptorUpdateTemplateEntry)];
        *out = (VkDescriptorUpdateTemplate)(uintptr_t)ng_tok(t); return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkDestroyDescriptorUpdateTemplate: { NG_TAKE(NGDescriptorUpdateTemplate, A1); return RET(VK_SUCCESS), 1; }
    case NG_OP_vkUpdateDescriptorSetWithTemplate: {
        NGDescriptorSet *set = NG_OBJ(NGDescriptorSet, A1);
        NGDescriptorUpdateTemplate *t = NG_OBJ(NGDescriptorUpdateTemplate, A2);
        const uint8_t *data = PTR(A3);
        if (!set || !t || !data || t.templateType != VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        const VkDescriptorUpdateTemplateEntry *es = (const VkDescriptorUpdateTemplateEntry *)t.entries.bytes;
        for (uint32_t i = 0; i < t.entryCount; i++) {
            const VkDescriptorUpdateTemplateEntry *e = &es[i];
            size_t esz = sizeof(VkDescriptorBufferInfo);
            switch (e->descriptorType) {
            case VK_DESCRIPTOR_TYPE_SAMPLER: case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
            case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
            case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: esz = sizeof(VkDescriptorImageInfo); break;
            case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER: case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
                esz = sizeof(VkBufferView); break;
            case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR: esz = sizeof(VkAccelerationStructureKHR); break;
            default: esz = sizeof(VkDescriptorBufferInfo); break;
            }
            size_t stride = e->stride ? e->stride : esz;
            NGSetBindingInfo *tbi = ng_find_info(set, e->dstBinding);
            for (uint32_t k = 0; k < e->descriptorCount; k++) {
                const uint8_t *src = data + e->offset + (size_t)k * stride;
                NGSlot *sl = ng_slot_at(set, e->dstBinding, e->dstArrayElement + k);
                if (!sl) continue;
                memset(sl, 0, sizeof *sl); sl->type = e->descriptorType; sl->initialized = 1;
                if (esz == sizeof(VkDescriptorImageInfo)) {
                    VkDescriptorImageInfo ii; memcpy(&ii, src, sizeof ii);
                    sl->imageView = (uint64_t)(uintptr_t)ii.imageView; sl->sampler = (uint64_t)(uintptr_t)ii.sampler;
                } else if (e->descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER || e->descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER) {
                    VkBufferView bv; memcpy(&bv, src, sizeof bv); sl->texel = (uint64_t)(uintptr_t)bv;
                } else if (e->descriptorType == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR) {
                    VkAccelerationStructureKHR as; memcpy(&as, src, sizeof as); sl->accel = (uint64_t)(uintptr_t)as;
                } else {
                    VkDescriptorBufferInfo bi; memcpy(&bi, src, sizeof bi);
                    sl->buffer = (uint64_t)(uintptr_t)bi.buffer; sl->offset = bi.offset; sl->range = bi.range;
                }
                ng_slot_mark_resident(sl);
                ng_set_hash_slot(tbi, e->dstArrayElement + k, sl);
                if (sl->imageView && (e->descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER || e->descriptorType == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE || e->descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE || e->descriptorType == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT)) {
                    NGImageView *hv = (__bridge NGImageView *)(void *)(uintptr_t)sl->imageView;
                    if (hv->_hasMtl && hv->_image && hv->_image.swapchainOwned) { if (tbi) tbi->hasSwapView = YES; set.hasSwapView = YES; }
                }
            }
        }
        set.version++;
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCreateDeferredOperationKHR: { if (PTR(A2)) wr64(A2, ng_tok([NSObject new])); return RET(VK_SUCCESS), 1; }
    case NG_OP_vkDestroyDeferredOperationKHR: return RET(VK_SUCCESS), 1;
    case NG_OP_vkDeferredOperationJoinKHR: return RET(VK_SUCCESS), 1;
    case NG_OP_vkGetDeferredOperationResultKHR: return RET(VK_SUCCESS), 1;
    case NG_OP_vkGetDeferredOperationMaxConcurrencyKHR: return RET(1), 1;

    // ---------------- shaders / pipelines / caches ----------------
    case NG_OP_vkCreateShaderModule: {
        const VkShaderModuleCreateInfo *ci = PTR(A1); VkShaderModule *out = PTR(A3); if (out) *out = 0;
        if (!ci || !out || !ci->pCode) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        NGShader *sh = [NGShader new]; sh.hash64 = ng_hash_fnv(ci->pCode, ci->codeSize);
        *out = (VkShaderModule)(uintptr_t)ng_tok(sh); return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkDestroyShaderModule: return RET(VK_SUCCESS), 1;
    case NG_OP_vkCreateGraphicsPipelines: {
        uint32_t count = (uint32_t)A2; const VkGraphicsPipelineCreateInfo *ci = PTR(A3); VkPipeline *out = PTR(AN(5));
        if (!ci || !out) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        for (uint32_t i = 0; i < count; i++) {
            NGPipeline *p = ng_create_gfx_pipeline(g_ng_dev, &ci[i], nil);
            out[i] = (VkPipeline)(uintptr_t)ng_tok(p);
        }
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCreateComputePipelines: {
        uint32_t count = (uint32_t)A2; const VkComputePipelineCreateInfo *ci = PTR(A3); VkPipeline *out = PTR(AN(5));
        if (!ci || !out) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        for (uint32_t i = 0; i < count; i++) { NGPipeline *p = ng_create_compute_pipeline(g_ng_dev, &ci[i]); out[i] = (VkPipeline)(uintptr_t)ng_tok(p); }
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkDestroyPipeline: {
        NGPipeline *p = NG_TAKE(NGPipeline, A1);
        if (p) {
            if (p.render) [g_ng_dev removeResidentLater:(id<MTLAllocation>)p.render];
            for (NSNumber *k in [p.rtRaygenStates allKeys]) { id<MTLComputePipelineState> st = p.rtRaygenStates[k]; if (st) [g_ng_dev removeResidentLater:(id<MTLAllocation>)st]; }
        }
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCreatePipelineCache: { if (PTR(A3)) wr64(A3, 0x4e475f5043414348ull); return RET(VK_SUCCESS), 1; }
    case NG_OP_vkDestroyPipelineCache: case NG_OP_vkMergePipelineCaches: return RET(VK_SUCCESS), 1;
    case NG_OP_vkGetPipelineCacheData: { size_t *sz = PTR(A2); if (sz) *sz = 0; return RET(VK_SUCCESS), 1; }

    // ---------------- render pass / framebuffer ----------------
    case NG_OP_vkCreateRenderPass: {
        const VkRenderPassCreateInfo *ci = PTR(A1); VkRenderPass *out = PTR(A3); if (out) *out = 0;
        if (!ci || !out) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        NGRenderPass *rp = [NGRenderPass new]; rp.info = *ci; rp.attachments = [NSMutableArray new]; rp.colorRefs = [NSMutableArray new]; rp.colorRefCounts = [NSMutableArray new];
        rp.subpassCount = ci->subpassCount;
        for (uint32_t i = 0; i < ci->attachmentCount; i++) [rp.attachments addObject:[NSValue valueWithBytes:&ci->pAttachments[i] objCType:@encode(VkAttachmentDescription)]];
        NSMutableData *dr = [NSMutableData dataWithLength:MAX(ci->subpassCount, 1u) * sizeof(VkAttachmentReference)];
        for (uint32_t s = 0; s < ci->subpassCount; s++) {
            const VkSubpassDescription *sp = &ci->pSubpasses[s];
            NSMutableArray *refs = [NSMutableArray new];
            for (uint32_t i = 0; i < sp->colorAttachmentCount; i++) [refs addObject:[NSValue valueWithBytes:&sp->pColorAttachments[i] objCType:@encode(VkAttachmentReference)]];
            [rp.colorRefs addObject:refs]; [rp.colorRefCounts addObject:@(sp->colorAttachmentCount)];
            VkAttachmentReference dref = sp->pDepthStencilAttachment ? *sp->pDepthStencilAttachment : (VkAttachmentReference){VK_ATTACHMENT_UNUSED, VK_IMAGE_LAYOUT_UNDEFINED};
            [dr replaceBytesInRange:NSMakeRange(s * sizeof dref, sizeof dref) withBytes:&dref];
            if (sp->inputAttachmentCount || (sp->pResolveAttachments != NULL) || sp->preserveAttachmentCount) NG_LOG("WARN renderpass subpass %u has input/resolve/preserve attachments (ignored)", s);
        }
        rp.depthRefs = dr;
        *out = (VkRenderPass)(uintptr_t)ng_tok(rp); return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkDestroyRenderPass: return RET(VK_SUCCESS), 1;
    case NG_OP_vkCreateFramebuffer: {
        const VkFramebufferCreateInfo *ci = PTR(A1); VkFramebuffer *out = PTR(A3); if (out) *out = 0;
        if (!ci || !out) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        NGFramebuffer *fb = [NGFramebuffer new]; fb.renderPass = (uint64_t)(uintptr_t)ci->renderPass; fb.width = ci->width; fb.height = ci->height; fb.layers = ci->layers; fb.attachments = [NSMutableArray new];
        for (uint32_t i = 0; i < ci->attachmentCount; i++) [fb.attachments addObject:@((uint64_t)(uintptr_t)ci->pAttachments[i])];
        *out = (VkFramebuffer)(uintptr_t)ng_tok(fb); return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkDestroyFramebuffer: return RET(VK_SUCCESS), 1;
    default: break;
    }
    return 0;
}

@interface NGQueryPool : NSObject
@property (nonatomic, strong) NGDevice *device;
@property (nonatomic, strong) id<MTL4CounterHeap> heap;
@property (nonatomic) uint32_t count;
@property (nonatomic) VkQueryType queryType;
@property (nonatomic, strong) id<MTLBuffer> gpuResults;
@property (nonatomic, strong) NSMutableData *written, *available, *results, *gpuWritten;
@property (nonatomic, strong) NSMutableData *gpuComplete, *gpuSourceEpoch, *gpuSourceToken;
@end
@implementation NGQueryPool
@end
static void ng_query_gpu_complete_batch(NGSubmitBatch *batch, BOOL success) {
    if (!batch || !batch.queryGpus.count) return;
    for (NGQueryGpuWriteRef *ref in batch.queryGpus) {
        NGQueryPool *p = ref.pool;
        if (!p || !p.gpuComplete) continue;
        @synchronized (p) {
            uint32_t first = ref.first, n = ref.count;
            if (first > p.count || n > p.count - first) continue;
            uint8_t *gc = (uint8_t *)p.gpuComplete.mutableBytes;
            if (!success && p.gpuResults) {
                uint64_t *gr = (uint64_t *)p.gpuResults.contents;
                for (uint32_t i = 0; i < n; i++) gr[first + i] = 0;
            }
            for (uint32_t i = 0; i < n; i++) gc[first + i] = 1;
        }
    }
}

static NGCommand *ng_cmd(uint64_t h) { return h ? (__bridge NGCommand *)(void *)(uintptr_t)h : nil; }
static void ng_cmd_barrier(NGCommand *cmd) {
    MTLStages all = MTLStageVertex | MTLStageFragment | MTLStageDispatch | MTLStageBlit;
    MTLStages work = MTLStageDispatch | MTLStageBlit | MTLStageAccelerationStructure;
    if (cmd.computeEnc) [cmd.computeEnc barrierAfterEncoderStages:work beforeEncoderStages:work visibilityOptions:MTL4VisibilityOptionDevice];
    if (cmd.renderEnc) [cmd.renderEnc barrierAfterQueueStages:all beforeStages:(MTLStageVertex | MTLStageFragment) visibilityOptions:MTL4VisibilityOptionDevice];
}
static void ng_cmd_ensure_compute_enc(NGCommand *cmd) {
    id<MTL4ComputeCommandEncoder> e = ng_ensure_compute_tag(cmd, 0x2);
    (void)e;
}
static void ng_signal_sem(NGSemaphore *s, uint64_t val, BOOL timeline) {
    if (!s) return;
    [s.cond lock];
    if (timeline) { if (val > s.value) s.value = val; }
    else s.binarySignaled = YES;
    [s.cond broadcast];
    [s.cond unlock];
}
static void ng_wait_sem(NGSemaphore *s, uint64_t val, BOOL timeline) {
    if (!s) return;
    NSDate *deadline = [NSDate dateWithTimeIntervalSinceNow:0.25];
    [s.cond lock];
    while (timeline ? (s.value < val) : !s.binarySignaled) {
        if (![s.cond waitUntilDate:deadline]) { NG_LOG("WARN semaphore wait timeout sem=%p timeline=%d value=%llu target=%llu binary=%d", s, s.timeline, (unsigned long long)s.value, (unsigned long long)val, s.binarySignaled); break; }
    }
    if (!timeline) s.binarySignaled = NO;
    [s.cond unlock];
}
static void ng_do_draw(NGCommand *cmd, uint32_t vc, uint32_t ic, uint32_t fv, uint32_t fi) {
    if (!cmd) return;
    if (cmd.pendingDC.count) ng_dc_flush(cmd);
    if (!ng_prepare_gfx_draw(cmd)) { atomic_fetch_add(&g_st_draw_skip, 1); return; }
    static _Atomic int dlog;
    if (g_dbg_timers && atomic_fetch_add(&dlog, 1) < 4) {
        NGPipeline *p = cmd.gfxPipeline;
        NG_LOG("DRAW prim=%d vc=%u ic=%u fv=%u fi=%u vs=%016llx fs=%016llx pass=%lux%lu vp=(%.0f,%.0f %.0fx%.0f) vpSet=%d scSet=%d sets=%lu/%lu/%lu/%lu",
            (int)p.prim, vc, ic, fv, fi, p.vsi ? (unsigned long long)p.vsi.hash64 : 0ull, p.fsi ? (unsigned long long)p.fsi.hash64 : 0ull,
            (unsigned long)cmd.pass.renderTargetWidth, (unsigned long)cmd.pass.renderTargetHeight,
            cmd.hasViewport ? cmd.viewport.originX : (double)cmd.areaX, cmd.hasViewport ? cmd.viewport.originY : (double)cmd.areaY,
            cmd.hasViewport ? cmd.viewport.width : (double)cmd.areaW, cmd.hasViewport ? cmd.viewport.height : (double)cmd.areaH,
            (int)cmd.hasViewport, (int)cmd.hasScissor,
            (unsigned long)(cmd.gfxSets.count > 0 && [cmd.gfxSets[0] isKindOfClass:[NGSetBinding class]] ? ((NGSetBinding *)cmd.gfxSets[0]).set.infos.count : 0),
            (unsigned long)(cmd.gfxSets.count > 1 && [cmd.gfxSets[1] isKindOfClass:[NGSetBinding class]] ? ((NGSetBinding *)cmd.gfxSets[1]).set.infos.count : 0),
            (unsigned long)(cmd.gfxSets.count > 2 && [cmd.gfxSets[2] isKindOfClass:[NGSetBinding class]] ? ((NGSetBinding *)cmd.gfxSets[2]).set.infos.count : 0),
            (unsigned long)(cmd.gfxSets.count > 3 && [cmd.gfxSets[3] isKindOfClass:[NGSetBinding class]] ? ((NGSetBinding *)cmd.gfxSets[3]).set.infos.count : 0));
    }
    atomic_fetch_add(&g_st_draw, 1);
    NG_TR("DRAW pipe=%p vs=%016llx fs=%016llx prim=%d vc=%u ic=%u fv=%u fi=%u", cmd.gfxPipeline, (unsigned long long)(cmd.gfxPipeline.vsi?cmd.gfxPipeline.vsi.hash64:0), (unsigned long long)(cmd.gfxPipeline.fsi?cmd.gfxPipeline.fsi.hash64:0), (int)cmd.gfxPipeline.prim, vc, ic, fv, fi);
    [cmd.renderEnc drawPrimitives:cmd.gfxPipeline.prim vertexStart:fv vertexCount:vc instanceCount:(ic ? ic : 1) baseInstance:fi];
}
static void ng_do_draw_indexed(NGCommand *cmd, uint32_t ic, uint32_t inst, uint32_t fi, int32_t vo, uint32_t finstance) {
    if (!cmd) return;
    if (cmd.pendingDC.count) ng_dc_flush(cmd);
    if (!ng_prepare_gfx_draw(cmd) || !cmd.ib) { atomic_fetch_add(&g_st_draw_skip, 1); return; }
    atomic_fetch_add(&g_st_draw, 1);
    static _Atomic int dilog;
    if (g_dbg_timers && atomic_fetch_add(&dilog, 1) < 4) {
        NGPipeline *p = cmd.gfxPipeline;
        NG_LOG("DRAW_INDEXED prim=%d ic=%u inst=%u fi=%u vo=%d vs=%016llx fs=%016llx pass=%lux%lu vp=(%.0f,%.0f %.0fx%.0f) sc=(%lu,%lu %lux%lu) ibSize=%llu",
            (int)p.prim, ic, inst, fi, vo, p.vsi ? (unsigned long long)p.vsi.hash64 : 0ull, p.fsi ? (unsigned long long)p.fsi.hash64 : 0ull,
            (unsigned long)cmd.pass.renderTargetWidth, (unsigned long)cmd.pass.renderTargetHeight,
            cmd.hasViewport ? cmd.viewport.originX : (double)cmd.areaX, cmd.hasViewport ? cmd.viewport.originY : (double)cmd.areaY,
            cmd.hasViewport ? cmd.viewport.width : (double)cmd.areaW, cmd.hasViewport ? cmd.viewport.height : (double)cmd.areaH,
            (unsigned long)cmd.scissor.x, (unsigned long)cmd.scissor.y, (unsigned long)cmd.scissor.width, (unsigned long)cmd.scissor.height,
            (unsigned long long)cmd.ib.size);
    }
    NG_TR("DRAWIDX pipe=%p vs=%016llx fs=%016llx prim=%d ic=%u inst=%u fi=%u vo=%d", cmd.gfxPipeline, (unsigned long long)(cmd.gfxPipeline.vsi?cmd.gfxPipeline.vsi.hash64:0), (unsigned long long)(cmd.gfxPipeline.fsi?cmd.gfxPipeline.fsi.hash64:0), (int)cmd.gfxPipeline.prim, ic, inst, fi, vo);
    NGBuffer *ib = cmd.ib;
    MTLIndexType it = cmd.ibType == VK_INDEX_TYPE_UINT32 ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16;
    uint64_t isz = cmd.ibType == VK_INDEX_TYPE_UINT32 ? 4 : 2;
    uint64_t rel = ib.mtlOffset + cmd.ibOffset + (uint64_t)fi * isz;
    if (rel > ib.mtl.length) return;
    uint64_t len = ib.mtl.length - rel;
    [cmd.renderEnc drawIndexedPrimitives:cmd.gfxPipeline.prim indexCount:ic indexType:it indexBuffer:ib.gpuAddress + cmd.ibOffset + (uint64_t)fi * isz indexBufferLength:(NSUInteger)len instanceCount:(inst ? inst : 1) baseVertex:vo baseInstance:finstance];
}
static int ng_exec_part2(int op, CPU *c) {
    switch (op) {
    case NG_OP_vkCreateCommandPool: {
        if (PTR(A3)) {
            NGCommandPool *pool = [NGCommandPool new]; pool.commands = [NSMutableArray new];
            wr64(A3, ng_tok(pool));
        }
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkDestroyCommandPool: {
        NGCommandPool *pool = NG_TAKE(NGCommandPool, A1);
        if (pool) {
            for (NSValue *v in pool.commands) {
                void *p = [v pointerValue];
                if (p) CFRelease((CFTypeRef)p);
            }
            [pool.commands removeAllObjects];
        }
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkResetCommandPool: return RET(VK_SUCCESS), 1;
    case NG_OP_vkAllocateCommandBuffers: {
        const VkCommandBufferAllocateInfo *ai = PTR(A1); VkCommandBuffer *out = PTR(A2);
        if (!ai || !out || !g_ng_dev) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        NGCommandPool *pool = ai->commandPool ? NG_OBJ(NGCommandPool, (uint64_t)(uintptr_t)ai->commandPool) : nil;
        for (uint32_t i = 0; i < ai->commandBufferCount; i++) {
            NGCommand *cmd = ng_new_command(g_ng_dev);
            out[i] = (VkCommandBuffer)(uintptr_t)ng_tok(cmd);
            if (pool) [pool.commands addObject:[NSValue valueWithPointer:(__bridge void *)cmd]];
        }
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkFreeCommandBuffers: {
        uint32_t n = (uint32_t)A2; const VkCommandBuffer *bufs = PTR(A3);
        NGCommandPool *pool = A1 ? NG_OBJ(NGCommandPool, A1) : nil;
        for (uint32_t i = 0; i < n; i++) {
            NGCommand *cmd = NG_TAKE(NGCommand, (uint64_t)(uintptr_t)bufs[i]);
            [cmd endActiveEncoders];
            if (pool) [pool.commands removeObject:[NSValue valueWithPointer:(__bridge void *)cmd]];
        }
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkBeginCommandBuffer: {
        NGCommand *cmd = ng_cmd(A0); const VkCommandBufferBeginInfo *bi = PTR(A1);
        if (!cmd || !bi || cmd.recording) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        @autoreleasepool {
            pthread_mutex_lock(&g_heavyCmdLock); cmd->lockedBusy = YES; pthread_mutex_unlock(&g_heavyCmdLock);
            if (![cmd ensureMetalObjects]) { pthread_mutex_lock(&g_heavyCmdLock); cmd->lockedBusy = NO; pthread_mutex_unlock(&g_heavyCmdLock); return RET(VK_ERROR_OUT_OF_HOST_MEMORY), 1; }
            [cmd.allocator reset];
            [cmd.cb beginCommandBufferWithAllocator:cmd.allocator];
            [cmd.cb useResidencySet:cmd.device.residency];
            [cmd resetRecord];
            ng_compact_inject(cmd);
            cmd->lastBegunSerial = atomic_load_explicit(&g_submitIssuedSerial, memory_order_relaxed) + 1ull;
            if (g_gpu_prof) ng_prof_begin(cmd);
        }
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkEndCommandBuffer: { NGCommand *cmd = ng_cmd(A0); if (!cmd) return RET(VK_ERROR_INITIALIZATION_FAILED), 1; [cmd endActiveEncoders]; cmd.recording = NO; cmd.ended = YES; return RET(VK_SUCCESS), 1; }
    case NG_OP_vkResetCommandBuffer: { NGCommand *cmd = ng_cmd(A0); if (cmd) { [cmd endActiveEncoders]; cmd.recording = NO; cmd.ended = NO; if (cmd->inFlight <= 0) { pthread_mutex_lock(&g_heavyCmdLock); cmd->lockedBusy = NO; pthread_mutex_unlock(&g_heavyCmdLock); } } return RET(VK_SUCCESS), 1; }
    case NG_OP_vkQueueSubmit: {
        const VkSubmitInfo *subs = PTR(A2); uint32_t count = (uint32_t)A1; NGDevice *dev = g_ng_dev;
        if (!dev) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        NGFence *wfence = A3 ? NG_OBJ(NGFence, A3) : nil;
        NSMutableArray *bCmds = [NSMutableArray new];
        NSMutableArray *bSems = [NSMutableArray new];
        NSMutableArray *bVals = [NSMutableArray new];
        NSMutableArray *pendSems = [NSMutableArray new];
        NSMutableData *pendVals = [NSMutableData data];
        uint64_t totalCmds = 0;
        for (uint32_t si = 0; si < count; si++) {
            const VkSubmitInfo *s = &subs[si];
            const VkTimelineSemaphoreSubmitInfo *ts = NULL;
            for (const VkBaseInStructure *nx = s->pNext; nx; nx = nx->pNext) if (nx->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO) ts = (const void *)nx;
            static _Atomic int s_log; int slog = atomic_fetch_add(&s_log, 1) < 12; int swin = ng_synctrace_on(ng_present_count()); if (swin) slog = 1;
            if (slog) NG_LOG("queueSubmit[%u] waits=%u cmds=%u signals=%u fence=0x%llx tid=%p pn=%llu t=%llums", si, s->waitSemaphoreCount, s->commandBufferCount, s->signalSemaphoreCount, (unsigned long long)A3, (void*)pthread_self(), (unsigned long long)ng_present_count(), (unsigned long long)ng_sync_tms());
            if (s->commandBufferCount == 0) {
                NSMutableArray *dstSems = bSems.count ? bSems.lastObject : pendSems;
                NSMutableData *dstVals = bVals.count ? bVals.lastObject : pendVals;
                for (uint32_t i = 0; i < s->signalSemaphoreCount; i++) {
                    NGSemaphore *sem = NG_OBJ(NGSemaphore, (uint64_t)(uintptr_t)s->pSignalSemaphores[i]);
                    uint64_t val = ts && ts->pSignalSemaphoreValues ? ts->pSignalSemaphoreValues[i] : 0;
                    if (sem) [dstSems addObject:sem]; else [dstSems addObject:NSNull.null];
                    [dstVals appendBytes:&val length:sizeof val];
                }
                continue;
            }
            NSMutableArray *cArr = [NSMutableArray new];
            for (uint32_t i = 0; i < s->commandBufferCount; i++) {
                NGCommand *cmd = ng_cmd((uint64_t)(uintptr_t)s->pCommandBuffers[i]);
                if (!cmd) continue;
                if (cmd.recording) { [cmd endActiveEncoders]; cmd.recording = NO; cmd.ended = YES; }
                [cArr addObject:cmd]; totalCmds++;
            }
            NSMutableArray *sArr = [NSMutableArray new];
            NSMutableData *vData = [NSMutableData data];
            if (pendSems.count) {
                [sArr addObjectsFromArray:pendSems]; [vData appendData:pendVals];
                [pendSems removeAllObjects]; [pendVals setLength:0];
            }
            for (uint32_t i = 0; i < s->signalSemaphoreCount; i++) {
                NGSemaphore *sem = NG_OBJ(NGSemaphore, (uint64_t)(uintptr_t)s->pSignalSemaphores[i]);
                uint64_t val = ts && ts->pSignalSemaphoreValues ? ts->pSignalSemaphoreValues[i] : 0;
                if (slog) NG_LOG("  submit[%u] signal sem[%u] val=%llu", si, i, (unsigned long long)val);
                if (sem) [sArr addObject:sem]; else [sArr addObject:NSNull.null];
                [vData appendBytes:&val length:sizeof val];
            }
            [bCmds addObject:cArr]; [bSems addObject:sArr]; [bVals addObject:vData];
        }
        if (pendSems.count) {
            if (bSems.count) {
                [bSems.lastObject addObjectsFromArray:pendSems];
                [bVals.lastObject appendData:pendVals];
            } else {
                ng_signal_signals(wfence ? @[wfence] : @[], pendSems, pendVals);
                wfence = nil;
            }
        }
        NSError *err = nil;
        for (NSUInteger bi = 0; bi < bCmds.count; bi++) {
            NSArray *cArr = bCmds[bi]; NSUInteger n = cArr.count;
            __unsafe_unretained NGCommand **cptr = (__unsafe_unretained NGCommand **)malloc(MAX(n, (NSUInteger)1) * sizeof(NGCommand *));
            for (NSUInteger k = 0; k < n; k++) cptr[k] = cArr[k];
            NSArray *fences = (bi + 1 == bCmds.count && wfence) ? @[wfence] : @[];
            NSArray *sems = bSems[bi]; NSData *vals = bVals[bi];
            ng_submit_batch(dev, cptr, n, &err, fences, sems, (const uint64_t *)vals.bytes, vals.length / sizeof(uint64_t));
            free(cptr);
        }
        if (bCmds.count == 0 && wfence) ng_signal_signals(@[wfence], @[], [NSData data]);
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkQueueSubmit2: case NG_OP_vkQueueSubmit2KHR: {
        uint32_t count = (uint32_t)A1; const VkSubmitInfo2 *subs = PTR(A2); NGDevice *dev = g_ng_dev;
        if (!dev) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        NGFence *wfence = A3 ? NG_OBJ(NGFence, A3) : nil;
        NSMutableArray *bCmds = [NSMutableArray new];
        NSMutableArray *bSems = [NSMutableArray new];
        NSMutableArray *bVals = [NSMutableArray new];
        NSMutableArray *pendSems = [NSMutableArray new];
        NSMutableData *pendVals = [NSMutableData data];
        for (uint32_t si = 0; si < count; si++) {
            const VkSubmitInfo2 *s = &subs[si];
            static _Atomic int s2_log; int slog = atomic_fetch_add(&s2_log, 1) < 12;
            if (slog) NG_LOG("queueSubmit2[%u] waits=%u cmds=%u signals=%u fence=0x%llx", si, s->waitSemaphoreInfoCount, s->commandBufferInfoCount, s->signalSemaphoreInfoCount, (unsigned long long)A3);
            if (s->commandBufferInfoCount == 0) {
                NSMutableArray *dstSems = bSems.count ? bSems.lastObject : pendSems;
                NSMutableData *dstVals = bVals.count ? bVals.lastObject : pendVals;
                for (uint32_t i = 0; i < s->signalSemaphoreInfoCount; i++) {
                    const VkSemaphoreSubmitInfo *wi = &s->pSignalSemaphoreInfos[i];
                    NGSemaphore *sem = NG_OBJ(NGSemaphore, (uint64_t)(uintptr_t)wi->semaphore);
                    uint64_t val = wi->value;
                    if (sem) [dstSems addObject:sem]; else [dstSems addObject:NSNull.null];
                    [dstVals appendBytes:&val length:sizeof val];
                }
                continue;
            }
            NSMutableArray *cArr = [NSMutableArray new];
            for (uint32_t i = 0; i < s->commandBufferInfoCount; i++) {
                const VkCommandBufferSubmitInfo *ci = &s->pCommandBufferInfos[i];
                NGCommand *cmd = ng_cmd((uint64_t)(uintptr_t)ci->commandBuffer);
                if (!cmd) continue;
                if (cmd.recording) { [cmd endActiveEncoders]; cmd.recording = NO; cmd.ended = YES; }
                [cArr addObject:cmd];
            }
            NSMutableArray *sArr = [NSMutableArray new];
            NSMutableData *vData = [NSMutableData data];
            if (pendSems.count) { [sArr addObjectsFromArray:pendSems]; [vData appendData:pendVals]; [pendSems removeAllObjects]; [pendVals setLength:0]; }
            for (uint32_t i = 0; i < s->signalSemaphoreInfoCount; i++) {
                const VkSemaphoreSubmitInfo *wi = &s->pSignalSemaphoreInfos[i];
                NGSemaphore *sem = NG_OBJ(NGSemaphore, (uint64_t)(uintptr_t)wi->semaphore);
                if (slog) NG_LOG("  submit2[%u] signal sem[%u] val=%llu", si, i, (unsigned long long)wi->value);
                if (sem) [sArr addObject:sem]; else [sArr addObject:NSNull.null];
                uint64_t val = wi->value; [vData appendBytes:&val length:sizeof val];
            }
            [bCmds addObject:cArr]; [bSems addObject:sArr]; [bVals addObject:vData];
        }
        if (pendSems.count) {
            if (bSems.count) { [bSems.lastObject addObjectsFromArray:pendSems]; [bVals.lastObject appendData:pendVals]; }
            else { ng_signal_signals(wfence ? @[wfence] : @[], pendSems, pendVals); wfence = nil; }
        }
        NSError *err = nil;
        for (NSUInteger bi = 0; bi < bCmds.count; bi++) {
            NSArray *cArr = bCmds[bi]; NSUInteger n = cArr.count;
            __unsafe_unretained NGCommand **cptr = (__unsafe_unretained NGCommand **)malloc(MAX(n, (NSUInteger)1) * sizeof(NGCommand *));
            for (NSUInteger k = 0; k < n; k++) cptr[k] = cArr[k];
            NSArray *fences = (bi + 1 == bCmds.count && wfence) ? @[wfence] : @[];
            NSArray *sems = bSems[bi]; NSData *vals = bVals[bi];
            ng_submit_batch(dev, cptr, n, &err, fences, sems, (const uint64_t *)vals.bytes, vals.length / sizeof(uint64_t));
            free(cptr);
        }
        if (bCmds.count == 0 && wfence) ng_signal_signals(@[wfence], @[], [NSData data]);
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkQueueBindSparse: {
        int qn = (int)atomic_fetch_add(&g_sparseQueueCalls, 1);
        uint32_t count = (uint32_t)A1; const VkBindSparseInfo *infos = PTR(A2);
        NGSparseCallStats tot; memset(&tot, 0, sizeof tot);
        uint64_t bufRanges = 0, imgRanges = 0; uint32_t bufInfos = 0, waitSems = 0, signalSems = 0;
        BOOL detail = (qn < 10);
        if (infos) {
            for (uint32_t i = 0; i < count; i++) {
                const VkBindSparseInfo *bi = &infos[i];
                waitSems += bi->waitSemaphoreCount; signalSems += bi->signalSemaphoreCount;
                for (uint32_t j = 0; j < bi->bufferBindCount; j++) {
                    const VkSparseBufferMemoryBindInfo *bb = &bi->pBufferBinds[j];
                    NGBuffer *b = NG_OBJ(NGBuffer, (uint64_t)(uintptr_t)bb->buffer);
                    bufInfos++; bufRanges += bb->bindCount;
                    if (detail) {
                        for (uint32_t k = 0; k < bb->bindCount && k < 6; k++) {
                            const VkSparseMemoryBind *mb = &bb->pBinds[k];
                            NG_LOG("SPARSEQ #%d info=%u buf=%p bsize=%llu b[%u] off=%llu size=%llu mem=%p memoff=%llu flags=0x%x", qn, i,
                                   bb->buffer, b ? (unsigned long long)b.size : 0ull, k, (unsigned long long)mb->resourceOffset,
                                   (unsigned long long)mb->size, (void *)(uintptr_t)mb->memory, (unsigned long long)mb->memoryOffset, (unsigned)mb->flags);
                        }
                    }
                    if (b && b.sparse) {
                        NGSparseCallStats cs;
                        ng_sparse_handle_binds(b, bb->pBinds, bb->bindCount, &cs);
                        tot.mapRanges += cs.mapRanges; tot.unmapRanges += cs.unmapRanges;
                        tot.mapPages += cs.mapPages; tot.unmapPages += cs.unmapPages;
                        tot.replacePages += cs.replacePages; tot.dupPages += cs.dupPages; tot.rangeBytes += cs.rangeBytes;
                    } else {
                        atomic_fetch_add(&g_sparseBadMem, 1);
                        static _Atomic int bblog; int n = atomic_fetch_add(&bblog, 1);
                        if (n < 8) NG_LOG("SPARSEBADBUF #%d buf=%p bsize=%llu bindCount=%u", n, bb->buffer,
                                          b ? (unsigned long long)b.size : 0ull, bb->bindCount);
                    }
                }
                for (uint32_t j = 0; j < bi->imageOpaqueBindCount; j++) { const VkSparseImageOpaqueMemoryBindInfo *ib = &bi->pImageOpaqueBinds[j]; imgRanges += ib->bindCount; }
                for (uint32_t j = 0; j < bi->imageBindCount; j++) { const VkSparseImageMemoryBindInfo *ib = &bi->pImageBinds[j]; imgRanges += ib->bindCount; }
            }
        }
        atomic_fetch_add(&g_sparseRanges, bufRanges + imgRanges);
        if (qn < 16 || (qn % 100) == 0)
            NG_LOG("SPARSEQ #%d infoCount=%u bufInfos=%u bufRanges=%llu imgRanges=%llu waitsem=%u signalsem=%u map_ranges=%llu unmap_ranges=%llu map_pages=%llu unmap_pages=%llu range_mb=%.2f replace_pages=%llu dup_pages=%llu mapped_mb=%.2f peak_simul_mb=%.2f metal_map_ops=%llu metal_unmap_ops=%llu metal_fail=%llu overlap=%llu",
                   qn, count, bufInfos, (unsigned long long)bufRanges, (unsigned long long)imgRanges, waitSems, signalSems,
                   (unsigned long long)tot.mapRanges, (unsigned long long)tot.unmapRanges,
                   (unsigned long long)tot.mapPages, (unsigned long long)tot.unmapPages, (double)tot.rangeBytes / 1e6,
                   (unsigned long long)tot.replacePages, (unsigned long long)tot.dupPages,
                   (double)atomic_load(&g_sparseMappedBytes) / 1e6, (double)atomic_load(&g_sparsePeakMappedBytes) / 1e6,
                   (unsigned long long)atomic_load(&g_sparseMetalMapOps), (unsigned long long)atomic_load(&g_sparseMetalUnmapOps),
                   (unsigned long long)atomic_load(&g_sparseMetalFail), (unsigned long long)atomic_load(&g_sparseOverlapEvents));
        if (A3) { NGFence *f = NG_OBJ(NGFence, A3); if (f) { [f.cond lock]; f.signaled = YES; [f.cond broadcast]; [f.cond unlock]; } }
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCreateFence: {
        const VkFenceCreateInfo *ci = PTR(A1); VkFence *out = PTR(A3); if (out) *out = 0;
        NGFence *f = [NGFence new]; f.signaled = ci && (ci->flags & VK_FENCE_CREATE_SIGNALED_BIT);
        if (out) *out = (VkFence)(uintptr_t)ng_tok(f); return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkDestroyFence: { NG_TAKE(NGFence, A1); return RET(VK_SUCCESS), 1; }
    case NG_OP_vkResetFences: { uint32_t n = (uint32_t)A1; const VkFence *fs = PTR(A2); for (uint32_t i = 0; i < n; i++) { NGFence *f = NG_OBJ(NGFence, (uint64_t)(uintptr_t)fs[i]); if (f) { [f.cond lock]; f.signaled = NO; [f.cond unlock]; } } return RET(VK_SUCCESS), 1; }
    case NG_OP_vkGetFenceStatus: { NGFence *f = NG_OBJ(NGFence, A1); if (!f) return RET(VK_ERROR_INITIALIZATION_FAILED), 1; [f.cond lock]; BOOL s = f.signaled; [f.cond unlock]; return RET(s ? VK_SUCCESS : VK_NOT_READY), 1; }
    case NG_OP_vkWaitForFences: {
        uint32_t n = (uint32_t)A1; const VkFence *fs = PTR(A2); VkBool32 all = (VkBool32)A3; uint64_t timeout = AN(4);
        static _Atomic int wlog; int wl = atomic_fetch_add(&wlog, 1) < 8;
        if (wl) NG_LOG("waitFences n=%u fs=%p all=%d timeout=%llu first=0x%llx tid=%p", n, fs, (int)all, (unsigned long long)timeout, (n && fs) ? (unsigned long long)(uintptr_t)fs[0] : 0ull, (void*)pthread_self());
        double sec = timeout == UINT64_MAX ? 30.0 : MIN((double)timeout / 1e9, 30.0);
        uint64_t _wf0 = ng_now_ns();
        atomic_fetch_add(&g_waitf_calls, 1);
        NSDate *deadline = [NSDate dateWithTimeIntervalSinceNow:sec];
        int dbg = 0;
        for (;;) {
            BOOL done = all ? YES : NO;
            for (uint32_t i = 0; i < n; i++) {
                NGFence *f = NG_OBJ(NGFence, (uint64_t)(uintptr_t)fs[i]);
                BOOL s = NO; if (f) { [f.cond lock]; s = f.signaled; [f.cond unlock]; }
                if (wl && dbg < 2) { NG_LOG("  waitFence check f=%p cls=%s signaled=%d", f, f ? object_getClassName(f) : "nil", (int)s); }
                if (all && !s) done = NO; if (!all && s) done = YES;
            }
            if (wl && dbg < 2) NG_LOG("  waitFence done=%d", (int)done);
            dbg++;
            if (done) { atomic_fetch_add(&g_t_waitf_ns, ng_now_ns() - _wf0); return RET(VK_SUCCESS), 1; }
            if ([(NSDate *)[NSDate date] compare:deadline] != NSOrderedAscending) { atomic_fetch_add(&g_t_waitf_ns, ng_now_ns() - _wf0); return RET(VK_TIMEOUT), 1; }
            usleep(atomic_load(&g_gpuFault) ? 10000 : 1000);
        }
    }
    case NG_OP_vkCreateSemaphore: {
        const VkSemaphoreCreateInfo *ci = PTR(A1); VkSemaphore *out = PTR(A3); if (out) *out = 0;
        NGSemaphore *s = [NGSemaphore new];
        for (const VkBaseInStructure *nx = ci ? ci->pNext : NULL; nx; nx = nx->pNext) {
            if (nx->sType == VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO) { const VkSemaphoreTypeCreateInfo *ti = (const void *)nx; if (ti->semaphoreType == VK_SEMAPHORE_TYPE_TIMELINE) { s.timeline = YES; s.value = ti->initialValue; } }
        }
        if (out) *out = (VkSemaphore)(uintptr_t)ng_tok(s); return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkDestroySemaphore: { NG_TAKE(NGSemaphore, A1); return RET(VK_SUCCESS), 1; }
    case NG_OP_vkGetSemaphoreCounterValue: case NG_OP_vkGetSemaphoreCounterValueKHR: {
        NGSemaphore *s = NG_OBJ(NGSemaphore, A1); if (!s) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        @synchronized (s) { if (PTR(A2)) wr64(A2, s.value); } return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkWaitSemaphores: case NG_OP_vkWaitSemaphoresKHR: {
        const VkSemaphoreWaitInfo *wi = PTR(A1); if (!wi) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        uint64_t _ws0 = ng_now_ns();
        atomic_fetch_add(&g_waitsem_calls, 1);
        static _Atomic int wslog; int wsl = atomic_fetch_add(&wslog, 1) < 10; int wswin = ng_synctrace_on(ng_present_count()); if (wswin) wsl = 1;
        uint64_t wtimeout = A2; NSDate *deadline = [NSDate dateWithTimeIntervalSinceNow:wtimeout == UINT64_MAX ? 30.0 : MIN((double)wtimeout / 1e9, 30.0)];
        for (uint32_t i = 0; i < wi->semaphoreCount; i++) {
            NGSemaphore *s = NG_OBJ(NGSemaphore, (uint64_t)(uintptr_t)wi->pSemaphores[i]); if (!s) continue;
            [s.cond lock];
            if (wsl) NG_LOG("waitSemaphores tid=%p sem=%p timeline=%d target=%llu cur=%llu timeout=%llu pn=%llu t=%llums", (void*)pthread_self(), s, s.timeline, (unsigned long long)wi->pValues[i], (unsigned long long)s.value, (unsigned long long)wtimeout, (unsigned long long)ng_present_count(), (unsigned long long)ng_sync_tms());
            while (s.value < wi->pValues[i]) { if (![s.cond waitUntilDate:deadline]) { [s.cond unlock]; atomic_fetch_add(&g_t_waitsem_ns, ng_now_ns() - _ws0); return RET(VK_TIMEOUT), 1; } }
            if (wsl) NG_LOG("waitSemaphores done cur=%llu dt_ms=%.2f pn=%llu t=%llums", (unsigned long long)s.value, (ng_now_ns() - _ws0) / 1e6, (unsigned long long)ng_present_count(), (unsigned long long)ng_sync_tms());
            [s.cond unlock];
        }
        atomic_fetch_add(&g_t_waitsem_ns, ng_now_ns() - _ws0);
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkSignalSemaphore: case NG_OP_vkSignalSemaphoreKHR: {
        const VkSemaphoreSignalInfo *si = PTR(A1); if (!si) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        NGSemaphore *s = NG_OBJ(NGSemaphore, (uint64_t)(uintptr_t)si->semaphore);
        if (s) { @synchronized (s) { if (si->value > s.value) s.value = si->value; [s.cond broadcast]; } }
        return RET(VK_SUCCESS), 1;
    }
    default: break;
    }
    return 37; // sentinel for part2 placeholder
}



// ---------------------------------------------------------------------------
// Operation switch part 3: command recording, transfers, events, queries
// ---------------------------------------------------------------------------
@interface NGEvent : NSObject
@property (nonatomic) BOOL signaled;
@end
@implementation NGEvent
@end

static void ng_fmt_block(VkFormat f, uint32_t *bw, uint32_t *bh, uint32_t *bytes) {
    *bw = 1; *bh = 1;
    switch (f) {
    case VK_FORMAT_R8_UNORM: case VK_FORMAT_R8_SNORM: case VK_FORMAT_R8_UINT: case VK_FORMAT_R8_SINT:
    case VK_FORMAT_R8_SRGB: case VK_FORMAT_S8_UINT: *bytes = 1; return;
    case VK_FORMAT_R8G8_UNORM: case VK_FORMAT_R8G8_SNORM: case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8_SINT:
    case VK_FORMAT_R8G8_SRGB: case VK_FORMAT_R16_UNORM: case VK_FORMAT_R16_SNORM: case VK_FORMAT_R16_UINT:
    case VK_FORMAT_R16_SINT: case VK_FORMAT_R16_SFLOAT: case VK_FORMAT_D16_UNORM: *bytes = 2; return;
    case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_R8G8B8A8_SNORM: case VK_FORMAT_R8G8B8A8_UINT: case VK_FORMAT_R8G8B8A8_SINT:
    case VK_FORMAT_R8G8B8A8_SRGB: case VK_FORMAT_B8G8R8A8_UNORM: case VK_FORMAT_B8G8R8A8_SRGB:
    case VK_FORMAT_R16G16_UNORM: case VK_FORMAT_R16G16_SNORM: case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R16G16_SINT:
    case VK_FORMAT_R16G16_SFLOAT: case VK_FORMAT_R32_UINT: case VK_FORMAT_R32_SINT: case VK_FORMAT_R32_SFLOAT:
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32: case VK_FORMAT_A2B10G10R10_UINT_PACK32: case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32: case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32: case VK_FORMAT_D32_SFLOAT:
    case VK_FORMAT_X8_D24_UNORM_PACK32: case VK_FORMAT_D24_UNORM_S8_UINT: *bytes = 4; return;
    case VK_FORMAT_R16G16B16A16_UNORM: case VK_FORMAT_R16G16B16A16_SNORM: case VK_FORMAT_R16G16B16A16_UINT:
    case VK_FORMAT_R16G16B16A16_SINT: case VK_FORMAT_R16G16B16A16_SFLOAT: case VK_FORMAT_R32G32_UINT:
    case VK_FORMAT_R32G32_SINT: case VK_FORMAT_R32G32_SFLOAT: case VK_FORMAT_D32_SFLOAT_S8_UINT: *bytes = 8; return;
    case VK_FORMAT_R32G32B32_UINT: case VK_FORMAT_R32G32B32_SINT: case VK_FORMAT_R32G32B32_SFLOAT: *bytes = 12; return;
    case VK_FORMAT_R32G32B32A32_UINT: case VK_FORMAT_R32G32B32A32_SINT: case VK_FORMAT_R32G32B32A32_SFLOAT: *bytes = 16; return;
    case VK_FORMAT_BC1_RGB_UNORM_BLOCK: case VK_FORMAT_BC1_RGB_SRGB_BLOCK: case VK_FORMAT_BC1_RGBA_UNORM_BLOCK:
    case VK_FORMAT_BC1_RGBA_SRGB_BLOCK: case VK_FORMAT_BC4_UNORM_BLOCK: case VK_FORMAT_BC4_SNORM_BLOCK:
        *bw = 4; *bh = 4; *bytes = 8; return;
    case VK_FORMAT_BC2_UNORM_BLOCK: case VK_FORMAT_BC2_SRGB_BLOCK: case VK_FORMAT_BC3_UNORM_BLOCK:
    case VK_FORMAT_BC3_SRGB_BLOCK: case VK_FORMAT_BC5_UNORM_BLOCK: case VK_FORMAT_BC5_SNORM_BLOCK:
    case VK_FORMAT_BC6H_UFLOAT_BLOCK: case VK_FORMAT_BC6H_SFLOAT_BLOCK: case VK_FORMAT_BC7_UNORM_BLOCK:
    case VK_FORMAT_BC7_SRGB_BLOCK: *bw = 4; *bh = 4; *bytes = 16; return;
    default:
        NG_LOG("FATAL unsupported copy format %d", (int)f);
        abort();
    }
}
static void ng_cmd_bind_sets(CPU *c, NGCommand *cmd, uint32_t bp, uint64_t layout_handle, uint32_t firstSet, uint32_t setCount,
                             uint64_t setsPtr, uint32_t dynCount, uint64_t dynPtr) {
    (void)c;
    NSMutableArray *arr = (bp == VK_PIPELINE_BIND_POINT_GRAPHICS) ? cmd.gfxSets :
                          (bp == VK_PIPELINE_BIND_POINT_COMPUTE) ? cmd.compSets : cmd.rtSets;
    NGPipelineLayout *pl = NG_OBJ(NGPipelineLayout, layout_handle);
    const VkDescriptorSet *sets = PTR(setsPtr);
    const uint32_t *dyns = PTR(dynPtr);
    if (dynCount && !dyns) { NG_LOG("FATAL vkCmdBindDescriptorSets dynCount=%u with null pDynamicOffsets", dynCount); abort(); }
    uint32_t dynPos = 0;
    for (uint32_t i = 0; i < setCount; i++) {
        uint32_t setIdx = firstSet + i;
        if (setIdx >= 16) { NG_LOG("FATAL descriptor set index %u >= 16", setIdx); abort(); }
        NGDescriptorSet *set = sets ? NG_OBJ(NGDescriptorSet, (uint64_t)(uintptr_t)sets[i]) : nil;
        if (!set) { arr[setIdx] = NSNull.null; continue; }
        NGSetBinding *sb = [arr[setIdx] isKindOfClass:[NGSetBinding class]] ? (NGSetBinding *)arr[setIdx] : [NGSetBinding new];
        sb.set = set; sb->dynInfoCount = 0;
        arr[setIdx] = sb;
        NGDescriptorLayout *dl = (pl && setIdx < pl.sets.count) ? pl.sets[setIdx] : set.layout;
        if (dynCount) {
            uint32_t dynStart = dynPos;
            uint32_t total = 0;
            for (NSUInteger bi = 0; bi < dl.bindings.count; bi++) {
                VkDescriptorSetLayoutBinding b; [dl.bindings[bi] getValue:&b];
                if (b.descriptorType != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC && b.descriptorType != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) continue;
                if (sb->dynInfoCount < 8) { NGDynInfo *di = &sb->dynInfo[sb->dynInfoCount++]; di->binding = b.binding; di->start = total; di->count = b.descriptorCount; }
                if (dynPos + b.descriptorCount > dynCount) { NG_LOG("FATAL dynamic offsets exhausted set=%u binding=%u need=%u have=%u", setIdx, b.binding, b.descriptorCount, dynCount); abort(); }
                total += b.descriptorCount; dynPos += b.descriptorCount;
            }
            if (total) [sb setDynValues:&dyns[dynStart] count:total];
        }
        arr[setIdx] = sb;
    }
    if (dynCount && dynPos != dynCount) NG_LOG("WARN dynamic offsets consumed %u of %u", dynPos, dynCount);
}
static _Atomic uint64_t g_dbg_barriers;
static void ng_cmd_barrier_now(NGCommand *cmd) {
    if (cmd && cmd.pendingDC.count) ng_dc_flush(cmd);
    atomic_fetch_add(&g_dbg_barriers, 1);
    if (0 && ng_tr()) NG_TR("BARRIER cmd=%p enc=%s", cmd, cmd.computeEnc ? "compute" : (cmd.renderEnc ? "render" : "none"));
    MTLStages work = MTLStageDispatch | MTLStageBlit | MTLStageAccelerationStructure;
    if (cmd.computeEnc) [cmd.computeEnc barrierAfterEncoderStages:work beforeEncoderStages:work visibilityOptions:MTL4VisibilityOptionDevice];
    else if (cmd.renderEnc) [cmd.renderEnc barrierAfterEncoderStages:(MTLStageVertex | MTLStageFragment) beforeEncoderStages:(MTLStageVertex | MTLStageFragment) visibilityOptions:MTL4VisibilityOptionDevice];
}

// ---------------------------------------------------------------------------
// Native hardware ray tracing: acceleration structures, RT pipelines, trace
// ---------------------------------------------------------------------------
typedef struct {
    uint64_t missAddress, missStride, hitAddress, hitStride, hitSize;
    uint64_t callableAddress, callableStride, hitTableOffset, raygenAddress;
    uint64_t swizzleAddress, bufferSizeAddress, dynamicOffsetsAddress;
    uint64_t accelerationStructureAddressTableAddress, int64AtomicLockTableAddress;
    uint64_t pushConstantsAddress;
    uint64_t descriptorSet[8];
    uint32_t pipelineFlags;
} NGRTDispatch;

static uint32_t ng_rt_usage_from_vk(VkBuildAccelerationStructureFlagsKHR f) {
    static int mode = -1;
    if (mode < 0) { const char *v = getenv("MT8_RT_USAGE_MODE"); mode = (v && *v) ? atoi(v) : 0; }
    uint32_t u = 0;
    if (f & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR) u |= MT8_RT_ACCEL_USAGE_REFIT;
    if ((f & VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR) || mode == 2) u |= MT8_RT_ACCEL_USAGE_PREFER_FAST_BUILD;
    if ((f & VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR) && mode != 1 && mode != 2) u |= MT8_RT_ACCEL_USAGE_PREFER_FAST_INTERSECTION;
    if (f & VK_BUILD_ACCELERATION_STRUCTURE_LOW_MEMORY_BIT_KHR) u |= MT8_RT_ACCEL_USAGE_MINIMIZE_MEMORY;
    return u;
}

static BOOL ng_rt_fill_blas_desc(NGCommand *cmd, const VkAccelerationStructureBuildGeometryInfoKHR *bi,
                                 const VkAccelerationStructureBuildRangeInfoKHR *ranges,
                                 const uint32_t *maxCounts, MT8RTBLASDesc *out,
                                 void **outTris, void **outBoxes) {
    uint32_t gc = bi->geometryCount;
    if (!gc) return NO;
    uint32_t nt = 0, nb = 0;
    for (uint32_t i = 0; i < gc; i++) {
        const VkAccelerationStructureGeometryKHR *g = bi->pGeometries ? &bi->pGeometries[i]
                                                    : (bi->ppGeometries ? bi->ppGeometries[i] : NULL);
        if (!g) { NG_LOG("FATAL BLAS geometry[%u] null", i); abort(); }
        if (g->geometryType == VK_GEOMETRY_TYPE_TRIANGLES_KHR) nt++;
        else if (g->geometryType == VK_GEOMETRY_TYPE_AABBS_KHR) nb++;
        else { NG_LOG("FATAL BLAS geometry[%u] unsupported type %u", i, (unsigned)g->geometryType); abort(); }
    }
    if (nt && nb) { NG_LOG("FATAL mixed triangle/AABB BLAS unsupported by native Metal4 RT backend"); abort(); }
    MT8RTTriangleGeometryDesc *tris = nt ? calloc(gc, sizeof *tris) : NULL;
    MT8RTBoundingBoxGeometryDesc *boxes = nb ? calloc(gc, sizeof *boxes) : NULL;
    if ((nt && !tris) || (nb && !boxes)) { NG_LOG("FATAL BLAS desc alloc failed"); abort(); }
    for (uint32_t i = 0; i < gc; i++) {
        const VkAccelerationStructureGeometryKHR *g = bi->pGeometries ? &bi->pGeometries[i] : bi->ppGeometries[i];
        VkAccelerationStructureBuildRangeInfoKHR r;
        memset(&r, 0, sizeof r);
        if (ranges) r = ranges[i];
        uint32_t count = ranges ? r.primitiveCount : (maxCounts ? maxCounts[i] : 0);
        BOOL emptyGeom = (count == 0);
        if (emptyGeom) count = 1; // degenerate dummy primitive keeps geometry slots stable
        if (nt) {
            const VkAccelerationStructureGeometryTrianglesDataKHR *td = &g->geometry.triangles;
            uint32_t vf = 0, defStride = 12;
            switch (td->vertexFormat) {
            case VK_FORMAT_R32G32B32_SFLOAT: vf = MT8_RT_VERTEX_FLOAT3; defStride = 12; break;
            case VK_FORMAT_R32G32B32A32_SFLOAT: vf = MT8_RT_VERTEX_FLOAT4; defStride = 16; break;
            case VK_FORMAT_R16G16B16_SFLOAT: vf = MT8_RT_VERTEX_HALF3; defStride = 6; break;
            case VK_FORMAT_R16G16B16A16_SFLOAT: vf = MT8_RT_VERTEX_HALF4; defStride = 8; break;
            case VK_FORMAT_R32G32_SFLOAT: vf = MT8_RT_VERTEX_FLOAT2; defStride = 8; break;
            case VK_FORMAT_R16G16_SFLOAT: vf = MT8_RT_VERTEX_HALF2; defStride = 4; break;
            case VK_FORMAT_R16G16_UNORM: vf = MT8_RT_VERTEX_USHORT2_NORM; defStride = 4; break;
            case VK_FORMAT_R16G16B16A16_UNORM: vf = MT8_RT_VERTEX_USHORT4_NORM; defStride = 8; break;
            case VK_FORMAT_R16G16_SNORM: vf = MT8_RT_VERTEX_SHORT2_NORM; defStride = 4; break;
            case VK_FORMAT_R16G16B16A16_SNORM: vf = MT8_RT_VERTEX_SHORT4_NORM; defStride = 8; break;
            default: NG_LOG("FATAL unsupported RT vertex format %d", (int)td->vertexFormat); abort();
            }
            uint32_t stride = (uint32_t)(td->vertexStride ? td->vertexStride : defStride);
            ng_mark_addr_resident(cmd, td->vertexData.deviceAddress);
            ng_mark_addr_resident(cmd, td->indexData.deviceAddress);
            if (td->transformData.deviceAddress != ~0ull) ng_mark_addr_resident(cmd, td->transformData.deviceAddress);
            BOOL indexed = td->indexType != VK_INDEX_TYPE_NONE_KHR;
            uint32_t it = MT8_RT_INDEX_NONE;
            uint64_t idxAddr = 0;
            if (indexed) {
                if (td->indexType == VK_INDEX_TYPE_UINT16) it = MT8_RT_INDEX_UINT16;
                else if (td->indexType == VK_INDEX_TYPE_UINT32) it = MT8_RT_INDEX_UINT32;
                else { NG_LOG("FATAL unsupported RT index type %d", (int)td->indexType); abort(); }
                idxAddr = td->indexData.deviceAddress + (ranges ? r.primitiveOffset : 0);
            }
            uint64_t vAddr = td->vertexData.deviceAddress
                           + (ranges ? (uint64_t)r.firstVertex * stride : 0)
                           + (indexed ? 0 : (ranges ? r.primitiveOffset : 0));
            uint64_t xf = td->transformData.deviceAddress;
            if (xf == ~0ull) xf = 0;
            uint64_t tAddr = xf ? xf + (ranges ? r.transformOffset : 0) : 0;
            static _Atomic int zlog; if (!td->vertexData.deviceAddress && atomic_fetch_add(&zlog, 1) < 3) { const uint64_t *qw = (const uint64_t *)td; NG_LOG("BLAS zero-vaddr: fmt=%d stride=%u tris=%u indexed=%d idxType=%d maxVertex=%u q=[%llx,%llx,%llx,%llx,%llx,%llx,%llx,%llx]", (int)td->vertexFormat, stride, count, (int)indexed, (int)td->indexType, td->maxVertex, (unsigned long long)qw[0],(unsigned long long)qw[1],(unsigned long long)qw[2],(unsigned long long)qw[3],(unsigned long long)qw[4],(unsigned long long)qw[5],(unsigned long long)qw[6],(unsigned long long)qw[7]); }
            if (emptyGeom) { vf = MT8_RT_VERTEX_FLOAT3; stride = 12; indexed = NO; it = MT8_RT_INDEX_NONE; idxAddr = 0; vAddr = g_ng_dev.dummyMetaAddress; tAddr = 0; }
            if (!vAddr) vAddr = g_ng_dev.dummyMetaAddress;
            if (indexed && !idxAddr) idxAddr = g_ng_dev.dummyMetaAddress;
            // Metal validation requires vertex stride >= 8 and a multiple of the vertex format size.
            // Size-only queries often carry template geometries that violate this; sanitize the stride there.
            if (!ranges) {
                uint32_t fsz = 12;
                switch (vf) {
                case MT8_RT_VERTEX_FLOAT4: fsz = 16; break;
                case MT8_RT_VERTEX_HALF3: fsz = 6; break;
                case MT8_RT_VERTEX_HALF4: fsz = 8; break;
                case MT8_RT_VERTEX_FLOAT2: fsz = 8; break;
                case MT8_RT_VERTEX_HALF2: case MT8_RT_VERTEX_USHORT2_NORM: case MT8_RT_VERTEX_SHORT2_NORM: fsz = 4; break;
                case MT8_RT_VERTEX_USHORT4_NORM: case MT8_RT_VERTEX_SHORT4_NORM: fsz = 8; break;
                default: fsz = 12; break;
                }
                if (stride < 8) stride = 8;
                stride = ((stride + fsz - 1) / fsz) * fsz;
            }
            MT8RTTriangleGeometryDesc *tdsc = &tris[i];
            memset(tdsc, 0, sizeof *tdsc);
            tdsc->struct_size = sizeof *tdsc;
            if (g->flags & VK_GEOMETRY_OPAQUE_BIT_KHR) tdsc->flags |= MT8_RT_GEOM_FLAG_OPAQUE;
            if (g->flags & VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR) tdsc->flags |= MT8_RT_GEOM_FLAG_FORBID_DUPLICATE_INTERSECTION;
            if (tAddr) tdsc->flags |= MT8_RT_GEOM_FLAG_ROW_MAJOR_TRANSFORM;
            tdsc->vertex_format = vf; tdsc->vertex_stride = stride; tdsc->index_type = it;
            tdsc->triangle_count = count;
            tdsc->vertex_buffer_address = vAddr;
            tdsc->index_buffer_address = idxAddr;
            tdsc->transform_buffer_address = tAddr;
        } else {
            const VkAccelerationStructureGeometryAabbsDataKHR *ad = &g->geometry.aabbs;
            ng_mark_addr_resident(cmd, ad->data.deviceAddress);
            MT8RTBoundingBoxGeometryDesc *bdsc = &boxes[i];
            memset(bdsc, 0, sizeof *bdsc);
            bdsc->struct_size = sizeof *bdsc;
            if (g->flags & VK_GEOMETRY_OPAQUE_BIT_KHR) bdsc->flags |= MT8_RT_GEOM_FLAG_OPAQUE;
            if (g->flags & VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR) bdsc->flags |= MT8_RT_GEOM_FLAG_FORBID_DUPLICATE_INTERSECTION;
            bdsc->bounding_box_count = count;
            bdsc->bounding_box_stride = (uint32_t)(ad->stride < 24 ? 24 : ad->stride);
            bdsc->bounding_box_buffer_address = ad->data.deviceAddress ? ad->data.deviceAddress + (ranges ? r.primitiveOffset : 0) : g_ng_dev.dummyMetaAddress;
            if (emptyGeom) { bdsc->bounding_box_stride = 24; bdsc->bounding_box_buffer_address = g_ng_dev.dummyMetaAddress; }
        }
    }
    memset(out, 0, sizeof *out);
    out->struct_size = sizeof *out;
    out->flags = ng_rt_usage_from_vk(bi->flags);
    out->geometry_count = gc;
    out->triangles = tris; out->bounding_boxes = boxes;
    if (outTris) *outTris = tris;
    if (outBoxes) *outBoxes = boxes;
    return YES;
}

typedef struct { uint32_t count, stride, refCount, arrayOfPointers; } NGTlasConvParams;
typedef struct { uint64_t token, rid; } NGTlasRefPair;
static int ng_pair_cmp(const void *a, const void *b) {
    const NGTlasRefPair *pa = a, *pb = b;
    return pa->token < pb->token ? -1 : (pa->token > pb->token ? 1 : 0);
}
static const char *const ng_tlas_conv_msl_src =
"#include <metal_stdlib>\nusing namespace metal;\n"
"struct mt8_tlas_convert_params { uint count; uint stride; uint refCount; uint arrayOfPointers; };\n"
"struct mt8_tlas_metal_instance { float cols[12]; uint options; uint mask; uint iftOffset; uint userId; ulong accelID; };\n"
"kernel void mt8_convert_tlas_instances(device const uchar* src [[buffer(0)]],\n"
"                                       device mt8_tlas_metal_instance* dst [[buffer(1)]],\n"
"                                       device uint2* meta [[buffer(2)]],\n"
"                                       device const ulong* ridTable [[buffer(3)]],\n"
"                                       constant mt8_tlas_convert_params& p [[buffer(4)]],\n"
"                                       uint gid [[thread_position_in_grid]]) {\n"
"    if (gid >= p.count) return;\n"
"    device const uchar* rec;\n"
"    if (p.arrayOfPointers != 0) {\n"
"        ulong ptr = *reinterpret_cast<device const ulong*>(src + (ulong)gid * 8ul);\n"
"        rec = reinterpret_cast<device const uchar*>(ptr);\n"
"    } else rec = src + (ulong)gid * p.stride;\n"
"    const device float* m = reinterpret_cast<const device float*>(rec);\n"
"    uint d1 = *reinterpret_cast<const device uint*>(rec + 48);\n"
"    uint d2 = *reinterpret_cast<const device uint*>(rec + 52);\n"
"    ulong ref = *reinterpret_cast<const device ulong*>(rec + 56);\n"
"    uint custom = d1 & 0xffffffu; uint mask = d1 >> 24;\n"
"    uint sbt = d2 & 0xffffffu; uint flags = d2 >> 24;\n"
"    ulong rid = 0;\n"
"    if (ref >= 0x4d54384100010000ul && (ref & 0xfful) == 0) {\n"
"        ulong idx = (ref - 0x4d54384100010000ul) >> 8;\n"
"        if (idx < (ulong)p.refCount) rid = ridTable[idx];\n"
"    }\n"
"    if (rid == 0) mask = 0;\n"
"    device mt8_tlas_metal_instance& o = dst[gid];\n"
"    o.cols[0] = m[0]; o.cols[1] = m[4]; o.cols[2] = m[8];\n"
"    o.cols[3] = m[1]; o.cols[4] = m[5]; o.cols[5] = m[9];\n"
"    o.cols[6] = m[2]; o.cols[7] = m[6]; o.cols[8] = m[10];\n"
"    o.cols[9] = m[3]; o.cols[10] = m[7]; o.cols[11] = m[11];\n"
"    o.options = flags; o.mask = mask; o.iftOffset = sbt; o.userId = custom; o.accelID = rid;\n"
"    meta[gid] = uint2(custom, sbt);\n"
"}\n";
static void ng_rid_master_set(uint64_t token, uint64_t rid) {
    if (!token || token < NG_ACCEL_TOKEN_BASE) return;
    uint64_t rel = token - NG_ACCEL_TOKEN_BASE;
    if (rel & 0xffull) return;
    uint64_t idx = rel >> 8;
    if (idx >= (1ull << 22)) return;
    pthread_mutex_lock(&g_ridLock);
    if (idx >= g_ridCap) {
        uint32_t ncap = g_ridCap ? g_ridCap : 4096;
        while (ncap <= idx) ncap <<= 1;
        uint64_t *nm = (uint64_t *)realloc(g_ridMaster, (size_t)ncap * 8u);
        if (!nm) { pthread_mutex_unlock(&g_ridLock); return; }
        memset(nm + g_ridCap, 0, (size_t)(ncap - g_ridCap) * 8u);
        g_ridMaster = nm; g_ridCap = ncap;
    }
    g_ridMaster[idx] = rid;
    if (idx + 1 > g_ridCount) g_ridCount = (uint32_t)(idx + 1);
    pthread_mutex_unlock(&g_ridLock);
}
static uint64_t ng_rid_table_snapshot(NGCommand *cmd, uint32_t *outCount) {
    uint32_t slot = atomic_fetch_add_explicit(&g_ridSnapCursor, 1, memory_order_relaxed) % NG_RID_SNAP_SLOTS;
    pthread_mutex_lock(&g_ridLock);
    uint32_t cnt = g_ridCount;
    uint64_t *master = g_ridMaster;
    NSUInteger needEnt = MAX((NSUInteger)cnt, (NSUInteger)4096);
    id<MTLBuffer> buf = g_ridBufs[slot];
    if (!buf || g_ridBufCaps[slot] < needEnt) {
        if (!g_ridRetiredBufs) g_ridRetiredBufs = [NSMutableArray new];
        if (buf) [g_ridRetiredBufs addObject:buf];
        NSUInteger cap = 4096; while (cap < needEnt) cap <<= 1;
        buf = [g_ng_dev.dev newBufferWithLength:cap * 8u options:MTLResourceStorageModeShared | MTLResourceCPUCacheModeWriteCombined | MTLResourceHazardTrackingModeUntracked];
        if (!buf) { pthread_mutex_unlock(&g_ridLock); NG_LOG("FATAL rid table buffer alloc cap=%lu", (unsigned long)cap); abort(); }
        g_ridBufs[slot] = buf; g_ridGpuAddrs[slot] = buf.gpuAddress; g_ridBufCaps[slot] = cap;
        [g_ng_dev useResident:(id<MTLAllocation>)buf];
    }
    if (cnt && master) memcpy(buf.contents, master, (size_t)cnt * sizeof(uint64_t));
    uint64_t gpu = g_ridGpuAddrs[slot];
    pthread_mutex_unlock(&g_ridLock);
    if (cmd) [cmd useResident:(id<MTLAllocation>)buf];
    *outCount = cnt;
    return gpu;
}
static id<MTLComputePipelineState> ng_tlas_convert_state(NGDevice *dev) {
    if (dev.tlasConvertState) return dev.tlasConvertState;
    NSError *e = nil;
    MTLCompileOptions *co = [MTLCompileOptions new];
    id<MTLLibrary> lib = [dev.dev newLibraryWithSource:[NSString stringWithUTF8String:ng_tlas_conv_msl_src] options:co error:&e];
    id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"mt8_convert_tlas_instances"] : nil;
    if (!fn) { NG_LOG("FATAL TLAS convert runtime library compile failed: %s", e.localizedDescription.UTF8String ?: "error"); abort(); }
    id<MTLComputePipelineState> st = [dev.dev newComputePipelineStateWithFunction:fn error:&e];
    if (!st) { NG_LOG("FATAL TLAS convert pipeline state: %s", e.localizedDescription.UTF8String ?: "error"); abort(); }
    dev.tlasConvertState = st;
    [dev addResident:(id<MTLAllocation>)st];
    return st;
}
#define NG_TLAS_AUX_RING 8
static inline uint64_t ng_mtlbuf_bytes(id b) {
    if (!b) return 0;
    id<MTLBuffer> mb = (id<MTLBuffer>)b;
    return (uint64_t)mb.allocatedSize ? (uint64_t)mb.allocatedSize : (uint64_t)mb.length;
}
static void ng_tlas_aux_retire_pair(NSArray *pair) {
    if (!pair || pair.count < 2) return;
    id a = pair[0], b = pair[1];
    uint64_t bytes = ng_mtlbuf_bytes(a) + ng_mtlbuf_bytes(b);
    uint64_t cur = atomic_load(&g_dbg_live_tlas_aux_bytes);
    if (bytes <= cur) atomic_fetch_sub(&g_dbg_live_tlas_aux_bytes, bytes); else atomic_store(&g_dbg_live_tlas_aux_bytes, 0);
    if (!g_ngRtAuxRetire) g_ngRtAuxRetire = [NSMutableArray new];
    [g_ngResLock lock];
    if (a) [g_ngRtAuxRetire addObject:a];
    if (b) [g_ngRtAuxRetire addObject:b];
    [g_ngResLock unlock];
}
static void ng_rt_make_tlas_desc(NGCommand *cmd, NGAccel *dst, const VkAccelerationStructureBuildGeometryInfoKHR *bi,
                                 const VkAccelerationStructureBuildRangeInfoKHR *ranges,
                                 MT8RTLASDesc *out, NSMutableArray *aux, id<MTLBuffer> *outMeta,
                                 id<MTLBuffer> *outInst,
                                 NGTlasConvParams *cp, uint64_t *outSrc) {
    const VkAccelerationStructureGeometryKHR *g = bi->pGeometries ? &bi->pGeometries[0]
                                                : (bi->ppGeometries ? bi->ppGeometries[0] : NULL);
    if (!g || bi->geometryCount != 1 || g->geometryType != VK_GEOMETRY_TYPE_INSTANCES_KHR) {
        NG_LOG("FATAL TLAS build geometry invalid gc=%u", bi->geometryCount); abort();
    }
    const VkAccelerationStructureGeometryInstancesDataKHR *idat = &g->geometry.instances;
    uint32_t count = ranges ? ranges[0].primitiveCount : 0;
    uint32_t off = ranges ? ranges[0].primitiveOffset : 0;
    uint32_t n = MAX(count, 1u);
    if (!dst.tlasAuxSlots) dst.tlasAuxSlots = [NSMutableArray new];
    while (dst.tlasAuxSlots.count < NG_TLAS_AUX_RING) [dst.tlasAuxSlots addObject:NSNull.null];
    uint32_t slot = dst.tlasSlotNext % NG_TLAS_AUX_RING; dst.tlasSlotNext = (slot + 1u) % NG_TLAS_AUX_RING;
    id slotObj = dst.tlasAuxSlots[slot];
    NSArray *pair = [slotObj isKindOfClass:[NSArray class]] ? (NSArray *)slotObj : nil;
    id<MTLBuffer> ib = pair.count > 0 ? pair[0] : nil;
    id<MTLBuffer> mb = pair.count > 1 ? pair[1] : nil;
    if (!ib || ib.length < (NSUInteger)n * 72u || !mb || mb.length < (NSUInteger)n * 8u) {
        uint64_t oldCap = ib ? (uint64_t)ib.length / 72ull : 0;
        uint64_t newCap = MAX((uint64_t)n, oldCap ? oldCap * 2ull : 64ull);
        if (newCap > (1ull << 26)) newCap = (uint64_t)n; /* >67M instances: avoid unbounded growth */
        if (pair) ng_tlas_aux_retire_pair(pair);
        id<MTLBuffer> nib = [g_ng_dev.dev newBufferWithLength:(NSUInteger)(newCap * 72ull)
                                                      options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        id<MTLBuffer> nmb = [g_ng_dev.dev newBufferWithLength:(NSUInteger)MAX(newCap * 8ull, 8ull)
                                                      options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        if (!nib || !nmb) {
            if (newCap != n) {
                nib = [g_ng_dev.dev newBufferWithLength:(NSUInteger)n * 72u options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                nmb = [g_ng_dev.dev newBufferWithLength:(NSUInteger)n * 8u options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                newCap = n;
            }
            if (!nib || !nmb) { NG_LOG("FATAL TLAS auxiliary buffer allocation n=%u failed", n); abort(); }
        }
        ib = nib; mb = nmb;
        pair = [NSArray arrayWithObjects:ib, mb, nil];
        dst.tlasAuxSlots[slot] = pair;
        uint64_t bytes = ng_mtlbuf_bytes(ib) + ng_mtlbuf_bytes(mb);
        atomic_fetch_add(&g_dbg_tlas_aux_bytes, bytes);
        atomic_fetch_add(&g_dbg_live_tlas_aux_bytes, bytes);
        static _Atomic int growlog; if (atomic_fetch_add(&growlog, 1) < 12)
            NG_LOG("TLASAUX grow n=%u cap=%llu ib=%lu mb=%lu live_mb=%.1f", n, (unsigned long long)newCap, (unsigned long)ib.length, (unsigned long)mb.length, (double)atomic_load(&g_dbg_live_tlas_aux_bytes)/1e6);
    }
    if (count == 0) {
        memset(ib.contents, 0, 72);
        memset(mb.contents, 0, 8);
    }
    [cmd useResident:ib]; [cmd useResident:mb];
    if (outInst) *outInst = ib;
    BOOL ptrs = idat->arrayOfPointers != 0;
    uint64_t baseAddr = idat->data.deviceAddress + off;
    ng_mark_addr_resident(cmd, idat->data.deviceAddress);
    if (ptrs) {
        // Mark pointer-array target buffers resident when host-readable.
        const uint8_t *pp = ng_lookup_gpu_range(baseAddr, NULL);
        if (pp) for (uint32_t i = 0; i < count; i++) { uint64_t ia = 0; memcpy(&ia, pp + (size_t)i * 8u, 8); ng_mark_addr_resident(cmd, ia); }
    }
    memset(out, 0, sizeof *out);
    out->struct_size = sizeof *out;
    out->flags = ng_rt_usage_from_vk(bi->flags);
    out->instance_descriptor_type = MT8_RT_INSTANCE_INDIRECT;
    out->instance_count = n;
    out->instance_descriptor_address = ib.gpuAddress;
    out->instance_descriptor_length = (uint64_t)n * 72u;
    out->instance_descriptor_stride = 72;
    out->matrix_layout = MT8_RT_MATRIX_COLUMN_MAJOR;
    if (outMeta) *outMeta = mb;
    if (cp) { memset(cp, 0, sizeof *cp); cp->count = count; cp->stride = 64; cp->arrayOfPointers = ptrs ? 1u : 0u; }
    if (outSrc) *outSrc = baseAddr;
}

static uint64_t ng_bd_hash(const MT8RTBLASDesc *bd) {
    uint64_t h = 1469598103934665603ull;
#define NG_BH(v) do { uint64_t _v = (uint64_t)(v); for (int _i = 0; _i < 8; _i++) { h ^= (_v >> (_i * 8)) & 0xffu; h *= 1099511628211ull; } } while (0)
    NG_BH(bd->flags); NG_BH(bd->geometry_count);
    if (bd->triangles) {
        for (uint32_t i = 0; i < bd->geometry_count; i++) {
            const MT8RTTriangleGeometryDesc *g = &bd->triangles[i];
            NG_BH(g->flags); NG_BH(g->intersection_function_table_offset); NG_BH(g->vertex_format); NG_BH(g->vertex_stride);
            NG_BH(g->index_type); NG_BH(g->triangle_count); NG_BH(g->primitive_data_stride);
            NG_BH(g->vertex_buffer_address); NG_BH(g->vertex_buffer_length); NG_BH(g->index_buffer_address); NG_BH(g->index_buffer_length);
            NG_BH(g->transform_buffer_address); NG_BH(g->transform_buffer_length); NG_BH(g->primitive_data_address); NG_BH(g->primitive_data_length);
            NG_BH(g->primitive_data_element_size);
        }
    } else if (bd->bounding_boxes) {
        for (uint32_t i = 0; i < bd->geometry_count; i++) {
            const MT8RTBoundingBoxGeometryDesc *g = &bd->bounding_boxes[i];
            NG_BH(g->flags); NG_BH(g->intersection_function_table_offset); NG_BH(g->bounding_box_count); NG_BH(g->bounding_box_stride);
            NG_BH(g->primitive_data_stride); NG_BH(g->bounding_box_buffer_address); NG_BH(g->bounding_box_buffer_length);
            NG_BH(g->primitive_data_address); NG_BH(g->primitive_data_length); NG_BH(g->primitive_data_element_size);
        }
    }
#undef NG_BH
    return h ? h : 1;
}
static inline void ng_hash2_mix(uint64_t *h1, uint64_t *h2, uint64_t v) {
    uint64_t a = *h1, b = *h2;
    a ^= v; a *= 1099511628211ull;
    uint64_t w = v ^ 0x9e3779b97f4a7c15ull; w ^= w >> 30; w *= 0xbf58476d1ce4e5b9ull; w ^= w >> 27;
    b ^= w; b *= 0x94d049bb133111ebull;
    *h1 = a; *h2 = b;
}
static inline void ng_hash2_bytes(uint64_t *h1, uint64_t *h2, const uint8_t *p, uint64_t len) {
    uint64_t a = *h1, b = *h2;
    uint64_t i = 0;
    for (; i + 8 <= len; i += 8) {
        uint64_t w; memcpy(&w, p + i, 8);
        a ^= w; a *= 1099511628211ull;
        uint64_t x = w * 0x9e3779b97f4a7c15ull; x ^= x >> 29;
        b ^= x; b *= 0xbf58476d1ce4e5b9ull;
    }
    if (i < len) {
        uint64_t w = 0; memcpy(&w, p + i, (size_t)(len - i));
        a ^= w; a *= 1099511628211ull;
        b ^= (w ^ len) * 0x94d049bb133111ebull; b *= 0xc2b2ae3d27d4eb4full;
    }
    a ^= len; a *= 1099511628211ull;
    b ^= len; b *= 0x9e3779b97f4a7c15ull;
    *h1 = a; *h2 = b;
}
/* Returns a readable host pointer for a geometry range only when the full range is
 * inside one mapped buffer and no GPU-written range overlaps it. */
static const uint8_t *ng_blas_cache_span(uint64_t addr, uint64_t len, uint64_t *h1, uint64_t *h2) {
    if (!len) return NULL;
    if (addr < 0x10000ull) { atomic_fetch_add(&g_blas_hash_unreadable, 1); return NULL; }
    if (len > (64ull << 20)) { atomic_fetch_add(&g_blas_hash_toolarge, 1); return NULL; } /* too large to hash reliably: treat as dynamic */
    if (ng_range_gpu_written(addr, len)) {
        atomic_fetch_add(&g_blas_hash_written, 1);
        static _Atomic int wl; if (atomic_fetch_add(&wl, 1) < 12) {
            uint64_t rg = 0, rs = 0, ru = 0; ng_gpu_write_overlap_info(addr, len, &rg, &rs, &ru);
            NG_LOG("BLASHASH written addr=0x%llx len=%llu hit_gpu=0x%llx hit_size=%llu until=%llu", (unsigned long long)addr, (unsigned long long)len, (unsigned long long)rg, (unsigned long long)rs, (unsigned long long)ru);
        }
        return NULL;
    }
    uint64_t avail = 0;
    const uint8_t *p = (const uint8_t *)ng_lookup_gpu_range(addr, &avail);
    if (!p || avail < len) { atomic_fetch_add(&g_blas_hash_unreadable, 1); return NULL; }
    ng_hash2_mix(h1, h2, addr);
    ng_hash2_mix(h1, h2, len);
    ng_hash2_bytes(h1, h2, p, len);
    return p;
}
/* Full-content geometry hash (no sampling). Cacheable only when every referenced
 * byte range is host-visible and never GPU-written (conservative SSBO-write map). */
static BOOL ng_blas_content_hash(const MT8RTBLASDesc *bd, uint64_t *outH1, uint64_t *outH2) {
    uint64_t h1 = 1469598103934665603ull ^ 0x5342414c53435348ull;
    uint64_t h2 = 0x9e3779b97f4a7c15ull ^ (uint64_t)bd->flags;
    ng_hash2_mix(&h1, &h2, bd->flags);
    ng_hash2_mix(&h1, &h2, bd->geometry_count);
    uint64_t total = 0;
    const uint64_t maxTotal = 64ull << 20;
    if (bd->triangles) {
        for (uint32_t i = 0; i < bd->geometry_count; i++) {
            const MT8RTTriangleGeometryDesc *g = &bd->triangles[i];
            ng_hash2_mix(&h1, &h2, 0x545249ull);
            ng_hash2_mix(&h1, &h2, ((uint64_t)i << 32) | g->triangle_count);
            ng_hash2_mix(&h1, &h2, ((uint64_t)g->vertex_format << 32) | g->vertex_stride);
            ng_hash2_mix(&h1, &h2, ((uint64_t)g->index_type << 32) | g->flags);
            uint32_t stride = g->vertex_stride;
            if (!stride) return NO;
            uint64_t tri = g->triangle_count;
            if (!tri) return NO;
            uint64_t idxLen = 0, maxIdx = 0;
            BOOL indexed = g->index_type != MT8_RT_INDEX_NONE;
            if (indexed) {
                if (g->index_type == MT8_RT_INDEX_UINT16) idxLen = tri * 6ull;
                else if (g->index_type == MT8_RT_INDEX_UINT32) idxLen = tri * 12ull;
                else return NO;
                if (idxLen > maxTotal || total + idxLen > maxTotal) return NO;
                if (g->index_buffer_address == g_ng_dev.dummyMetaAddress) { /* degenerate empty geometry */ }
                else {
                    if (!g->index_buffer_address) return NO;
                    uint64_t avail = 0;
                    if (ng_range_gpu_written(g->index_buffer_address, idxLen)) { atomic_fetch_add(&g_blas_hash_written, 1); static _Atomic int iw; if (atomic_fetch_add(&iw, 1) < 6) { uint64_t rg=0,rs=0,ru=0; ng_gpu_write_overlap_info(g->index_buffer_address, idxLen, &rg,&rs,&ru); NG_LOG("BLASHASH idx-written addr=0x%llx len=%llu hit_gpu=0x%llx hit_size=%llu until=%llu", (unsigned long long)g->index_buffer_address, (unsigned long long)idxLen, (unsigned long long)rg, (unsigned long long)rs, (unsigned long long)ru); } return NO; }
                    const uint8_t *ip = (const uint8_t *)ng_lookup_gpu_range(g->index_buffer_address, &avail);
                    if (!ip || avail < idxLen) { atomic_fetch_add(&g_blas_hash_unreadable, 1); return NO; }
                    if (g->index_type == MT8_RT_INDEX_UINT16) {
                        for (uint64_t k = 0; k < tri * 3ull; k += 3) {
                            uint16_t a, b, c; memcpy(&a, ip + k * 2, 2); memcpy(&b, ip + k * 2 + 2, 2); memcpy(&c, ip + k * 2 + 4, 2);
                            uint16_t m = a; if (b > m) m = b; if (c > m) m = c; if (m > maxIdx) maxIdx = m;
                        }
                    } else {
                        for (uint64_t k = 0; k < tri * 3ull; k += 3) {
                            uint32_t a, b, c; memcpy(&a, ip + k * 4, 4); memcpy(&b, ip + k * 4 + 4, 4); memcpy(&c, ip + k * 4 + 8, 4);
                            uint32_t m = a; if (b > m) m = b; if (c > m) m = c; if (m > maxIdx) maxIdx = m;
                        }
                    }
                    ng_hash2_mix(&h1, &h2, g->index_buffer_address);
                    ng_hash2_mix(&h1, &h2, idxLen);
                    ng_hash2_bytes(&h1, &h2, ip, idxLen);
                    total += idxLen;
                }
            } else {
                maxIdx = tri * 3ull - 1ull;
            }
            uint64_t vCount = maxIdx + 1ull;
            if (vCount == 0 || vCount > (1ull << 31)) return NO;
            uint64_t vLen = vCount * (uint64_t)stride;
            if (vLen > maxTotal || total + vLen > maxTotal) return NO;
            if (g->vertex_buffer_address != g_ng_dev.dummyMetaAddress) {
                if (ng_blas_cache_span(g->vertex_buffer_address, vLen, &h1, &h2) == NULL) return NO;
                total += vLen;
            } else {
                ng_hash2_mix(&h1, &h2, 0xdeadbeefull);
            }
            if (g->transform_buffer_address) {
                if (total + 48ull > maxTotal) return NO;
                if (ng_blas_cache_span(g->transform_buffer_address, 48, &h1, &h2) == NULL) return NO;
                total += 48ull;
            }
        }
    } else if (bd->bounding_boxes) {
        for (uint32_t i = 0; i < bd->geometry_count; i++) {
            const MT8RTBoundingBoxGeometryDesc *g = &bd->bounding_boxes[i];
            uint64_t stride = g->bounding_box_stride ? g->bounding_box_stride : 24u;
            uint64_t len = (uint64_t)g->bounding_box_count * stride;
            if (!len || len > maxTotal || total + len > maxTotal) return NO;
            if (g->bounding_box_buffer_address == g_ng_dev.dummyMetaAddress) { ng_hash2_mix(&h1, &h2, 0xdeadbeefull); continue; }
            if (ng_blas_cache_span(g->bounding_box_buffer_address, len, &h1, &h2) == NULL) return NO;
            total += len;
        }
    } else return NO;
    if (total > 64ull << 20) return NO;
    *outH1 = h1 ? h1 : 1; *outH2 = h2 ? h2 : 1;
    return YES;
}
static uint64_t ng_bd_sample_range(uint64_t addr, uint64_t len, uint32_t chunk) {
    if (!addr) return 0;
    uint64_t avail = 0;
    const uint8_t *p = (const uint8_t *)ng_lookup_gpu_range(addr, &avail);
    if (!p || !avail) return 0;
    if (len == 0 || len > avail) len = avail;
    if (len > (8ull << 20)) len = 8ull << 20;
    uint64_t h = 1469598103934665603ull;
    if (len <= chunk) {
        for (uint64_t i = 0; i + 8 <= len; i += 8) { uint64_t w; memcpy(&w, p + i, 8); h ^= w; h *= 1099511628211ull; }
    } else {
        uint64_t chunks = 12;
        for (uint64_t c = 0; c < chunks; c++) {
            uint64_t off = (len - chunk) * c / (chunks - 1);
            for (uint64_t i = 0; i + 8 <= chunk; i += 8) { uint64_t w; memcpy(&w, p + off + i, 8); h ^= w; h *= 1099511628211ull; }
        }
    }
    return h ? h : 1;
}
static void ng_bd_note(NGAccel *dst, const MT8RTBLASDesc *bd, uint32_t extraGeomCount) {
    static int diag = -1; if (diag < 0) { const char *v = getenv("MT8_BLAS_DIAG"); diag = (v && *v) ? 1 : 0; }
    if (!diag) return;
    uint64_t key = ng_bd_hash(bd);
    uint64_t content = 0;
    if (bd->triangles) {
        for (uint32_t i = 0; i < bd->geometry_count; i++) {
            const MT8RTTriangleGeometryDesc *g = &bd->triangles[i];
            uint64_t maxidx = (uint64_t)g->triangle_count * 3ull - 1ull;
            uint64_t il = g->index_type == MT8_RT_INDEX_UINT16 ? (uint64_t)g->triangle_count * 6ull : (g->index_type == MT8_RT_INDEX_UINT32 ? (uint64_t)g->triangle_count * 12ull : 0ull);
            uint64_t ch = 0;
            if (g->index_type != MT8_RT_INDEX_NONE && g->index_buffer_address) {
                uint64_t avail = 0;
                const uint8_t *ip = (const uint8_t *)ng_lookup_gpu_range(g->index_buffer_address, &avail);
                if (ip && avail >= 2) {
                    uint64_t cnt = (uint64_t)g->triangle_count * 3ull;
                    uint64_t mx = 0;
                    if (g->index_type == MT8_RT_INDEX_UINT16) { if (cnt * 2 > avail) cnt = avail / 2; for (uint64_t k = 0; k < cnt; k += 3) { uint16_t a, b, c; memcpy(&a, ip + k * 2, 2); memcpy(&b, ip + k * 2 + 2, 2); memcpy(&c, ip + k * 2 + 4, 2); if (a > mx) mx = a; if (b > mx) mx = b; if (c > mx) mx = c; } }
                    else { if (cnt * 4 > avail) cnt = avail / 4; for (uint64_t k = 0; k < cnt; k += 3) { uint32_t a, b, c; memcpy(&a, ip + k * 4, 4); memcpy(&b, ip + k * 4 + 4, 4); memcpy(&c, ip + k * 4 + 8, 4); if (a > mx) mx = a; if (b > mx) mx = b; if (c > mx) mx = c; } }
                    maxidx = mx;
                }
                ch ^= ng_bd_sample_range(g->index_buffer_address, il, 128) * 1099511628211ull;
            }
            uint64_t vl = (maxidx + 1ull) * (uint64_t)g->vertex_stride;
            ch ^= ng_bd_sample_range(g->vertex_buffer_address, vl, 256) * 0x9e3779b97f4a7c15ull;
            content ^= ch; content *= 1099511628211ull;
        }
    } else if (bd->bounding_boxes) {
        for (uint32_t i = 0; i < bd->geometry_count; i++) {
            const MT8RTBoundingBoxGeometryDesc *g = &bd->bounding_boxes[i];
            uint64_t bl = (uint64_t)g->bounding_box_count * (g->bounding_box_stride ? g->bounding_box_stride : 24u);
            content ^= ng_bd_sample_range(g->bounding_box_buffer_address, bl, 256); content *= 1099511628211ull;
        }
    }
    atomic_fetch_add(&g_bd_builds, 1);
    uint64_t frame = 1;
    { uint64_t ss = 0; (void)ss; }
    pthread_mutex_lock(&g_bd_lock);
    BOOL sameAccelSameKey = (dst.blasDiagValid && dst.blasDiagKey == key);
    if (sameAccelSameKey) atomic_fetch_add(&g_bd_sameaccel_samekey, 1);
    BOOL beforeValid = dst.blasDiagValid;
    uint64_t prevContent = dst.blasDiagContent;
    uint64_t p = (uintptr_t)(__bridge void *)dst;
    int slot = (int)(key & 4095u);
    int found = 0;
    for (int probe = 0; probe < 64; probe++) {
        int idx = (slot + probe) & 4095;
        if (!g_bd_tab[idx].valid) { g_bd_tab[idx].valid = 1; g_bd_tab[idx].key = key; g_bd_tab[idx].lastP = p; atomic_fetch_add(&g_bd_newkey, 1); break; }
        if (g_bd_tab[idx].key == key) {
            g_bd_tab[idx].lastP = p;
            atomic_fetch_add(&g_bd_samekey_seen, 1);
            found = 1; break;
        }
    }
    (void)found;
    uint64_t primsum = (bd->triangles && bd->geometry_count) ? (uint64_t)bd->triangles[0].triangle_count : 0;
    if (beforeValid && sameAccelSameKey && prevContent == content) { atomic_fetch_add(&g_bd_content_same, 1); atomic_fetch_add(&g_bd_same_prims, primsum); }
    else if (beforeValid && sameAccelSameKey && prevContent != content) { atomic_fetch_add(&g_bd_content_changed, 1); atomic_fetch_add(&g_bd_changed_prims, primsum); }
    pthread_mutex_unlock(&g_bd_lock);
    dst.blasDiagKey = key; dst.blasDiagContent = content; dst.blasDiagValid = YES;
    (void)extraGeomCount;
}
static void ng_rt_record_build(NGCommand *cmd, const VkAccelerationStructureBuildGeometryInfoKHR *bi,
                               const VkAccelerationStructureBuildRangeInfoKHR *ranges) {
    NGAccel *dst = NG_OBJ(NGAccel, (uint64_t)(uintptr_t)bi->dstAccelerationStructure);
    if (!dst) { NG_LOG("FATAL vkCmdBuildAccelerationStructuresKHR missing destination"); abort(); }
    VkAccelerationStructureTypeKHR type = bi->type == VK_ACCELERATION_STRUCTURE_TYPE_GENERIC_KHR ? dst.type : bi->type;
    dst.type = type;
    { static _Atomic int rblog; if (atomic_fetch_add(&rblog, 1) < 12) NG_LOG("RTBUILD type=%d mode=%d flags=0x%x existed=%d geom=%u prims=%u dstSize=%llu src=%d", (int)type, (int)bi->mode, bi->flags, dst.native != NULL, bi->geometryCount, (ranges && bi->geometryCount) ? ranges[0].primitiveCount : 0u, (unsigned long long)dst.size, bi->srcAccelerationStructure != 0); }
    if (type == VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR) atomic_fetch_add(&g_rt_b_blas, 1); else if (type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR) atomic_fetch_add(&g_rt_b_tlas, 1);
    if (dst.native) atomic_fetch_add(&g_rt_b_existed, 1);
    atomic_fetch_add(&g_rt_b_geoms, bi->geometryCount);
    { uint64_t pr = 0; for (uint32_t gi = 0; ranges && gi < bi->geometryCount; gi++) pr += ranges[gi].primitiveCount; atomic_fetch_add(&g_rt_b_prims, pr); if (type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR) atomic_fetch_add(&g_rt_b_inst, pr); }
    if (ng_present_count() > 3300) { static _Atomic int rblog2; if (atomic_fetch_add(&rblog2, 1) < 16) NG_LOG("RTBUILD-LIVE type=%d mode=%d flags=0x%x existed=%d geom=%u prims=%llu dstSize=%llu", (int)type, (int)bi->mode, bi->flags, dst.native != NULL, bi->geometryCount, (unsigned long long)((ranges && bi->geometryCount) ? ranges[0].primitiveCount : 0u), (unsigned long long)dst.size); }
    NSMutableArray *aux = [NSMutableArray new];
    id<MTLBuffer> meta = nil;
    id<MTLBuffer> tlasInstBuf = nil;
    NGTlasConvParams tcp; memset(&tcp, 0, sizeof tcp);
    uint64_t tlasSrcAddr = 0;
    char err[512] = {0};
    int rc = MT8_RT_OK;
    MT8RTAccel na = NULL;
    BOOL isBlas = (type == VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR);
    BOOL blasCacheSkip = NO, blasCacheable = NO;
    uint64_t blasCacheKey = 0, blasCacheH1 = 0, blasCacheH2 = 0;
    uint64_t _rtA = ng_now_ns();
    if (type == VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR) {
        MT8RTBLASDesc bd; void *tris = NULL, *boxes = NULL;
        if (!ng_rt_fill_blas_desc(cmd, bi, ranges, NULL, &bd, &tris, &boxes)) { NG_LOG("FATAL BLAS build with zero geometry"); abort(); }
        uint64_t _rtB = ng_now_ns(); atomic_fetch_add(&g_rtp_ns[0], _rtB - _rtA);
        uint64_t bkey = ng_bd_hash(&bd);
        uint64_t ch1 = 0, ch2 = 0;
        blasCacheable = ng_blas_content_hash(&bd, &ch1, &ch2);
        blasCacheKey = bkey; blasCacheH1 = ch1; blasCacheH2 = ch2;
        uint64_t _rtC = ng_now_ns(); atomic_fetch_add(&g_rtp_ns[1], _rtC - _rtB);
        if (blasCacheable && dst.native && dst.rawNative && dst.blasCacheValid &&
            dst.blasCacheKey == bkey && dst.blasCacheH1 == ch1 && dst.blasCacheH2 == ch2) {
            atomic_fetch_add(&g_blas_cache_hits, 1);
            free(tris); free(boxes);
            cmd->asBlasDirty = YES;
            return;
        }
        if (blasCacheable) atomic_fetch_add(&g_blas_cache_misses, 1);
        else atomic_fetch_add(&g_blas_cache_dynamic, 1);
        { static _Atomic int cacheLog; if (atomic_fetch_add(&cacheLog, 1) < 10) NG_LOG("BLASBUILD dst=%p cacheable=%d key=%llx h=(%llx,%llx) prevValid=%d prevKey=%llx", dst, (int)blasCacheable, (unsigned long long)bkey, (unsigned long long)ch1, (unsigned long long)ch2, (int)dst.blasCacheValid, (unsigned long long)dst.blasCacheKey); }
        [g_ngResLock lock];
        rc = mt8_rt_blas_create_raw(g_ng_dev.rtCtxRaw, &bd, bkey, &na, err, sizeof err);
        if (rc == MT8_RT_OK) atomic_fetch_add(&g_st_blas, 1);
        [g_ngResLock unlock];
        free(tris); free(boxes);
        atomic_fetch_add(&g_rtp_ns[2], ng_now_ns() - _rtC);
        if (rc != MT8_RT_OK) { NG_LOG("FATAL mt8_rt_blas_create_raw rc=%d: %s", rc, err); abort(); }
    } else if (type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR) {
        MT8RTLASDesc ld;
        ng_rt_make_tlas_desc(cmd, dst, bi, ranges, &ld, aux, &meta, &tlasInstBuf, &tcp, &tlasSrcAddr);
        uint64_t _rtT0 = ng_now_ns();
        [g_ngResLock lock];
        rc = mt8_rt_tlas_create(g_ng_dev.rtCtx, &ld, 0, &na, err, sizeof err);
        if (rc == MT8_RT_OK) atomic_fetch_add(&g_st_tlas, 1);
        [g_ngResLock unlock];
        atomic_fetch_add(&g_rtp_ns[5], ng_now_ns() - _rtT0);
        if (rc != MT8_RT_OK) { NG_LOG("FATAL mt8_rt_tlas_create rc=%d: %s", rc, err); abort(); }
    } else {
        NG_LOG("FATAL unsupported acceleration structure build type %d", (int)type); abort();
    }
    uint64_t _rtD = ng_now_ns();
    [g_ngResLock lock];
    if (dst.native) {
        if (dst.rawNative) mt8_rt_accel_retire_raw(dst.native);
        else mt8_rt_accel_retire(dst.native, NULL);
        dst.native = NULL;
    }
    if (dst.aux.count) {
        [g_ngResLock lock];
        for (id b2 in dst.aux) [g_ngRtAuxRetire addObject:b2];
        [g_ngResLock unlock];
        [dst.aux removeAllObjects];
    }
    dst.native = na;
    dst.nativeSize = mt8_rt_accel_size_raw(na);
    dst.rid = mt8_rt_accel_gpu_resource_id_raw(na);
    dst.built = YES; dst.meta = meta;
    dst.rawNative = (type == VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR);
    dst.buildOrigin = 1; /* build */
    dst.contentEpoch = atomic_fetch_add(&g_accelContentEpoch, 1) + 1;
    dst.compactSwapCount = 0;
    dst.lastBuildFrame = atomic_load_explicit(&g_compactFrame, memory_order_relaxed);
    ng_rid_master_set(dst.token, dst.rid);
    atomic_fetch_add(&g_ngAccelEpoch, 1);
    [g_ngResLock unlock];
    atomic_fetch_add(&g_rtp_ns[3], ng_now_ns() - _rtD);
    BOOL needTlasConvert = (type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR && tcp.count > 0 && tlasInstBuf);
    uint64_t ridTableGpu = 0;
    if (needTlasConvert) {
        uint32_t rcount = 0;
        ridTableGpu = ng_rid_table_snapshot(cmd, &rcount);
        tcp.refCount = rcount;
    }
    id<MTL4ComputeCommandEncoder> enc = ng_ensure_compute_tag(cmd, 0x21);
    BOOL asNeedsBarrier = NO;
    if (needTlasConvert) {
        if (cmd->encWritesDirty) {
            [enc barrierAfterEncoderStages:(MTLStageDispatch | MTLStageBlit)
                        beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
            cmd->encWritesDirty = NO;
        }
        if (g_gpu_inenc) ng_prof_stamp_enc(cmd, 0x22);
        id<MTLComputePipelineState> tstate = ng_tlas_convert_state(cmd.device);
        [enc setComputePipelineState:tstate];
        [cmd useResident:(id<MTLAllocation>)tstate];
        uint8_t *pp = NULL;
        uint64_t pa = [cmd arenaAlloc:sizeof(NGTlasConvParams) cpu:&pp];
        memcpy(pp, &tcp, sizeof tcp);
        [cmd.ctable setAddress:tlasSrcAddr atIndex:0];
        [cmd.ctable setAddress:tlasInstBuf.gpuAddress atIndex:1];
        [cmd.ctable setAddress:meta.gpuAddress atIndex:2];
        [cmd.ctable setAddress:ridTableGpu atIndex:3];
        [cmd.ctable setAddress:pa atIndex:4];
        [enc dispatchThreads:MTLSizeMake(tcp.count, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        cmd->encWritesDirty = YES;
        asNeedsBarrier = YES;
        if (g_gpu_inenc) ng_prof_stamp_enc(cmd, 0x21);
        static _Atomic int tclog;
        if (atomic_fetch_add(&tclog, 1) < 4) NG_LOG("TLAS GPU convert count=%u stride=%u ptrs=%u refs=%u", tcp.count, tcp.stride, tcp.arrayOfPointers, tcp.refCount);
    }
    if (asNeedsBarrier || cmd->encWritesDirty || (type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR && cmd->asBlasDirty)) {
        MTLStages after = 0;
        if (cmd->encWritesDirty) after |= (MTLStageDispatch | MTLStageBlit);
        if (type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR && cmd->asBlasDirty) after |= MTLStageAccelerationStructure;
        if (after) {
            [enc barrierAfterEncoderStages:after
                        beforeEncoderStages:MTLStageAccelerationStructure visibilityOptions:MTL4VisibilityOptionDevice];
        }
        cmd->encWritesDirty = NO;
        if (type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR) cmd->asBlasDirty = NO;
    }
    uint64_t scratch = bi->scratchData.deviceAddress;
    if (!scratch) { NG_LOG("FATAL acceleration structure build scratch address is zero"); abort(); }
    ng_mark_addr_resident(cmd, scratch);
    MT8RTBuildSizes used; memset(&used, 0, sizeof used);
    mt8_rt_accel_sizes_used_raw(na, &used);
    uint64_t slen = used.build_scratch_size ? used.build_scratch_size : 256ull;
    { static _Atomic int sl; int sli = atomic_fetch_add(&sl, 1); if (sli < 24) NG_LOG("RTSCRATCH type=%d scratch=0x%llx slen=%llu dst=%p existed=%d prim0=%u flags=0x%x", (int)type, (unsigned long long)scratch, (unsigned long long)slen, dst, dst.native != nil, (ranges && bi->geometryCount) ? ranges[0].primitiveCount : 0u, bi->flags); }
    uint64_t _rtE = ng_now_ns();
    rc = mt8_rt_build_raw((__bridge void *)enc, na, scratch, slen, err, sizeof err);
    atomic_fetch_add(&g_rtp_ns[4], ng_now_ns() - _rtE);
    if (rc != MT8_RT_OK) { NG_LOG("FATAL mt8_rt_build_raw rc=%d: %s", rc, err); abort(); }
    cmd->asDirty = YES;
    if (isBlas) {
        dst.blasCacheKey = blasCacheKey; dst.blasCacheH1 = blasCacheH1; dst.blasCacheH2 = blasCacheH2;
        dst.blasCacheValid = blasCacheable;
        g_blas_builds_fresh++;
        cmd->asBlasDirty = YES;
        ng_compact_on_blas_built(cmd, dst, na, enc);
    }
    [cmd invalidateComputeTableCaches];
}

static void ng_rt_ensure_dst_native(NGAccel *dst, uint64_t minSize) {
    uint64_t sz = MAX(dst.size, minSize);
    if (sz == 0) {
        NG_LOG("FATAL AS copy destination token=0x%llx type=%d has declared_size=0 and minSize=0; refusing to guess a destination size",
               (unsigned long long)dst.token, (int)dst.type);
        abort();
    }
    if (dst.native) {
        uint64_t cur = mt8_rt_accel_size_raw(dst.native);
        if (cur >= sz) return;
        /* P1a: an existing registered destination that needs more capacity gets a new
         * independent native allocation; the old one stays alive until its last GPU user
         * completes through the normal retirement path. */
    }
    uint32_t kind = dst.type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR ? MT8_RT_ACCEL_KIND_TLAS
                  : (dst.type == VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR ? MT8_RT_ACCEL_KIND_BLAS : 0);
    char err[512] = {0};
    MT8RTAccel na = NULL;
    [g_ngResLock lock];
    int rc = mt8_rt_accel_create_empty(g_ng_dev.rtCtx, sz, kind, "ng-copy-dst", &na, err, sizeof err);
    [g_ngResLock unlock];
    if (rc != MT8_RT_OK) { NG_LOG("FATAL mt8_rt_accel_create_empty rc=%d: %s (size=%llu)", rc, err, (unsigned long long)sz); abort(); }
    [g_ngResLock lock];
    void *old = dst.native;
    BOOL oldRaw = dst.rawNative;
    dst.native = na; dst.nativeSize = mt8_rt_accel_size_raw(na);
    dst.rid = mt8_rt_accel_gpu_resource_id_raw(na); dst.built = YES; dst.rawNative = NO;
    dst.buildOrigin = 0; dst.contentEpoch = 0; dst.compactSwapCount = 0;
    if (dst.token) ng_rid_master_set(dst.token, dst.rid);
    if (old) { if (oldRaw) mt8_rt_accel_retire_raw(old); else mt8_rt_accel_retire(old, NULL); }
    atomic_fetch_add(&g_ngAccelEpoch, 1);
    [g_ngResLock unlock];
}

static void ng_rt_record_copy(NGCommand *cmd, const VkCopyAccelerationStructureInfoKHR *ci) {
    NGAccel *src = NG_OBJ(NGAccel, (uint64_t)(uintptr_t)ci->src);
    NGAccel *dst = NG_OBJ(NGAccel, (uint64_t)(uintptr_t)ci->dst);
    if (!src || !src.native || !dst) { NG_LOG("FATAL vkCmdCopyAccelerationStructureKHR invalid src/dst"); abort(); }
    if (ci->mode == VK_COPY_ACCELERATION_STRUCTURE_MODE_SERIALIZE_KHR || ci->mode == VK_COPY_ACCELERATION_STRUCTURE_MODE_DESERIALIZE_KHR) {
        NG_LOG("FATAL AS serialize/deserialize unsupported natively (mode=%d)", (int)ci->mode); abort();
    }
    BOOL isCompact = (ci->mode == VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR);
    int mode = (int)ci->mode;
    if (mode < 0 || mode > 7) mode = 7;
    uint64_t srcSize0 = mt8_rt_accel_size_raw(src.native);
    uint64_t srcEpoch = src.contentEpoch;
    BOOL dstExisted = (dst.native != NULL);
    uint64_t dstDeclared = dst.size;
    uint64_t dstNativeBefore = dstExisted ? mt8_rt_accel_size_raw(dst.native) : 0;
    int dstOriginBefore = dst.buildOrigin;
    atomic_fetch_add(&g_ascopy_calls, 1); atomic_fetch_add(&g_ascopy_bytes, srcSize0);
    if (isCompact) atomic_fetch_add(&g_ascopy_compact, 1);
    /* Correct copy semantics: COPY deep-copies into a destination allocation,
     * COMPACT performs a real GPU copyAndCompact into the destination (sized from
     * the compacted-size query). No aliasing shortcut: compaction must actually
     * shrink memory, and every destination gets its own resource ID. */
    uint64_t minSize = isCompact ? 0 : srcSize0;
    if (!dst.native) ng_rt_ensure_dst_native(dst, minSize);
    [g_ngResLock lock];
    dst.buildOrigin = isCompact ? 3 : 2;
    dst.contentEpoch = atomic_fetch_add(&g_accelContentEpoch, 1) + 1;
    dst.compactSwapCount = 0;
    dst.lastBuildFrame = atomic_load_explicit(&g_compactFrame, memory_order_relaxed);
    dst.built = YES;
    dst.copyCount++;
    uint64_t dstCopyCountAfter = dst.copyCount;
    uint64_t dstEpoch = dst.contentEpoch;
    [g_ngResLock unlock];
    uint64_t dstNativeAfter = mt8_rt_accel_size_raw(dst.native);
    uint64_t mcnt = atomic_fetch_add(&g_copyModeCalls[mode], 1) + 1;
    if (!dstExisted) {
        atomic_fetch_add(&g_copyModeNewCount[mode], 1);
        atomic_fetch_add(&g_copyModeNewBytes[mode], dstNativeAfter);
    }
    atomic_fetch_add(&g_copyModeDeclaredBytes[mode], dstDeclared);
    atomic_fetch_add(&g_copyModeNativeAfterBytes[mode], dstNativeAfter);
    atomic_fetch_add(&g_copyAuditCalls, 1);
    BOOL cloneUndersized = (!isCompact && dstDeclared < srcSize0);
    BOOL compactZero = (isCompact && dstDeclared == 0);
    if (cloneUndersized) atomic_fetch_add(&g_copyCloneUndersized, 1);
    if (compactZero) atomic_fetch_add(&g_copyCompactZero, 1);
    if (mcnt <= 12 || (mcnt % 4096) == 0)
        NG_LOG("ASCOPYSAMPLE mode=%d modeCnt=%llu srcTok=0x%llx dstTok=0x%llx srcType=%d dstType=%d srcEpoch=%llu srcSize=%llu dstDeclared=%llu dstNativeBefore=%llu minSize=%llu dstNativeAfter=%llu dstExists=%d repeated=%llu dstOriginBefore=%d dstOriginAfter=%d dstEpoch=%llu cloneUndersized=%d compactZero=%d",
               mode, (unsigned long long)mcnt, (unsigned long long)src.token, (unsigned long long)dst.token,
               (int)src.type, (int)dst.type, (unsigned long long)srcEpoch, (unsigned long long)srcSize0,
               (unsigned long long)dstDeclared, (unsigned long long)dstNativeBefore, (unsigned long long)minSize,
               (unsigned long long)dstNativeAfter, dstExisted ? 1 : 0, (unsigned long long)dstCopyCountAfter,
               dstOriginBefore, (int)dst.buildOrigin, (unsigned long long)dstEpoch, cloneUndersized ? 1 : 0, compactZero ? 1 : 0);
    if (cloneUndersized || compactZero) {
        static _Atomic int mlog;
        if (atomic_fetch_add(&mlog, 1) < 12)
            NG_LOG("ASCOPYMISMATCH mode=%d srcTok=0x%llx dstTok=0x%llx srcSize=%llu dstDeclared=%llu allocated=%llu repeated=%llu",
                   mode, (unsigned long long)src.token, (unsigned long long)dst.token, (unsigned long long)srcSize0,
                   (unsigned long long)dstDeclared, (unsigned long long)dstNativeAfter, (unsigned long long)dstCopyCountAfter);
    }
    ng_rid_master_set(dst.token, dst.rid);
    id<MTL4ComputeCommandEncoder> enc = ng_ensure_compute_tag(cmd, 0x24);
    [enc barrierAfterEncoderStages:MTLStageAccelerationStructure
                    beforeEncoderStages:MTLStageAccelerationStructure visibilityOptions:MTL4VisibilityOptionDevice];
    char err[512] = {0};
    int compactMode = (ci->mode == VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR) ? 1 : 0;
    int rc = mt8_rt_cmd_copy_raw((__bridge void *)enc, src.native, dst.native, compactMode, err, sizeof err);
    if (rc != MT8_RT_OK) { NG_LOG("FATAL AS copy rc=%d: %s", rc, err); abort(); }
    [enc barrierAfterEncoderStages:MTLStageAccelerationStructure
                    beforeEncoderStages:MTLStageAccelerationStructure visibilityOptions:MTL4VisibilityOptionDevice];
    cmd->asDirty = YES; if (dst.type == VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR) cmd->asBlasDirty = YES;
}

static NGPipeline *ng_create_rt_pipeline(NGDevice *dev, const VkRayTracingPipelineCreateInfoKHR *ci) {
    NGPipeline *p = [NGPipeline new];
    p.device = dev; p.kind = 3;
    uint32_t sc = ci->stageCount;
    NSMutableArray<NGShaderInfo *> *infos = [NSMutableArray new];
    NSMutableArray<NSNumber *> *flags = [NSMutableArray new];
    NSMutableArray<NSString *> *visNames = [NSMutableArray new];
    uint32_t raygenIdx = UINT32_MAX;
    for (uint32_t i = 0; i < sc; i++) {
        const VkPipelineShaderStageCreateInfo *st = &ci->pStages[i];
        NGShader *sh = NG_OBJ(NGShader, (uint64_t)(uintptr_t)st->module);
        NGShaderInfo *si = sh ? ng_shader_info(sh.hash64) : nil;
        if (!si) { NG_LOG("FATAL RT stage[%u] missing manifest hash=%016llx stage=0x%x", i, sh ? sh.hash64 : 0ull, st->stage); abort(); }
        [infos addObject:si];
        [flags addObject:@(st->stage)];
        if (st->stage == VK_SHADER_STAGE_RAYGEN_BIT_KHR) {
            if (raygenIdx == UINT32_MAX) { raygenIdx = i; p.rtRaygen = si; }
        } else if (st->stage == VK_SHADER_STAGE_CALLABLE_BIT_KHR) {
            NG_LOG("WARN RT callable stage encountered (not supported in emulation path) hash=%016llx", sh.hash64);
        } else if (![visNames containsObject:si.entry]) {
            [visNames addObject:si.entry];
        }
    }
    if (raygenIdx == UINT32_MAX) { NG_LOG("FATAL RT pipeline has no raygen stage"); abort(); }
    static _Atomic int rtplog;
    if (atomic_fetch_add(&rtplog, 1) < 2) {
        uint32_t nr = 0;
        for (uint32_t i = 0; i < sc; i++) if (flags[i].unsignedIntValue == VK_SHADER_STAGE_RAYGEN_BIT_KHR) nr++;
        NG_LOG("RT pipeline create stages=%u groups=%u raygens=%u maxRec=%u", sc, ci->groupCount, nr, ci->maxPipelineRayRecursionDepth);
    }
    uint32_t gc = ci->groupCount;
    uint32_t *gp = calloc(MAX(gc, 1u), 3 * sizeof(uint32_t));
    for (uint32_t g = 0; g < gc; g++) {
        const VkRayTracingShaderGroupCreateInfoKHR *gr = &ci->pGroups[g];
        uint32_t a = 0, b = 0, c = 0;
        if (gr->type == VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR) {
            if (gr->generalShader != VK_SHADER_UNUSED_KHR && gr->generalShader < sc) a = gr->generalShader + 1;
        } else {
            if (gr->closestHitShader != VK_SHADER_UNUSED_KHR && gr->closestHitShader < sc) a = gr->closestHitShader + 1;
            if (gr->anyHitShader != VK_SHADER_UNUSED_KHR && gr->anyHitShader < sc) b = gr->anyHitShader + 1;
            if (gr->intersectionShader != VK_SHADER_UNUSED_KHR && gr->intersectionShader < sc) c = gr->intersectionShader + 1;
        }
        gp[g * 3 + 0] = a; gp[g * 3 + 1] = b; gp[g * 3 + 2] = c;
    }
    p.rtGroups = [NSData dataWithBytes:gp length:(NSUInteger)gc * 12u];
    p.rtGroupCount = gc;
    free(gp);
    p.rtPipelineFlags = 0; // use full traversal path (any-hit/intersection aware)
    p.rtStageInfos = [NSMutableArray arrayWithArray:infos];
    p.rtFirstRaygenStage = raygenIdx;
    p.rtRaygenStates = [NSMutableDictionary new];
    id<MTLLibrary> lib = ng_library(@"guest_rt.metallib");
    NSMutableArray<MTL4FunctionDescriptor *> *linkedFds = nil;
    if (visNames.count) {
        linkedFds = [NSMutableArray new];
        for (NSString *nm in visNames) {
            MTL4LibraryFunctionDescriptor *fd = [MTL4LibraryFunctionDescriptor new];
            fd.library = lib; fd.name = nm;
            [linkedFds addObject:fd];
        }
    }
    MTL4PipelineStageDynamicLinkingDescriptor *dl = [MTL4PipelineStageDynamicLinkingDescriptor new];
    dl.maxCallStackDepth = MAX(8u, ci->maxPipelineRayRecursionDepth + 2u);
    dl.preloadedLibraries = @[];
    id<MTLComputePipelineState> mainState = nil;
    for (uint32_t i = 0; i < sc; i++) {
        if (flags[i].unsignedIntValue != VK_SHADER_STAGE_RAYGEN_BIT_KHR) continue;
        NGShaderInfo *rsi = infos[i];
        MTL4LibraryFunctionDescriptor *kfd = [MTL4LibraryFunctionDescriptor new];
        kfd.library = lib; kfd.name = rsi.entry;
        MTL4ComputePipelineDescriptor *pd = [MTL4ComputePipelineDescriptor new];
        pd.computeFunctionDescriptor = kfd;
        pd.label = [NSString stringWithFormat:@"mt8-guest-rt-%u", i];
        if (linkedFds) {
            MTL4StaticLinkingDescriptor *sl = [MTL4StaticLinkingDescriptor new];
            sl.functionDescriptors = linkedFds;
            pd.staticLinkingDescriptor = sl;
        }
        NSError *e = nil;
        id<MTLComputePipelineState> st = nil;
        @try {
            st = [dev.rtCompiler newComputePipelineStateWithDescriptor:pd dynamicLinkingDescriptor:dl
                                                 compilerTaskOptions:[MTL4CompilerTaskOptions new] error:&e];
        } @catch (NSException *ex) {
            NG_LOG("FATAL RT pipeline create stage %u exception: %s", i, ex.reason.UTF8String ?: "?"); abort();
        }
        if (!st) { NG_LOG("FATAL RT pipeline create stage %u (%s): %s", i, rsi.entry.UTF8String, e.localizedDescription.UTF8String ?: "error"); abort(); }
        [dev addResident:(id<MTLAllocation>)st];
        p.rtRaygenStates[@(i)] = st;
        if (!mainState) mainState = st;
    }
    if (!mainState) { NG_LOG("FATAL RT pipeline created no raygen states"); abort(); }
    p.compute = mainState;
    p.rtFuncHandles = [NSMutableArray new];
    MTLVisibleFunctionTableDescriptor *vd = [MTLVisibleFunctionTableDescriptor new];
    vd.functionCount = (NSUInteger)sc + 1;
    id<MTLVisibleFunctionTable> ft = [mainState newVisibleFunctionTableWithDescriptor:vd];
    if (!ft) { NG_LOG("FATAL RT visible function table allocation"); abort(); }
    NSMutableArray<NSValue *> *missHandleCache = [NSMutableArray new];
    for (uint32_t i = 0; i < sc; i++) {
        if ((flags[i].unsignedIntValue & VK_SHADER_STAGE_RAYGEN_BIT_KHR) != 0) continue;
        NGShaderInfo *si = infos[i];
        id<MTLFunctionHandle> fh = [mainState functionHandleWithName:si.entry];
        if (!fh) { NG_LOG("FATAL RT function handle missing for %s", si.entry.UTF8String); abort(); }
        [p.rtFuncHandles addObject:fh];
        [ft setFunction:fh atIndex:(NSUInteger)(i + 1)];
    }
    (void)missHandleCache;
    p.rtFunctionsTable = ft;
    [dev addResident:(id<MTLAllocation>)ft];
    MTLVisibleFunctionTableDescriptor *cd = [MTLVisibleFunctionTableDescriptor new];
    cd.functionCount = 1;
    id<MTLVisibleFunctionTable> ct = [mainState newVisibleFunctionTableWithDescriptor:cd];
    if (!ct) { NG_LOG("FATAL RT callable table allocation"); abort(); }
    p.rtCallablesTable = ct;
    [dev addResident:(id<MTLAllocation>)ct];
    return p;
}

static uint64_t ng_encode_rt_set(NGCommand *cmd, NGShaderInfo *si, uint32_t setIdx, NGSetBinding *sb) {
    if (!si || setIdx >= NG_SETS) return 0;
    const NGFieldC *fields = si->_fieldsC[setIdx];
    uint32_t fcount = si->_fieldCount[setIdx];
    if (!fcount) return 0;
    NGDescriptorSet *set = sb ? sb.set : nil;
    NGSlot *slotBase = set ? (NGSlot *)set.slots.bytes : NULL;
    uint64_t total = 0;
    for (uint32_t fi = 0; fi < fcount; fi++) {
        const NGFieldC *f = &fields[fi];
        uint32_t n = f->count;
        if (set && f->kind != 'x') { NGSetBindingInfo *bi = ng_find_info(set, f->binding); if (bi && bi.count > n) n = bi.count; }
        uint64_t end = (uint64_t)f->offset + (uint64_t)n * 8ull;
        if (end > total) total = end;
    }
    if (!total) return 0;
    uint8_t *cpu = NULL;
    uint64_t addr = [cmd arenaAlloc:(NSUInteger)total cpu:&cpu];
    memset(cpu, 0, (size_t)total);
    for (uint32_t fi = 0; fi < fcount; fi++) {
        const NGFieldC *f = &fields[fi];
        uint32_t n = f->count;
        NGSetBindingInfo *bi = set ? ng_find_info(set, f->binding) : nil;
        if (set && f->kind != 'x' && bi && bi.count > n) n = bi.count;
        if (!n) continue;
        uint64_t *out = (uint64_t *)(cpu + f->offset);
        NGSlot *sl = (slotBase && bi) ? &slotBase[bi.base] : NULL;
        uint32_t lim = (sl && bi) ? MIN(n, bi.count) : 0;
        switch (f->kind) {
        case 'b': {
            int32_t dynStart = -1;
            if (sb && sb->dynInfoCount) for (uint32_t k = 0; k < sb->dynInfoCount; k++) if (sb->dynInfo[k].binding == f->binding) { dynStart = (int32_t)sb->dynInfo[k].start; break; }
            for (uint32_t i = 0; i < lim; i++) {
                uint64_t bh = sl[i].buffer; if (!bh) continue;
                NGBuffer *b = (__bridge NGBuffer *)(void *)(uintptr_t)bh;
                if (!b->_hasMtl) continue;
                uint64_t a = b->_gpuAddress + sl[i].offset;
                if (dynStart >= 0) { uint32_t j = (uint32_t)dynStart + i; if (j < sb->dynValueCount) a += sb->dynValues[j]; }
                out[i] = a;
            }
            break;
        }
        case 't':
            for (uint32_t i = 0; i < lim; i++) { uint64_t vh = sl[i].imageView; if (!vh) continue; NGImageView *v = (__bridge NGImageView *)(void *)(uintptr_t)vh; if (!v->_hasMtl) continue; out[i] = v->_gpuResourceID; }
            break;
        case 's':
            for (uint32_t i = 0; i < lim; i++) { uint64_t sh = sl[i].sampler; if (!sh) continue; NGSampler *sm = (__bridge NGSampler *)(void *)(uintptr_t)sh; if (!sm->_hasState) continue; out[i] = sm->_gpuResourceID; }
            break;
        case 'a':
            for (uint32_t i = 0; i < lim; i++) {
                uint64_t ah = sl[i].accel; if (!ah) continue;
                [g_ngResLock lock];
                if (ng_ps_has(&g_liveAccels, (uintptr_t)ah)) {
                    NGAccel *a = (__bridge NGAccel *)(void *)(uintptr_t)ah;
                    id<MTLBuffer> meta = a.meta;
                    if (meta) [cmd useResident:(id<MTLAllocation>)meta];
                    out[i] = a.rid ? a.rid : (a.native ? mt8_rt_accel_gpu_resource_id_raw(a.native) : 0);
                }
                [g_ngResLock unlock];
            }
            break;
        case 'x':
            for (uint32_t i = 0; i < n; i++) {
                uint64_t ah = (i < lim) ? sl[i].accel : 0;
                if (!ah) { out[i] = cmd.device.dummyMetaAddress; continue; }
                [g_ngResLock lock];
                if (ng_ps_has(&g_liveAccels, (uintptr_t)ah)) {
                    NGAccel *a = (__bridge NGAccel *)(void *)(uintptr_t)ah;
                    id<MTLBuffer> meta = a.meta;
                    if (meta) { [cmd useResident:(id<MTLAllocation>)meta]; out[i] = meta.gpuAddress; }
                    else out[i] = cmd.device.dummyMetaAddress;
                } else out[i] = cmd.device.dummyMetaAddress;
                [g_ngResLock unlock];
            }
            break;
        default: break;
        }
    }
    return addr;
}

static void ng_rt_trace(NGCommand *cmd, const VkStridedDeviceAddressRegionKHR *rg,
                        const VkStridedDeviceAddressRegionKHR *ms, const VkStridedDeviceAddressRegionKHR *ht,
                        const VkStridedDeviceAddressRegionKHR *ca, uint32_t w, uint32_t h, uint32_t d) {
    NGPipeline *p = cmd.rtPipeline;
    if (!cmd || !p || p.kind != 3 || !p.compute || !p.rtRaygen || !p.rtRaygenStates.count) { NG_LOG("FATAL trace rays without valid RT pipeline"); abort(); }
    NGDevice *dev = cmd.device;
    uint32_t selStage = p.rtFirstRaygenStage;
    if (rg && rg->deviceAddress) {
        const uint8_t *rrec = ng_lookup_gpu_range(rg->deviceAddress, NULL);
        if (rrec) {
            uint32_t w0 = 0; memcpy(&w0, rrec, 4);
            if (w0) {
                uint32_t cand = w0 - 1u;
                if (p.rtRaygenStates[@(cand)]) selStage = cand;
            }
        }
    }
    id<MTLComputePipelineState> rayState = p.rtRaygenStates[@(selStage)] ?: p.compute;
    NGShaderInfo *rsi = (selStage < p.rtStageInfos.count && p.rtRaygenStates[@(selStage)]) ? p.rtStageInfos[selStage] : p.rtRaygen;
    if (rg) ng_mark_addr_resident(cmd, rg->deviceAddress);
    if (ms) ng_mark_addr_resident(cmd, ms->deviceAddress);
    if (ht) ng_mark_addr_resident(cmd, ht->deviceAddress);
    if (ca) ng_mark_addr_resident(cmd, ca->deviceAddress);
    atomic_fetch_add(&g_st_trace, 1);
    NG_TR("TRACE pipe=%p rayState=%p stage=%u dims=%u,%u,%u rg=%llx ms=%llx ht=%llx ca=%llx", p, (__bridge void *)rayState, selStage, w, h, d, (unsigned long long)(rg?rg->deviceAddress:0), (unsigned long long)(ms?ms->deviceAddress:0), (unsigned long long)(ht?ht->deviceAddress:0), (unsigned long long)(ca?ca->deviceAddress:0));
    id<MTL4ComputeCommandEncoder> enc = ng_ensure_compute_tag(cmd, 0x20);
    [enc fillBuffer:dev.rtLockTable range:NSMakeRange(0, dev.rtLockTable.length) value:0];
    [enc barrierAfterEncoderStages:(MTLStageBlit | MTLStageDispatch | MTLStageAccelerationStructure)
                  beforeEncoderStages:(MTLStageDispatch | MTLStageAccelerationStructure)
                visibilityOptions:MTL4VisibilityOptionDevice];
    cmd->asDirty = NO; cmd->asBlasDirty = NO; cmd->encWritesDirty = YES;
    [enc setComputePipelineState:rayState];
    [cmd useResident:(id<MTLAllocation>)rayState];
    uint64_t setAddrs[8] = {0};
    for (uint32_t s = 0; s < NG_SETS; s++) {
        NGSetBinding *sb = (s < cmd.rtSets.count && [cmd.rtSets[s] isKindOfClass:[NGSetBinding class]]) ? cmd.rtSets[s] : nil;
        if ([rsi.setFields[s] count]) setAddrs[s] = ng_encode_rt_set(cmd, rsi, s, sb);
    }
    uint8_t *dcpu = NULL;
    uint64_t descAddr = [cmd arenaAlloc:sizeof(NGRTDispatch) cpu:&dcpu];
    memset(dcpu, 0, sizeof(NGRTDispatch));
    NGRTDispatch *dsc = (NGRTDispatch *)dcpu;
    if (ms && ms->deviceAddress) { dsc->missAddress = ms->deviceAddress; dsc->missStride = ms->stride; }
    if (ht && ht->deviceAddress) {
        dsc->hitAddress = ht->deviceAddress;
        dsc->hitStride = ht->stride ? ht->stride : 32ull;
        dsc->hitSize = ht->size ? ht->size : dsc->hitStride;
    }
    if (ca && ca->deviceAddress) { dsc->callableAddress = ca->deviceAddress; dsc->callableStride = ca->stride; }
    dsc->hitTableOffset = 0;
    dsc->raygenAddress = rg ? rg->deviceAddress : 0;
    dsc->int64AtomicLockTableAddress = dev.rtLockTable.gpuAddress;
    uint8_t *pcpu = NULL;
    uint64_t pcaddr = [cmd arenaAlloc:4096 cpu:&pcpu];
    memcpy(pcpu, cmd.pushData.bytes, 4096);
    dsc->pushConstantsAddress = pcaddr;
    for (uint32_t s = 0; s < NG_SETS; s++) dsc->descriptorSet[s] = setAddrs[s];
    dsc->pipelineFlags = p.rtPipelineFlags;
    [cmd.ctable setAddress:descAddr atIndex:28];
    [cmd.ctable setResource:p.rtFunctionsTable.gpuResourceID atBufferIndex:29];
    [cmd.ctable setResource:p.rtFunctionsTable.gpuResourceID atBufferIndex:17];
    [cmd.ctable setResource:p.rtFunctionsTable.gpuResourceID atBufferIndex:15];
    [cmd.ctable setResource:p.rtFunctionsTable.gpuResourceID atBufferIndex:14];
    [cmd.ctable setResource:p.rtCallablesTable.gpuResourceID atBufferIndex:16];
    [cmd.ctable setAddress:dev.rtLockTable.gpuAddress atIndex:24];
    for (uint32_t s = 0; s < NG_SETS; s++) {
        int32_t bidx = rsi->_setBuf[s];
        if (bidx >= 0 && bidx <= 30 && setAddrs[s]) [cmd.ctable setAddress:setAddrs[s] atIndex:(NSUInteger)bidx];
    }
    [enc barrierAfterEncoderStages:MTLStageAccelerationStructure beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];
    static _Atomic uint64_t traceLog;
    uint64_t tl = atomic_fetch_add(&traceLog, 1);
    if (tl < 8) {
        NG_LOG("trace #%llu %ux%ux%u raygen=0x%llx stage=%u miss=0x%llx/%llu hit=0x%llx/%llu/%llu callable=0x%llx groups=%u",
               (unsigned long long)tl, w, h, d, (unsigned long long)dsc->raygenAddress, selStage,
               (unsigned long long)dsc->missAddress, (unsigned long long)dsc->missStride,
               (unsigned long long)dsc->hitAddress, (unsigned long long)dsc->hitStride, (unsigned long long)dsc->hitSize,
               (unsigned long long)dsc->callableAddress, p.rtGroupCount);
    }
    if (w && h && d) [enc dispatchThreads:MTLSizeMake(w, h, d) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [cmd invalidateComputeTableCaches];
}

static uint64_t ng_buf_gpu_addr(NGBuffer *b) {
    if (!b || !b.bound) { NG_LOG("FATAL use of unbound buffer (token=%p)", b); abort(); }
    return b.gpuAddress;
}
static uint32_t ng_read_buffer_u32(NGBuffer *b, uint64_t off) {
    if (!b || !b.mtl) return 0;
    uint64_t base = b.gpuAddress - b.mtl.gpuAddress;
    if (base + off + 4 > b.mtl.length) return 0;
    uint32_t v = 0; memcpy(&v, (const uint8_t *)b.mtl.contents + base + off, 4); return v;
}
static void ng_fill_pattern(NGCommand *cmd, NGBuffer *dst, uint64_t off, uint64_t size, uint32_t value) {
    ng_mark_buffer_resident(cmd, dst);
    id<MTL4ComputeCommandEncoder> enc = ng_ensure_compute_tag(cmd, 0x23);
    cmd->encWritesDirty = YES;
    uint64_t abs = dst.mtlOffset + off;
    if (value == 0) { [enc fillBuffer:dst.mtl range:NSMakeRange((NSUInteger)abs, (NSUInteger)size) value:0]; return; }
    uint32_t chunk = 65536; if (size < chunk) chunk = (uint32_t)((size + 3) & ~3ull);
    id<MTLBuffer> tmp = [g_ng_dev.dev newBufferWithLength:chunk options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    if (!tmp) { NG_LOG("FATAL fill temp alloc %u", chunk); abort(); }
    uint32_t *p = tmp.contents; for (uint32_t i = 0; i < chunk / 4; i++) p[i] = value;
    [cmd useResident:tmp];
    [cmd.tempBuffers addObject:tmp];
    uint64_t done = 0;
    while (done < size) {
        uint64_t n = size - done; if (n > chunk) n = chunk;
        [enc copyFromBuffer:tmp sourceOffset:0 toBuffer:dst.mtl destinationOffset:(NSUInteger)(abs + done) size:(NSUInteger)n];
        done += n;
    }
}
static void ng_clear_color_image(NGCommand *cmd, NGImage *im, const VkClearColorValue *cv, const VkImageSubresourceRange *range) {
    if (!im || !im.mtl) { NG_LOG("FATAL clear color on missing image"); abort(); }
    NG_TR("CLEARIMG %p fmt=%d %lux%lu clr=(%.3f,%.3f,%.3f,%.3f) mip=%u..%u layer=%u..%u", (__bridge void *)im.mtl, (int)im.ci.format, (unsigned long)im.mtl.width, (unsigned long)im.mtl.height, cv->float32[0], cv->float32[1], cv->float32[2], cv->float32[3], range->baseMipLevel, range->levelCount, range->baseArrayLayer, range->layerCount);
    [cmd endActiveEncoders];
    uint32_t baseMip = range->baseMipLevel, mips = range->levelCount;
    uint32_t baseLayer = range->baseArrayLayer, layers = range->layerCount;
    uint32_t maxMip = (uint32_t)im.mtl.mipmapLevelCount, maxLayer = (uint32_t)im.mtl.arrayLength;
    if (mips == VK_REMAINING_MIP_LEVELS) mips = maxMip - baseMip;
    if (layers == VK_REMAINING_ARRAY_LAYERS) layers = maxLayer - baseLayer;
    BOOL is3d = im.ci.imageType == VK_IMAGE_TYPE_3D;
    if (is3d) { baseLayer = 0; layers = 1; }
    if (baseMip >= maxMip || baseMip + mips > maxMip || (!is3d && baseLayer >= maxLayer) || (!is3d && baseLayer + layers > maxLayer)) { NG_LOG("FATAL clear color image bad range"); abort(); }
    MTLClearColor cc = MTLClearColorMake(cv->float32[0], cv->float32[1], cv->float32[2], cv->float32[3]);
    ng_mark_image_resident(cmd, im);
    ng_image_note_mips(im, baseMip, mips);
    for (uint32_t l = 0; l < layers; l++) for (uint32_t m = 0; m < mips; m++) {
        MTL4RenderPassDescriptor *pass = [MTL4RenderPassDescriptor new];
        MTLRenderPassColorAttachmentDescriptor *a = pass.colorAttachments[0];
        a.texture = im.mtl; a.level = baseMip + m; a.slice = baseLayer + l; a.depthPlane = is3d ? 0 : 0;
        a.loadAction = MTLLoadActionClear; a.storeAction = MTLStoreActionStore; a.clearColor = cc;
        NSUInteger w = MAX((NSUInteger)1, im.mtl.width >> (baseMip + m)), h = MAX((NSUInteger)1, im.mtl.height >> (baseMip + m));
        pass.renderTargetWidth = w; pass.renderTargetHeight = h; pass.defaultRasterSampleCount = 1;
        id<MTL4RenderCommandEncoder> e = [cmd.cb renderCommandEncoderWithDescriptor:pass];
        if (!e) { NG_LOG("FATAL clear color image encoder nil fmt=%d", (int)im.ci.format); abort(); }
        [e endEncoding];
    }
}
static void ng_copy_tex_region(NGCommand *cmd, id<MTLTexture> src, id<MTLTexture> dst,
                               uint32_t sLayer, uint32_t sLevel, MTLOrigin so, MTLSize sSize,
                               uint32_t dLayer, uint32_t dLevel, MTLOrigin do_, const char *who) {
    if (!src || !dst) { NG_LOG("FATAL %s copy missing texture", who); abort(); }
    if (src.pixelFormat != dst.pixelFormat) { NG_LOG("FATAL %s copy pixel format mismatch %lu -> %lu", who, (unsigned long)src.pixelFormat, (unsigned long)dst.pixelFormat); abort(); }
    /* Callers mark the owning images resident (heap-aware); never add heap suballocations directly. */
    atomic_fetch_add(&g_cp_img_calls, 1); atomic_fetch_add(&g_cp_img_pixels, (uint64_t)sSize.width * sSize.height * sSize.depth);
    id<MTL4ComputeCommandEncoder> enc = ng_ensure_compute_tag(cmd, 0x23);
    cmd->encWritesDirty = YES;
    [enc copyFromTexture:src sourceSlice:sLayer sourceLevel:sLevel sourceOrigin:so sourceSize:sSize
               toTexture:dst destinationSlice:dLayer destinationLevel:dLevel destinationOrigin:do_];
}
static MTLBlitOption ng_blit_option(VkFormat fmt, VkImageAspectFlags aspect) {
    if (fmt == VK_FORMAT_D32_SFLOAT_S8_UINT || fmt == VK_FORMAT_D24_UNORM_S8_UINT) {
        if (aspect & VK_IMAGE_ASPECT_DEPTH_BIT) return MTLBlitOptionDepthFromDepthStencil;
        if (aspect & VK_IMAGE_ASPECT_STENCIL_BIT) return MTLBlitOptionStencilFromDepthStencil;
    }
    return MTLBlitOptionNone;
}
static void ng_cmd_buffer_image_copy_args(int toImage, uint64_t cmdH, uint64_t bufH, uint64_t imgH, uint32_t regionCount, const VkBufferImageCopy *regs) {
    NGCommand *cmdp = ng_cmd(cmdH);
    if (!cmdp) { NG_LOG("FATAL copy cmd null"); abort(); }
    NGBuffer *buf = NG_OBJ(NGBuffer, bufH);
    NGImage *im = NG_OBJ(NGImage, imgH);
    if (!buf || !im || !im.mtl) { NG_LOG("FATAL %s missing buffer/image", toImage ? "bufferToImage" : "imageToBuffer"); abort(); }
    ng_mark_buffer_resident(cmdp, buf);
    ng_mark_image_resident(cmdp, im);
    uint32_t bw, bh, bytes; ng_fmt_block(im.ci.format, &bw, &bh, &bytes);
    id<MTL4ComputeCommandEncoder> enc = ng_ensure_compute_tag(cmdp, 0x23);
    cmdp->encWritesDirty = YES;
    for (uint32_t i = 0; i < regionCount; i++) {
        const VkBufferImageCopy *r = &regs[i];
        uint32_t w = r->imageExtent.width, h = r->imageExtent.height, d = r->imageExtent.depth;
        if (!w || !h || !d) continue;
        uint64_t rowTexels = r->bufferRowLength ? r->bufferRowLength : w;
        uint64_t imgTexels = r->bufferImageHeight ? r->bufferImageHeight : h;
        uint64_t rowBytes = (rowTexels / bw) * bytes;
        if (rowBytes < (uint64_t)((w + bw - 1) / bw) * bytes) rowBytes = ((uint64_t)((w + bw - 1) / bw) * bytes);
        uint64_t sliceBytes = (imgTexels / bh) * rowBytes;
        if (sliceBytes < (uint64_t)((h + bh - 1) / bh) * rowBytes) sliceBytes = (uint64_t)((h + bh - 1) / bh) * rowBytes;
        MTLSize size = MTLSizeMake(w, h, d); // compressed edge blocks clamp to texture bounds in Metal
        VkImageSubresourceLayers sl = r->imageSubresource;
        uint32_t layerCount = sl.layerCount ? sl.layerCount : 1;
        MTLBlitOption opt = ng_blit_option(im.ci.format, sl.aspectMask);
        uint64_t bufBase = buf.mtlOffset + r->bufferOffset;
        if (!toImage) {
            uint64_t markLen = (d > 1 ? sliceBytes * (uint64_t)d : sliceBytes * (uint64_t)MAX(layerCount, 1u));
            if (markLen && r->bufferOffset <= buf.size && markLen <= buf.size - r->bufferOffset) ng_mark_gpu_write_range(buf.gpuAddress + r->bufferOffset, markLen);
        }
        ng_image_note_mips(im, sl.mipLevel, 1u);
        if (toImage) {
            if (d > 1 || layerCount == 1) {
                [enc copyFromBuffer:buf.mtl sourceOffset:(NSUInteger)bufBase sourceBytesPerRow:(NSUInteger)rowBytes
             sourceBytesPerImage:(NSUInteger)(d > 1 ? sliceBytes : 0) sourceSize:size toTexture:im.mtl
                  destinationSlice:sl.baseArrayLayer destinationLevel:sl.mipLevel
                 destinationOrigin:MTLOriginMake((NSUInteger)r->imageOffset.x, (NSUInteger)r->imageOffset.y, (NSUInteger)r->imageOffset.z) options:opt];
            } else {
                for (uint32_t l = 0; l < layerCount; l++) {
                    [enc copyFromBuffer:buf.mtl sourceOffset:(NSUInteger)(bufBase + (uint64_t)l * sliceBytes) sourceBytesPerRow:(NSUInteger)rowBytes
                 sourceBytesPerImage:0 sourceSize:size toTexture:im.mtl
                      destinationSlice:sl.baseArrayLayer + l destinationLevel:sl.mipLevel
                     destinationOrigin:MTLOriginMake((NSUInteger)r->imageOffset.x, (NSUInteger)r->imageOffset.y, 0) options:opt];
                }
            }
        } else {
            if (d > 1 || layerCount == 1) {
                [enc copyFromTexture:im.mtl sourceSlice:sl.baseArrayLayer sourceLevel:sl.mipLevel
                      sourceOrigin:MTLOriginMake((NSUInteger)r->imageOffset.x, (NSUInteger)r->imageOffset.y, (NSUInteger)r->imageOffset.z)
                        sourceSize:size toBuffer:buf.mtl destinationOffset:(NSUInteger)bufBase
             destinationBytesPerRow:(NSUInteger)rowBytes destinationBytesPerImage:(NSUInteger)(d > 1 ? sliceBytes : 0) options:opt];
            } else {
                for (uint32_t l = 0; l < layerCount; l++) {
                    [enc copyFromTexture:im.mtl sourceSlice:sl.baseArrayLayer + l sourceLevel:sl.mipLevel
                          sourceOrigin:MTLOriginMake((NSUInteger)r->imageOffset.x, (NSUInteger)r->imageOffset.y, 0)
                            sourceSize:size toBuffer:buf.mtl destinationOffset:(NSUInteger)(bufBase + (uint64_t)l * sliceBytes)
                 destinationBytesPerRow:(NSUInteger)rowBytes destinationBytesPerImage:0 options:opt];
                }
            }
        }
    }
}
static id<MTLRenderPipelineState> ng_clear_pipeline(NGDevice *dev, MTL4RenderPassDescriptor *pass, BOOL isColor, NSUInteger colorIdx) {
    NSMutableString *key = [NSMutableString stringWithFormat:@"%@%lu", isColor ? @"C" : @"D", (unsigned long)colorIdx];
    for (NSUInteger i = 0; i < 8; i++) {
        id<MTLTexture> t = pass.colorAttachments[i].texture;
        [key appendFormat:@":%lu", t ? (unsigned long)t.pixelFormat : 0ul];
    }
    id<MTLTexture> dt = pass.depthAttachment.texture, st = pass.stencilAttachment.texture;
    [key appendFormat:@"|%lu|%lu", dt ? (unsigned long)dt.pixelFormat : 0ul, st ? (unsigned long)st.pixelFormat : 0ul];
    @synchronized (dev.clearPipelines) {
        id<MTLRenderPipelineState> stt = dev.clearPipelines[key];
        if (stt) return stt;
        id<MTLLibrary> lib = ng_library(@"guest_rt.metallib");
        MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [lib newFunctionWithName:@"mt8_clear_vs"];
        d.fragmentFunction = [lib newFunctionWithName:(isColor ? @"mt8_clear_color_fs" : @"mt8_clear_depth_fs")];
        if (!d.vertexFunction || !d.fragmentFunction) { NG_LOG("FATAL clear helper shader missing"); abort(); }
        for (NSUInteger i = 0; i < 8; i++) {
            id<MTLTexture> t = pass.colorAttachments[i].texture;
            if (!t) continue;
            MTLRenderPipelineColorAttachmentDescriptor *ca = d.colorAttachments[i];
            ca.pixelFormat = t.pixelFormat;
            ca.writeMask = (isColor && i == colorIdx) ? MTLColorWriteMaskAll : MTLColorWriteMaskNone;
            ca.blendingEnabled = NO;
        }
        if (dt) d.depthAttachmentPixelFormat = dt.pixelFormat;
        if (st) d.stencilAttachmentPixelFormat = st.pixelFormat;
        NSError *e = nil;
        stt = [dev.dev newRenderPipelineStateWithDescriptor:d error:&e];
        if (!stt) { NG_LOG("FATAL clear pipeline create: %s", e.localizedDescription.UTF8String ?: "error"); abort(); }
        dev.clearPipelines[key] = stt;
        [dev addResident:(id<MTLAllocation>)stt];
        return stt;
    }
}
static id<MTLDepthStencilState> ng_clear_dss(NGDevice *dev, BOOL depthWrite, BOOL stencilWrite) {
    MTLDepthStencilDescriptor *d = [MTLDepthStencilDescriptor new];
    d.depthCompareFunction = MTLCompareFunctionAlways;
    d.depthWriteEnabled = depthWrite ? YES : NO;
    if (stencilWrite) {
        MTLStencilDescriptor *s = [MTLStencilDescriptor new];
        s.stencilCompareFunction = MTLCompareFunctionAlways;
        s.stencilFailureOperation = MTLStencilOperationKeep;
        s.depthFailureOperation = MTLStencilOperationKeep;
        s.depthStencilPassOperation = MTLStencilOperationReplace;
        s.readMask = 0xff; s.writeMask = 0xff;
        d.frontFaceStencil = s; d.backFaceStencil = [s copy];
    }
    return [dev.dev newDepthStencilStateWithDescriptor:d];
}
static void ng_clear_rect_apply(NGCommand *cmd, const VkClearAttachment *att, const VkClearRect *rect) {
    MTL4RenderPassDescriptor *pass = cmd.pass;
    id<MTL4RenderCommandEncoder> enc = cmd.renderEnc;
    if (!enc || !pass) return;
    int64_t x0 = MAX((int64_t)0, (int64_t)rect->rect.offset.x), y0 = MAX((int64_t)0, (int64_t)rect->rect.offset.y);
    int64_t x1 = MIN((int64_t)pass.renderTargetWidth, (int64_t)rect->rect.offset.x + (int64_t)rect->rect.extent.width);
    int64_t y1 = MIN((int64_t)pass.renderTargetHeight, (int64_t)rect->rect.offset.y + (int64_t)rect->rect.extent.height);
    if (x1 <= x0 || y1 <= y0) return;
    MTLViewport vp = {0.0, 0.0, (double)pass.renderTargetWidth, (double)pass.renderTargetHeight, 0.0, 1.0};
    MTLScissorRect sc = {(NSUInteger)x0, (NSUInteger)y0, (NSUInteger)(x1 - x0), (NSUInteger)(y1 - y0)};
    [enc setViewport:vp];
    [enc setScissorRect:sc];
    [enc setCullMode:MTLCullModeNone];
    [enc setTriangleFillMode:MTLTriangleFillModeFill];
    [enc setDepthBias:0.0f slopeScale:0.0f clamp:0.0f];
    if (att->aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) {
        NSUInteger ci = att->colorAttachment;
        if (ci < 8 && pass.colorAttachments[ci].texture) {
            id<MTLRenderPipelineState> ps = ng_clear_pipeline(cmd.device, pass, YES, ci);
            id<MTLDepthStencilState> dss = ng_clear_dss(cmd.device, NO, NO);
            [enc setRenderPipelineState:ps];
            [enc setDepthStencilState:dss];
            uint8_t *pcpu = NULL;
            uint64_t pa = [cmd arenaAlloc:16 cpu:&pcpu];
            memcpy(pcpu, &att->clearValue.color.float32[0], 16);
            [cmd.ftable setAddress:pa atIndex:28];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:1];
        }
    }
    BOOL depthBit = (att->aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
    BOOL stencilBit = (att->aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) != 0;
    if ((depthBit && pass.depthAttachment.texture) || (stencilBit && pass.stencilAttachment.texture)) {
        id<MTLRenderPipelineState> ps = ng_clear_pipeline(cmd.device, pass, NO, 0);
        id<MTLDepthStencilState> dss = ng_clear_dss(cmd.device, depthBit, stencilBit);
        [enc setRenderPipelineState:ps];
        [enc setDepthStencilState:dss];
        uint8_t *pcpu = NULL;
        uint64_t pa = [cmd arenaAlloc:4 cpu:&pcpu];
        float dv = att->clearValue.depthStencil.depth;
        memcpy(pcpu, &dv, 4);
        [cmd.ftable setAddress:pa atIndex:28];
        [enc setStencilReferenceValue:(stencilBit ? (uint32_t)(att->clearValue.depthStencil.stencil & 0xff) : 0u)];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:1];
    }
    [cmd invalidateRenderEncoderState];
    cmd->tabAddrF[28] = 0;
}
static void ng_cmd_clear_attachments(NGCommand *cmd, uint32_t ac, const VkClearAttachment *atts, uint32_t rc, const VkClearRect *rects) {
    if (cmd && cmd.pendingDC.count) ng_dc_flush(cmd);
    if (!cmd || !cmd.renderEnc || !cmd.pass) { NG_LOG("WARN vkCmdClearAttachments outside active render pass"); return; }
    if (!ac || !atts || !rc || !rects) return;
    atomic_fetch_add(&g_st_clear, 1);
    static _Atomic int calog;
    int li = atomic_fetch_add(&calog, 1);
    if (li < 24) {
        NG_LOG("clearAttachments n=%u rects=%u aspect0=0x%x colorIdx=%u rect0=(%d,%d %ux%u) pass=%lux%lu area=(%u,%u %ux%u)",
               ac, rc, atts[0].aspectMask, atts[0].colorAttachment, rects[0].rect.offset.x, rects[0].rect.offset.y,
               rects[0].rect.extent.width, rects[0].rect.extent.height, (unsigned long)cmd.pass.renderTargetWidth, (unsigned long)cmd.pass.renderTargetHeight,
               cmd.areaX, cmd.areaY, cmd.areaW, cmd.areaH);
    }
    BOOL full = (rc == 1);
    if (full) {
        const VkClearRect *r = &rects[0];
        int64_t x0 = r->rect.offset.x, y0 = r->rect.offset.y, x1 = x0 + r->rect.extent.width, y1 = y0 + r->rect.extent.height;
        if (x0 > (int64_t)cmd.areaX || y0 > (int64_t)cmd.areaY ||
            x1 < (int64_t)cmd.areaX + (int64_t)cmd.areaW || y1 < (int64_t)cmd.areaY + (int64_t)cmd.areaH) full = NO;
    }
    if (!full) {
        for (uint32_t i = 0; i < ac; i++)
            for (uint32_t r = 0; r < rc; r++) ng_clear_rect_apply(cmd, &atts[i], &rects[r]);
        return;
    }
    MTL4RenderPassDescriptor *pass = cmd.pass;
    for (NSUInteger i = 0; i < 8; i++) if (pass.colorAttachments[i].texture) pass.colorAttachments[i].loadAction = MTLLoadActionLoad;
    if (pass.depthAttachment.texture) pass.depthAttachment.loadAction = MTLLoadActionLoad;
    if (pass.stencilAttachment.texture) pass.stencilAttachment.loadAction = MTLLoadActionLoad;
    BOOL any = NO;
    for (uint32_t i = 0; i < ac; i++) {
        const VkClearAttachment *a = &atts[i];
        if (a->aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) {
            if (a->colorAttachment < 8 && pass.colorAttachments[a->colorAttachment].texture) {
                MTLRenderPassColorAttachmentDescriptor *ca = pass.colorAttachments[a->colorAttachment];
                ca.clearColor = MTLClearColorMake(a->clearValue.color.float32[0], a->clearValue.color.float32[1], a->clearValue.color.float32[2], a->clearValue.color.float32[3]);
                ca.loadAction = MTLLoadActionClear; any = YES;
            }
        }
        if ((a->aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) && pass.depthAttachment.texture) {
            pass.depthAttachment.clearDepth = a->clearValue.depthStencil.depth;
            pass.depthAttachment.loadAction = MTLLoadActionClear; any = YES;
        }
        if ((a->aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) && pass.stencilAttachment.texture) {
            pass.stencilAttachment.clearStencil = a->clearValue.depthStencil.stencil & 0xff;
            pass.stencilAttachment.loadAction = MTLLoadActionClear; any = YES;
        }
    }
    if (!any) return;
    [cmd.renderEnc endEncoding];
    cmd.renderEnc = nil;
    id<MTL4RenderCommandEncoder> e = [cmd.cb renderCommandEncoderWithDescriptor:pass];
    if (!e) { NG_LOG("FATAL clearAttachments reopen render encoder failed"); abort(); }
    [e barrierAfterQueueStages:(MTLStageVertex | MTLStageFragment | MTLStageDispatch | MTLStageBlit | MTLStageAccelerationStructure)
                  beforeStages:(MTLStageVertex | MTLStageFragment)
              visibilityOptions:MTL4VisibilityOptionDevice];
    ng_attach_tables(cmd, e, YES);
    [cmd invalidateRenderEncoderState];
    cmd.renderEnc = e;
    cmd.pass = pass;
    cmd.passOpen = YES;
    for (NSUInteger i = 0; i < 8; i++) if (pass.colorAttachments[i].texture) pass.colorAttachments[i].loadAction = MTLLoadActionLoad;
    if (pass.depthAttachment.texture) pass.depthAttachment.loadAction = MTLLoadActionLoad;
    if (pass.stencilAttachment.texture) pass.stencilAttachment.loadAction = MTLLoadActionLoad;
}
static void ng_do_draw_indirect(NGCommand *cmd, NGBuffer *ib, NGBuffer *args, uint64_t offset, uint32_t count, uint32_t stride, BOOL indexed) {
    if (!cmd || !args) { NG_LOG("FATAL indirect draw missing args buffer"); abort(); }
    if (cmd.pendingDC.count) ng_dc_flush(cmd);
    ng_mark_buffer_resident(cmd, args);
    if (!ng_prepare_gfx_draw(cmd)) { atomic_fetch_add(&g_st_draw_skip, 1); return; }
    atomic_fetch_add(&g_st_draw_ind, count);
    NGPipeline *p = cmd.gfxPipeline;
    id<MTL4RenderCommandEncoder> enc = cmd.renderEnc;
    NG_TR("DRAWIND %s pipe=%p vs=%016llx fs=%016llx count=%u stride=%u off=%llu", indexed?"idx":"non", p, (unsigned long long)(p.vsi?p.vsi.hash64:0), (unsigned long long)(p.fsi?p.fsi.hash64:0), count, stride, (unsigned long long)offset);
    if (indexed) {
        if (!cmd.ib) { NG_LOG("FATAL indexed indirect draw without index buffer"); abort(); }
        NGBuffer *ibf = cmd.ib;
        MTLIndexType it = cmd.ibType == VK_INDEX_TYPE_UINT32 ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16;
        uint64_t isz = cmd.ibType == VK_INDEX_TYPE_UINT32 ? 4 : 2;
        uint64_t idxAddr = ibf.gpuAddress + cmd.ibOffset;
        uint64_t idxLen = ibf.size > cmd.ibOffset ? ibf.size - cmd.ibOffset : 0;
        if (cmd.ibOffset % isz) { NG_LOG("FATAL index buffer offset %llu misaligned", (unsigned long long)cmd.ibOffset); abort(); }
        for (uint32_t i = 0; i < count; i++) {
            uint64_t a = args.gpuAddress + offset + (uint64_t)i * (stride ? stride : sizeof(MTLDrawIndexedPrimitivesIndirectArguments));
            [enc drawIndexedPrimitives:p.prim indexType:it indexBuffer:idxAddr indexBufferLength:(NSUInteger)idxLen indirectBuffer:a];
        }
    } else {
        for (uint32_t i = 0; i < count; i++) {
            uint64_t a = args.gpuAddress + offset + (uint64_t)i * (stride ? stride : sizeof(MTLDrawPrimitivesIndirectArguments));
            [enc drawPrimitives:p.prim indirectBuffer:a];
        }
    }
    (void)ib;
}
static id<MTLComputePipelineState> ng_sanitize_state(NGDevice *dev) {
    if (dev.sanitizeState) return dev.sanitizeState;
    id<MTLLibrary> lib = ng_library(@"guest_rt.metallib");
    id<MTLFunction> fn = [lib newFunctionWithName:@"mt8_sanitize_indirect_args"];
    if (!fn) { NG_LOG("FATAL sanitize kernel missing in guest_rt.metallib"); abort(); }
    NSError *e = nil;
    id<MTLComputePipelineState> st = [dev.dev newComputePipelineStateWithFunction:fn error:&e];
    if (!st) { NG_LOG("FATAL sanitize pipeline state: %s", e.localizedDescription.UTF8String ?: "error"); abort(); }
    dev.sanitizeState = st;
    [dev addResident:(id<MTLAllocation>)st];
    return st;
}
typedef struct NGICBParams {
    uint64_t argsAddr, countAddr, rangeAddr, indexBufAddr, indexOffset;
    uint32_t stride, maxCount, primType, indexType, sliceBase, indexed, rangeCount;
} NGICBParams;
static const char *const ng_icb_msl_src = "#include <metal_stdlib>\n#include <metal_command_buffer>\nusing namespace metal;\nstruct mt8_icb_container { command_buffer cb [[id(0)]]; };\nstruct mt8_icb_params {\n    ulong argsAddr;\n    ulong countAddr;\n    ulong rangeAddr;\n    ulong indexBufAddr;\n    ulong indexOffset;\n    uint stride;\n    uint maxCount;\n    uint primType;\n    uint indexType;\n    uint sliceBase;\n    uint indexed;\n    uint rangeCount;\n};\nkernel void mt8_encode_icb_draws(device mt8_icb_container* icb [[buffer(0)]],\n                                 constant mt8_icb_params& p [[buffer(1)]],\n                                 uint gid [[thread_position_in_grid]]) {\n    if (gid >= p.maxCount) return;\n    device const uint* countPtr = reinterpret_cast<device const uint*>(p.countAddr);\n    uint cnt = countPtr[0];\n    if (cnt > p.maxCount) cnt = p.maxCount;\n    if (gid == 0u) {\n        device uint2* rng = reinterpret_cast<device uint2*>(p.rangeAddr);\n        rng[0] = uint2(p.sliceBase, cnt);\n    }\n    if (gid >= cnt) return;\n    render_command cmd(icb->cb, p.sliceBase + gid);\n    if (p.indexed != 0) {\n        device const uint* a = reinterpret_cast<device const uint*>(p.argsAddr + (ulong)gid * (ulong)p.stride);\n        uint indexCount = a[0], instanceCount = a[1], firstIndex = a[2], firstInstance = a[4];\n        int vertexOffset = (int)a[3];\n        if (indexCount == 0u || instanceCount == 0u) { cmd.reset(); return; }\n        if (p.indexType == 0u) {\n            device const ushort* ib = reinterpret_cast<device const ushort*>(p.indexBufAddr + p.indexOffset + (ulong)firstIndex * 2ul);\n            if (p.primType == 3u) cmd.draw_indexed_primitives(primitive_type::triangle, indexCount, ib, instanceCount, vertexOffset, firstInstance);\n            else if (p.primType == 4u) cmd.draw_indexed_primitives(primitive_type::triangle_strip, indexCount, ib, instanceCount, vertexOffset, firstInstance);\n            else if (p.primType == 0u) cmd.draw_indexed_primitives(primitive_type::point, indexCount, ib, instanceCount, vertexOffset, firstInstance);\n            else if (p.primType == 1u) cmd.draw_indexed_primitives(primitive_type::line, indexCount, ib, instanceCount, vertexOffset, firstInstance);\n            else if (p.primType == 2u) cmd.draw_indexed_primitives(primitive_type::line_strip, indexCount, ib, instanceCount, vertexOffset, firstInstance);\n            else cmd.draw_indexed_primitives(primitive_type::triangle, indexCount, ib, instanceCount, vertexOffset, firstInstance);\n        } else {\n            device const uint* ib = reinterpret_cast<device const uint*>(p.indexBufAddr + p.indexOffset + (ulong)firstIndex * 4ul);\n            if (p.primType == 3u) cmd.draw_indexed_primitives(primitive_type::triangle, indexCount, ib, instanceCount, vertexOffset, firstInstance);\n            else if (p.primType == 4u) cmd.draw_indexed_primitives(primitive_type::triangle_strip, indexCount, ib, instanceCount, vertexOffset, firstInstance);\n            else if (p.primType == 0u) cmd.draw_indexed_primitives(primitive_type::point, indexCount, ib, instanceCount, vertexOffset, firstInstance);\n            else if (p.primType == 1u) cmd.draw_indexed_primitives(primitive_type::line, indexCount, ib, instanceCount, vertexOffset, firstInstance);\n            else if (p.primType == 2u) cmd.draw_indexed_primitives(primitive_type::line_strip, indexCount, ib, instanceCount, vertexOffset, firstInstance);\n            else cmd.draw_indexed_primitives(primitive_type::triangle, indexCount, ib, instanceCount, vertexOffset, firstInstance);\n        }\n    } else {\n        device const uint* a = reinterpret_cast<device const uint*>(p.argsAddr + (ulong)gid * (ulong)p.stride);\n        uint vertexCount = a[0], instanceCount = a[1], vertexStart = a[2], firstInstance = a[3];\n        if (vertexCount == 0u || instanceCount == 0u) { cmd.reset(); return; }\n        if (p.primType == 3u) cmd.draw_primitives(primitive_type::triangle, vertexStart, vertexCount, instanceCount, firstInstance);\n        else if (p.primType == 4u) cmd.draw_primitives(primitive_type::triangle_strip, vertexStart, vertexCount, instanceCount, firstInstance);\n        else if (p.primType == 0u) cmd.draw_primitives(primitive_type::point, vertexStart, vertexCount, instanceCount, firstInstance);\n        else if (p.primType == 1u) cmd.draw_primitives(primitive_type::line, vertexStart, vertexCount, instanceCount, firstInstance);\n        else if (p.primType == 2u) cmd.draw_primitives(primitive_type::line_strip, vertexStart, vertexCount, instanceCount, firstInstance);\n        else cmd.draw_primitives(primitive_type::triangle, vertexStart, vertexCount, instanceCount, firstInstance);\n    }\n}\n";
static id<MTLComputePipelineState> ng_icb_encode_state(NGDevice *dev) {
    if (dev.icbEncodeState) return dev.icbEncodeState;
    NSError *e = nil;
    MTLCompileOptions *co = [MTLCompileOptions new];
    id<MTLLibrary> lib = [dev.dev newLibraryWithSource:[NSString stringWithUTF8String:ng_icb_msl_src] options:co error:&e];
    if (!lib) NG_LOG("WARN ICB runtime library compile failed: %s", e.localizedDescription.UTF8String ?: "error");
    id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"mt8_encode_icb_draws"] : nil;
    if (!fn) {
        lib = ng_library(@"guest_rt.metallib");
        fn = [lib newFunctionWithName:@"mt8_encode_icb_draws"];
    }
    if (!fn) { NG_LOG("FATAL ICB encode kernel missing"); abort(); }
    id<MTLComputePipelineState> st = [dev.dev newComputePipelineStateWithFunction:fn error:&e];
    if (!st) { NG_LOG("FATAL ICB encode pipeline state: %s", e.localizedDescription.UTF8String ?: "error"); abort(); }
    dev.icbEncodeState = st;
    [dev addResident:(id<MTLAllocation>)st];
    return st;
}
static id<MTLIndirectCommandBuffer> ng_icb_alloc(NGCommand *cmd, uint32_t maxCount, uint32_t *outBase) {
    if (!cmd.icbNexts) cmd.icbNexts = [NSMutableArray new];
    while (cmd.icbNexts.count < cmd.icbChunks.count) [cmd.icbNexts addObject:@(0)];
    /* P17: first-fit across existing per-command chunks instead of append-only sequential
     * allocation. Variable draw-count bounds previously left usable tails unreachable and
     * appended new chunks until cache trims caused repeated reallocation. Existing chunks
     * are retained for the command's lifetime; no cold-tail eviction is used. */
    for (NSUInteger i = 0; i < cmd.icbChunks.count; i++) {
        NSUInteger cap = [cmd.icbCaps[i] unsignedIntegerValue];
        NSUInteger used = [cmd.icbNexts[i] unsignedIntegerValue];
        if (used + (NSUInteger)maxCount <= cap) {
            *outBase = (uint32_t)used;
            cmd.icbNexts[i] = @(used + (NSUInteger)maxCount);
            cmd.icbUsedThisRecord = YES;
            if (i > cmd.icbMaxChunkIdx) cmd.icbMaxChunkIdx = i;
            if (used + (NSUInteger)maxCount > cmd.icbMaxNext) cmd.icbMaxNext = used + (NSUInteger)maxCount;
            return cmd.icbChunks[i];
        }
    }
    // Round to 1024-command steps (minimum 1024) instead of power-of-two starting at 4096:
    // a 5-command draw no longer pins a 4096-slot (2.8 MB) ICB chunk, and large counts no
    // longer waste up to 2x capacity (e.g. 51,822 slots no longer forces 65,536).
    NSUInteger cap = maxCount ? (NSUInteger)maxCount : 1;
    cap = (cap + 1023) & ~(NSUInteger)1023;
    if (cap < 1024) cap = 1024;
    /* P18: during level transitions a single frame can allocate new ICB chunks while idle
     * completed command generations still retain expired chunks, pushing live ICB memory
     * far above the 800 MiB cache budget until the next feedback trim. Reclaim idle cached
     * chunks from already-completed generations BEFORE allocating this chunk, using the
     * existing LRU byte-budget trim (never active/recording/in-flight chunks). Also drain
     * the just-queued removals so their Metal allocations are not left overlapping the new
     * chunk. */
    {
        /* Metal shared ICB backing is ~700 bytes per slot (observed 692-703 B/slot).
         * Reclaim idle cached generations before adding a chunk past the 800 MiB budget.
         * With the 2048 MiB pool this fires only during initial load/reload bursts (the
         * 30-min 2048 soak trimmed 9 times); the 1536 pool that caused runaway churn is
         * rejected. Hysteresis was removed because it let reload peaks reach 8,088 MB. */
        uint64_t estBytes = (uint64_t)cap * 704ull + 65536ull;
        uint64_t budget = ng_command_cache_budget_bytes();
        if (g_ng_dev && atomic_load(&g_dbg_live_icb_bytes) + estBytes > budget) {
            ng_command_cache_trim(ng_heavy_cmd_limit(), NO);
            ng_residency_reap_removed(g_ng_dev);
            uint64_t ep = atomic_load(&g_ngFrameEpoch);
            uint64_t prev = atomic_load(&g_icbWaitEpoch);
            if (prev != ep && atomic_compare_exchange_strong(&g_icbWaitEpoch, &prev, ep))
                ng_icb_wait_prior_frame(g_ng_dev);
        }
    }
    MTLIndirectCommandBufferDescriptor *d = [MTLIndirectCommandBufferDescriptor new];
    d.commandTypes = MTLIndirectCommandTypeDrawIndexed | MTLIndirectCommandTypeDraw;
    d.inheritPipelineState = YES;
    d.inheritBuffers = YES;
    id<MTLIndirectCommandBuffer> icb = [cmd.device.dev newIndirectCommandBufferWithDescriptor:d maxCommandCount:cap options:MTLResourceStorageModeShared];
    if (!icb) { NG_LOG("FATAL ICB alloc failed maxCount=%u cap=%lu", maxCount, (unsigned long)cap); abort(); }
    atomic_fetch_add(&g_dbg_icb_chunks, 1); atomic_fetch_add(&g_dbg_icb_cmds, cap);
    atomic_fetch_add(&g_dbg_live_icb_bytes, (uint64_t)icb.allocatedSize);
    NG_LOG("ICB new chunk cap=%lu maxCount=%u cmd=%p alloc_mb=%.2f", (unsigned long)cap, maxCount, cmd, (double)icb.allocatedSize / 1e6);
    [cmd.icbChunks addObject:icb];
    [cmd.icbCaps addObject:@(cap)];
    [cmd.icbNexts addObject:@(maxCount)];
    NSUInteger idx = cmd.icbChunks.count - 1;
    *outBase = 0;
    cmd.icbUsedThisRecord = YES;
    if (idx > cmd.icbMaxChunkIdx) cmd.icbMaxChunkIdx = idx;
    if ((NSUInteger)maxCount > cmd.icbMaxNext) cmd.icbMaxNext = (NSUInteger)maxCount;
    return icb;
}
@interface NGDCPending : NSObject {
@public
    void *vbBuf[32];
    uint64_t vbOff[32];
}
@property (nonatomic, strong) id<MTLIndirectCommandBuffer> icb;
@property (nonatomic) uint64_t rangeAddr, caddr, pAddr;
@property (nonatomic) uint32_t maxCount;
@property (nonatomic, strong) NGPipeline *pipe;
@property (nonatomic, strong) NSMutableArray *sets;
@property (nonatomic, strong) NSData *push;
@property (nonatomic) uint32_t pushHigh, pushVersion, vbMask;
@property (nonatomic, strong) NSArray *vbKeep;
@property (nonatomic, strong) NGBuffer *ib;
@property (nonatomic) uint64_t ibOffset;
@property (nonatomic) VkIndexType ibType;
@property (nonatomic) BOOL hasViewport, hasScissor, hasDepthBias, hasStencilCmp, hasStencilWrite, hasStencilRef;
@property (nonatomic) MTLViewport viewport;
@property (nonatomic) MTLScissorRect scissor;
@property (nonatomic) float dbConst, dbClamp, dbSlope;
@property (nonatomic) uint8_t cmpMask, writeMask, stencilRef;
@property (nonatomic) float lineWidth;
@end
@implementation NGDCPending
@end
static NSMutableArray *ng_dc_copy_sets(NSArray *src) {
    NSMutableArray *dst = [NSMutableArray arrayWithCapacity:16];
    for (NSUInteger i = 0; i < src.count && i < 16; i++) {
        id e = src[i];
        if ([e isKindOfClass:[NGSetBinding class]]) {
            NGSetBinding *sb = (NGSetBinding *)e;
            NGSetBinding *cp = [NGSetBinding new];
            cp.set = sb.set;
            cp->dynInfoCount = sb->dynInfoCount;
            if (sb->dynInfoCount) memcpy(cp->dynInfo, sb->dynInfo, sb->dynInfoCount * sizeof(NGDynInfo));
            if (sb->dynValueCount) [cp setDynValues:sb->dynValues count:sb->dynValueCount];
            [dst addObject:cp];
        } else [dst addObject:NSNull.null];
    }
    while (dst.count < 16) [dst addObject:NSNull.null];
    return dst;
}
static NGDCPending *ng_dc_capture(NGCommand *cmd, id<MTLIndirectCommandBuffer> icb, uint64_t rangeAddr, uint64_t caddr, uint64_t pAddr, uint32_t maxCount) {
    NGDCPending *e = [NGDCPending new];
    e.icb = icb; e.rangeAddr = rangeAddr; e.caddr = caddr; e.pAddr = pAddr; e.maxCount = maxCount;
    e.pipe = cmd.gfxPipeline;
    e.sets = ng_dc_copy_sets(cmd.gfxSets);
    uint32_t ph = MIN(cmd.pushHigh, 4096u);
    e.pushHigh = ph; e.pushVersion = cmd.pushVersion;
    e.push = ph ? [NSData dataWithBytes:cmd.pushData.bytes length:ph] : [NSData data];
    memcpy(e->vbBuf, cmd->vbBuf, sizeof e->vbBuf);
    memcpy(e->vbOff, cmd->vbOff, sizeof e->vbOff);
    e.vbMask = cmd->vbMask;
    NSMutableArray *keep = [NSMutableArray new];
    uint32_t m = cmd->vbMask;
    while (m) { unsigned b = (unsigned)__builtin_ctz(m); m &= m - 1; if (b < 32 && cmd->vbBuf[b]) { id o = (__bridge id)cmd->vbBuf[b]; if (o) [keep addObject:o]; } }
    e.vbKeep = keep;
    e.ib = cmd.ib; e.ibOffset = cmd.ibOffset; e.ibType = cmd.ibType;
    e.hasViewport = cmd.hasViewport; e.viewport = cmd.viewport;
    e.hasScissor = cmd.hasScissor; e.scissor = cmd.scissor;
    e.hasDepthBias = cmd.hasDepthBias; e.dbConst = cmd.dbConst; e.dbClamp = cmd.dbClamp; e.dbSlope = cmd.dbSlope;
    e.cmpMask = cmd.cmpMask; e.writeMask = cmd.writeMask; e.stencilRef = cmd.stencilRef;
    e.hasStencilCmp = cmd.hasStencilCmp; e.hasStencilWrite = cmd.hasStencilWrite; e.hasStencilRef = cmd.hasStencilRef;
    e.lineWidth = cmd.lineWidth;
    return e;
}
static void ng_dc_apply(NGCommand *cmd, NGDCPending *e) {
    cmd.gfxPipeline = e.pipe;
    cmd.gfxSets = e.sets;
    uint32_t ph = MIN(e.pushHigh, 4096u);
    if (ph) memcpy(cmd.pushData.mutableBytes, e.push.bytes, ph);
    cmd.pushHigh = ph; cmd.pushVersion = e.pushVersion;
    cmd->pushArenaVer = 0; cmd->pushArenaAddr = 0;
    if (cmd.pushScanVersion == e.pushVersion) cmd.pushScanVersion = 0xffffffffu;
    memcpy(cmd->vbBuf, e->vbBuf, sizeof e->vbBuf);
    memcpy(cmd->vbOff, e->vbOff, sizeof e->vbOff);
    cmd->vbMask = e.vbMask;
    cmd.ib = e.ib; cmd.ibOffset = e.ibOffset; cmd.ibType = e.ibType;
    cmd.hasViewport = e.hasViewport; cmd.viewport = e.viewport;
    cmd.hasScissor = e.hasScissor; cmd.scissor = e.scissor;
    cmd.hasDepthBias = e.hasDepthBias; cmd.dbConst = e.dbConst; cmd.dbClamp = e.dbClamp; cmd.dbSlope = e.dbSlope;
    cmd.cmpMask = e.cmpMask; cmd.writeMask = e.writeMask; cmd.stencilRef = e.stencilRef;
    cmd.hasStencilCmp = e.hasStencilCmp; cmd.hasStencilWrite = e.hasStencilWrite; cmd.hasStencilRef = e.hasStencilRef;
    cmd.lineWidth = e.lineWidth;
}
static void ng_dc_flush(NGCommand *cmd) {
    if (!cmd || !cmd.pendingDC || !cmd.pendingDC.count) return;
    NSArray *entries = [cmd.pendingDC copy];
    [cmd.pendingDC removeAllObjects];
    MTL4RenderPassDescriptor *pass = cmd.pass;
    if (!pass) { NG_LOG("FATAL pending draw_count batch without render pass"); abort(); }
    if (cmd.renderEnc) { [cmd.renderEnc endEncoding]; cmd.renderEnc = nil; }
    for (NSUInteger i = 0; i < 8; i++) if (pass.colorAttachments[i].texture) pass.colorAttachments[i].loadAction = MTLLoadActionLoad;
    if (pass.depthAttachment.texture) pass.depthAttachment.loadAction = MTLLoadActionLoad;
    if (pass.stencilAttachment.texture) pass.stencilAttachment.loadAction = MTLLoadActionLoad;
    uint64_t _e0 = ng_now_ns();
    cmd.profCompTag = 0x11;
    id<MTL4ComputeCommandEncoder> ce = ng_ensure_compute_tag(cmd, 0x11);
    cmd.profCompTag = 2;
    id<MTLComputePipelineState> sst = ng_icb_encode_state(cmd.device);
    [ce setComputePipelineState:sst];
    [cmd useResident:(id<MTLAllocation>)sst];
    for (NGDCPending *e in entries) {
        [cmd useResident:(id<MTLAllocation>)e.icb];
        [cmd.ctable setAddress:e.caddr atIndex:0];
        [cmd.ctable setAddress:e.pAddr atIndex:1];
        [ce dispatchThreads:MTLSizeMake(e.maxCount, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
    cmd->encWritesDirty = YES;
    [ce endEncoding];
    cmd.computeEnc = nil;
    [cmd invalidateComputeTableCaches];
    uint64_t _e1 = ng_now_ns();
    ng_prof_boundary(cmd, cmd.profPassTag);
    id<MTL4RenderCommandEncoder> re = [cmd.cb renderCommandEncoderWithDescriptor:pass];
    uint64_t _e2 = ng_now_ns();
    if (!re) { NG_LOG("FATAL draw_count batch reopen render encoder failed"); abort(); }
    [re barrierAfterQueueStages:(MTLStageVertex | MTLStageFragment | MTLStageDispatch | MTLStageBlit | MTLStageAccelerationStructure)
                   beforeStages:(MTLStageVertex | MTLStageFragment)
              visibilityOptions:MTL4VisibilityOptionDevice];
    cmd->asDirty = NO; cmd->asBlasDirty = NO; cmd->encWritesDirty = NO;
    ng_attach_tables(cmd, re, YES);
    [cmd invalidateRenderEncoderState];
    cmd.renderEnc = re;
    cmd.pass = pass; cmd.passOpen = YES;
    NGPipeline *livePipe = cmd.gfxPipeline;
    NSMutableArray *liveSets = cmd.gfxSets;
    uint32_t livePushHigh = cmd.pushHigh, livePushVersion = cmd.pushVersion, livePushScan = cmd.pushScanVersion;
    NSMutableData *livePushData = [NSMutableData dataWithLength:livePushHigh ? livePushHigh : 1];
    if (livePushHigh) memcpy(livePushData.mutableBytes, cmd.pushData.bytes, livePushHigh);
    void *liveVbBuf[32]; uint64_t liveVbOff[32]; uint32_t liveVbMask = cmd->vbMask;
    memcpy(liveVbBuf, cmd->vbBuf, sizeof liveVbBuf); memcpy(liveVbOff, cmd->vbOff, sizeof liveVbOff);
    NGBuffer *liveIb = cmd.ib; uint64_t liveIbOff = cmd.ibOffset; VkIndexType liveIbType = cmd.ibType;
    BOOL lhv = cmd.hasViewport, lhs = cmd.hasScissor, lhdb = cmd.hasDepthBias, lhsc = cmd.hasStencilCmp, lhsw = cmd.hasStencilWrite, lhsr = cmd.hasStencilRef;
    MTLViewport lvp = cmd.viewport; MTLScissorRect lsc = cmd.scissor;
    float ldbc = cmd.dbConst, lbcl = cmd.dbClamp, ldbs = cmd.dbSlope;
    uint8_t lcm = cmd.cmpMask, lwm = cmd.writeMask, lsr = cmd.stencilRef; float llw = cmd.lineWidth;
    uint64_t _x0 = ng_now_ns();
    for (NGDCPending *e in entries) {
        ng_dc_apply(cmd, e);
        if (!ng_prepare_gfx_draw(cmd)) continue;
        if (g_gpu_prof) cmd.profCurTag = 0x1F;
        [cmd.renderEnc executeCommandsInBuffer:e.icb indirectBuffer:(MTLGPUAddress)e.rangeAddr];
        if (e.maxCount > 4096) NG_LOG("ICB xexec max=%u cap=%lu cmd=%p", e.maxCount, (unsigned long)e.icb.size, cmd);
    }
    uint64_t _x1 = ng_now_ns();
    atomic_fetch_add(&g_dc_ns[1], _e1 - _e0); atomic_fetch_add(&g_dc_ns[2], _e2 - _e1); atomic_fetch_add(&g_dc_ns[3], _x1 - _e2);
    cmd.gfxPipeline = livePipe; cmd.gfxSets = liveSets;
    if (livePushHigh) memcpy(cmd.pushData.mutableBytes, livePushData.bytes, livePushHigh);
    cmd.pushHigh = livePushHigh; cmd.pushVersion = livePushVersion; cmd.pushScanVersion = livePushScan;
    cmd->pushArenaVer = 0; cmd->pushArenaAddr = 0;
    memcpy(cmd->vbBuf, liveVbBuf, sizeof liveVbBuf); memcpy(cmd->vbOff, liveVbOff, sizeof liveVbOff); cmd->vbMask = liveVbMask;
    cmd.ib = liveIb; cmd.ibOffset = liveIbOff; cmd.ibType = liveIbType;
    cmd.hasViewport = lhv; cmd.viewport = lvp; cmd.hasScissor = lhs; cmd.scissor = lsc; cmd.hasDepthBias = lhdb; cmd.dbConst = ldbc; cmd.dbClamp = lbcl; cmd.dbSlope = ldbs;
    cmd.cmpMask = lcm; cmd.writeMask = lwm; cmd.stencilRef = lsr; cmd.hasStencilCmp = lhsc; cmd.hasStencilWrite = lhsw; cmd.hasStencilRef = lhsr; cmd.lineWidth = llw;
}
static void ng_do_draw_count(NGCommand *cmd, NGBuffer *args, uint64_t offset, NGBuffer *countBuf, uint64_t countOff, uint32_t maxCount, uint32_t stride, BOOL indexed) {
    uint64_t _dt0 = ng_now_ns();
    if (cmd && cmd.gfxPipeline) NG_TR("DRAWCOUNT %s pipe=%p vs=%016llx fs=%016llx max=%u stride=%u countOff=%llu", indexed?"idx":"non", cmd.gfxPipeline, (unsigned long long)(cmd.gfxPipeline.vsi?cmd.gfxPipeline.vsi.hash64:0), (unsigned long long)(cmd.gfxPipeline.fsi?cmd.gfxPipeline.fsi.hash64:0), maxCount, stride, (unsigned long long)countOff);
    if (!cmd || !args || !countBuf) { NG_LOG("FATAL indirect count draw missing args/count buffer"); abort(); }
    if (!cmd.gfxPipeline || !cmd.pass || !cmd.passOpen) { NG_LOG("WARN indirect count draw outside active render pass"); return; }
    if (!maxCount) return;
    if (!stride) stride = indexed ? 20 : 16;
    ng_mark_buffer_resident(cmd, countBuf);
    ng_mark_buffer_resident(cmd, args);
    if ((args.gpuAddress + offset) & 3ull) { NG_LOG("FATAL indirect count args offset misaligned"); abort(); }
    if ((countBuf.gpuAddress + countOff) & 3ull) { NG_LOG("FATAL indirect count buffer offset misaligned"); abort(); }
    if (indexed && !cmd.ib) { NG_LOG("FATAL indexed indirect count draw without index buffer"); abort(); }
    @autoreleasepool {
        uint64_t _p0 = _dt0;
        MTL4RenderPassDescriptor *pass = cmd.pass;
        if (cmd.renderEnc) {
            [cmd.renderEnc endEncoding];
            cmd.renderEnc = nil;
        }
        for (NSUInteger i = 0; i < 8; i++) if (pass.colorAttachments[i].texture) pass.colorAttachments[i].loadAction = MTLLoadActionLoad;
        if (pass.depthAttachment.texture) pass.depthAttachment.loadAction = MTLLoadActionLoad;
        if (pass.stencilAttachment.texture) pass.stencilAttachment.loadAction = MTLLoadActionLoad;
        uint64_t _p1 = ng_now_ns();
        uint32_t sliceBase = 0;
        id<MTLIndirectCommandBuffer> icb = ng_icb_alloc(cmd, maxCount, &sliceBase);
        [cmd useResident:(id<MTLAllocation>)icb];
        uint8_t *ccpu = NULL;
        uint64_t caddr = [cmd arenaAlloc:16 cpu:&ccpu];
        memset(ccpu, 0, 16);
        MTLResourceID icbRid = icb.gpuResourceID;
        memcpy(ccpu, &icbRid, sizeof(icbRid));
        uint8_t *rcpu = NULL;
        uint64_t rangeAddr = [cmd arenaAlloc:8u cpu:&rcpu];
        memset(rcpu, 0, 8u);
        uint8_t *pcpu = NULL;
        uint64_t pAddr = [cmd arenaAlloc:sizeof(NGICBParams) cpu:&pcpu];
        NGICBParams *ip = (NGICBParams *)pcpu;
        NGPipeline *p = cmd.gfxPipeline;
        ip->argsAddr = args.gpuAddress + offset;
        ip->countAddr = countBuf.gpuAddress + countOff;
        ip->rangeAddr = rangeAddr;
        ip->indexBufAddr = indexed ? cmd.ib.gpuAddress : 0ull;
        ip->indexOffset = indexed ? cmd.ibOffset : 0ull;
        ip->stride = stride;
        ip->maxCount = maxCount;
        ip->primType = (uint32_t)p.prim;
        ip->indexType = (indexed && cmd.ibType == VK_INDEX_TYPE_UINT32) ? 1u : 0u;
        ip->sliceBase = sliceBase;
        ip->indexed = indexed ? 1u : 0u;
        ip->rangeCount = 1u;
        uint64_t _p2 = ng_now_ns();
        NGDCPending *e = ng_dc_capture(cmd, icb, rangeAddr, caddr, pAddr, maxCount);
        [cmd.pendingDC addObject:e];
        atomic_fetch_add(&g_dc_ns[0], _p1 - _p0); atomic_fetch_add(&g_dc_ns[1], _p2 - _p1);
        atomic_fetch_add(&g_dc_cnt[0], 1);
    }
}
static int ng_exec_part3(int op, CPU *c) {
    switch (op) {
    case NG_OP_vkCmdBindPipeline: {
        NGCommand *cmd = ng_cmd(A0); uint32_t bp = (uint32_t)A1; NGPipeline *p = NG_OBJ(NGPipeline, A2);
        if (!cmd || !p) { NG_LOG("FATAL vkCmdBindPipeline null"); abort(); }
        if (bp == VK_PIPELINE_BIND_POINT_GRAPHICS) { if (p.kind != 2) { NG_LOG("FATAL graphics bind of kind=%u", p.kind); abort(); } cmd.gfxPipeline = p; }
        else if (bp == VK_PIPELINE_BIND_POINT_COMPUTE) { if (p.kind != 1) { NG_LOG("FATAL compute bind of kind=%u", p.kind); abort(); } cmd.compPipeline = p; }
        else { if (p.kind != 3) { NG_LOG("FATAL ray tracing bind of kind=%u", p.kind); abort(); } cmd.rtPipeline = p; }
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCmdBindDescriptorSets: {
        NGCommand *cmd = ng_cmd(A0); if (!cmd) { NG_LOG("FATAL bind sets null cmd"); abort(); }
        ng_cmd_bind_sets(c, cmd, (uint32_t)A1, A2, (uint32_t)A3, (uint32_t)AN(4), AN(5), (uint32_t)AN(6), AN(7));
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCmdPushConstants: {
        NGCommand *cmd = ng_cmd(A0); uint32_t offset = (uint32_t)A3, size = (uint32_t)AN(4); const void *vals = PTR(AN(5));
        if (!cmd) { NG_LOG("FATAL push constants null cmd"); abort(); }
        if (offset > 4096 || size > 4096 - offset || (size && !vals)) { NG_LOG("FATAL push constants range offset=%u size=%u", offset, size); abort(); }
        if (size) memcpy((uint8_t *)cmd.pushData.mutableBytes + offset, vals, size);
        if (offset + size > cmd.pushHigh) cmd.pushHigh = offset + size;
        cmd.pushVersion++;
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCmdBindVertexBuffers: {
        NGCommand *cmd = ng_cmd(A0); uint32_t first = (uint32_t)A1, n = (uint32_t)A2;
        const VkBuffer *bufs = PTR(A3); const VkDeviceSize *offs = PTR(AN(4));
        if (!cmd) { NG_LOG("FATAL bind vb null cmd"); abort(); }
        for (uint32_t i = 0; i < n; i++) {
            uint32_t bind = first + i;
            if (bind >= 32) break;
            NGBuffer *b = NG_OBJ(NGBuffer, (uint64_t)(uintptr_t)bufs[i]);
            if (!b) continue;
            [cmd useResident:b.mtl];
            cmd->vbBuf[bind] = (__bridge void *)b;
            cmd->vbOff[bind] = offs ? (uint64_t)offs[i] : 0ull;
            cmd->vbMask |= (1u << bind);
            cmd->lastVBAddr[bind] = 0;
        }
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCmdBindIndexBuffer: {
        NGCommand *cmd = ng_cmd(A0); NGBuffer *b = NG_OBJ(NGBuffer, A1); uint64_t off = A2; uint32_t type = (uint32_t)A3;
        if (!cmd || !b) { NG_LOG("FATAL bind index buffer null"); abort(); }
        [cmd useResident:b.mtl];
        cmd.ib = b; cmd.ibOffset = off; cmd.ibType = (VkIndexType)type;
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCmdSetViewport: {
        NGCommand *cmd = ng_cmd(A0); uint32_t first = (uint32_t)A1, count = (uint32_t)A2; const VkViewport *vps = PTR(A3);
        if (!cmd || !count || !vps) return RET(VK_SUCCESS), 1;
        if (first != 0 || count > 1) { NG_LOG("WARN vkCmdSetViewport first=%u count=%u using first", first, count); }
        VkViewport v = vps[0];
        MTLViewport m = {v.x, v.y, v.width, v.height, v.minDepth, v.maxDepth};
        if (v.height < 0) { m.height = -v.height; m.originY = v.y + v.height; }
        cmd.viewport = m; cmd.hasViewport = YES;
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCmdSetScissor: {
        NGCommand *cmd = ng_cmd(A0); uint32_t count = (uint32_t)A2; const VkRect2D *rs = PTR(A3);
        if (!cmd || !count || !rs) return RET(VK_SUCCESS), 1;
        if ((uint32_t)A1 != 0 || count > 1) NG_LOG("WARN vkCmdSetScissor first=%u count=%u using first", (uint32_t)A1, count);
        VkRect2D r = rs[0];
        int64_t x = r.offset.x < 0 ? 0 : r.offset.x, y = r.offset.y < 0 ? 0 : r.offset.y;
        if (r.offset.x < 0) { /* keep width adjusted below */ }
        int64_t w = (int64_t)r.extent.width + (r.offset.x < 0 ? r.offset.x : 0);
        int64_t h = (int64_t)r.extent.height + (r.offset.y < 0 ? r.offset.y : 0);
        if (w < 0) w = 0; if (h < 0) h = 0;
        cmd.scissor = (MTLScissorRect){(NSUInteger)x, (NSUInteger)y, (NSUInteger)w, (NSUInteger)h}; cmd.hasScissor = YES;
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCmdSetDepthBias: {
        NGCommand *cmd = ng_cmd(A0); if (!cmd) return RET(VK_SUCCESS), 1;
        cmd.hasDepthBias = YES; cmd.dbConst = AF(1); cmd.dbClamp = AF(2); cmd.dbSlope = AF(3);
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCmdSetLineWidth: { NGCommand *cmd = ng_cmd(A0); if (cmd) cmd.lineWidth = AF(1); return RET(VK_SUCCESS), 1; }
    case NG_OP_vkCmdSetStencilCompareMask: { NGCommand *cmd = ng_cmd(A0); if (cmd) { cmd.cmpMask = (uint8_t)A2; cmd.hasStencilCmp = YES; } return RET(VK_SUCCESS), 1; }
    case NG_OP_vkCmdSetStencilWriteMask: { NGCommand *cmd = ng_cmd(A0); if (cmd) { cmd.writeMask = (uint8_t)A2; cmd.hasStencilWrite = YES; } return RET(VK_SUCCESS), 1; }
    case NG_OP_vkCmdSetStencilReference: { NGCommand *cmd = ng_cmd(A0); if (cmd) { cmd.stencilRef = (uint8_t)A2; cmd.hasStencilRef = YES; } return RET(VK_SUCCESS), 1; }
    case NG_OP_vkCmdDraw: {
        NGCommand *cmd = ng_cmd(A0);
        ng_do_draw(cmd, (uint32_t)A1, (uint32_t)A2, (uint32_t)A3, (uint32_t)AN(4));
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCmdDrawIndexed: {
        NGCommand *cmd = ng_cmd(A0);
        ng_do_draw_indexed(cmd, (uint32_t)A1, (uint32_t)A2, (uint32_t)A3, (int32_t)AN(4), (uint32_t)AN(5));
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCmdDrawIndirect: {
        NGCommand *cmd = ng_cmd(A0); NGBuffer *b = NG_OBJ(NGBuffer, A1);
        uint64_t off = A2; uint32_t count = (uint32_t)A3, stride = (uint32_t)AN(4);
        ng_do_draw_indirect(cmd, nil, b, off, count, stride ? stride : 16, NO);
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCmdDrawIndexedIndirect: {
        NGCommand *cmd = ng_cmd(A0); NGBuffer *b = NG_OBJ(NGBuffer, A1);
        uint64_t off = A2; uint32_t count = (uint32_t)A3, stride = (uint32_t)AN(4);
        ng_do_draw_indirect(cmd, nil, b, off, count, stride ? stride : 20, YES);
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCmdDrawIndirectCount: {
        NGCommand *cmd = ng_cmd(A0); NGBuffer *args = NG_OBJ(NGBuffer, A1), *cnt = NG_OBJ(NGBuffer, A3);
        ng_do_draw_count(cmd, args, A2, cnt, AN(4), (uint32_t)AN(5), (uint32_t)AN(6) ? (uint32_t)AN(6) : 16, NO);
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCmdDrawIndexedIndirectCount: {
        NGCommand *cmd = ng_cmd(A0); NGBuffer *args = NG_OBJ(NGBuffer, A1), *cnt = NG_OBJ(NGBuffer, A3);
        ng_do_draw_count(cmd, args, A2, cnt, AN(4), (uint32_t)AN(5), (uint32_t)AN(6) ? (uint32_t)AN(6) : 20, YES);
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCmdDispatch: {
        NGCommand *cmd = ng_cmd(A0); uint32_t gx = (uint32_t)A1, gy = (uint32_t)A2, gz = (uint32_t)A3;
        if (!gx || !gy || !gz) return RET(VK_SUCCESS), 1;
        atomic_fetch_add(&g_st_dispatch, 1);
        if (!ng_prepare_compute_dispatch(cmd)) return RET(VK_ERROR_UNKNOWN), 1;
        NGShaderInfo *si = cmd.compPipeline.csi;
        id<MTL4ComputeCommandEncoder> enc = cmd.computeEnc;
        MTLSize tg = MTLSizeMake(si->_wg[0], si->_wg[1], si->_wg[2]);
        NG_TR("DISPATCH pipe=%p csi=%016llx groups=%u,%u,%u tg=%lu,%lu,%lu", cmd.compPipeline, (unsigned long long)si.hash64, gx, gy, gz, (unsigned long)tg.width, (unsigned long)tg.height, (unsigned long)tg.depth);
        { static int dst = -1; if (dst < 0) { const char *v = getenv("MT8_DISPATCH_STAT"); dst = (v && *v) ? 1 : 0; } if (dst) ng_dstat_add(si.hash64, (uint64_t)gx * (uint64_t)gy * (uint64_t)gz); }
        if (si.hash64 == 0x2a3f3e9663df09b2ULL) {
            atomic_fetch_add(&g_dbg_63_disp, 1);
            static _Atomic int h63log; int hl = atomic_fetch_add(&h63log, 1) < 8;
            if (hl) NG_LOG("HOT63 direct groups=%u,%u,%u tg=%lu,%lu,%lu", gx, gy, gz, (unsigned long)tg.width, (unsigned long)tg.height, (unsigned long)tg.depth);
        }
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz) threadsPerThreadgroup:tg];
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCmdDispatchIndirect: {
        NGCommand *cmd = ng_cmd(A0); NGBuffer *b = NG_OBJ(NGBuffer, A1); uint64_t off = A2;
        if (!b) { NG_LOG("FATAL dispatch indirect null buffer"); abort(); }
        ng_mark_buffer_resident(cmd, b);
        if (!ng_prepare_compute_dispatch(cmd)) return RET(VK_ERROR_UNKNOWN), 1;
        NGShaderInfo *si = cmd.compPipeline.csi;
        id<MTL4ComputeCommandEncoder> enc = cmd.computeEnc;
        NG_TR("DISPATCHIND pipe=%p csi=%016llx off=%llu", cmd.compPipeline, (unsigned long long)si.hash64, (unsigned long long)off);
        if (si.hash64 == 0x2a3f3e9663df09b2ULL) {
            atomic_fetch_add(&g_dbg_63_ind, 1);
            static _Atomic int h63ilog; int hl = atomic_fetch_add(&h63ilog, 1) < 8;
            if (hl) { uint32_t gd[3] = {0,0,0}; uint64_t boff = b.mtlOffset + off; if (b.mtl && boff + 12 <= b.mtl.length) memcpy(gd, (const uint8_t *)b.mtl.contents + boff, 12); NG_LOG("HOT63 indirect groups(last frame)=%u,%u,%u off=%llu tg=%u,%u,%u", gd[0], gd[1], gd[2], (unsigned long long)off, si->_wg[0], si->_wg[1], si->_wg[2]); }
        }
        [enc dispatchThreadgroupsWithIndirectBuffer:b.gpuAddress + off threadsPerThreadgroup:MTLSizeMake(si->_wg[0], si->_wg[1], si->_wg[2])];
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCmdDispatchBase: {
        uint32_t baseX = (uint32_t)A1, baseY = (uint32_t)A2, baseZ = (uint32_t)A3;
        if (baseX || baseY || baseZ) { NG_LOG("UNIMPLEMENTED vkCmdDispatchBase nonzero base (%u,%u,%u)", baseX, baseY, baseZ); return 0; }
        NGCommand *cmd = ng_cmd(A0); uint32_t gx = (uint32_t)AN(4), gy = (uint32_t)AN(5), gz = (uint32_t)AN(6);
        if (!gx || !gy || !gz) return RET(VK_SUCCESS), 1;
        if (!ng_prepare_compute_dispatch(cmd)) return RET(VK_ERROR_UNKNOWN), 1;
        NGShaderInfo *si = cmd.compPipeline.csi;
        [cmd.computeEnc dispatchThreadgroups:MTLSizeMake(gx, gy, gz) threadsPerThreadgroup:MTLSizeMake(si->_wg[0], si->_wg[1], si->_wg[2])];
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCmdBeginRendering: case NG_OP_vkCmdBeginRenderingKHR: {
        NGCommand *cmd = ng_cmd(A0); const VkRenderingInfo *ri = PTR(A1);
        if (!cmd || !ri) { NG_LOG("FATAL vkCmdBeginRendering null"); abort(); }
        if (ri->viewMask) NG_LOG("WARN vkCmdBeginRendering viewMask=0x%x unsupported", ri->viewMask);
        ng_begin_dynamic_rendering(cmd, ri);
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCmdEndRendering: case NG_OP_vkCmdEndRenderingKHR: {
        NGCommand *cmd = ng_cmd(A0);
        if (cmd && cmd.pendingDC.count) ng_dc_flush(cmd);
        if (cmd && cmd.renderEnc) { [cmd.renderEnc endEncoding]; cmd.renderEnc = nil; cmd.pass = nil; cmd.passOpen = NO; }
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCmdBeginRenderPass: {
        NGCommand *cmd = ng_cmd(A0); const VkRenderPassBeginInfo *bi = PTR(A1); uint32_t contents = (uint32_t)A2;
        if (!cmd || !bi) { NG_LOG("FATAL vkCmdBeginRenderPass null"); abort(); }
        if (contents != VK_SUBPASS_CONTENTS_INLINE) { NG_LOG("FATAL vkCmdBeginRenderPass non-inline contents=%u", contents); abort(); }
        ng_begin_legacy_renderpass(cmd, bi);
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCmdEndRenderPass: {
        NGCommand *cmd = ng_cmd(A0);
        if (cmd && cmd.pendingDC.count) ng_dc_flush(cmd);
        if (cmd && cmd.renderEnc) { [cmd.renderEnc endEncoding]; cmd.renderEnc = nil; cmd.pass = nil; cmd.passOpen = NO; }
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCmdPipelineBarrier: case NG_OP_vkCmdPipelineBarrier2: case NG_OP_vkCmdPipelineBarrier2KHR: {
        NGCommand *cmd = ng_cmd(A0); if (!cmd) return RET(VK_SUCCESS), 1;
        ng_cmd_barrier_now(cmd);
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCmdFillBuffer: {
        NGCommand *cmd = ng_cmd(A0); NGBuffer *dst = NG_OBJ(NGBuffer, A1); uint64_t off = A2, size = A3; uint32_t val = (uint32_t)AN(4);
        if (size == VK_WHOLE_SIZE) size = dst.size - off;
        if (!cmd || !dst || off > dst.size || size > dst.size - off) { NG_LOG("FATAL vkCmdFillBuffer invalid range"); abort(); }
        ng_mark_buffer_resident(cmd, dst);
        if (size) ng_mark_gpu_write_range(dst.gpuAddress + off, size);
        if ((off & 3) || (size & 3)) { NG_LOG("WARN vkCmdFillBuffer misaligned off=%llu size=%llu", (unsigned long long)off, (unsigned long long)size); }
        ng_fill_pattern(cmd, dst, off, size, val);
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCmdCopyBuffer: {
        NGCommand *cmd = ng_cmd(A0); NGBuffer *src = NG_OBJ(NGBuffer, A1), *dst = NG_OBJ(NGBuffer, A2);
        uint32_t n = (uint32_t)A3; const VkBufferCopy *regs = PTR(AN(4));
        if (!cmd || !src || !dst || !regs) { NG_LOG("FATAL vkCmdCopyBuffer null"); abort(); }
        ng_mark_buffer_resident(cmd, src); ng_mark_buffer_resident(cmd, dst);
        id<MTL4ComputeCommandEncoder> enc = ng_ensure_compute_tag(cmd, 0x23);
        cmd->encWritesDirty = YES;
        for (uint32_t i = 0; i < n; i++) {
            const VkBufferCopy *r = &regs[i];
            atomic_fetch_add(&g_cp_buf_calls, 1); atomic_fetch_add(&g_cp_buf_bytes, r->size);
            if (!r->size) continue;
            if (src.mtlOffset + r->srcOffset + r->size > src.mtl.length || dst.mtlOffset + r->dstOffset + r->size > dst.mtl.length) { NG_LOG("FATAL vkCmdCopyBuffer range out of bounds"); abort(); }
            if (r->dstOffset <= dst.size && r->size <= dst.size - r->dstOffset) ng_mark_gpu_write_range(dst.gpuAddress + r->dstOffset, r->size);
            [enc copyFromBuffer:src.mtl sourceOffset:(NSUInteger)(src.mtlOffset + r->srcOffset) toBuffer:dst.mtl destinationOffset:(NSUInteger)(dst.mtlOffset + r->dstOffset) size:(NSUInteger)r->size];
        }
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCmdCopyBufferToImage: { ng_cmd_buffer_image_copy_args(1, A0, A1, A2, (uint32_t)AN(4), PTR(AN(5))); return RET(VK_SUCCESS), 1; }
    case NG_OP_vkCmdCopyImageToBuffer: { ng_cmd_buffer_image_copy_args(0, A0, A3, A1, (uint32_t)AN(4), PTR(AN(5))); return RET(VK_SUCCESS), 1; }
    case NG_OP_vkCmdCopyImage: {
        NGCommand *cmd = ng_cmd(A0); NGImage *src = NG_OBJ(NGImage, A1), *dst = NG_OBJ(NGImage, A3);
        if (0 && ng_tr()) NG_TR("COPYIMG src=%p fmt=%d %lux%lu dst=%p fmt=%d %lux%lu n=%u", src?(__bridge void*)src.mtl:NULL, src?(int)src.ci.format:-1, src?(unsigned long)src.mtl.width:0ul, src?(unsigned long)src.mtl.height:0ul, dst?(__bridge void*)dst.mtl:NULL, dst?(int)dst.ci.format:-1, dst?(unsigned long)dst.mtl.width:0ul, dst?(unsigned long)dst.mtl.height:0ul, (uint32_t)AN(5));
        uint32_t n = (uint32_t)AN(5); const VkImageCopy *regs = PTR(AN(6));
        if (!cmd || !src || !dst || !regs || !src.mtl || !dst.mtl) { NG_LOG("FATAL vkCmdCopyImage null"); abort(); }
        ng_mark_image_resident(cmd, src); ng_mark_image_resident(cmd, dst);
        cmd->encWritesDirty = YES;
        for (uint32_t i = 0; i < n; i++) {
            const VkImageCopy *r = &regs[i];
            if (!r->extent.width || !r->extent.height || !r->extent.depth) continue;
            ng_image_note_mips(src, r->srcSubresource.mipLevel, 1u);
            ng_image_note_mips(dst, r->dstSubresource.mipLevel, 1u);
            MTLSize size = MTLSizeMake(r->extent.width, r->extent.height, r->extent.depth);
            if (r->srcSubresource.layerCount > 1 && r->extent.depth == 1) {
                for (uint32_t l = 0; l < r->srcSubresource.layerCount; l++)
                    ng_copy_tex_region(cmd, src.mtl, dst.mtl, r->srcSubresource.baseArrayLayer + l, r->srcSubresource.mipLevel,
                        MTLOriginMake((NSUInteger)MAX(0, r->srcOffset.x), (NSUInteger)MAX(0, r->srcOffset.y), (NSUInteger)MAX(0, r->srcOffset.z)), size,
                        r->dstSubresource.baseArrayLayer + l, r->dstSubresource.mipLevel,
                        MTLOriginMake((NSUInteger)MAX(0, r->dstOffset.x), (NSUInteger)MAX(0, r->dstOffset.y), (NSUInteger)MAX(0, r->dstOffset.z)), "vkCmdCopyImage");
            } else {
                ng_copy_tex_region(cmd, src.mtl, dst.mtl, r->srcSubresource.baseArrayLayer, r->srcSubresource.mipLevel,
                    MTLOriginMake((NSUInteger)MAX(0, r->srcOffset.x), (NSUInteger)MAX(0, r->srcOffset.y), (NSUInteger)MAX(0, r->srcOffset.z)), size,
                    r->dstSubresource.baseArrayLayer, r->dstSubresource.mipLevel,
                    MTLOriginMake((NSUInteger)MAX(0, r->dstOffset.x), (NSUInteger)MAX(0, r->dstOffset.y), (NSUInteger)MAX(0, r->dstOffset.z)), "vkCmdCopyImage");
            }
        }
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCmdBlitImage: {
        NGCommand *cmd = ng_cmd(A0); NGImage *src = NG_OBJ(NGImage, A1), *dst = NG_OBJ(NGImage, A3);
        uint32_t n = (uint32_t)AN(5); const VkImageBlit *regs = PTR(AN(6));
        if (!cmd || !src || !dst || !regs || !src.mtl || !dst.mtl) { NG_LOG("FATAL vkCmdBlitImage null"); abort(); }
        ng_mark_image_resident(cmd, src); ng_mark_image_resident(cmd, dst);
        for (uint32_t i = 0; i < n; i++) {
            const VkImageBlit *r = &regs[i];
            int32_t sx0 = MIN(r->srcOffsets[0].x, r->srcOffsets[1].x), sx1 = MAX(r->srcOffsets[0].x, r->srcOffsets[1].x);
            int32_t sy0 = MIN(r->srcOffsets[0].y, r->srcOffsets[1].y), sy1 = MAX(r->srcOffsets[0].y, r->srcOffsets[1].y);
            int32_t sz0 = MIN(r->srcOffsets[0].z, r->srcOffsets[1].z), sz1 = MAX(r->srcOffsets[0].z, r->srcOffsets[1].z);
            int32_t dx0 = MIN(r->dstOffsets[0].x, r->dstOffsets[1].x), dx1 = MAX(r->dstOffsets[0].x, r->dstOffsets[1].x);
            int32_t dy0 = MIN(r->dstOffsets[0].y, r->dstOffsets[1].y), dy1 = MAX(r->dstOffsets[0].y, r->dstOffsets[1].y);
            int32_t dz0 = MIN(r->dstOffsets[0].z, r->dstOffsets[1].z), dz1 = MAX(r->dstOffsets[0].z, r->dstOffsets[1].z);
            ng_image_note_mips(src, r->srcSubresource.mipLevel, 1u);
            ng_image_note_mips(dst, r->dstSubresource.mipLevel, 1u);
            MTLSize ss = MTLSizeMake((NSUInteger)(sx1 - sx0), (NSUInteger)(sy1 - sy0), (NSUInteger)MAX(1, sz1 - sz0));
            MTLSize ds = MTLSizeMake((NSUInteger)(dx1 - dx0), (NSUInteger)(dy1 - dy0), (NSUInteger)MAX(1, dz1 - dz0));
            if (ss.width == ds.width && ss.height == ds.height && ss.depth == ds.depth && src.mtl.pixelFormat == dst.mtl.pixelFormat) {
                ng_copy_tex_region(cmd, src.mtl, dst.mtl, r->srcSubresource.baseArrayLayer, r->srcSubresource.mipLevel,
                    MTLOriginMake((NSUInteger)MAX(0, sx0), (NSUInteger)MAX(0, sy0), (NSUInteger)MAX(0, sz0)), ss,
                    r->dstSubresource.baseArrayLayer, r->dstSubresource.mipLevel,
                    MTLOriginMake((NSUInteger)MAX(0, dx0), (NSUInteger)MAX(0, dy0), (NSUInteger)MAX(0, dz0)), "vkCmdBlitImage");
            } else {
                NG_LOG("UNIMPLEMENTED vkCmdBlitImage scaled/filtered blit src %dx%dx%d -> dst %dx%dx%d fmt %d/%d filter=%d", sx1-sx0, sy1-sy0, sz1-sz0, dx1-dx0, dy1-dy0, dz1-dz0, (int)src.ci.format, (int)dst.ci.format, (int)(uintptr_t)AN(7));
                return 0;
            }
        }
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCmdClearColorImage: {
        NGCommand *cmd = ng_cmd(A0); NGImage *im = NG_OBJ(NGImage, A1); const VkClearColorValue *cv = PTR(A3); uint32_t n = (uint32_t)AN(4); const VkImageSubresourceRange *rs = PTR(AN(5));
        if (!cmd || !im || !cv || !rs) { NG_LOG("FATAL vkCmdClearColorImage null"); abort(); }
        for (uint32_t i = 0; i < n; i++) ng_clear_color_image(cmd, im, cv, &rs[i]);
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCmdClearAttachments: {
        NGCommand *cmd = ng_cmd(A0);
        ng_cmd_clear_attachments(cmd, (uint32_t)A1, PTR(A2), (uint32_t)A3, PTR(AN(4)));
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCreateEvent: {
        VkEvent *out = PTR(A3); if (out) *out = 0;
        NGEvent *e = [NGEvent new]; if (out) *out = (VkEvent)(uintptr_t)ng_tok(e); return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkDestroyEvent: { NG_TAKE(NGEvent, A1); return RET(VK_SUCCESS), 1; }
    case NG_OP_vkResetEvent: { NGEvent *e = NG_OBJ(NGEvent, A1); if (e) e.signaled = NO; return RET(VK_SUCCESS), 1; }
    case NG_OP_vkGetEventStatus: { NGEvent *e = NG_OBJ(NGEvent, A1); if (!e) return RET(VK_ERROR_INITIALIZATION_FAILED), 1; return RET(e.signaled ? VK_EVENT_SET : VK_EVENT_RESET), 1; }
    case NG_OP_vkCmdSetEvent: { NGEvent *e = NG_OBJ(NGEvent, A1); if (e) e.signaled = YES; return RET(VK_SUCCESS), 1; }
    case NG_OP_vkCmdResetEvent: { NGEvent *e = NG_OBJ(NGEvent, A1); if (e) e.signaled = NO; return RET(VK_SUCCESS), 1; }
    case NG_OP_vkCmdWaitEvents: {
        NGCommand *cmd = ng_cmd(A0); if (cmd) ng_cmd_barrier_now(cmd);
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCreateQueryPool: {
        const VkQueryPoolCreateInfo *ci = PTR(A1); VkQueryPool *out = PTR(A3); if (out) *out = 0;
        if (!ci || !out || !ci->queryCount) { NG_LOG("FATAL vkCreateQueryPool invalid"); abort(); }
        NGQueryPool *p = [NGQueryPool new]; p.device = g_ng_dev; p.count = ci->queryCount; p.queryType = ci->queryType;
        p.written = [NSMutableData dataWithLength:ci->queryCount]; p.available = [NSMutableData dataWithLength:ci->queryCount];
        p.gpuWritten = [NSMutableData dataWithLength:ci->queryCount];
        p.gpuComplete = [NSMutableData dataWithLength:ci->queryCount];
        p.gpuSourceEpoch = [NSMutableData dataWithLength:(NSUInteger)ci->queryCount * sizeof(uint64_t)];
        p.gpuSourceToken = [NSMutableData dataWithLength:(NSUInteger)ci->queryCount * sizeof(uint64_t)];
        p.results = [NSMutableData dataWithLength:(NSUInteger)ci->queryCount * sizeof(uint64_t)];
        if (ci->queryType == VK_QUERY_TYPE_TIMESTAMP) {
            MTL4CounterHeapDescriptor *d = [MTL4CounterHeapDescriptor new]; d.type = MTL4CounterHeapTypeTimestamp; d.count = ci->queryCount;
            NSError *err = nil;
            p.heap = [g_ng_dev.dev newCounterHeapWithDescriptor:d error:&err];
            if (!p.heap) { NG_LOG("FATAL newCounterHeapWithDescriptor count=%u: %s", ci->queryCount, err.localizedDescription.UTF8String ?: "?"); abort(); }
        } else {
            NG_LOG("query pool type=%u count=%u (host/shared result storage)", ci->queryType, ci->queryCount);
            if (ci->queryType == VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR) {
                p.gpuResults = [g_ng_dev.dev newBufferWithLength:(NSUInteger)MAX(ci->queryCount, 1u) * sizeof(uint64_t)
                                                        options:MTLResourceStorageModeShared | MTLResourceCPUCacheModeDefaultCache | MTLResourceHazardTrackingModeUntracked];
                if (!p.gpuResults) { NG_LOG("FATAL compacted-size query pool buffer alloc count=%u", ci->queryCount); abort(); }
                [g_ng_dev useResident:(id<MTLAllocation>)p.gpuResults];
            }
        }
        *out = (VkQueryPool)(uintptr_t)ng_tok(p); return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkDestroyQueryPool: { NG_TAKE(NGQueryPool, A1); return RET(VK_SUCCESS), 1; }
    case NG_OP_vkCmdResetQueryPool: {
        NGQueryPool *p = NG_OBJ(NGQueryPool, A1); uint32_t first = (uint32_t)A2, count = (uint32_t)A3;
        if (!p || first > p.count || count > p.count - first) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        if (count) { memset((uint8_t *)p.written.mutableBytes + first, 0, count); memset((uint8_t *)p.available.mutableBytes + first, 0, count); if (p.gpuWritten) memset((uint8_t *)p.gpuWritten.mutableBytes + first, 0, count); if (p.gpuComplete) memset((uint8_t *)p.gpuComplete.mutableBytes + first, 0, count); }
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCmdWriteTimestamp: case NG_OP_vkCmdWriteTimestamp2KHR: {
        NGCommand *cmd = ng_cmd(A0); NGQueryPool *p = NG_OBJ(NGQueryPool, A2); uint32_t index = (uint32_t)A3;
        if (!cmd || !p || !p.heap || index >= p.count) { NG_LOG("FATAL vkCmdWriteTimestamp invalid cmd=%p pool=%p idx=%u", cmd, p, index); abort(); }
        if (cmd.pendingDC.count) ng_dc_flush(cmd);
        if (cmd.renderEnc) [cmd.renderEnc writeTimestampWithGranularity:MTL4TimestampGranularityRelaxed afterStage:MTLRenderStageFragment intoHeap:p.heap atIndex:index];
        else if (cmd.computeEnc) [cmd.computeEnc writeTimestampWithGranularity:MTL4TimestampGranularityRelaxed intoHeap:p.heap atIndex:index];
        else [cmd.cb writeTimestampIntoHeap:p.heap atIndex:index];
        ((uint8_t *)p.written.mutableBytes)[index] = 1;
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkGetQueryPoolResults: {
        NGQueryPool *p = NG_OBJ(NGQueryPool, A1); uint32_t first = (uint32_t)A2, count = (uint32_t)A3;
        size_t dataSize = (size_t)AN(4); void *data = PTR(AN(5)); uint64_t stride = AN(6); uint32_t flags = (uint32_t)AN(7);
        if (!p || first > p.count || count > p.count - first || (count && !data)) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        size_t width = (flags & VK_QUERY_RESULT_64_BIT) ? 8 : 4;
        if (!p.heap) {
            size_t need0 = stride ? (count ? (size_t)(count - 1) * stride + width + ((flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) ? width : 0) : 0) : 0;
            if (count && dataSize < need0) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
            BOOL anyGpu = NO, waitFlag = (flags & VK_QUERY_RESULT_WAIT_BIT) != 0;
            uint64_t qr = 0, pendingBefore = 0, pendingAfter = 0;
            BOOL drained = NO;
            const uint8_t *gwAll = p.gpuWritten ? (const uint8_t *)p.gpuWritten.bytes : NULL;
            if (gwAll) for (uint32_t i = 0; i < count; i++) if (gwAll[first + i]) { anyGpu = YES; break; }
            if (anyGpu && g_ng_dev) {
                qr = atomic_fetch_add(&g_qpoolGpuReadOps, 1) + 1;
                [g_ng_dev.inflightCond lock]; pendingBefore = (uint64_t)g_ng_dev.pendingBatches.count; [g_ng_dev.inflightCond unlock];
                const uint8_t *gcAll = p.gpuComplete ? (const uint8_t *)p.gpuComplete.bytes : NULL;
                uint32_t incomplete = 0;
                for (uint32_t i = 0; i < count; i++) if (gwAll[first + i] && (!gcAll || !gcAll[first + i])) incomplete++;
                if (incomplete && waitFlag) {
                    ng_drain_submits(g_ng_dev, 2.0);
                    drained = YES;
                    atomic_fetch_add(&g_qpoolDrains, 1);
                }
                [g_ng_dev.inflightCond lock]; pendingAfter = (uint64_t)g_ng_dev.pendingBatches.count; [g_ng_dev.inflightCond unlock];
            }
            VkResult overall = VK_SUCCESS;
            const uint8_t *written = p.written ? (const uint8_t *)p.written.bytes + first : NULL;
            const uint8_t *gw = p.gpuWritten ? (const uint8_t *)p.gpuWritten.bytes + first : NULL;
            const uint8_t *gc = p.gpuComplete ? (const uint8_t *)p.gpuComplete.bytes + first : NULL;
            const uint64_t *gr = p.gpuResults ? (const uint64_t *)p.gpuResults.contents : NULL;
            const uint64_t *ge = p.gpuSourceEpoch ? (const uint64_t *)p.gpuSourceEpoch.bytes + first : NULL;
            const uint64_t *gt = p.gpuSourceToken ? (const uint64_t *)p.gpuSourceToken.bytes + first : NULL;
            uint64_t readySlots = 0, unreadySlots = 0, staleSlots = 0;
            for (uint32_t i = 0; i < count; i++) {
                uint8_t *dst = (uint8_t *)data + (stride ? (size_t)i * stride : (size_t)i * (width + ((flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) ? width : 0)));
                uint64_t val = 0, ready = 0;
                if (gw && gw[i]) {
                    BOOL complete = (gc && gc[i]) ? YES : NO;
                    BOOL stale = NO;
                    if (complete) {
                        uint64_t tok = gt ? gt[i] : 0, epv = ge ? ge[i] : 0;
                        if (!tok) stale = YES;
                        else {
                            [g_ngResLock lock];
                            id o = g_ngAccelByToken ? g_ngAccelByToken[@(tok)] : nil;
                            if (![o isKindOfClass:[NGAccel class]] || ((NGAccel *)o).contentEpoch != epv) stale = YES;
                            [g_ngResLock unlock];
                        }
                    }
                    if (complete && !stale) { val = gr ? gr[first + i] : 0; ready = 1; readySlots++; }
                    else { val = 0; ready = 0; unreadySlots++; if (complete && stale) staleSlots++; }
                } else {
                    val = ((const uint64_t *)p.results.bytes)[first + i];
                    ready = (written && !written[i]) ? 0 : 1;
                }
                if (!ready && !(flags & VK_QUERY_RESULT_PARTIAL_BIT)) overall = VK_NOT_READY;
                memcpy(dst, &val, width);
                if (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) memcpy(dst + width, &ready, width);
            }
            if (anyGpu && (qr <= 12 || (qr % 1024) == 0))
                NG_LOG("QPOOLREAD n=%llu first=%u count=%u wait=%d partial=%d pendingBefore=%llu pendingAfter=%llu drained=%d ready=%llu unready=%llu stale=%llu v0=%llu",
                       (unsigned long long)qr, first, count, waitFlag ? 1 : 0,
                       (flags & VK_QUERY_RESULT_PARTIAL_BIT) ? 1 : 0, (unsigned long long)pendingBefore,
                       (unsigned long long)pendingAfter, drained ? 1 : 0, (unsigned long long)readySlots,
                       (unsigned long long)unreadySlots, (unsigned long long)staleSlots,
                       (unsigned long long)(gr ? gr[first] : 0));
            return RET(overall), 1;
        }
        size_t need = stride ? (size_t)(count - 1) * stride + width + ((flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) ? width : 0) : 0;
        if (dataSize < need) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        NSData *resolved = count ? [p.heap resolveCounterRange:NSMakeRange(first, count)] : [NSData data];
        if (count && resolved.length < count * sizeof(MTL4TimestampHeapEntry)) { NG_LOG("FATAL resolveCounterRange short %lu", (unsigned long)resolved.length); abort(); }
        const MTL4TimestampHeapEntry *entries = (const MTL4TimestampHeapEntry *)resolved.bytes;
        VkResult overall = VK_SUCCESS;
        const uint8_t *written = (const uint8_t *)p.written.bytes + first;
        for (uint32_t i = 0; i < count; i++) {
            uint8_t *dst = (uint8_t *)data + (stride ? (size_t)i * stride : (size_t)i * (width + ((flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) ? width : 0)));
            uint64_t ready = written[i] ? 1 : 0;
            if (ready) { uint64_t ts = entries[i].timestamp; memcpy(dst, &ts, width); }
            else { memset(dst, 0, width); if (!(flags & VK_QUERY_RESULT_PARTIAL_BIT)) overall = VK_NOT_READY; }
            if (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) memcpy(dst + width, &ready, width);
        }
        if (flags & VK_QUERY_RESULT_WAIT_BIT) { memset(p.available.mutableBytes, 1, p.available.length); }
        return RET(overall), 1;
    }
    case NG_OP_vkCmdCopyQueryPoolResults: {
        NGCommand *cmd = ng_cmd(A0); NGQueryPool *p = NG_OBJ(NGQueryPool, A1); uint32_t first = (uint32_t)A2, count = (uint32_t)A3;
        NGBuffer *dst = NG_OBJ(NGBuffer, AN(4)); uint64_t dstOff = AN(5), stride = AN(6); uint32_t flags = (uint32_t)AN(7);
        if (!cmd || !p || !dst || first > p.count || count > p.count - first) { NG_LOG("FATAL vkCmdCopyQueryPoolResults invalid"); abort(); }
        ng_mark_buffer_resident(cmd, dst);
        if (!p.heap) {
            const uint8_t *gw = p.gpuWritten ? (const uint8_t *)p.gpuWritten.bytes + first : NULL;
            BOOL anyGpu = NO;
            for (uint32_t i = 0; i < count; i++) if (gw && gw[i]) { anyGpu = YES; break; }
            size_t w0 = (flags & VK_QUERY_RESULT_64_BIT) ? 8 : 4;
            if (!anyGpu) { uint8_t *base0 = (uint8_t *)dst.mtl.contents + (dst.mtlOffset) + dstOff; for (uint32_t i = 0; i < count; i++) { uint64_t val = ((const uint64_t *)p.results.bytes)[first + i]; memcpy(base0 + (stride ? (size_t)i * stride : (size_t)i * w0), &val, w0); } return RET(VK_SUCCESS), 1; }
            id<MTL4ComputeCommandEncoder> enc = ng_ensure_compute_tag(cmd, 0x26);
            [enc barrierAfterEncoderStages:(MTLStageAccelerationStructure | MTLStageDispatch | MTLStageBlit) beforeEncoderStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
            [cmd useResident:(id<MTLAllocation>)p.gpuResults];
            for (uint32_t i = 0; i < count; i++) {
                if (!(gw && gw[i])) continue;
                [enc copyFromBuffer:p.gpuResults sourceOffset:(NSUInteger)((first + i) * 8) toBuffer:dst.mtl destinationOffset:(NSUInteger)(dst.mtlOffset + dstOff + (stride ? (size_t)i * stride : (size_t)i * w0)) size:w0];
            }
            cmd->encWritesDirty = YES;
            ng_mark_gpu_write_range(dst.gpuAddress, dst.size);
            return RET(VK_SUCCESS), 1;
        }
        // Execute on host after the submit that owns this command buffer completes. Our queue submits are synchronous and all
        // memory is shared, so resolve here lazily into the buffer by recording a block executed right after GPU wait.
        NSData *resolved = count ? [p.heap resolveCounterRange:NSMakeRange(first, count)] : [NSData data];
        if (count && resolved.length < count * sizeof(MTL4TimestampHeapEntry)) { NG_LOG("FATAL resolve short in copy"); abort(); }
        const MTL4TimestampHeapEntry *entries = (const MTL4TimestampHeapEntry *)resolved.bytes;
        const uint8_t *written = (const uint8_t *)p.written.bytes + first;
        uint8_t *base = (uint8_t *)dst.mtl.contents + (dst.gpuAddress - dst.mtl.gpuAddress) + dstOff;
        size_t width = (flags & VK_QUERY_RESULT_64_BIT) ? 8 : 4;
        for (uint32_t i = 0; i < count; i++) {
            uint8_t *d = base + (stride ? (size_t)i * stride : (size_t)i * width);
            uint64_t ts = written[i] ? entries[i].timestamp : 0; memcpy(d, &ts, width);
        }
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkGetDeviceBufferMemoryRequirements: {
        const VkDeviceBufferMemoryRequirements *info = PTR(A1); VkMemoryRequirements2 *out = PTR(A2);
        if (!info || !out || !info->pCreateInfo) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        VkMemoryRequirements *r = &out->memoryRequirements; memset(r, 0, sizeof *r);
        r->size = MAX(info->pCreateInfo->size, 1ull); r->alignment = 256; r->memoryTypeBits = 3;
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkGetDeviceImageMemoryRequirements: {
        const VkDeviceImageMemoryRequirements *info = PTR(A1); VkMemoryRequirements2 *out = PTR(A2);
        if (!info || !out || !info->pCreateInfo) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        VkMemoryRequirements *r = &out->memoryRequirements; memset(r, 0, sizeof *r);
        VkImageCreateInfo ci = *info->pCreateInfo; MTLTextureDescriptor *td = ng_texture_desc(&ci);
        MTLSizeAndAlign sa = [g_ng_dev.dev heapTextureSizeAndAlignWithDescriptor:td];
        r->size = sa.size ? sa.size : 256; r->alignment = sa.align ? sa.align : 256; r->memoryTypeBits = 3;
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkGetImageSparseMemoryRequirements: { if (PTR(A2)) wr32(A2, 0); return RET(VK_SUCCESS), 1; }
    case NG_OP_vkGetImageSparseMemoryRequirements2: case NG_OP_vkGetImageSparseMemoryRequirements2KHR: { if (PTR(A2)) wr32(A2, 0); return RET(VK_SUCCESS), 1; }
    default: break;
    }
    return 37;
    (void)c;
}

static int ng_exec_rt(int op, CPU *c) {
    switch (op) {
    case NG_OP_vkGetAccelerationStructureBuildSizesKHR: {
        const VkAccelerationStructureBuildGeometryInfoKHR *bi = PTR(A2);
        const uint32_t *maxp = PTR(A3);
        VkAccelerationStructureBuildSizesInfoKHR *out = PTR(AN(4));
        if (!bi || !out) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        out->accelerationStructureSize = 0; out->updateScratchSize = 0; out->buildScratchSize = 0;
        if (!g_ng_dev || !g_ng_dev.rtCtx) return RET(VK_SUCCESS), 1;
        uint32_t buildType = (uint32_t)A1;
        if (buildType == VK_ACCELERATION_STRUCTURE_BUILD_TYPE_HOST_KHR) return RET(VK_SUCCESS), 1;
        MT8RTBuildSizes sizes; memset(&sizes, 0, sizeof sizes);
        char err[512] = {0}; int rc = 0;
        if (bi->type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR) {
            uint32_t maxInst = maxp ? maxp[0] : 0;
            uint32_t n = MAX(maxInst, 1u);
            MT8RTLASDesc ld; memset(&ld, 0, sizeof ld);
            ld.struct_size = sizeof ld;
            ld.flags = ng_rt_usage_from_vk(bi->flags);
            ld.instance_descriptor_type = MT8_RT_INSTANCE_INDIRECT;
            ld.instance_count = n;
            ld.instance_descriptor_address = g_ng_dev.dummyMetaAddress;
            ld.instance_descriptor_length = (uint64_t)n * 72ull;
            ld.instance_descriptor_stride = 72;
            ld.matrix_layout = MT8_RT_MATRIX_COLUMN_MAJOR;
            rc = mt8_rt_tlas_sizes(g_ng_dev.rtCtx, &ld, &sizes, err, sizeof err);
        } else {
            MT8RTBLASDesc bd; void *tris = NULL, *boxes = NULL;
            if (!ng_rt_fill_blas_desc(NULL, bi, NULL, maxp, &bd, &tris, &boxes)) {
                free(tris); free(boxes); return RET(VK_SUCCESS), 1;
            }
            rc = mt8_rt_blas_sizes(g_ng_dev.rtCtx, &bd, &sizes, err, sizeof err);
            free(tris); free(boxes);
        }
        if (rc != MT8_RT_OK) { NG_LOG("FATAL GetAccelerationStructureBuildSizes rc=%d: %s (type=%d gc=%u)", rc, err, (int)bi->type, bi->geometryCount); abort(); }
        out->accelerationStructureSize = MAX(sizes.acceleration_structure_size, 256ull);
        out->buildScratchSize = MAX(sizes.build_scratch_size, 256ull);
        out->updateScratchSize = MAX(MAX(sizes.build_scratch_size, sizes.refit_scratch_size), 256ull);
        static _Atomic int slog;
        if (atomic_fetch_add(&slog, 1) < 8) NG_LOG("AS sizes type=%d gc=%u -> as=%llu build=%llu update=%llu", (int)bi->type, bi->geometryCount,
            (unsigned long long)out->accelerationStructureSize, (unsigned long long)out->buildScratchSize, (unsigned long long)out->updateScratchSize);
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCreateAccelerationStructureKHR: {
        const VkAccelerationStructureCreateInfoKHR *ci = PTR(A1);
        VkAccelerationStructureKHR *out = PTR(A3);
        if (out) *out = 0;
        if (!ci || !out) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        NGAccel *a = [NGAccel new];
        a.device = g_ng_dev; a.type = ci->type; a.size = ci->size; a.aux = [NSMutableArray new];
        uint64_t tok = 0;
        [g_ngResLock lock];
        if (!g_ngAccelByToken) g_ngAccelByToken = [NSMutableDictionary new];
        tok = g_ngNextAccelToken; g_ngNextAccelToken += 0x100ull;
        a.token = tok;
        g_ngAccelByToken[@(tok)] = a;
        ng_ps_add(&g_liveAccels, (uintptr_t)(__bridge void *)a);
        [g_ngResLock unlock];
        *out = (VkAccelerationStructureKHR)(uintptr_t)ng_tok(a);
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkDestroyAccelerationStructureKHR: {
        NGAccel *a = NG_OBJ(NGAccel, A1);
        if (a) {
            [g_ngResLock lock];
            if (a.token && g_ngAccelByToken) [g_ngAccelByToken removeObjectForKey:@(a.token)];
            if (a.native) { if (a.rawNative) mt8_rt_accel_retire_raw(a.native); else mt8_rt_accel_retire(a.native, NULL); a.native = NULL; }
            if (a.aux.count) {
                [g_ngResLock lock];
                for (id b in a.aux) [g_ngRtAuxRetire addObject:b];
                [g_ngResLock unlock];
                [a.aux removeAllObjects];
            }
            if (a.tlasAuxSlots.count) {
                for (id slotObj in a.tlasAuxSlots) if ([slotObj isKindOfClass:[NSArray class]]) ng_tlas_aux_retire_pair((NSArray *)slotObj);
                [a.tlasAuxSlots removeAllObjects];
            }
            a.meta = nil; a.rid = 0;
            ng_rid_master_set(a.token, 0);
            ng_ps_remove(&g_liveAccels, (uintptr_t)(__bridge void *)a);
            atomic_fetch_add(&g_ngAccelEpoch, 1);
            [g_ngResLock unlock];
        }
        (void)a; /* token wrapper kept alive to make stale handles safe */
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkGetAccelerationStructureDeviceAddressKHR: {
        const VkAccelerationStructureDeviceAddressInfoKHR *info = PTR(A1);
        NGAccel *a = info ? NG_OBJ(NGAccel, (uint64_t)(uintptr_t)info->accelerationStructure) : nil;
        return RET(a ? a.token : 0), 1;
    }
    case NG_OP_vkGetDeviceAccelerationStructureCompatibilityKHR: {
        if (PTR(A2)) wr32(A2, VK_ACCELERATION_STRUCTURE_COMPATIBILITY_COMPATIBLE_KHR);
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCmdBuildAccelerationStructuresKHR: {
        NGCommand *cmd = ng_cmd(A0);
        uint32_t n = (uint32_t)A1;
        const VkAccelerationStructureBuildGeometryInfoKHR *infos = PTR(A2);
        const VkAccelerationStructureBuildRangeInfoKHR *const *ranges = (const VkAccelerationStructureBuildRangeInfoKHR *const *)PTR(A3);
        if (!cmd || !infos) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        for (uint32_t i = 0; i < n; i++) ng_rt_record_build(cmd, &infos[i], ranges ? ranges[i] : NULL);
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkBuildAccelerationStructuresKHR: {
        NGDevice *dev = g_ng_dev;
        uint32_t n = (uint32_t)A2;
        const VkAccelerationStructureBuildGeometryInfoKHR *infos = PTR(A3);
        const VkAccelerationStructureBuildRangeInfoKHR *const *ranges = (const VkAccelerationStructureBuildRangeInfoKHR *const *)PTR(AN(4));
        if (!dev || !infos) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        NGCommand *tmp = ng_new_command(dev);
        pthread_mutex_lock(&g_heavyCmdLock); tmp->lockedBusy = YES; pthread_mutex_unlock(&g_heavyCmdLock);
        if (![tmp ensureMetalObjects]) return RET(VK_ERROR_OUT_OF_HOST_MEMORY), 1;
        [tmp.allocator reset];
        [tmp.cb beginCommandBufferWithAllocator:tmp.allocator];
        [tmp.cb useResidencySet:dev.residency];
        [tmp resetRecord];
        tmp.recording = YES;
        tmp->lastBegunSerial = atomic_load_explicit(&g_submitIssuedSerial, memory_order_relaxed) + 1ull;
        for (uint32_t i = 0; i < n; i++) ng_rt_record_build(tmp, &infos[i], ranges ? ranges[i] : NULL);
        [tmp endActiveEncoders];
        tmp.recording = NO; tmp.ended = YES;
        NSError *err = nil;
        ng_submit_metal_buffer(dev, tmp, &err);
        return RET(err ? VK_ERROR_DEVICE_LOST : VK_SUCCESS), 1;
    }
    case NG_OP_vkCmdCopyAccelerationStructureKHR: {
        NGCommand *cmd = ng_cmd(A0);
        const VkCopyAccelerationStructureInfoKHR *ci = PTR(A1);
        if (!cmd || !ci) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        ng_rt_record_copy(cmd, ci);
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCopyAccelerationStructureKHR: {
        NGDevice *dev = g_ng_dev;
        const VkCopyAccelerationStructureInfoKHR *ci = PTR(A2);
        if (!dev || !ci) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        NGCommand *tmp = ng_new_command(dev);
        pthread_mutex_lock(&g_heavyCmdLock); tmp->lockedBusy = YES; pthread_mutex_unlock(&g_heavyCmdLock);
        if (![tmp ensureMetalObjects]) return RET(VK_ERROR_OUT_OF_HOST_MEMORY), 1;
        [tmp.allocator reset];
        [tmp.cb beginCommandBufferWithAllocator:tmp.allocator];
        [tmp.cb useResidencySet:dev.residency];
        [tmp resetRecord];
        tmp.recording = YES;
        tmp->lastBegunSerial = atomic_load_explicit(&g_submitIssuedSerial, memory_order_relaxed) + 1ull;
        ng_rt_record_copy(tmp, ci);
        [tmp endActiveEncoders];
        tmp.recording = NO; tmp.ended = YES;
        NSError *err = nil;
        ng_submit_metal_buffer(dev, tmp, &err);
        return RET(err ? VK_ERROR_DEVICE_LOST : VK_SUCCESS), 1;
    }
    case NG_OP_vkCreateRayTracingPipelinesKHR: {
        uint32_t count = (uint32_t)A3;
        const VkRayTracingPipelineCreateInfoKHR *infos = PTR(AN(4));
        VkPipeline *out = PTR(AN(6));
        if (!infos || !out) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        for (uint32_t i = 0; i < count; i++) {
            NGPipeline *p = ng_create_rt_pipeline(g_ng_dev, &infos[i]);
            out[i] = (VkPipeline)(uintptr_t)ng_tok(p);
        }
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkGetRayTracingShaderGroupHandlesKHR:
    case NG_OP_vkGetRayTracingCaptureReplayShaderGroupHandlesKHR: {
        NGPipeline *p = NG_OBJ(NGPipeline, A1);
        uint32_t first = (uint32_t)A2, count = (uint32_t)A3;
        size_t dataSize = (size_t)AN(4);
        void *data = PTR(AN(5));
        if (!p || p.kind != 3 || !data) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        if (first > p.rtGroupCount || count > p.rtGroupCount - first) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        size_t need = (size_t)count * 32u;
        if (dataSize < need) return RET(VK_INCOMPLETE), 1;
        const uint8_t *gp = p.rtGroups.bytes;
        uint8_t *dst = (uint8_t *)data;
        for (uint32_t g = 0; g < count; g++) {
            memset(dst + (size_t)g * 32u, 0, 32u);
            uint32_t w[3];
            memcpy(w, gp + (size_t)(first + g) * 12u, 12);
            memcpy(dst + (size_t)g * 32u, w, 12);
        }
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCmdWriteAccelerationStructuresPropertiesKHR: {
        NGCommand *cmd = ng_cmd(A0);
        uint32_t n = (uint32_t)A1;
        const VkAccelerationStructureKHR *list = PTR(A2);
        VkQueryType qt = (VkQueryType)A3;
        NGQueryPool *pool = NG_OBJ(NGQueryPool, AN(4));
        uint32_t first = (uint32_t)AN(5);
        if (!cmd || !pool || first > pool.count || n > pool.count - first) { NG_LOG("FATAL vkCmdWriteAccelerationStructuresPropertiesKHR invalid cmd=%p pool=%p n=%u first=%u", cmd, pool, n, first); abort(); }
        if (qt == VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR) {
            if (!pool.gpuResults) {
                pool.gpuResults = [cmd.device.dev newBufferWithLength:(NSUInteger)MAX(pool.count, 1u) * sizeof(uint64_t)
                                                              options:MTLResourceStorageModeShared | MTLResourceCPUCacheModeDefaultCache | MTLResourceHazardTrackingModeUntracked];
                if (!pool.gpuResults) { NG_LOG("FATAL compacted-size query buffer lazy alloc failed count=%u", pool.count); abort(); }
                [cmd.device useResident:(id<MTLAllocation>)pool.gpuResults];
            }
            if (!pool.gpuWritten) pool.gpuWritten = [NSMutableData dataWithLength:pool.count];
            if (!pool.gpuComplete) pool.gpuComplete = [NSMutableData dataWithLength:pool.count];
            if (!pool.gpuSourceEpoch) pool.gpuSourceEpoch = [NSMutableData dataWithLength:(NSUInteger)pool.count * sizeof(uint64_t)];
            if (!pool.gpuSourceToken) pool.gpuSourceToken = [NSMutableData dataWithLength:(NSUInteger)pool.count * sizeof(uint64_t)];
            id<MTL4ComputeCommandEncoder> enc = ng_ensure_compute_tag(cmd, 0x25);
            [cmd useResident:(id<MTLAllocation>)pool.gpuResults];
            [enc barrierAfterEncoderStages:(MTLStageAccelerationStructure | MTLStageDispatch | MTLStageBlit)
                       beforeEncoderStages:MTLStageAccelerationStructure visibilityOptions:MTL4VisibilityOptionDevice];
            uint8_t *gw = (uint8_t *)pool.gpuWritten.mutableBytes;
            uint8_t *gc = (uint8_t *)pool.gpuComplete.mutableBytes;
            uint8_t *wr = (uint8_t *)pool.written.mutableBytes;
            uint8_t *av = (uint8_t *)pool.available.mutableBytes;
            uint8_t *grBase = (uint8_t *)pool.gpuResults.contents;
            uint64_t *ge = (uint64_t *)pool.gpuSourceEpoch.mutableBytes;
            uint64_t *gt = (uint64_t *)pool.gpuSourceToken.mutableBytes;
            for (uint32_t i = 0; i < n; i++) {
                NGAccel *a = NG_OBJ(NGAccel, (uint64_t)(uintptr_t)list[i]);
                uint32_t slot = first + i;
                uint64_t zero = 0;
                memcpy(grBase + (size_t)slot * 8, &zero, 8);
                if (a && a.native) {
                    char err[256] = {0};
                    int rc = mt8_rt_cmd_write_compacted_size_raw((__bridge void *)enc, a.native,
                                                                 pool.gpuResults.gpuAddress + (uint64_t)slot * 8ull, 8, err, sizeof err);
                    if (rc != MT8_RT_OK) { NG_LOG("FATAL writeCompactedSize rc=%d: %s", rc, err); abort(); }
                    gw[slot] = 1; gc[slot] = 0; wr[slot] = 0; av[slot] = 0;
                    ge[slot] = a.contentEpoch; gt[slot] = a.token;
                } else {
                    gw[slot] = 0; gc[slot] = 1; wr[slot] = 1; av[slot] = 1;
                    ge[slot] = 0; gt[slot] = 0;
                }
            }
            if (n) {
                if (!cmd.queryGpuWrites) cmd.queryGpuWrites = [NSMutableArray new];
                NGQueryGpuWriteRef *ref = [NGQueryGpuWriteRef new];
                ref.pool = pool; ref.first = first; ref.count = n;
                [cmd.queryGpuWrites addObject:ref];
            }
            [enc barrierAfterEncoderStages:MTLStageAccelerationStructure
                       beforeEncoderStages:(MTLStageAccelerationStructure | MTLStageDispatch | MTLStageBlit) visibilityOptions:MTL4VisibilityOptionDevice];
            cmd->asBlasDirty = YES;
            static _Atomic int qlog;
            if (atomic_fetch_add(&qlog, 1) < 4) NG_LOG("AS properties write cmd count=%u type=%d first=%u (gpu compacted-size queries)", n, (int)qt, first);
            uint64_t qw = atomic_fetch_add(&g_qpoolGpuWriteOps, 1) + 1;
            if (qw <= 8) {
                NGAccel *a0 = n ? NG_OBJ(NGAccel, (uint64_t)(uintptr_t)list[0]) : nil;
                NG_LOG("QPOOLWRITE n=%llu count=%u first=%u tok0=0x%llx type0=%d declared0=%llu native0=%llu epoch0=%llu",
                       (unsigned long long)qw, n, first, (unsigned long long)(a0 ? a0.token : 0ull), a0 ? (int)a0.type : -1,
                       (unsigned long long)(a0 ? a0.size : 0ull),
                       (unsigned long long)(a0 && a0.native ? mt8_rt_accel_size_raw(a0.native) : 0ull),
                       (unsigned long long)(a0 ? a0.contentEpoch : 0ull));
            }
            return RET(VK_SUCCESS), 1;
        }
        for (uint32_t i = 0; i < n; i++) {
            NGAccel *a = NG_OBJ(NGAccel, (uint64_t)(uintptr_t)list[i]);
            uint64_t val = 0;
            if (a) val = a.native ? mt8_rt_accel_size_raw(a.native) : a.size;
            ((uint64_t *)pool.results.mutableBytes)[first + i] = val;
            ((uint8_t *)pool.written.mutableBytes)[first + i] = 1;
            ((uint8_t *)pool.available.mutableBytes)[first + i] = 1;
            if (pool.gpuWritten) ((uint8_t *)pool.gpuWritten.mutableBytes)[first + i] = 0;
        }
        static _Atomic int qlogh;
        if (atomic_fetch_add(&qlogh, 1) < 4) NG_LOG("AS properties write cmd count=%u type=%d first=%u (host fallback)", n, (int)qt, first);
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkWriteAccelerationStructuresPropertiesKHR: {
        uint32_t n = (uint32_t)A1;
        const VkAccelerationStructureKHR *list = PTR(A2);
        VkQueryType qt = (VkQueryType)A3;
        size_t dataSize = (size_t)AN(4);
        uint8_t *data = PTR(AN(5));
        size_t stride = (size_t)AN(6);
        if (!data && n) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        if (!stride) stride = 8;
        if (n && dataSize < (size_t)(n - 1) * stride + 8) return RET(VK_INCOMPLETE), 1;
        for (uint32_t i = 0; i < n; i++) {
            NGAccel *a = NG_OBJ(NGAccel, (uint64_t)(uintptr_t)list[i]);
            uint64_t val = 0;
            if (a) val = a.native ? mt8_rt_accel_size_raw(a.native) : a.size;
            memcpy(data + (size_t)i * stride, &val, 8);
        }
        (void)qt;
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCmdTraceRaysKHR: {
        NGCommand *cmd = ng_cmd(A0);
        if (!cmd) return RET(VK_ERROR_INITIALIZATION_FAILED), 1;
        ng_rt_trace(cmd, PTR(A1), PTR(A2), PTR(A3), PTR(AN(4)), (uint32_t)AN(5), (uint32_t)AN(6), (uint32_t)AN(7));
        return RET(VK_SUCCESS), 1;
    }
    case NG_OP_vkCmdTraceRaysIndirectKHR: {
        NGCommand *cmd = ng_cmd(A0);
        uint64_t addr = AN(5);
        uint64_t avail = 0;
        const uint8_t *pp = ng_lookup_gpu_range(addr, &avail);
        if (!cmd || !pp || avail < 12) { NG_LOG("FATAL trace indirect address 0x%llx not mapped (avail=%llu)", (unsigned long long)addr, (unsigned long long)avail); abort(); }
        uint32_t dims[3]; memcpy(dims, pp, 12);
        ng_rt_trace(cmd, PTR(A1), PTR(A2), PTR(A3), PTR(AN(4)), dims[0], dims[1], dims[2]);
        return RET(VK_SUCCESS), 1;
    }
    default: break;
    }
    return 0;
}

static void ng_exec(int op, CPU *c) {
    BOOL timing = g_op_timing != 0;
    uint64_t _t0 = timing ? ng_now_ns() : 0;
    BOOL prof = (timing && (unsigned)op < NG_OP_COUNT && (g_prof_state == 1 || g_prof_state == 2));
    if (timing) atomic_fetch_add_explicit(&g_op_calls, 1, memory_order_relaxed);
    if (prof) {
        static _Atomic int op_cnt[NG_OP_COUNT];
        unsigned cc = atomic_fetch_add(&op_cnt[op], 1);
        if (cc < 2) NG_LOG("op %s #%u tid=%p", ng_op_names[op], cc, (void*)pthread_self());
    }
    @autoreleasepool {
        int done = 1;
        if (ng_exec_part1(op, c)) { }
        else {
            int r = ng_exec_part2(op, c);
            if (r != 37) { }
            else {
                r = ng_exec_part3(op, c);
                if (r == 37) { if (!ng_exec_rt(op, c)) { ng_exec_default(op, c); } }
            }
        }
        (void)done;
    }
    if (timing) {
        uint64_t _dt = ng_now_ns() - _t0;
        atomic_fetch_add_explicit(&g_t_exec_ns, _dt, memory_order_relaxed);
        static _Atomic int nthr; static _Thread_local int tidx = -1;
        if (tidx < 0) { tidx = atomic_fetch_add(&nthr, 1); if (tidx > 31) tidx = 31; }
        atomic_fetch_add_explicit(&g_thr_ns[tidx], _dt, memory_order_relaxed);
        atomic_fetch_add_explicit(&g_thr_cnt[tidx], 1, memory_order_relaxed);
        if (prof) { atomic_fetch_add(&g_prof_ns[op], _dt); atomic_fetch_add(&g_prof_cnt[op], 1); }
    }
}
uint64_t mt8_native_guest_lookup(const char *name) {
    for (size_t i = 0; i < sizeof ng_entries / sizeof *ng_entries; i++) {
        if (!strcmp(name, ng_entries[i].name)) return rt_host_fn(ng_entries[i].fn, ng_entries[i].name);
    }
    static _Atomic int misslog;
    int ml = atomic_fetch_add(&misslog, 1);
    if (ml < 60) NG_LOG("proc lookup missing: %s", name ? name : "(null)");
    return 0;
}
void mt8_native_guest_invoke(const char *name, CPU *c) {
    for (size_t i = 0; i < sizeof ng_entries / sizeof *ng_entries; i++)
        if (!strcmp(name, ng_entries[i].name)) { ng_entries[i].fn(c); return; }
    fprintf(stderr, "[MT8-NATIVE-GUEST] UNKNOWN operation %s fn=0x%llx\n", name, (unsigned long long)c->fn);
    abort();
}
static void ng_exec_default(int op, CPU *c) {
    fprintf(stderr, "[MT8-NATIVE-GUEST] UNIMPLEMENTED %s fn=0x%llx retaddr=0x%llx\n", (unsigned)(op) < NG_OP_COUNT ? ng_op_names[op] : "?", (unsigned long long)c->fn, (unsigned long long)rd64(c->rsp));
    fflush(stderr);
    abort();
}

// ---------------------------------------------------------------------------
// Native FidelityFX host API bridge -> B7 MT8NativePlatform temporal MetalFX
// (replaces the historical MoltenVK MAGE-FFX bridge; no Vulkan/MoltenVK path).
// ---------------------------------------------------------------------------
typedef struct NGFFXHeader { uint64_t type; struct NGFFXHeader *pNext; } NGFFXHeader;
typedef struct { uint32_t width, height; } NGFFXDimensions2D;
typedef struct { float x, y; } NGFFXFloats2D;
typedef struct { uint32_t type, format, width, height, depth, mipCount, flags, usage; } NGFFXResourceDescription;
typedef struct { void *resource; NGFFXResourceDescription description; uint32_t state; } NGFFXResource;
typedef struct {
    NGFFXHeader header;
    uint32_t flags;
    NGFFXDimensions2D maxRenderSize;
    NGFFXDimensions2D maxUpscaleSize;
    void *fpMessage;
} NGFFXCreateContextDescUpscale;
typedef struct {
    NGFFXHeader header;
    void *commandList;
    NGFFXResource color, depth, motionVectors, exposure, reactive, transparencyAndComposition, output;
    NGFFXFloats2D jitterOffset, motionVectorScale;
    NGFFXDimensions2D renderSize, upscaleSize;
    bool enableSharpening;
    uint8_t pad0[3];
    float sharpness, frameTimeDelta, preExposure;
    bool reset;
    uint8_t pad1[3];
    float cameraNear, cameraFar, cameraFovAngleVertical, viewSpaceToMetersFactor;
    uint32_t flags;
} NGFFXDispatchDescUpscale;
typedef struct { NGFFXHeader header; uint64_t createDescType; void *device; uint64_t *outputCount; uint64_t *versionIds; const char **versionNames; } NGFFXQueryDescGetVersions;
typedef struct { NGFFXHeader header; uint64_t versionId; const char *versionName; } NGFFXQueryGetProviderVersion;
typedef struct { NGFFXHeader header; uint32_t qualityMode; float *pOutUpscaleRatio; } NGFFXQueryDescUpscaleGetUpscaleRatioFromQualityMode;
typedef struct { NGFFXHeader header; uint32_t displayWidth, displayHeight, qualityMode; uint32_t *pOutRenderWidth; uint32_t *pOutRenderHeight; } NGFFXQueryDescUpscaleGetRenderResolutionFromQualityMode;
typedef struct { NGFFXHeader header; uint32_t renderWidth, displayWidth; int32_t *pOutPhaseCount; } NGFFXQueryDescUpscaleGetJitterPhaseCount;
typedef struct { NGFFXHeader header; int32_t index, phaseCount; float *pOutX; float *pOutY; } NGFFXQueryDescUpscaleGetJitterOffset;
typedef struct { NGFFXHeader header; uint64_t required_resources; uint64_t optional_resources; } NGFFXQueryDescUpscaleGetResourceRequirements;
typedef struct { NGFFXHeader header; void *usage; } NGFFXQueryDescUpscaleGetGPUMemoryUsage;
typedef struct { NGFFXHeader header; uint32_t version; } NGFFXCreateContextDescUpscaleVersion;

_Static_assert(sizeof(NGFFXHeader) == 16, "FFX header ABI");
_Static_assert(sizeof(NGFFXResourceDescription) == 32, "FFX resource description ABI");
_Static_assert(sizeof(NGFFXResource) == 48, "FFX resource ABI");
_Static_assert(sizeof(NGFFXCreateContextDescUpscale) == 48, "FFX create desc ABI");
_Static_assert(sizeof(NGFFXDispatchDescUpscale) == 432, "FFX dispatch desc ABI");
_Static_assert(offsetof(NGFFXDispatchDescUpscale, commandList) == 16, "FFX dispatch commandList ABI");
_Static_assert(offsetof(NGFFXDispatchDescUpscale, color) == 24, "FFX dispatch color ABI");
_Static_assert(offsetof(NGFFXDispatchDescUpscale, output) == 312, "FFX dispatch output ABI");
_Static_assert(offsetof(NGFFXDispatchDescUpscale, renderSize) == 376, "FFX dispatch renderSize ABI");
_Static_assert(offsetof(NGFFXDispatchDescUpscale, enableSharpening) == 392, "FFX dispatch sharpening ABI");
_Static_assert(offsetof(NGFFXDispatchDescUpscale, reset) == 408, "FFX dispatch reset ABI");
_Static_assert(offsetof(NGFFXDispatchDescUpscale, flags) == 428, "FFX dispatch flags ABI");

enum {
    NG_FFX_CREATE_UPSCALE = 0x10000,
    NG_FFX_CREATE_UPSCALE_VERSION = 0x1000b,
    NG_FFX_DISPATCH_UPSCALE = 0x10001,
    NG_FFX_QUERY_GET_VERSIONS = 4,
    NG_FFX_QUERY_GET_PROVIDER_VERSION = 6,
    NG_FFX_QUERY_UPSCALE_RATIO = 0x10002,
    NG_FFX_QUERY_UPSCALE_RENDER_RES = 0x10003,
    NG_FFX_QUERY_UPSCALE_JITTER_PHASE = 0x10004,
    NG_FFX_QUERY_UPSCALE_JITTER_OFFSET = 0x10005,
    NG_FFX_CONFIGURE_UPSCALE_KEY_VALUE = 0x10007,
    NG_FFX_QUERY_UPSCALE_GPU_MEM = 0x10008,
    NG_FFX_QUERY_UPSCALE_GPU_MEM_V2 = 0x10009,
    NG_FFX_QUERY_UPSCALE_RESOURCE_REQ = 0x1000a,
};
enum {
    NG_FFX_FLAG_HDR = 1u << 0,
    NG_FFX_FLAG_DISPLAY_RES_MV = 1u << 1,
    NG_FFX_FLAG_JITTERED_MV = 1u << 2,
    NG_FFX_FLAG_DEPTH_INVERTED = 1u << 3,
    NG_FFX_FLAG_DYNAMIC_RES = 1u << 6,
    NG_FFX_FLAG_NON_LINEAR = 1u << 8,
    NG_FFX_FLAG_AUTO_EXPOSURE = 1u << 5,
};

@interface NGFFXCachedScaler : NSObject
@property (nonatomic) void *scaler;
@property (nonatomic) uint32_t cf, df, mf, of, inW, inH, outW, outH, flags, useSeq;
@end
@implementation NGFFXCachedScaler
@end

@interface NGFFXContext : NSObject
@property (nonatomic) uint32_t flags;
@property (nonatomic) uint32_t extVersion;
@property (nonatomic) uint32_t maxRenderW, maxRenderH, maxUpscaleW, maxUpscaleH;
@property (nonatomic) MT8NPTemporalScaler scaler;
@property (nonatomic, strong) id<MTLTexture> scalerOutput;
@property (nonatomic, strong) NSMutableArray *scalerPool;
@property (nonatomic) uint32_t scalerUseSeq;
@property (nonatomic) uint32_t cfgColorFmt, cfgDepthFmt, cfgMotionFmt, cfgOutFmt;
@property (nonatomic) uint32_t cfgFlags, cfgInW, cfgInH, cfgOutW, cfgOutH, cfgDynamic;
@property (nonatomic) uint32_t outReqFmt, outReqW, outReqH, outReqUsage;
@property (nonatomic) BOOL dynScaler;
@property (nonatomic) uint32_t dynInW, dynInH, dynOutW, dynOutH;
@property (nonatomic, strong) id<MTLTexture> dynColorTex, dynDepthTex, dynMotionTex;
@property (nonatomic) uint64_t frames, failures;
@end
@implementation NGFFXContext
@end

static NSMutableDictionary<NSNumber *, NGFFXContext *> *g_ffxContexts;
static NSLock *g_ffxLock;
static pthread_mutex_t g_npCtxMutex = PTHREAD_MUTEX_INITIALIZER;
static MT8NPContext g_npCtx = NULL;
static _Atomic uint64_t g_ffxNextHandle = 0x100000;
static _Atomic uint64_t g_ffxDiagFrame;

static MT8NPContext ng_np_context(void) {
    pthread_mutex_lock(&g_npCtxMutex);
    if (!g_npCtx && g_ng_dev && g_ng_dev.dev && g_ng_dev.queue && g_ng_dev.residency) {
        MT8NPContextDesc pd; memset(&pd, 0, sizeof pd);
        pd.struct_size = sizeof pd;
        pd.device = (__bridge void *)g_ng_dev.dev;
        pd.queue = (__bridge void *)g_ng_dev.queue;
        pd.residency_set = (__bridge void *)g_ng_dev.residency;
        pd.label = "mt8-native-guest";
        char err[256] = {0};
        int rc = mt8np_context_create(&g_npCtx, &pd, err, sizeof err);
        if (rc != MT8NP_OK || !g_npCtx) {
            NG_LOG("[MT8-FFX] platform context create failed rc=%d: %s", rc, err);
            g_npCtx = NULL;
        } else {
            MT8NPContextInfo ci; memset(&ci, 0, sizeof ci); ci.struct_size = sizeof ci;
            int irc = mt8np_context_info(g_npCtx, &ci);
            NG_LOG("[MT8-FFX] platform context attached rc=%d device=%s metal4=%u temporal=%u/%u", irc, ci.device_name, ci.metal4, ci.supports_metalfx_temporal, ci.supports_metalfx_temporal4);
        }
    }
    MT8NPContext c = g_npCtx;
    pthread_mutex_unlock(&g_npCtxMutex);
    return c;
}

// ---------------------------------------------------------------------------
// Native MetalFX frame interpolation (MTL4FXFrameInterpolator)
// ---------------------------------------------------------------------------
@interface NGFrameGen : NSObject
@property (nonatomic) BOOL enabled, disabled;
@property (nonatomic) BOOL historyValid, pendingValid, pendingReset, pendingDepthReversed;
@property (nonatomic) uint32_t rendered, generated, failures, skippedNoInput, resets, displayed;
@property (nonatomic) uint32_t cfgOutW, cfgOutH, cfgInW, cfgInH, cfgColorFmt, cfgDepthFmt, cfgMotionFmt, cfgDepthTexId, cfgMotionTexId;
@property (nonatomic) uint32_t failedCfgValid, failColorFmt, failDepthFmt, failMotionFmt, failOutW, failOutH;
@property (nonatomic) MT8NPFrameInterpolator interp;
@property (nonatomic, strong) id<MTLTexture> prevColor, workColor, interpOut;
@property (nonatomic, strong) id<MTLTexture> pendingDepth, pendingMotion;
@property (nonatomic) uint32_t pendingInW, pendingInH, pendingOutW, pendingOutH;
@property (nonatomic) float pendingNear, pendingFar, pendingFovRads, pendingMvX, pendingMvY, pendingJitterX, pendingJitterY;
@property (nonatomic) uint64_t lastPresentNs, startNs;
@property (nonatomic, strong) id<MTLTexture> lastResidentDepth, lastResidentMotion;
@end
@implementation NGFrameGen
@end

static NGFrameGen *g_fgState = nil;
static dispatch_semaphore_t g_fgSem = NULL;
static _Atomic uint64_t g_fgFeedbackCount = 0, g_fgFeedbackGpuNs = 0;

static NGFrameGen *ng_fg_state(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        g_fgState = [NGFrameGen new];
        g_fgSem = dispatch_semaphore_create(1);
        const char *v = getenv("MT8_FRAME_GEN");
        if (!v || !*v) v = getenv("MT8_FG");
        BOOL on = (v && *v && strcmp(v, "0") && strcmp(v, "off") && strcmp(v, "false")) ? YES : NO;
        g_fgState.enabled = on;
        g_fgState.startNs = ng_now_ns();
        if (on) NG_LOG("[MT8-FG] native MetalFX frame interpolation requested (MTL4FXFrameInterpolator; env override; off unless FFX temporal upscaler dispatches)");
    });
    return g_fgState;
}

static BOOL ng_fg_enabled(void) { return ng_fg_state().enabled ? YES : NO; }

/* Called from the settings apply hub with the UI "MetalFX Frame Generation" request (On only
 * takes effect while Apple MetalFX is the active upscaler). The MT8_FRAME_GEN/MT8_FG environment
 * override, when set, always wins for automated probes. */
void mt8_native_guest_framegen_set_request(int on) {
    const char *v = getenv("MT8_FRAME_GEN"); if (!v || !*v) v = getenv("MT8_FG");
    if (v && *v) return;
    NGFrameGen *fg = ng_fg_state();
    BOOL want = on ? YES : NO;
    if (fg.enabled == want) return;
    fg.enabled = want;
    fg.historyValid = NO; fg.pendingValid = NO;
    fg.pendingReset = NO; fg.pendingDepth = nil; fg.pendingMotion = nil;
    NG_LOG("[MT8-FG] settings request=%d enabled=%d", on ? 1 : 0, want ? 1 : 0);
}

static void ng_fg_add_resident_textures(NSArray<id<MTLTexture>> *textures) {
    if (!g_ng_dev || !g_ng_dev.residency || !textures.count) return;
    NSMutableArray<id<MTLAllocation>> *newOnes = [NSMutableArray array];
    for (id<MTLTexture> t in textures) if (t) [newOnes addObject:(id<MTLAllocation>)t];
    if (!newOnes.count) return;
    NSUInteger n = newOnes.count;
    __unsafe_unretained id<MTLAllocation> *arr = (__unsafe_unretained id<MTLAllocation> *)malloc(n * sizeof(id));
    if (!arr) return;
    for (NSUInteger i = 0; i < n; i++) arr[i] = newOnes[i];
    [g_ng_dev.residency addAllocations:arr count:n];
    free(arr);
    [g_ng_dev.residency commit];
}

static BOOL ng_fg_create_config(NGFrameGen *fg, MT8NPContext np, MTLPixelFormat colorPf, uint32_t outW, uint32_t outH,
                                id<MTLTexture> depthTex, id<MTLTexture> motionTex, uint32_t inW, uint32_t inH) {
    MT8NPFormat cf = mt8np_format_from_native((uint32_t)colorPf);
    MT8NPFormat of = cf;
    MT8NPFormat df = mt8np_format_from_native((uint32_t)depthTex.pixelFormat);
    MT8NPFormat mf = mt8np_format_from_native((uint32_t)motionTex.pixelFormat);
    if (fg.interp) { mt8np_interp_destroy(fg.interp); fg.interp = NULL; }
    fg.prevColor = nil; fg.workColor = nil; fg.interpOut = nil; fg.historyValid = NO;
    fg.pendingValid = NO;
    if (cf == MT8NP_FMT_UNDEFINED || of == MT8NP_FMT_UNDEFINED || df == MT8NP_FMT_UNDEFINED || mf == MT8NP_FMT_UNDEFINED) {
        if (fg.failures < 6) NG_LOG("[MT8-FG] unsupported format color=%lu depth=%lu motion=%lu", (unsigned long)colorPf, (unsigned long)depthTex.pixelFormat, (unsigned long)motionTex.pixelFormat);
        fg.failures++;
        fg.failedCfgValid = 1; fg.failColorFmt = (uint32_t)colorPf; fg.failDepthFmt = (uint32_t)depthTex.pixelFormat; fg.failMotionFmt = (uint32_t)motionTex.pixelFormat; fg.failOutW = outW; fg.failOutH = outH;
        return NO;
    }
    MT8NPInterpDesc idesc; memset(&idesc, 0, sizeof idesc);
    idesc.struct_size = sizeof idesc;
    idesc.color_format = (uint32_t)cf;
    idesc.output_format = (uint32_t)of;
    idesc.depth_format = (uint32_t)df;
    idesc.motion_format = (uint32_t)mf;
    idesc.ui_format = (uint32_t)of;
    idesc.input_width = inW; idesc.input_height = inH;
    idesc.output_width = outW; idesc.output_height = outH;
    idesc.label = "mt8-native-framegen";
    char err[256] = {0};
    MT8NPFrameInterpolator fi = NULL;
    int rc = mt8np_interp_create(np, &idesc, &fi, err, sizeof err);
    if (rc != MT8NP_OK || !fi) {
        NG_LOG("[MT8-FG] interpolator create failed rc=%d color=%d depth=%d motion=%d %ux%u->%ux%u: %s", rc, (int)cf, (int)df, (int)mf, inW, inH, outW, outH, err);
        fg.failures++;
        fg.failedCfgValid = 1; fg.failColorFmt = (uint32_t)colorPf; fg.failDepthFmt = (uint32_t)depthTex.pixelFormat; fg.failMotionFmt = (uint32_t)motionTex.pixelFormat; fg.failOutW = outW; fg.failOutH = outH;
        return NO;
    }
    fg.interp = fi;
    MT8NPInterpInfo info; memset(&info, 0, sizeof info); info.struct_size = sizeof info;
    mt8np_interp_query(fi, &info);
    fg.cfgOutW = outW; fg.cfgOutH = outH; fg.cfgInW = inW; fg.cfgInH = inH;
    fg.cfgColorFmt = (uint32_t)colorPf; fg.cfgDepthFmt = (uint32_t)depthTex.pixelFormat; fg.cfgMotionFmt = (uint32_t)motionTex.pixelFormat;
    fg.failedCfgValid = 0;
    MTLTextureUsage colorUsage = (MTLTextureUsage)(info.color_texture_usage | info.output_texture_usage |
                                                    MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget);
    if (!colorUsage) colorUsage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:colorPf width:outW height:outH mipmapped:NO];
    td.usage = colorUsage; td.storageMode = MTLStorageModePrivate;
    fg.prevColor = [g_ng_dev.dev newTextureWithDescriptor:td];
    fg.workColor = [g_ng_dev.dev newTextureWithDescriptor:td];
    fg.interpOut = [g_ng_dev.dev newTextureWithDescriptor:td];
    if (!fg.prevColor || !fg.workColor || !fg.interpOut) {
        NG_LOG("[MT8-FG] texture allocation failed %ux%u fmt=%lu", outW, outH, (unsigned long)colorPf);
        fg.failures++; mt8np_interp_destroy(fg.interp); fg.interp = NULL; fg.prevColor = nil; fg.workColor = nil; fg.interpOut = nil;
        return NO;
    }
    ng_fg_add_resident_textures(@[fg.prevColor, fg.workColor, fg.interpOut]);
    fg.lastResidentDepth = nil; fg.lastResidentMotion = nil;
    NG_LOG("[MT8-FG] interpolator created in=%ux%u out=%ux%u color=%lu output=%lu depth=%lu motion=%lu usage c=%u d=%u m=%u o=%u ui=%u",
           inW, inH, outW, outH, (unsigned long)info.color_format, (unsigned long)info.output_format, (unsigned long)info.depth_format,
           (unsigned long)info.motion_format, info.color_texture_usage, info.depth_texture_usage, info.motion_texture_usage,
           info.output_texture_usage, info.ui_texture_usage);
    return YES;
}

static BOOL ng_fg_present_drawable(NGSwapchain *sc, id<CAMetalDrawable> dr) {
    if (!ng_fg_enabled() || !sc || !dr || !dr.texture) return NO;
    NGFrameGen *fg = ng_fg_state();
    if (fg.disabled) return NO;
    MT8NPContext np = ng_np_context();
    if (!np) return NO;
    id<MTLTexture> drawTex = dr.texture;
    MTLPixelFormat colorPf = drawTex.pixelFormat;
    uint32_t outW = (uint32_t)drawTex.width, outH = (uint32_t)drawTex.height;
    if (!outW || !outH) return NO;
    uint64_t now = ng_now_ns();

    @synchronized (fg) {
        if (fg.failedCfgValid && fg.failColorFmt == (uint32_t)colorPf && fg.failOutW == outW && fg.failOutH == outH &&
            fg.pendingValid && fg.failDepthFmt == (uint32_t)fg.pendingDepth.pixelFormat && fg.failMotionFmt == (uint32_t)fg.pendingMotion.pixelFormat) {
            fg.skippedNoInput++;
            return NO;
        }
        if (!fg.pendingValid || !fg.pendingDepth || !fg.pendingMotion) {
            fg.skippedNoInput++;
            return NO;
        }
        id<MTLTexture> depthTex = fg.pendingDepth;
        id<MTLTexture> motionTex = fg.pendingMotion;
        uint32_t inW = (uint32_t)depthTex.width, inH = (uint32_t)depthTex.height;
        if (!inW || !inH) return NO;
        if (fg.interp && (fg.cfgOutW != outW || fg.cfgOutH != outH || fg.cfgInW != inW || fg.cfgInH != inH ||
                          fg.cfgColorFmt != (uint32_t)colorPf || fg.cfgDepthFmt != (uint32_t)depthTex.pixelFormat ||
                          fg.cfgMotionFmt != (uint32_t)motionTex.pixelFormat)) {
            mt8np_interp_destroy(fg.interp); fg.interp = NULL;
            fg.prevColor = nil; fg.workColor = nil; fg.interpOut = nil; fg.historyValid = NO; fg.pendingValid = NO;
        }
        if (!fg.interp) {
            if (!ng_fg_create_config(fg, np, colorPf, outW, outH, depthTex, motionTex, inW, inH)) {
                fg.pendingValid = NO;
                return NO;
            }
        }
        if (!fg.historyValid) {
            // First frame: capture the final composited drawable as history and present the real frame normally.
            id<MTL4CommandAllocator> alloc = [g_ng_dev.dev newCommandAllocator];
            id<MTL4CommandBuffer> cb = [g_ng_dev.dev newCommandBuffer];
            [cb beginCommandBufferWithAllocator:alloc];
            [cb useResidencySet:g_ng_dev.residency];
            id<MTL4ComputeCommandEncoder> ce = [cb computeCommandEncoder];
            if (!ce) { fg.failures++; return NO; }
            [ce barrierAfterQueueStages:(MTLStageVertex | MTLStageFragment | MTLStageDispatch | MTLStageBlit | MTLStageAccelerationStructure)
                           beforeStages:(MTLStageDispatch | MTLStageBlit) visibilityOptions:MTL4VisibilityOptionDevice];
            [ce copyFromTexture:drawTex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                     sourceSize:MTLSizeMake(outW, outH, 1) toTexture:fg.prevColor destinationSlice:0 destinationLevel:0
              destinationOrigin:MTLOriginMake(0, 0, 0)];
            [ce endEncoding];
            [cb endCommandBuffer];
            MTL4CommitOptions *opt = [MTL4CommitOptions new];
            [opt addFeedbackHandler:^(id<MTL4CommitFeedback> fb) { (void)alloc; (void)cb; (void)fb; }];
            id<MTL4CommandBuffer> cbs[1] = { cb };
            @try { [g_ng_dev.queue commit:cbs count:1 options:opt]; }
            @catch (NSException *ex) { (void)ex; fg.failures++; return NO; }
            fg.historyValid = YES;
            fg.pendingReset = NO; fg.pendingValid = NO;
            fg.lastPresentNs = now;
            fg.lastResidentDepth = nil; fg.lastResidentMotion = nil;
            return NO;
        }
        // Snapshot pending parameters and consume the pending motion/depth for this rendered frame.
        float mvx = fg.pendingMvX, mvy = fg.pendingMvY;
        float nearP = fg.pendingNear, farP = fg.pendingFar, fovRads = fg.pendingFovRads;
        float jx = fg.pendingJitterX, jy = fg.pendingJitterY;
        BOOL reset = fg.pendingReset ? YES : NO;
        BOOL depthRev = fg.pendingDepthReversed ? YES : NO;
        fg.pendingValid = NO; fg.pendingReset = NO;
        double dt = fg.lastPresentNs ? (double)(now - fg.lastPresentNs) / 1e9 : (1.0 / 60.0);
        fg.lastPresentNs = now;
        if (dt <= 0.0 || dt > 0.1) dt = 1.0 / 60.0;

        BOOL semHeld = NO;
        if (dispatch_semaphore_wait(g_fgSem, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(1.0 * NSEC_PER_SEC))) != 0) {
            fg.failures++;
            if (fg.failures <= 8) NG_LOG("[MT8-FG] timed out waiting for previous interpolated frame to complete");
            return NO;
        }
        semHeld = YES;
        id<CAMetalDrawable> genDr = nil;
        @try { genDr = [sc.layer nextDrawable]; } @catch (NSException *ex) { (void)ex; genDr = nil; }
        if (!genDr || !genDr.texture) {
            if (semHeld) dispatch_semaphore_signal(g_fgSem);
            fg.failures++;
            if (fg.failures <= 8) NG_LOG("[MT8-FG] nextDrawable for interpolated frame returned nil");
            return NO;
        }
        if (@available(macOS 26.0, *)) { [g_ng_dev.queue waitForDrawable:genDr]; }

        if (fg.lastResidentDepth != depthTex || fg.lastResidentMotion != motionTex) {
            ng_fg_add_resident_textures(@[depthTex, motionTex]);
            fg.lastResidentDepth = depthTex; fg.lastResidentMotion = motionTex;
        }
        id<MTLTexture> workColor = fg.workColor;
        id<MTLTexture> outTex = fg.interpOut;
        id<MTL4CommandAllocator> alloc = [g_ng_dev.dev newCommandAllocator];
        id<MTL4CommandBuffer> cb = [g_ng_dev.dev newCommandBuffer];
        [cb beginCommandBufferWithAllocator:alloc];
        [cb useResidencySet:g_ng_dev.residency];
        id<MTL4ComputeCommandEncoder> ce = [cb computeCommandEncoder];
        if (!ce) { dispatch_semaphore_signal(g_fgSem); fg.failures++; return NO; }
        [ce barrierAfterQueueStages:(MTLStageVertex | MTLStageFragment | MTLStageDispatch | MTLStageBlit | MTLStageAccelerationStructure)
                       beforeStages:(MTLStageDispatch | MTLStageBlit) visibilityOptions:MTL4VisibilityOptionDevice];
        [ce copyFromTexture:drawTex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                 sourceSize:MTLSizeMake(outW, outH, 1) toTexture:workColor destinationSlice:0 destinationLevel:0
          destinationOrigin:MTLOriginMake(0, 0, 0)];
        [ce barrierAfterQueueStages:(MTLStageVertex | MTLStageFragment | MTLStageDispatch | MTLStageBlit | MTLStageAccelerationStructure)
                       beforeStages:(MTLStageDispatch | MTLStageBlit) visibilityOptions:MTL4VisibilityOptionDevice];
        [ce endEncoding];

        MT8NPInterpFrame fr; memset(&fr, 0, sizeof fr);
        fr.struct_size = sizeof fr;
        fr.flags = (reset ? MT8NP_INTERP_FRAME_FLAG_RESET : 0u) | (depthRev ? MT8NP_INTERP_FRAME_FLAG_DEPTH_REVERSED : 0u);
        fr.prev_color_texture = (__bridge void *)fg.prevColor;
        fr.color_texture = (__bridge void *)workColor;
        fr.depth_texture = (__bridge void *)depthTex;
        fr.motion_texture = (__bridge void *)motionTex;
        fr.output_texture = (__bridge void *)outTex;
        fr.ui_texture = NULL;
        fr.delta_time = (float)dt;
        fr.near_plane = nearP > 0.0f ? nearP : 0.1f;
        fr.far_plane = farP > fr.near_plane ? farP : 1000.0f;
        float fovDeg = fovRads > 0.0f ? fovRads * (180.0f / 3.14159265358979323846f) : 90.0f;
        if (fovDeg < 1.0f || fovDeg > 179.0f) fovDeg = 90.0f;
        fr.field_of_view = fovDeg;
        fr.aspect_ratio = (float)outW / (float)outH;
        // Motion vectors are sampled at input (render) resolution; the interpolator converts
        // each texel to pixel deltas with motionVectorScale, so pass the FFX/engine scale
        // (-renderWidth, -renderHeight) directly rather than rescaling to display size.
        if (mvx == 0.0f && mvy == 0.0f) { mvx = 1.0f; mvy = 1.0f; }
        fr.motion_vector_scale_x = mvx;
        fr.motion_vector_scale_y = mvy;
        fr.jitter_offset_x = 0.0f;
        fr.jitter_offset_y = 0.0f;
        char err[256] = {0};
        int rc = mt8np_interp_set_frame(fg.interp, &fr, err, sizeof err);
        if (rc == MT8NP_OK) rc = mt8np_interp_encode(fg.interp, (__bridge void *)cb, err, sizeof err);
        if (rc != MT8NP_OK) {
            if (semHeld) dispatch_semaphore_signal(g_fgSem);
            fg.failures++;
            if (fg.failures <= 8) NG_LOG("[MT8-FG] interpolation encode failed rc=%d: %s", rc, err);
            return NO;
        }
        ce = [cb computeCommandEncoder];
        if (!ce) { dispatch_semaphore_signal(g_fgSem); fg.failures++; return NO; }
        [ce barrierAfterQueueStages:(MTLStageVertex | MTLStageFragment | MTLStageDispatch | MTLStageBlit | MTLStageAccelerationStructure)
                       beforeStages:(MTLStageBlit) visibilityOptions:MTL4VisibilityOptionDevice];
        [ce copyFromTexture:outTex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                 sourceSize:MTLSizeMake(outW, outH, 1) toTexture:genDr.texture destinationSlice:0 destinationLevel:0
          destinationOrigin:MTLOriginMake(0, 0, 0)];
        [ce endEncoding];
        [cb endCommandBuffer];
        MTL4CommitOptions *opt = [MTL4CommitOptions new];
        [opt addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
            (void)alloc; (void)cb;
            double gs = fb.GPUStartTime, ge = fb.GPUEndTime;
            if (ge > gs) atomic_fetch_add(&g_fgFeedbackGpuNs, (uint64_t)((ge - gs) * 1e9));
            atomic_fetch_add(&g_fgFeedbackCount, 1);
            dispatch_semaphore_signal(g_fgSem);
        }];
        id<MTL4CommandBuffer> cbs[1] = { cb };
        @try { [g_ng_dev.queue commit:cbs count:1 options:opt]; }
        @catch (NSException *ex) {
            (void)ex;
            dispatch_semaphore_signal(g_fgSem);
            fg.failures++;
            if (fg.failures <= 8) NG_LOG("[MT8-FG] commit raised; interpolated frame skipped");
            return NO;
        }
        // The generated mid-frame is displayed before the real rendered frame.
        [g_ng_dev.queue signalDrawable:genDr];
        [genDr present];
        id<MTLTexture> oldPrev = fg.prevColor;
        fg.prevColor = workColor; fg.workColor = oldPrev;
        fg.generated++;
        atomic_fetch_add(&g_fgGenTotal, 1);
        if (reset) fg.resets++;
        g_fgLastDeltaNs = (uint64_t)(dt * 1e9);
        g_fgLastFovX1000 = (uint64_t)(fovDeg * 1000.0);
        g_fgLastMvX1000 = (int64_t)(fr.motion_vector_scale_x * 1000.0);
        g_fgLastMvY1000 = (int64_t)(fr.motion_vector_scale_y * 1000.0);
        g_fgLastJitX1000 = (int64_t)(jx * 1000.0);
        g_fgLastJitY1000 = (int64_t)(jy * 1000.0);
        g_fgLastDepthRev = depthRev ? 1u : 0u;
        return YES;
    }
}

// Called once for every real engine-presented drawable. Tracks rendered frames separately
// from generated frames and emits interval-based statistics (rendered FPS, generated FPS
// and displayed FPS over the stat window) so they are measured independently.
static _Atomic int g_fgStatInit = 0;
static _Atomic uint64_t g_fgStatLastNs = 0, g_fgStatPrevRendered = 0, g_fgStatPrevGenerated = 0;
static _Atomic int g_fgStatLogged = 0;
static void ng_fg_note_real_present(void) {
    if (!ng_fg_enabled()) return;
    NGFrameGen *fg = ng_fg_state();
    if (fg.disabled) return;
    uint64_t now = ng_now_ns();
    @synchronized (fg) {
        fg.rendered++;
        fg.displayed = fg.rendered + fg.generated;
        if (atomic_load(&g_fgStatInit) == 0) {
            // Seed the first interval when the first interpolated frame is produced so FPS
            // reflects steady-state frame generation rather than startup/loading time.
            if (fg.generated == 0) return;
            atomic_store(&g_fgStatPrevRendered, fg.rendered);
            atomic_store(&g_fgStatPrevGenerated, fg.generated);
            atomic_store(&g_fgStatLastNs, now);
            atomic_store(&g_fgStatInit, 1);
            return;
        }
        uint64_t lastNs = atomic_load(&g_fgStatLastNs);
        if (now < lastNs || now - lastNs < 5000000000ull) return;
        uint64_t prevR = atomic_exchange(&g_fgStatPrevRendered, (uint64_t)fg.rendered);
        uint64_t prevG = atomic_exchange(&g_fgStatPrevGenerated, (uint64_t)fg.generated);
        atomic_store(&g_fgStatLastNs, now);
        double win = (double)(now - lastNs) / 1e9;
        uint64_t dR = (uint64_t)fg.rendered >= prevR ? (uint64_t)fg.rendered - prevR : 0;
        uint64_t dG = (uint64_t)fg.generated >= prevG ? (uint64_t)fg.generated - prevG : 0;
        atomic_fetch_add(&g_fgStatLogged, 1);
        double elapsed = (double)(now - fg.startNs) / 1e9;
        uint64_t gdone = atomic_load(&g_fgFeedbackCount), gns = atomic_load(&g_fgFeedbackGpuNs);
        NG_LOG("[MT8-FG] STAT rendered=%u generated=%u displayed=%u failures=%u resets=%u in=%ux%u out=%ux%u fmt=%lu depthFmt=%lu motionFmt=%lu delta=%.2fms fov=%.1f mv=(%.3f,%.3f) jitter=(%.3f,%.3f) depthRev=%d gpu=%.2fms (%llu frames) window=%.2fs rendered_fps=%.1f generated_fps=%.1f display_fps=%.1f elapsed=%.1fs",
               fg.rendered, fg.generated, fg.displayed, fg.failures, fg.resets, fg.cfgInW, fg.cfgInH, fg.cfgOutW, fg.cfgOutH,
               (unsigned long)fg.cfgColorFmt, (unsigned long)fg.cfgDepthFmt, (unsigned long)fg.cfgMotionFmt,
               (double)g_fgLastDeltaNs / 1e6, (double)g_fgLastFovX1000 / 1000.0, (double)g_fgLastMvX1000 / 1000.0, (double)g_fgLastMvY1000 / 1000.0,
               (double)g_fgLastJitX1000 / 1000.0, (double)g_fgLastJitY1000 / 1000.0, g_fgLastDepthRev,
               gdone ? (double)gns / 1e6 / (double)gdone : 0.0, (unsigned long long)gdone, win,
               dR / win, dG / win, (dR + dG) / win, elapsed);
    }
}

static NGFFXContext *ng_ffx_lookup(uint64_t *handle) {
    if (!handle || !*handle) return nil;
    if (!g_ffxLock) return nil;
    [g_ffxLock lock];
    NGFFXContext *ctx = g_ffxContexts[@(*handle)];
    [g_ffxLock unlock];
    return ctx;
}

static id<MTLTexture> ng_ffx_tex_from_handle(uint64_t handle) {
    if (!handle) return nil;
    id obj = (__bridge id)(void *)(uintptr_t)handle;
    if ([obj isKindOfClass:[NGImageView class]]) return ((NGImageView *)obj).mtl;
    if ([obj isKindOfClass:[NGImage class]]) return ((NGImage *)obj).mtl;
    return nil;
}
/* Resolve an FFX resource handle to its owning allocation (heap for heap-backed images). */
static void ng_ffx_mark_handle_resident(NGCommand *cmd, uint64_t handle) {
    if (!cmd || !handle) return;
    id obj = (__bridge id)(void *)(uintptr_t)handle;
    if ([obj isKindOfClass:[NGImageView class]]) ng_mark_view_resident(cmd, (NGImageView *)obj);
    else if ([obj isKindOfClass:[NGImage class]]) ng_mark_image_resident(cmd, (NGImage *)obj);
}

static double ng_ffx_radical_inverse(uint32_t n, uint32_t base) {
    double x = 0.0, f = 1.0;
    while (n) { f /= base; x += f * (double)(n % base); n /= base; }
    return x;
}

static uint32_t ng_ffx_query_global(NGFFXHeader *h) {
    if (!h) return 6;
    switch (h->type) {
    case NG_FFX_QUERY_GET_VERSIONS: {
        NGFFXQueryDescGetVersions *d = (NGFFXQueryDescGetVersions *)h;
        if (!d->outputCount || h->pNext || d->createDescType != NG_FFX_CREATE_UPSCALE) return 6;
        if (*d->outputCount == 0) { *d->outputCount = 1; }
        else { if (d->versionIds) d->versionIds[0] = 1; if (d->versionNames) d->versionNames[0] = "MacTech8 Native MetalFX temporal 4.1.2"; *d->outputCount = 1; }
        return 0;
    }
    case NG_FFX_QUERY_GET_PROVIDER_VERSION: {
        NGFFXQueryGetProviderVersion *d = (NGFFXQueryGetProviderVersion *)h;
        if (!d->versionName) return 6;
        d->versionId = 1; d->versionName = "MacTech8 Native MetalFX temporal 4.1.2";
        return 0;
    }
    case NG_FFX_QUERY_UPSCALE_RATIO: {
        static const float ratios[] = {1.0f, 1.5f, 1.7f, 2.0f, 3.0f};
        NGFFXQueryDescUpscaleGetUpscaleRatioFromQualityMode *d = (NGFFXQueryDescUpscaleGetUpscaleRatioFromQualityMode *)h;
        if (d->qualityMode >= 5 || !d->pOutUpscaleRatio) return 6;
        *d->pOutUpscaleRatio = ratios[d->qualityMode];
        return 0;
    }
    case NG_FFX_QUERY_UPSCALE_RENDER_RES: {
        static const float ratios[] = {1.0f, 1.5f, 1.7f, 2.0f, 3.0f};
        NGFFXQueryDescUpscaleGetRenderResolutionFromQualityMode *d = (NGFFXQueryDescUpscaleGetRenderResolutionFromQualityMode *)h;
        if (d->qualityMode >= 5 || !d->displayWidth || !d->displayHeight || !d->pOutRenderWidth || !d->pOutRenderHeight || d->pOutRenderWidth == d->pOutRenderHeight) return 6;
        double w = d->displayWidth / (double)ratios[d->qualityMode];
        double v = d->displayHeight / (double)ratios[d->qualityMode];
        if (w < 1.0 || v < 1.0) return 6;
        uint32_t rw = (uint32_t)w, rh = (uint32_t)v;
        if (rw & 1u) ++rw;
        if (rh & 1u) ++rh;
        *d->pOutRenderWidth = rw; *d->pOutRenderHeight = rh;
        return 0;
    }
    case NG_FFX_QUERY_UPSCALE_JITTER_PHASE: {
        NGFFXQueryDescUpscaleGetJitterPhaseCount *d = (NGFFXQueryDescUpscaleGetJitterPhaseCount *)h;
        if (!d->renderWidth || !d->displayWidth || !d->pOutPhaseCount) return 6;
        double r = (double)d->displayWidth / (double)d->renderWidth;
        double n = 8.0 * r * r;
        if (n < 1.0 || n > 2147483647.0) return 6;
        *d->pOutPhaseCount = (int32_t)n;
        return 0;
    }
    case NG_FFX_QUERY_UPSCALE_JITTER_OFFSET: {
        NGFFXQueryDescUpscaleGetJitterOffset *d = (NGFFXQueryDescUpscaleGetJitterOffset *)h;
        if (d->index < 0 || d->phaseCount <= 0 || !d->pOutX || !d->pOutY || d->pOutX == d->pOutY) return 6;
        uint32_t n = (uint32_t)(d->index % d->phaseCount) + 1u;
        *d->pOutX = (float)(ng_ffx_radical_inverse(n, 2) - 0.5);
        *d->pOutY = (float)(ng_ffx_radical_inverse(n, 3) - 0.5);
        return 0;
    }
    case NG_FFX_QUERY_UPSCALE_GPU_MEM: {
        NGFFXQueryDescUpscaleGetGPUMemoryUsage *d = (NGFFXQueryDescUpscaleGetGPUMemoryUsage *)h;
        if (d->usage) { uint64_t *u = (uint64_t *)d->usage; u[0] = 0; u[1] = 0; }
        return 0;
    }
    case NG_FFX_QUERY_UPSCALE_GPU_MEM_V2:
        return 0;
    default:
        return 2;
    }
}

static void ng_ffx_destroy_dynamic_scaler(NGFFXContext *xc) {
    if (!xc) return;
    if (xc.scaler && xc.dynScaler) { mt8np_temporal_destroy(xc.scaler); xc.scaler = NULL; }
    if (xc.dynColorTex) { if (g_ng_dev) [g_ng_dev removeResidentLater:(id<MTLAllocation>)xc.dynColorTex]; xc.dynColorTex = nil; }
    if (xc.dynDepthTex) { if (g_ng_dev) [g_ng_dev removeResidentLater:(id<MTLAllocation>)xc.dynDepthTex]; xc.dynDepthTex = nil; }
    if (xc.dynMotionTex) { if (g_ng_dev) [g_ng_dev removeResidentLater:(id<MTLAllocation>)xc.dynMotionTex]; xc.dynMotionTex = nil; }
    xc.dynScaler = NO;
    xc.cfgDynamic = 0;
    xc.dynInW = xc.dynInH = xc.dynOutW = xc.dynOutH = 0;
}
static int ng_ffx_sync_enabled(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("MT8_FFX_SYNC"); v = (e && !strcmp(e, "0")) ? 0 : 1; }
    return v;
}
static int ng_ffx_prepare_scaler(NGFFXContext *xc, id<MTLDevice> dev, id<MTLTexture> color, id<MTLTexture> depth, id<MTLTexture> motion, id<MTLTexture> output) {
    MT8NPContext np = ng_np_context();
    if (!np) return 0;
    MT8NPFormat cf = mt8np_format_from_native((uint32_t)color.pixelFormat);
    MT8NPFormat df = mt8np_format_from_native((uint32_t)depth.pixelFormat);
    MT8NPFormat mf = mt8np_format_from_native((uint32_t)motion.pixelFormat);
    MT8NPFormat of = mt8np_format_from_native((uint32_t)output.pixelFormat);
    if (cf == MT8NP_FMT_UNDEFINED || df == MT8NP_FMT_UNDEFINED || mf == MT8NP_FMT_UNDEFINED || of == MT8NP_FMT_UNDEFINED) {
        if (xc.failures < 8) NG_LOG("[MT8-FFX] scaler: unsupported format color=%lu depth=%lu motion=%lu out=%lu", (unsigned long)color.pixelFormat, (unsigned long)depth.pixelFormat, (unsigned long)motion.pixelFormat, (unsigned long)output.pixelFormat);
        return 0;
    }
    uint32_t inW = (uint32_t)color.width, inH = (uint32_t)color.height;
    uint32_t outW = (uint32_t)output.width, outH = (uint32_t)output.height;
    uint32_t cfgFlags = xc.flags & (NG_FFX_FLAG_AUTO_EXPOSURE | NG_FFX_FLAG_DISPLAY_RES_MV | NG_FFX_FLAG_JITTERED_MV);
    static int dynEnv = -1;
    if (dynEnv < 0) { const char *v = getenv("MT8_FFX_DYNAMIC"); dynEnv = (v && !strcmp(v, "0")) ? 0 : 1; }
    BOOL wantDynamic = dynEnv && (xc.flags & NG_FFX_FLAG_DYNAMIC_RES) != 0 && xc.maxRenderW >= 256 && xc.maxRenderH >= 256 &&
                       inW <= xc.maxRenderW && inH <= xc.maxRenderH &&
                       depth.width <= xc.maxRenderW && depth.height <= xc.maxRenderH &&
                       motion.width <= xc.maxRenderW && motion.height <= xc.maxRenderH;
    if (wantDynamic) {
        uint32_t dw = xc.maxRenderW, dh = xc.maxRenderH;
        if (xc.scaler && xc.dynScaler && xc.cfgColorFmt == (uint32_t)cf && xc.cfgDepthFmt == (uint32_t)df &&
            xc.cfgMotionFmt == (uint32_t)mf && xc.cfgOutFmt == (uint32_t)of && xc.cfgFlags == cfgFlags &&
            xc.dynInW == dw && xc.dynInH == dh && xc.dynOutW == outW && xc.dynOutH == outH) return 1;
        if (xc.dynScaler) ng_ffx_destroy_dynamic_scaler(xc);
        MT8NPCaps caps; memset(&caps, 0, sizeof caps);
        char capErr[128] = {0};
        mt8np_query_caps(np, &caps, capErr, sizeof capErr);
        float minS = caps.temporal_input_content_min_scale, maxS = caps.temporal_input_content_max_scale;
        if (!(minS >= 1.0f && minS <= 4.0f)) minS = 1.0f;
        if (!(maxS >= minS && maxS <= 8.0f)) maxS = MAX(minS, 3.0f);
        MT8NPTemporalDesc td; mt8np_temporal_desc_init(&td);
        td.input_format = (uint32_t)cf; td.output_format = (uint32_t)of; td.depth_format = (uint32_t)df; td.motion_format = (uint32_t)mf;
        td.input_width = dw; td.input_height = dh; td.output_width = outW; td.output_height = outH;
        td.auto_exposure = (cfgFlags & NG_FFX_FLAG_AUTO_EXPOSURE) ? 1u : 0u;
        td.output_resolution_motion_vectors = (cfgFlags & NG_FFX_FLAG_DISPLAY_RES_MV) ? 1u : 0u;
        td.jittered_motion_vectors = (cfgFlags & NG_FFX_FLAG_JITTERED_MV) ? 1u : 0u;
        td.synchronous_init = ng_ffx_sync_enabled() ? 1u : 0u;
        td.reactive_mask_enabled = 0u;
        td.input_content_properties_enabled = 1u;
        td.input_content_min_scale = minS;
        td.input_content_max_scale = maxS;
        td.label = "mt8-native-ffx-temporal-dynamic";
        char err[256] = {0}; MT8NPTemporalScaler ts = NULL;
        uint64_t t0 = ng_now_ns();
        uint64_t mtlBefore = g_mtl_device ? g_mtl_device.currentAllocatedSize : 0;
        int rc = mt8np_temporal_create(np, &td, &ts, err, sizeof err);
        double createMs = (double)(ng_now_ns() - t0) / 1e6;
        uint64_t mtlAfter = g_mtl_device ? g_mtl_device.currentAllocatedSize : 0;
        if (rc == MT8NP_OK && ts) {
            MT8NPTemporalInfo ti; memset(&ti, 0, sizeof ti); ti.struct_size = sizeof ti;
            mt8np_temporal_query(ts, &ti);
            id<MTLTexture> wc = nil, wd = nil, wm = nil;
            @try {
                MTLTextureDescriptor *tdc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:color.pixelFormat width:dw height:dh mipmapped:NO];
                tdc.usage = (MTLTextureUsage)ti.color_texture_usage; tdc.storageMode = MTLStorageModePrivate;
                wc = [dev newTextureWithDescriptor:tdc];
                MTLTextureDescriptor *tdd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:depth.pixelFormat width:dw height:dh mipmapped:NO];
                tdd.usage = (MTLTextureUsage)ti.depth_texture_usage; tdd.storageMode = MTLStorageModePrivate;
                wd = [dev newTextureWithDescriptor:tdd];
                MTLTextureDescriptor *tdm = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:motion.pixelFormat width:dw height:dh mipmapped:NO];
                tdm.usage = (MTLTextureUsage)ti.motion_texture_usage; tdm.storageMode = MTLStorageModePrivate;
                wm = [dev newTextureWithDescriptor:tdm];
            } @catch (NSException *ex) { (void)ex; wc = wd = wm = nil; }
            if (wc && wd && wm) {
                xc.scaler = ts; xc.dynScaler = YES;
                xc.dynColorTex = wc; xc.dynDepthTex = wd; xc.dynMotionTex = wm;
                xc.dynInW = dw; xc.dynInH = dh; xc.dynOutW = outW; xc.dynOutH = outH;
                xc.cfgColorFmt = (uint32_t)cf; xc.cfgDepthFmt = (uint32_t)df; xc.cfgMotionFmt = (uint32_t)mf; xc.cfgOutFmt = (uint32_t)of;
                xc.cfgInW = dw; xc.cfgInH = dh; xc.cfgOutW = outW; xc.cfgOutH = outH; xc.cfgFlags = cfgFlags; xc.cfgDynamic = 1;
                xc.outReqFmt = 0;
                NG_LOG("[MT8-FFX] scaler: created mode=dynamic colorFmt=%d depthFmt=%d motionFmt=%d outFmt=%d %ux%u->%ux%u flags=0x%x sync=%d create_ms=%.1f pool=0 cap=0 mtl_after_mb=%.0f mtl_delta_mb=%+.1f scale=%.2f..%.2f wrappers=%ux%u usage req c=%u d=%u m=%u o=%u",
                       (int)cf, (int)df, (int)mf, (int)of, dw, dh, outW, outH, xc.flags, ng_ffx_sync_enabled(), createMs,
                       (double)mtlAfter / 1e6, ((double)mtlAfter - (double)mtlBefore) / 1e6, minS, maxS, dw, dh,
                       ti.color_texture_usage, ti.depth_texture_usage, ti.motion_texture_usage, ti.output_texture_usage);
                return 1;
            }
            if (ts) mt8np_temporal_destroy(ts);
            static _Atomic int dynWrapLog; if (atomic_fetch_add(&dynWrapLog, 1) < 4) NG_LOG("[MT8-FFX] dynamic scaler wrapper allocation failed %ux%u", dw, dh);
        } else {
            if (ts) mt8np_temporal_destroy(ts);
            static _Atomic int dynFailLog; if (atomic_fetch_add(&dynFailLog, 1) < 4) NG_LOG("[MT8-FFX] dynamic scaler creation failed rc=%d %ux%u->%ux%u scale=%.2f..%.2f: %s", rc, dw, dh, outW, outH, minS, maxS, err);
        }
        /* fall back to direct-size scaler path */
    } else if (xc.dynScaler) {
        ng_ffx_destroy_dynamic_scaler(xc);
    }
    if (!xc.scalerPool) xc.scalerPool = [NSMutableArray new];
    uint32_t useSeq = ++xc.scalerUseSeq;
    /* Direct-size MetalFX scaler cache. The dynamic-content MetalFX path (single max-size
     * scaler + per-frame inputContentWidth/Height + wrapper copies) produced multi-second
     * GPU stalls/timeouts in the front-end; direct scalers created synchronously are fast
     * and stable. Cache per input size (LRU) so dynamic-resolution oscillation reuses a
     * warm scaler instead of synchronously compiling/destroying one on every size change. */
    for (NGFFXCachedScaler *e in xc.scalerPool) {
        if (e.scaler && e.cf == (uint32_t)cf && e.df == (uint32_t)df && e.mf == (uint32_t)mf && e.of == (uint32_t)of &&
            e.inW == inW && e.inH == inH && e.outW == outW && e.outH == outH && e.flags == cfgFlags) {
            e.useSeq = useSeq;
            xc.scaler = (MT8NPTemporalScaler)e.scaler;
            xc.cfgColorFmt = (uint32_t)cf; xc.cfgDepthFmt = (uint32_t)df; xc.cfgMotionFmt = (uint32_t)mf; xc.cfgOutFmt = (uint32_t)of;
            xc.cfgInW = inW; xc.cfgInH = inH; xc.cfgOutW = outW; xc.cfgOutH = outH; xc.cfgFlags = cfgFlags; xc.cfgDynamic = 0;
            return 1;
        }
    }
    /* Direct-size MetalFX scalers cost ~60 ms to create synchronously. Dynamic resolution
     * walks through several sizes, so a tiny LRU cache thrashes; 5 keeps the observed
     * working set warm without rebuilding scalers during traversal. */
    int cacheCap = 5;
    const char *cv = getenv("MT8_FFX_CACHE");
    if (cv && *cv) { int x = atoi(cv); if (x >= 1 && x <= 12) cacheCap = x; }
    while ((int)xc.scalerPool.count >= cacheCap) {
        NSUInteger best = 0; uint32_t bestSeq = UINT32_MAX;
        for (NSUInteger i = 0; i < xc.scalerPool.count; i++) {
            NGFFXCachedScaler *e = xc.scalerPool[i];
            if (e.useSeq < bestSeq) { bestSeq = e.useSeq; best = i; }
        }
        NGFFXCachedScaler *ev = xc.scalerPool[best];
        if (ev.scaler) {
            uint64_t evBefore = g_mtl_device ? g_mtl_device.currentAllocatedSize : 0;
            if (xc.scaler == (MT8NPTemporalScaler)ev.scaler) xc.scaler = NULL;
            mt8np_temporal_destroy((MT8NPTemporalScaler)ev.scaler);
            uint64_t evAfter = g_mtl_device ? g_mtl_device.currentAllocatedSize : 0;
            static _Atomic int evlog; if (atomic_fetch_add(&evlog, 1) < 8)
                NG_LOG("[MT8-FFX] scaler cache evict %ux%u (pool=%lu cap=%d) mtl_after_mb=%.0f mtl_delta_mb=%+.1f",
                       ev.inW, ev.inH, (unsigned long)xc.scalerPool.count - 1, cacheCap,
                       (double)evAfter / 1e6, ((double)evAfter - (double)evBefore) / 1e6);
        }
        [xc.scalerPool removeObjectAtIndex:best];
    }
    if (!xc.scalerPool) xc.scalerPool = [NSMutableArray new];
    MT8NPTemporalDesc td; mt8np_temporal_desc_init(&td);
    td.input_format = (uint32_t)cf; td.output_format = (uint32_t)of; td.depth_format = (uint32_t)df; td.motion_format = (uint32_t)mf;
    td.input_width = inW; td.input_height = inH; td.output_width = outW; td.output_height = outH;
    td.auto_exposure = (cfgFlags & NG_FFX_FLAG_AUTO_EXPOSURE) ? 1u : 0u;
    td.output_resolution_motion_vectors = (cfgFlags & NG_FFX_FLAG_DISPLAY_RES_MV) ? 1u : 0u;
    td.jittered_motion_vectors = (cfgFlags & NG_FFX_FLAG_JITTERED_MV) ? 1u : 0u;
    static int syncEnv = -1;
    if (syncEnv < 0) { const char *e = getenv("MT8_FFX_SYNC"); syncEnv = (e && !strcmp(e, "0")) ? 0 : 1; }
    td.synchronous_init = syncEnv ? 1u : 0u;
    td.reactive_mask_enabled = 0u;
    td.input_content_properties_enabled = 0u;
    td.label = "mt8-native-ffx-temporal";
    char err[256] = {0};
    MT8NPTemporalScaler ts = NULL;
    uint64_t t0 = ng_now_ns();
    uint64_t mtlBefore = g_mtl_device ? g_mtl_device.currentAllocatedSize : 0;
    int rc = mt8np_temporal_create(np, &td, &ts, err, sizeof err);
    double createMs = (double)(ng_now_ns() - t0) / 1e6;
    uint64_t mtlAfter = g_mtl_device ? g_mtl_device.currentAllocatedSize : 0;
    if (rc != MT8NP_OK || !ts) {
        if (ts) mt8np_temporal_destroy(ts);
        if (xc.failures < 8) NG_LOG("[MT8-FFX] scaler: creation failed rc=%d colorFmt=%lu depthFmt=%lu motionFmt=%lu outFmt=%lu %ux%u->%ux%u flags=0x%x: %s", rc, (unsigned long)cf, (unsigned long)df, (unsigned long)mf, (unsigned long)of, inW, inH, outW, outH, xc.flags, err);
        return 0;
    }
    MT8NPTemporalInfo ti; memset(&ti, 0, sizeof ti); ti.struct_size = sizeof ti;
    mt8np_temporal_query(ts, &ti);
    NGFFXCachedScaler *ne = [NGFFXCachedScaler new];
    ne.scaler = (void *)ts; ne.cf = (uint32_t)cf; ne.df = (uint32_t)df; ne.mf = (uint32_t)mf; ne.of = (uint32_t)of;
    ne.inW = inW; ne.inH = inH; ne.outW = outW; ne.outH = outH; ne.flags = cfgFlags; ne.useSeq = useSeq;
    [xc.scalerPool addObject:ne];
    xc.scaler = ts;
    xc.cfgColorFmt = (uint32_t)cf; xc.cfgDepthFmt = (uint32_t)df; xc.cfgMotionFmt = (uint32_t)mf; xc.cfgOutFmt = (uint32_t)of;
    xc.cfgInW = inW; xc.cfgInH = inH; xc.cfgOutW = outW; xc.cfgOutH = outH; xc.cfgFlags = cfgFlags; xc.cfgDynamic = 0;
    xc.outReqFmt = 0;
    NG_LOG("[MT8-FFX] scaler: created colorFmt=%d depthFmt=%d motionFmt=%d outFmt=%d %ux%u->%ux%u flags=0x%x sync=%d create_ms=%.1f pool=%lu cap=%d mtl_after_mb=%.0f mtl_delta_mb=%+.1f usage req c=%u d=%u m=%u o=%u actual c=%lu d=%lu m=%lu o=%lu outStorage=%lu",
           (int)cf, (int)df, (int)mf, (int)of, inW, inH, outW, outH, xc.flags, syncEnv, createMs, (unsigned long)xc.scalerPool.count, cacheCap,
           (double)mtlAfter / 1e6, ((double)mtlAfter - (double)mtlBefore) / 1e6,
           ti.color_texture_usage, ti.depth_texture_usage, ti.motion_texture_usage, ti.output_texture_usage,
           (unsigned long)color.usage, (unsigned long)depth.usage, (unsigned long)motion.usage, (unsigned long)output.usage, (unsigned long)output.storageMode);
    return 1;
}

static void ng_ffx_encode(NGCommand *cmd, NGFFXContext *xc, const NGFFXDispatchDescUpscale *d) {
    id<MTLTexture> color = ng_ffx_tex_from_handle((uint64_t)(uintptr_t)d->color.resource);
    id<MTLTexture> depth = ng_ffx_tex_from_handle((uint64_t)(uintptr_t)d->depth.resource);
    id<MTLTexture> motion = ng_ffx_tex_from_handle((uint64_t)(uintptr_t)d->motionVectors.resource);
    id<MTLTexture> output = ng_ffx_tex_from_handle((uint64_t)(uintptr_t)d->output.resource);
    id<MTLTexture> exposure = ng_ffx_tex_from_handle((uint64_t)(uintptr_t)d->exposure.resource);
    if (!color || !depth || !motion || !output) {
        if (xc.failures < 8) NG_LOG("[MT8-FFX] dispatch: unresolved resource handles color=%p depth=%p motion=%p output=%p", (__bridge void *)color, (__bridge void *)depth, (__bridge void *)motion, (__bridge void *)output);
        return;
    }
    @synchronized (xc) {
        if (!ng_ffx_prepare_scaler(xc, cmd.device.dev, color, depth, motion, output)) return;
        MT8NPTemporalInfo ti; memset(&ti, 0, sizeof ti); ti.struct_size = sizeof ti;
        if (mt8np_temporal_query(xc.scaler, &ti) != MT8NP_OK) return;
        uint32_t reqUsage = ti.output_texture_usage;
        if (output.storageMode != MTLStorageModePrivate || (output.usage & (NSUInteger)reqUsage) != (NSUInteger)reqUsage) {
            if (!xc.scalerOutput || xc.outReqFmt != (uint32_t)output.pixelFormat || xc.outReqW != (uint32_t)output.width || xc.outReqH != (uint32_t)output.height || xc.outReqUsage != reqUsage) {
                id<MTLTexture> oldOut = xc.scalerOutput;
                MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:output.pixelFormat width:output.width height:output.height mipmapped:NO];
                td.usage = (MTLTextureUsage)reqUsage;
                td.storageMode = MTLStorageModePrivate;
                xc.scalerOutput = [cmd.device.dev newTextureWithDescriptor:td];
                if (oldOut && oldOut != xc.scalerOutput && g_ng_dev) [g_ng_dev removeResidentLater:(id<MTLAllocation>)oldOut];
                xc.outReqFmt = (uint32_t)output.pixelFormat; xc.outReqW = (uint32_t)output.width; xc.outReqH = (uint32_t)output.height; xc.outReqUsage = reqUsage;
            }
        } else {
            xc.scalerOutput = nil;
        }
        id<MTLTexture> scalerOut = xc.scalerOutput ?: output;
        if (!scalerOut) { if (xc.failures < 8) NG_LOG("[MT8-FFX] encode: failed to allocate private scaler output"); return; }

        ng_ffx_mark_handle_resident(cmd, (uint64_t)(uintptr_t)d->color.resource);
        ng_ffx_mark_handle_resident(cmd, (uint64_t)(uintptr_t)d->depth.resource);
        ng_ffx_mark_handle_resident(cmd, (uint64_t)(uintptr_t)d->motionVectors.resource);
        ng_ffx_mark_handle_resident(cmd, (uint64_t)(uintptr_t)d->output.resource);
        if (scalerOut != output) [cmd useResident:(id<MTLAllocation>)scalerOut];
        if (d->exposure.resource) ng_ffx_mark_handle_resident(cmd, (uint64_t)(uintptr_t)d->exposure.resource);
        BOOL hadRender = (cmd.renderEnc != nil);
        MTL4RenderPassDescriptor *savedPass = hadRender ? cmd.pass : nil;
        uint32_t contentW = d->renderSize.width ? d->renderSize.width : (uint32_t)color.width;
        uint32_t contentH = d->renderSize.height ? d->renderSize.height : (uint32_t)color.height;
        NSUInteger limW = MIN(color.width, MIN(depth.width, motion.width));
        NSUInteger limH = MIN(color.height, MIN(depth.height, motion.height));
        if (contentW > limW) contentW = (uint32_t)limW;
        if (contentH > limH) contentH = (uint32_t)limH;
        if (contentW == 0) contentW = (uint32_t)limW;
        if (contentH == 0) contentH = (uint32_t)limH;

        // Close active encoders and order all prior queue work before MetalFX.
        [cmd endActiveEncoders];
        BOOL dyn = xc.dynScaler ? YES : NO;
        id<MTLTexture> srcColor = color, srcDepth = depth, srcMotion = motion;
        if (dyn) {
            id<MTL4ComputeCommandEncoder> dce = [cmd.cb computeCommandEncoder];
            if (dce && xc.dynColorTex && xc.dynDepthTex && xc.dynMotionTex) {
                [cmd useResident:(id<MTLAllocation>)xc.dynColorTex];
                [cmd useResident:(id<MTLAllocation>)xc.dynDepthTex];
                [cmd useResident:(id<MTLAllocation>)xc.dynMotionTex];
                NSUInteger cw = MIN(color.width, (NSUInteger)xc.dynInW), ch = MIN(color.height, (NSUInteger)xc.dynInH);
                NSUInteger dw = MIN(depth.width, (NSUInteger)xc.dynInW), dh = MIN(depth.height, (NSUInteger)xc.dynInH);
                NSUInteger mw = MIN(motion.width, (NSUInteger)xc.dynInW), mh = MIN(motion.height, (NSUInteger)xc.dynInH);
                [dce copyFromTexture:color sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(cw, ch, 1)
                           toTexture:xc.dynColorTex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
                [dce copyFromTexture:depth sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(dw, dh, 1)
                           toTexture:xc.dynDepthTex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
                [dce copyFromTexture:motion sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(mw, mh, 1)
                           toTexture:xc.dynMotionTex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
                [dce endEncoding];
                srcColor = xc.dynColorTex; srcDepth = xc.dynDepthTex; srcMotion = xc.dynMotionTex;
            } else if (dce) {
                [dce endEncoding];
            } else {
                xc.failures++;
                if (xc.failures <= 8) NG_LOG("[MT8-FFX] dynamic scaler: compute encoder allocation failed; skipping frame");
                return;
            }
        }
        ng_ensure_compute_tag(cmd, 0x25);
        ng_clear_compute_encoder(cmd);

        MT8NPTemporalFrame fr; memset(&fr, 0, sizeof fr); fr.struct_size = sizeof fr;
        fr.flags = ((d->reset || xc.frames == 0) ? MT8NP_TEMPORAL_FRAME_FLAG_RESET : 0u) |
                   ((xc.flags & NG_FFX_FLAG_DEPTH_INVERTED) ? MT8NP_TEMPORAL_FRAME_FLAG_DEPTH_REVERSED : 0u);
        if (!exposure) fr.flags |= MT8NP_TEMPORAL_FRAME_FLAG_NO_EXPOSURE_TEXTURE;
        fr.color_texture = (__bridge void *)srcColor;
        fr.depth_texture = (__bridge void *)srcDepth;
        fr.motion_texture = (__bridge void *)srcMotion;
        fr.output_texture = (__bridge void *)scalerOut;
        fr.exposure_texture = exposure ? (__bridge void *)exposure : NULL;
        fr.jitter_offset_x = d->jitterOffset.x; fr.jitter_offset_y = d->jitterOffset.y;
        fr.motion_vector_scale_x = d->motionVectorScale.x; fr.motion_vector_scale_y = d->motionVectorScale.y;
        fr.pre_exposure = d->preExposure > 0.0f ? d->preExposure : 1.0f;
        fr.input_content_width = contentW; fr.input_content_height = contentH;
        {
            static _Atomic int trlog[2];
            uint64_t curKey = ((uint64_t)contentW << 32) | contentH;
            uint64_t curSrc = ((uint64_t)color.width << 48) ^ ((uint64_t)color.height << 32) ^ ((uint64_t)depth.width << 16) ^ depth.height;
            static uint64_t lastKey = 0, lastSrc = 0;
            static _Atomic int chgLog;
            BOOL chg = (curKey != lastKey || curSrc != lastSrc);
            if (chg && atomic_fetch_add(&chgLog, 1) < 24) {
                lastKey = curKey; lastSrc = curSrc;
                NG_LOG("[MT8-FFX] input#%llu frame=%llu render=%ux%u src c=%lux%lu d=%lux%lu m=%lux%lu out=%lux%lu reset=%d pool=%lu", (unsigned long long)xc.frames, (unsigned long long)(uint64_t)atomic_fetch_add(&g_ffxDiagFrame, 1), contentW, contentH, (unsigned long)color.width,(unsigned long)color.height,(unsigned long)depth.width,(unsigned long)depth.height,(unsigned long)motion.width,(unsigned long)motion.height,(unsigned long)output.width,(unsigned long)output.height, (int)((fr.flags & MT8NP_TEMPORAL_FRAME_FLAG_RESET) != 0), (unsigned long)xc.scalerPool.count);
            }
            int k = atomic_fetch_add(&trlog[0], 1);
            if (k < 4 || (k >= 100 && k < 118 && (k % 2) == 0)) {
                NG_LOG("[MT8-FFX] enc seq=%d render=%ux%u out=%lux%lu reset=%d jitter=(%.3f,%.3f) mv=(%.1f,%.1f)", k, contentW, contentH, (unsigned long)output.width,(unsigned long)output.height, (int)((fr.flags & MT8NP_TEMPORAL_FRAME_FLAG_RESET) != 0), d->jitterOffset.x, d->jitterOffset.y, d->motionVectorScale.x, d->motionVectorScale.y);
            }
        }

        char err[256] = {0};
        int rc = mt8np_temporal_set_frame(xc.scaler, &fr, err, sizeof err);
        if (rc == MT8NP_OK) rc = mt8np_temporal_encode(xc.scaler, (__bridge void *)cmd.cb, err, sizeof err);
        if (rc == MT8NP_OK) {
            if (scalerOut != output) {
                id<MTL4ComputeCommandEncoder> ce = ng_ensure_compute_tag(cmd, 0x25);
                [ce copyFromTexture:scalerOut sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                          sourceSize:MTLSizeMake(scalerOut.width, scalerOut.height, 1)
                           toTexture:output destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
                ng_clear_compute_encoder(cmd);
            }
            if (hadRender && savedPass) {
                for (int i = 0; i < 8; i++) if (savedPass.colorAttachments[i].texture) savedPass.colorAttachments[i].loadAction = MTLLoadActionLoad;
                if (savedPass.depthAttachment.texture) savedPass.depthAttachment.loadAction = MTLLoadActionLoad;
                if (savedPass.stencilAttachment.texture) savedPass.stencilAttachment.loadAction = MTLLoadActionLoad;
                id<MTL4RenderCommandEncoder> e = [cmd.cb renderCommandEncoderWithDescriptor:savedPass];
                if (e) {
                    [e barrierAfterQueueStages:(MTLStageVertex | MTLStageFragment | MTLStageDispatch | MTLStageBlit | MTLStageAccelerationStructure)
                                  beforeStages:(MTLStageVertex | MTLStageFragment | MTLStageDispatch | MTLStageBlit)
                            visibilityOptions:MTL4VisibilityOptionDevice];
                    ng_attach_tables(cmd, e, YES);
                    cmd.renderEnc = e; cmd.pass = savedPass; cmd.passOpen = YES;
                    [cmd invalidateRenderEncoderState];
                }
            }
            [cmd invalidateComputeEncoderState];
            xc.frames++;
            if (xc.frames <= 4) NG_LOG("[MT8-FFX] encode#%llu MetalFX dispatched render=%ux%u upscale=%ux%u mvScale=(%.2f,%.2f) jitter=(%.4f,%.4f) reset=%d preExp=%.3f depthRev=%d outStorage=%lu",
                (unsigned long long)xc.frames, contentW, contentH, d->upscaleSize.width, d->upscaleSize.height,
                d->motionVectorScale.x, d->motionVectorScale.y, d->jitterOffset.x, d->jitterOffset.y,
                (int)((fr.flags & MT8NP_TEMPORAL_FRAME_FLAG_RESET) != 0), fr.pre_exposure, (int)((fr.flags & MT8NP_TEMPORAL_FRAME_FLAG_DEPTH_REVERSED) != 0),
                (unsigned long)output.storageMode);
            if (ng_fg_enabled()) {
                NGFrameGen *fg = ng_fg_state();
                @synchronized (fg) {
                    fg.pendingValid = YES;
                    fg.pendingDepth = depth;
                    fg.pendingMotion = motion;
                    fg.pendingInW = (uint32_t)depth.width; fg.pendingInH = (uint32_t)depth.height;
                    fg.pendingOutW = (uint32_t)output.width; fg.pendingOutH = (uint32_t)output.height;
                    float fgNear = d->cameraNear, fgFar = d->cameraFar;
                    if (fgNear <= 0.0f) fgNear = 0.1f;
                    if (fgFar <= 0.0f) fgFar = 1000.0f;
                    if (fgNear > fgFar) { float ft = fgNear; fgNear = fgFar; fgFar = ft; }
                    fg.pendingNear = fgNear;
                    fg.pendingFar = fgFar;
                    fg.pendingFovRads = d->cameraFovAngleVertical;
                    fg.pendingMvX = d->motionVectorScale.x;
                    fg.pendingMvY = d->motionVectorScale.y;
                    fg.pendingJitterX = d->jitterOffset.x;
                    fg.pendingJitterY = d->jitterOffset.y;
                    fg.pendingDepthReversed = (xc.flags & NG_FFX_FLAG_DEPTH_INVERTED) ? YES : NO;
                    fg.pendingReset = (d->reset || xc.frames <= 1) ? YES : NO;
                    if (xc.frames <= 4) NG_LOG("[MT8-FG] input#%llu depth=%lux%lu fmt=%lu motion=%lux%lu fmt=%lu out=%lux%lu fmt=%lu mv=(%.3f,%.3f) jitter=(%.3f,%.3f) near=%.3f far=%.1f fovRads=%.3f reset=%d",
                        (unsigned long long)xc.frames, (unsigned long)depth.width, (unsigned long)depth.height, (unsigned long)depth.pixelFormat,
                        (unsigned long)motion.width, (unsigned long)motion.height, (unsigned long)motion.pixelFormat,
                        (unsigned long)output.width, (unsigned long)output.height, (unsigned long)output.pixelFormat,
                        d->motionVectorScale.x, d->motionVectorScale.y, d->jitterOffset.x, d->jitterOffset.y,
                        d->cameraNear, d->cameraFar, d->cameraFovAngleVertical, fg.pendingReset ? 1 : 0);
                }
            }
        } else {
            xc.failures++;
            if (xc.failures <= 8) NG_LOG("[MT8-FFX] encode: MetalFX encode failed rc=%d: %s", rc, err);
            if (hadRender && savedPass) {
                for (int i = 0; i < 8; i++) if (savedPass.colorAttachments[i].texture) savedPass.colorAttachments[i].loadAction = MTLLoadActionLoad;
                if (savedPass.depthAttachment.texture) savedPass.depthAttachment.loadAction = MTLLoadActionLoad;
                if (savedPass.stencilAttachment.texture) savedPass.stencilAttachment.loadAction = MTLLoadActionLoad;
                id<MTL4RenderCommandEncoder> e = [cmd.cb renderCommandEncoderWithDescriptor:savedPass];
                if (e) {
                    [e barrierAfterQueueStages:(MTLStageVertex | MTLStageFragment | MTLStageDispatch | MTLStageBlit | MTLStageAccelerationStructure)
                                  beforeStages:(MTLStageVertex | MTLStageFragment)
                            visibilityOptions:MTL4VisibilityOptionDevice];
                    ng_attach_tables(cmd, e, YES);
                    cmd.renderEnc = e; cmd.pass = savedPass; cmd.passOpen = YES;
                    [cmd invalidateRenderEncoderState];
                }
            }
        }
    }
}

int mt8_native_guest_ffx_active(void) { return g_ng_dev != nil ? 1 : 0; }

uint32_t mt8_native_guest_ffx_create(uint64_t *handle, const void *descPtr, const void *allocCallbacks) {
    if (!handle || *handle || !descPtr || allocCallbacks) return 6;
    const NGFFXCreateContextDescUpscale *desc = (const NGFFXCreateContextDescUpscale *)descPtr;
    if (desc->header.type != NG_FFX_CREATE_UPSCALE || desc->fpMessage) return 4;
    if (!desc->maxRenderSize.width || !desc->maxRenderSize.height || !desc->maxUpscaleSize.width || !desc->maxUpscaleSize.height) return 6;
    static NSLock *sInitLock; static dispatch_once_t once;
    dispatch_once(&once, ^{ sInitLock = [NSLock new]; (void)sInitLock; g_ffxContexts = [NSMutableDictionary new]; g_ffxLock = [NSLock new]; });
    NGFFXContext *ctx = [NGFFXContext new];
    ctx.flags = desc->flags; ctx.maxRenderW = desc->maxRenderSize.width; ctx.maxRenderH = desc->maxRenderSize.height;
    ctx.maxUpscaleW = desc->maxUpscaleSize.width; ctx.maxUpscaleH = desc->maxUpscaleSize.height;
    for (const NGFFXHeader *ext = desc->header.pNext; ext && ext != &desc->header; ext = ext->pNext) {
        if (ext->type == NG_FFX_CREATE_UPSCALE_VERSION) ctx.extVersion = ((const NGFFXCreateContextDescUpscaleVersion *)ext)->version;
    }
    uint64_t key = atomic_fetch_add(&g_ffxNextHandle, 1);
    [g_ffxLock lock]; g_ffxContexts[@(key)] = ctx; [g_ffxLock unlock];
    *handle = key;
    static _Atomic int cread; if (atomic_fetch_add(&cread, 1) < 4)
        NG_LOG("[MT8-FFX] create handle=0x%llx flags=0x%x maxRender=%ux%u maxUpscale=%ux%u extVersion=0x%x", (unsigned long long)key, ctx.flags, ctx.maxRenderW, ctx.maxRenderH, ctx.maxUpscaleW, ctx.maxUpscaleH, ctx.extVersion);
    return 0;
}

uint32_t mt8_native_guest_ffx_destroy(uint64_t *handle, const void *allocCallbacks) {
    if (!handle || !*handle || allocCallbacks) return 6;
    if (!g_ffxLock) return 6;
    [g_ffxLock lock];
    NGFFXContext *ctx = g_ffxContexts[@(*handle)];
    if (ctx) [g_ffxContexts removeObjectForKey:@(*handle)];
    [g_ffxLock unlock];
    if (!ctx) return 6;
    @synchronized (ctx) {
        if (ctx.dynScaler) ng_ffx_destroy_dynamic_scaler(ctx);
        if (ctx.scalerPool) {
            for (NGFFXCachedScaler *e in ctx.scalerPool) if (e.scaler) mt8np_temporal_destroy((MT8NPTemporalScaler)e.scaler);
            [ctx.scalerPool removeAllObjects];
        }
        ctx.scaler = NULL;
        if (ctx.scalerOutput) { if (g_ng_dev) [g_ng_dev removeResidentLater:(id<MTLAllocation>)ctx.scalerOutput]; ctx.scalerOutput = nil; }
        static _Atomic int dlog; if (atomic_fetch_add(&dlog, 1) < 4)
            NG_LOG("[MT8-FFX] destroy handle=0x%llx frames=%llu failures=%llu", (unsigned long long)*handle, (unsigned long long)ctx.frames, (unsigned long long)ctx.failures);
    }
    *handle = 0;
    return 0;
}

uint32_t mt8_native_guest_ffx_query(uint64_t *handle, void *descPtr) {
    NGFFXHeader *desc = (NGFFXHeader *)descPtr;
    if (!desc) return 6;
    if (!handle || !*handle) return ng_ffx_query_global(desc);
    NGFFXContext *ctx = ng_ffx_lookup(handle);
    if (!ctx) return 6;
    if (desc->type == NG_FFX_QUERY_GET_PROVIDER_VERSION) {
        NGFFXQueryGetProviderVersion *pv = (NGFFXQueryGetProviderVersion *)desc;
        if (desc->pNext || !pv->versionName) return 6;
        pv->versionId = 1; pv->versionName = "MacTech8 Native MetalFX temporal 4.1.2";
        return 0;
    }
    if (desc->type == NG_FFX_QUERY_UPSCALE_RESOURCE_REQ) {
        NGFFXQueryDescUpscaleGetResourceRequirements *rr = (NGFFXQueryDescUpscaleGetResourceRequirements *)desc;
        if (desc->pNext) return 6;
        rr->required_resources = 1ull | 2ull | 4ull | 8ull;
        rr->optional_resources = 16ull | 32ull;
        return 0;
    }
    return ng_ffx_query_global(desc);
}

uint32_t mt8_native_guest_ffx_configure(uint64_t *handle, void *descPtr) {
    NGFFXHeader *desc = (NGFFXHeader *)descPtr;
    if (!desc || !handle || !*handle) return 6;
    NGFFXContext *ctx = ng_ffx_lookup(handle);
    if (!ctx) return 6;
    if (desc->type == NG_FFX_CONFIGURE_UPSCALE_KEY_VALUE) return 0;
    return 6;
}

uint32_t mt8_native_guest_ffx_dispatch(uint64_t *handle, void *descPtr) {
    NGFFXDispatchDescUpscale *desc = (NGFFXDispatchDescUpscale *)descPtr;
    if (!desc || !handle || !*handle) return 6;
    if (desc->header.type != NG_FFX_DISPATCH_UPSCALE || desc->header.pNext) return 2;
    NGFFXContext *ctx = ng_ffx_lookup(handle);
    if (!ctx) return 6;
    if (!desc->commandList) return 6;
    NGCommand *cmd = ng_cmd((uint64_t)(uintptr_t)desc->commandList);
    if (!cmd || !cmd.recording) {
        static _Atomic int clog; if (atomic_fetch_add(&clog, 1) < 4) NG_LOG("[MT8-FFX] dispatch: invalid commandList=%p recording=%d", desc->commandList, cmd ? (int)cmd.recording : -1);
        return 6;
    }
    ng_ffx_encode(cmd, ctx, desc);
    return 0;
}

// ---------------------------------------------------------------------------
// Native presentation screenshot capture (PPM P6 from the CAMetalDrawable).
// ---------------------------------------------------------------------------
static pthread_mutex_t g_shotLock = PTHREAD_MUTEX_INITIALIZER;
static char *g_shotPending = NULL;

int mt8_native_guest_request_screenshot(const char *path) {
    if (!path || !*path) return 0;
    char *dup = strdup(path);
    if (!dup) return 0;
    pthread_mutex_lock(&g_shotLock);
    free(g_shotPending); g_shotPending = dup;
    pthread_mutex_unlock(&g_shotLock);
    return 1;
}

int mt8_native_guest_snapshot_request(void) {
    const char *p = getenv("MT8_SNAPSHOT_PATH");
    if (!p || !*p) p = "/private/tmp/mt8_snapshot.ppm";
    return mt8_native_guest_request_screenshot(p);
}

static void ng_capture_pending_screenshot(NGDevice *dev, id<MTLTexture> tex) {
    if (!dev || !tex) return;
    char *path = NULL;
    pthread_mutex_lock(&g_shotLock);
    if (g_shotPending) { path = g_shotPending; g_shotPending = NULL; }
    pthread_mutex_unlock(&g_shotLock);
    if (!path) return;
    ng_drain_submits(dev, 30.0);
    @autoreleasepool {
        MTLPixelFormat pf = tex.pixelFormat;
        BOOL bgra = (pf == MTLPixelFormatBGRA8Unorm || pf == MTLPixelFormatBGRA8Unorm_sRGB);
        BOOL rgba = (pf == MTLPixelFormatRGBA8Unorm || pf == MTLPixelFormatRGBA8Unorm_sRGB);
        if (!bgra && !rgba) { NG_LOG("screenshot failed: unsupported drawable format %lu", (unsigned long)pf); free(path); return; }
        NSUInteger w = tex.width, h = tex.height;
        if (!w || !h) { free(path); return; }
        NSUInteger bpr = (w * 4 + 255) & ~(NSUInteger)255;
        if (!dev.shotQueue) dev.shotQueue = [dev.dev newCommandQueue];
        id<MTLBuffer> buf = [dev.dev newBufferWithLength:bpr * h options:MTLResourceStorageModeShared];
        if (!dev.shotQueue || !buf) { NG_LOG("screenshot failed: no queue/buffer"); free(path); return; }
        id<MTLCommandBuffer> cb = [dev.shotQueue commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromTexture:tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1)
                   toBuffer:buf destinationOffset:0 destinationBytesPerRow:bpr destinationBytesPerImage:bpr * h];
        [bl endEncoding];
        [cb commit]; [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            NG_LOG("screenshot failed: blit status=%ld err=%s", (long)cb.status, cb.error ? cb.error.localizedDescription.UTF8String : "nil");
            free(path); return;
        }
        FILE *f = fopen(path, "wb");
        if (!f) { NG_LOG("screenshot failed: cannot open %s (%s)", path, strerror(errno)); free(path); return; }
        fprintf(f, "P6\n%lu %lu\n255\n", (unsigned long)w, (unsigned long)h);
        const uint8_t *src = (const uint8_t *)buf.contents;
        uint8_t *row = (uint8_t *)malloc(w * 3);
        if (!row) { fclose(f); free(path); return; }
        for (NSUInteger y = 0; y < h; y++) {
            const uint8_t *s = src + y * bpr;
            for (NSUInteger x = 0; x < w; x++) {
                if (bgra) { row[x * 3 + 0] = s[x * 4 + 2]; row[x * 3 + 1] = s[x * 4 + 1]; row[x * 3 + 2] = s[x * 4 + 0]; }
                else { row[x * 3 + 0] = s[x * 4 + 0]; row[x * 3 + 1] = s[x * 4 + 1]; row[x * 3 + 2] = s[x * 4 + 2]; }
            }
            fwrite(row, 1, w * 3, f);
        }
        free(row);
        fclose(f);
        NG_LOG("screenshot saved %s (%lux%lu fmt=%lu)", path, (unsigned long)w, (unsigned long)h, (unsigned long)pf);
    }
    free(path);
}
