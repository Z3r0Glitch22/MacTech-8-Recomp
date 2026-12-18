/*
 * V14A164/V14A166 Workstream A/B — PROVISIONAL native timestamp-query lifecycle.
 *
 * V14A166 amendment: record-time host-clock timestamps are NOT equivalent to
 * GPU execution timestamps. vkCmdWriteTimestamp and vkGetQueryPoolResults are
 * reclassified provisional and do not count toward complete Vulkan removal
 * until genuine Metal 4 GPU execution timestamps (MTL4CounterHeap facilities,
 * implemented in MT8NativeMetal4.m) are wired through native command
 * recording and validated in retail. This host-clock path remains the active
 * provisional fallback for the hybrid renderer; MT8_NATIVE_QUERY_POOLS=0
 * restores the historical Vulkan procs.
 *
 * Original V14A164 notes:
 *
 * Engine-side Vulkan timestamp-query operations are replaced with a native
 * monotonic-clock query-pool implementation that has no Vulkan/MoltenVK
 * object, descriptor or encoder dependency:
 *   vkCreateQueryPool / vkDestroyQueryPool / vkCmdResetQueryPool /
 *   vkCmdWriteTimestamp / vkGetQueryPoolResults
 *
 * Apple GPU/MoltenVK timestampPeriod is 1.0 ns; timestamps use
 * clock_gettime_nsec_np(CLOCK_UPTIME_RAW). Non-timestamp query types or pool
 * exhaustion fall back to the original Vulkan proc (selectable
 * MT8_NATIVE_QUERY_POOLS=0 fallback for the whole group).
 * Availability is recorded when the engine records the timestamp; this is a
 * record-time host clock, not a GPU post-execution timestamp — the engine uses
 * these pools for timing/pacing, and the representative retail flow validates
 * functional parity. vkCmdCopyQueryPoolResults remains on the fallback path
 * (not used in representative gameplay).
 */
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MT8_NQ_MAX_POOLS 64
#define MT8_NQ_MAX_QUERIES 65536u
#define MT8_NQ_QUERY_TYPE_TIMESTAMP 2u
#define MT8_NQ_64BIT 0x1u
#define MT8_NQ_WAIT 0x2u
#define MT8_NQ_WITH_AVAILABILITY 0x4u
#define MT8_NQ_PARTIAL 0x8u

typedef struct MT8NativeQueryPool {
    uint32_t active;
    uint32_t query_type;
    uint32_t query_count;
    uint64_t *timestamps;
    uint8_t *valid;
} MT8NativeQueryPool;

static MT8NativeQueryPool g_pools[MT8_NQ_MAX_POOLS];
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static int g_enabled = -1;
static int g_stats_on = -1;
static uint64_t g_last_log_ns;
static uint64_t g_c_create, g_c_create_fallback, g_c_reset, g_c_write,
                g_c_get, g_c_get_success, g_c_get_not_ready, g_c_destroy,
                g_c_copy_unsupported;
static uint64_t g_c_reset_fallback; /* atomic relaxed; wrapper increments for foreign-pool resets */

static int nq_enabled(void) {
    if (g_enabled < 0) {
        const char *v = getenv("MT8_NATIVE_QUERY_POOLS");
        g_enabled = (!v || !*v || v[0] != '0') ? 1 : 0;
    }
    return g_enabled;
}
static int nq_stats_on(void) {
    if (g_stats_on < 0) {
        const char *v = getenv("MT8_NATIVE_QUERY_STATS");
        g_stats_on = (v && v[0] == '1' && v[1] == '\0') ? 1 : 0;
    }
    return g_stats_on;
}
static void nq_maybe_log_locked(uint64_t now) {
    if (!nq_stats_on()) { return; }
    if (g_last_log_ns && now - g_last_log_ns < 2000000000ull) { return; }
    g_last_log_ns = now;
    uint64_t reset_fallback = __atomic_load_n(&g_c_reset_fallback, __ATOMIC_RELAXED);
    fprintf(stderr,
        "[MT8-NATIVE-QUERY] created=%llu create_fallback=%llu reset=%llu reset_fallback=%llu write_ts=%llu get=%llu get_success=%llu get_not_ready=%llu destroy=%llu copy_unsupported=%llu\n",
        (unsigned long long)g_c_create, (unsigned long long)g_c_create_fallback,
        (unsigned long long)g_c_reset, (unsigned long long)reset_fallback,
        (unsigned long long)g_c_write,
        (unsigned long long)g_c_get, (unsigned long long)g_c_get_success,
        (unsigned long long)g_c_get_not_ready, (unsigned long long)g_c_destroy,
        (unsigned long long)g_c_copy_unsupported);
    fflush(stderr);
}
static MT8NativeQueryPool *nq_lookup_locked(uint64_t handle) {
    /* Native pool handles are the exact addresses of entries in g_pools.
     * Validate range/alignment in O(1) instead of scanning 64 slots per
     * timestamp write/read (called every frame). Foreign MoltenVK handles
     * fall outside the table and still decline to the historical proc. */
    const uintptr_t base = (uintptr_t)&g_pools[0];
    const uintptr_t end = (uintptr_t)&g_pools[MT8_NQ_MAX_POOLS];
    if (handle < base || handle >= end) { return NULL; }
    const uintptr_t off = (uintptr_t)handle - base;
    if (off % sizeof(MT8NativeQueryPool) != 0) { return NULL; }
    MT8NativeQueryPool *p = &g_pools[off / sizeof(MT8NativeQueryPool)];
    return p->active ? p : NULL;
}

int mt8_native_query_pool_create(uint32_t query_type, uint32_t query_count, uint64_t *out_handle) {
    if (!out_handle) { return 0; }
    /* Only timestamp pools are fully independent: non-timestamp pools are
     * referenced by MoltenVK-internal commands such as
     * MVKCmdWriteAccelerationStructuresProperties and must remain real
     * MVKQueryPool objects for the hybrid renderer (fallback to Vulkan proc). */
    if (!nq_enabled() || query_type != MT8_NQ_QUERY_TYPE_TIMESTAMP ||
        query_count == 0 || query_count > MT8_NQ_MAX_QUERIES) {
        /* Caller (wrapper) records the single physical fallback create via
         * mt8_native_query_pool_note_create_fallback(); do not double-count. */
        return 0;
    }
    pthread_mutex_lock(&g_lock);
    for (int i = 0; i < MT8_NQ_MAX_POOLS; ++i) {
        MT8NativeQueryPool *p = &g_pools[i];
        if (!p->active && !p->timestamps) {
            p->timestamps = (uint64_t *)calloc(query_count, sizeof(uint64_t));
            p->valid = (uint8_t *)calloc(query_count, sizeof(uint8_t));
            if (!p->timestamps || !p->valid) {
                free(p->timestamps); free(p->valid);
                p->timestamps = NULL; p->valid = NULL;
                break;
            }
            p->query_type = query_type;
            p->query_count = query_count;
            p->active = 1;
            *out_handle = (uint64_t)(uintptr_t)p;
            g_c_create++;
            nq_maybe_log_locked(clock_gettime_nsec_np(CLOCK_UPTIME_RAW));
            pthread_mutex_unlock(&g_lock);
            return 1;
        }
    }
    /* Pool table exhausted: caller records the single fallback create. */
    pthread_mutex_unlock(&g_lock);
    return 0;
}

int mt8_native_query_pool_destroy(uint64_t handle) {
    pthread_mutex_lock(&g_lock);
    MT8NativeQueryPool *p = nq_lookup_locked(handle);
    if (!p) { pthread_mutex_unlock(&g_lock); return 0; }
    p->active = 0;
    p->query_count = 0;
    g_c_destroy++;
    nq_maybe_log_locked(clock_gettime_nsec_np(CLOCK_UPTIME_RAW));
    pthread_mutex_unlock(&g_lock);
    return 1;
}

int mt8_native_query_pool_reset(uint64_t handle, uint32_t first, uint32_t count) {
    pthread_mutex_lock(&g_lock);
    MT8NativeQueryPool *p = nq_lookup_locked(handle);
    if (!p) { pthread_mutex_unlock(&g_lock); return 0; }
    if (first < p->query_count) {
        uint32_t end = first + count;
        if (end > p->query_count || end < first) { end = p->query_count; }
        const uint32_t n = end - first;
        memset(p->valid + first, 0, n);
        memset(p->timestamps + first, 0, (size_t)n * sizeof(uint64_t));
    }
    g_c_reset++;
    nq_maybe_log_locked(clock_gettime_nsec_np(CLOCK_UPTIME_RAW));
    pthread_mutex_unlock(&g_lock);
    return 1;
}

int mt8_native_query_pool_write_timestamp(uint64_t handle, uint32_t index) {
    pthread_mutex_lock(&g_lock);
    MT8NativeQueryPool *p = nq_lookup_locked(handle);
    if (!p) { pthread_mutex_unlock(&g_lock); return 0; }
    if (index < p->query_count) {
        p->timestamps[index] = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        p->valid[index] = 1;
    }
    g_c_write++;
    nq_maybe_log_locked(p->timestamps ? p->timestamps[0] ? p->timestamps[0] : clock_gettime_nsec_np(CLOCK_UPTIME_RAW) : clock_gettime_nsec_np(CLOCK_UPTIME_RAW));
    pthread_mutex_unlock(&g_lock);
    return 1;
}

int mt8_native_query_pool_get_results(uint64_t handle, uint32_t first, uint32_t count,
                                      size_t data_size, void *data, uint64_t stride,
                                      uint32_t flags, uint32_t *out_result) {
    if (!out_result) { return 0; }
    pthread_mutex_lock(&g_lock);
    MT8NativeQueryPool *p = nq_lookup_locked(handle);
    if (!p) { pthread_mutex_unlock(&g_lock); return 0; }
    g_c_get++;
    const int is64 = (flags & MT8_NQ_64BIT) != 0;
    const int with_avail = (flags & MT8_NQ_WITH_AVAILABILITY) != 0;
    const int wait_bit = (flags & MT8_NQ_WAIT) != 0;
    const size_t value_bytes = is64 ? 8u : 4u;
    const size_t elem_bytes = value_bytes + (with_avail ? 4u : 0u);
    if (!stride) { stride = elem_bytes; }
    int all_valid = 1;
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t qi = first + i;
        if (qi >= p->query_count || !p->valid[qi]) { all_valid = 0; break; }
    }
    int result = 0; /* VK_SUCCESS */
    if (!all_valid && !wait_bit) {
        result = 1; /* VK_NOT_READY */
        g_c_get_not_ready++;
        if (!(flags & MT8_NQ_PARTIAL)) {
            nq_maybe_log_locked(clock_gettime_nsec_np(CLOCK_UPTIME_RAW));
            pthread_mutex_unlock(&g_lock);
            *out_result = (uint32_t)result;
            return 1;
        }
    } else if (!all_valid && wait_bit) {
        /* Record-time host clock semantics: satisfy WAIT without blocking. */
        result = 0;
    }
    if (data) {
        size_t needed = (count > 0 ? (size_t)(count - 1) * (size_t)stride + elem_bytes : 0);
        if (data_size < needed) {
            nq_maybe_log_locked(clock_gettime_nsec_np(CLOCK_UPTIME_RAW));
            pthread_mutex_unlock(&g_lock);
            *out_result = 2; /* VK_ERROR_INITIALIZATION_FAILED */
            return 1;
        }
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t qi = first + i;
            uint8_t *dst = (uint8_t *)data + (size_t)i * (size_t)stride;
            if (qi < p->query_count && p->valid[qi]) {
                uint64_t ts = p->timestamps[qi];
                if (is64) { memcpy(dst, &ts, 8); }
                else { uint32_t lo = (uint32_t)ts; memcpy(dst, &lo, 4); }
                if (with_avail) { uint32_t av = 1; memcpy(dst + value_bytes, &av, 4); }
            } else {
                memset(dst, 0, elem_bytes);
            }
        }
    }
    g_c_get_success++;
    nq_maybe_log_locked(clock_gettime_nsec_np(CLOCK_UPTIME_RAW));
    pthread_mutex_unlock(&g_lock);
    *out_result = (uint32_t)result;
    return 1;
}

int mt8_native_query_pool_copy_unsupported(uint64_t handle) {
    pthread_mutex_lock(&g_lock);
    MT8NativeQueryPool *p = nq_lookup_locked(handle);
    if (!p) { pthread_mutex_unlock(&g_lock); return 0; }
    g_c_copy_unsupported++;
    nq_maybe_log_locked(clock_gettime_nsec_np(CLOCK_UPTIME_RAW));
    pthread_mutex_unlock(&g_lock);
    return 1;
}

void mt8_native_query_pool_note_reset_fallback(void) {
    __atomic_fetch_add(&g_c_reset_fallback, 1, __ATOMIC_RELAXED);
}

void mt8_native_query_pool_note_create_fallback(uint32_t query_type, uint32_t query_count, uint32_t stats_count) {
    pthread_mutex_lock(&g_lock);
    g_c_create_fallback++;
    if (nq_stats_on() && g_c_create_fallback <= 16) {
        fprintf(stderr, "[MT8-NATIVE-QUERY-FALLBACK] type=%u count=%u stats=%u\n",
                query_type, query_count, stats_count);
        fflush(stderr);
    }
    nq_maybe_log_locked(clock_gettime_nsec_np(CLOCK_UPTIME_RAW));
    pthread_mutex_unlock(&g_lock);
}
