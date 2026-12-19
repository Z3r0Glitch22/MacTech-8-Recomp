// Native Force Touch trackpad haptics (public NSHapticFeedbackManager implementation).
//
// The module deliberately uses only public AppKit haptic feedback. No private trackpad actuator API is used, so
// requests are conservatively limited to the patterns macOS exposes and the system remains free to suppress them
// (for example when no finger is touching the trackpad). The worker never runs when RT_TRACKPAD_HAPTICS is off.
#import <Foundation/Foundation.h>
#include "trackpad_haptics.h"
#include <stdatomic.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <pthread.h>
#include <time.h>
#include <unistd.h>

#if TARGET_OS_OSX
#import <AppKit/AppKit.h>
#endif

#define MT8TP_RING_CAP 256

typedef struct {
    uint64_t timestamp_ns;
    uint16_t left;
    uint16_t right;
    int slot;
} MT8TPRawEvent;

typedef struct {
    bool active;
    bool emitted;
    uint64_t start_ns;
    uint64_t last_nonzero_ns;
    uint64_t decide_at_ns;
    uint64_t last_emit_ns;
    uint32_t samples;
    uint16_t peak_left;
    uint16_t peak_right;
    uint16_t first_left;
    uint16_t first_right;
    bool long_emitted;
} MT8TPEpisode;

static pthread_once_t g_once = PTHREAD_ONCE_INIT;
static pthread_mutex_t g_mutex;
static pthread_cond_t g_cond;
static pthread_t g_thread;
static bool g_worker_running;
static bool g_shutdown;
static bool g_enabled;
static bool g_trace;
static int g_intensity = 65;
static double g_stats_seconds = 5.0;
static uint32_t g_min_interval_ms = 45;
static _Atomic uint64_t g_calls;
static _Atomic uint64_t g_queued_count, g_dropped_count, g_episode_count;
static MT8TPStats g_stats;
static MT8TPRawEvent g_ring[MT8TP_RING_CAP];
static _Atomic uint32_t g_ring_head; // written by producer
static uint32_t g_ring_tail;         // consumed by worker
static MT8TPEpisode g_episodes[4];
static uint64_t g_last_emit_ns;

static uint64_t tp_now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0)
        return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
    return (uint64_t)(ts.tv_sec * 1000000000ll + ts.tv_nsec);
}

const char *mt8_tp_category_name(MT8TPCategory c) {
    switch (c) {
        case MT8TP_WEAPON_LIGHT: return "weapon_light";
        case MT8TP_WEAPON_HEAVY: return "weapon_heavy";
        case MT8TP_WEAPON_SUSTAINED: return "weapon_sustained";
        case MT8TP_LANDING: return "heavy_landing";
        case MT8TP_SHIELD_IMPACT: return "shield_impact";
        case MT8TP_EXPLOSION: return "explosion";
        case MT8TP_MELEE: return "melee_impact";
        case MT8TP_GENERAL: return "general";
        default: return "none";
    }
}

// Classifies a single vibration episode from its peak per-channel amplitudes and duration. Pure function so it
// can be validated deterministically without hardware.
MT8TPCategory mt8_tp_classify_for_test(uint16_t peak_left, uint16_t peak_right, uint32_t duration_ms) {
    float l = (float)peak_left / 65535.0f;
    float r = (float)peak_right / 65535.0f;
    float hi = l > r ? l : r;
    float lo = l > r ? r : l;
    if (hi < 0.04f) return MT8TP_NONE;
    if (hi >= 0.85f && lo >= 0.65f) return MT8TP_EXPLOSION;
    if (l >= 0.45f && l > r * 1.55f) {
        if (duration_ms >= 170 || hi >= 0.80f) return MT8TP_LANDING;
        return MT8TP_SHIELD_IMPACT;
    }
    if (duration_ms >= 240 && lo >= 0.35f) return MT8TP_WEAPON_SUSTAINED;
    if (duration_ms <= 175 && l >= 0.35f && l > r * 1.35f && hi >= 0.45f) return MT8TP_SHIELD_IMPACT;
    if (r >= l * 1.25f && r >= 0.12f) {
        if (hi >= 0.72f) return MT8TP_WEAPON_HEAVY;
        if (duration_ms >= 90 && r >= 0.35f) return MT8TP_WEAPON_HEAVY;
        return MT8TP_WEAPON_LIGHT;
    }
    if (hi >= 0.7f && duration_ms < 160) return MT8TP_WEAPON_HEAVY;
    if (duration_ms >= 200) return MT8TP_WEAPON_SUSTAINED;
    if (duration_ms < 110 && hi >= 0.2f) return MT8TP_MELEE;
    return MT8TP_GENERAL;
}

// Peak-only classifier used for low-latency cue emission before the episode duration is known. Long-running
// episodes get a second, category-appropriate cue when they cross the sustained/long threshold below.
static MT8TPCategory tp_classify_peak(uint16_t peak_left, uint16_t peak_right) {
    float l = (float)peak_left / 65535.0f;
    float r = (float)peak_right / 65535.0f;
    float hi = l > r ? l : r;
    float lo = l > r ? r : l;
    if (hi < 0.04f) return MT8TP_NONE;
    if (hi >= 0.85f && lo >= 0.65f) return MT8TP_EXPLOSION;
    if (l >= 0.80f && l > r * 1.55f) return MT8TP_LANDING;
    if (l >= 0.45f && l > r * 1.55f) return MT8TP_SHIELD_IMPACT;
    if (r >= l * 1.25f && r >= 0.12f) return hi >= 0.72f ? MT8TP_WEAPON_HEAVY : MT8TP_WEAPON_LIGHT;
    if (hi >= 0.7f) return MT8TP_WEAPON_HEAVY;
    if (hi >= 0.2f) return MT8TP_MELEE;
    return MT8TP_GENERAL;
}

static void tp_log(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void tp_log(const char *fmt, ...) {
    char line[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(line, sizeof line, fmt, ap);
    va_end(ap);
    fputs(line, stderr);
    fflush(stderr);
}

static void tp_parse_env_locked(void) {
    const char *on = getenv("RT_TRACKPAD_HAPTICS");
    g_enabled = (on && (!strcmp(on, "1") || !strcmp(on, "on") || !strcmp(on, "true") || !strcmp(on, "yes"))) ? true : false;
    const char *v = getenv("RT_TRACKPAD_INTENSITY");
    if (v && *v) {
        int n = atoi(v);
        if (n < 0) n = 0;
        if (n > 100) n = 100;
        g_intensity = n;
    }
    const char *tr = getenv("RT_TRACKPAD_TRACE");
    g_trace = (tr && *tr && strcmp(tr, "0") && strcmp(tr, "off")) ? true : false;
    const char *st = getenv("RT_TRACKPAD_STATS_SECONDS");
    if (st && *st) {
        double d = atof(st);
        if (d >= 0.0 && d <= 3600.0) g_stats_seconds = d;
    }
    const char *mi = getenv("RT_TRACKPAD_MIN_INTERVAL_MS");
    if (mi && *mi) {
        int n = atoi(mi);
        if (n < 0) n = 0;
        if (n > 1000) n = 1000;
        g_min_interval_ms = (uint32_t)n;
    }
}

static void tp_global_init(void) {
    pthread_mutex_init(&g_mutex, NULL);
    pthread_cond_init(&g_cond, NULL);
    memset(&g_stats, 0, sizeof g_stats);
    memset(g_episodes, 0, sizeof g_episodes);
    pthread_mutex_lock(&g_mutex);
    tp_parse_env_locked();
    g_stats.enabled = g_enabled;
    g_stats.intensity = g_intensity;
    snprintf(g_stats.backend, sizeof g_stats.backend, "nshapticfeedback");
    pthread_mutex_unlock(&g_mutex);
}

static void tp_ensure(void) { pthread_once(&g_once, tp_global_init); }

#if TARGET_OS_OSX
static void tp_dispatch_pattern(NSHapticFeedbackPattern pattern) {
    // Use Now to avoid waiting for a CA draw transaction from a background worker; the system still coalesces
    // or suppresses requests according to user settings and whether a finger is on the trackpad.
    dispatch_async(dispatch_get_main_queue(), ^{
        id<NSHapticFeedbackPerformer> performer = NSHapticFeedbackManager.defaultPerformer;
        [performer performFeedbackPattern:pattern performanceTime:NSHapticFeedbackPerformanceTimeNow];
    });
}
#else
static void tp_dispatch_pattern(int pattern) { (void)pattern; }
#endif

static void tp_emit_cue(MT8TPCategory category, float amplitude, uint64_t now_ns) {
    if (category == MT8TP_NONE || g_intensity <= 0) return;
    if (g_last_emit_ns && now_ns >= g_last_emit_ns) {
        uint64_t min_ns = (uint64_t)g_min_interval_ms * 1000000ull;
        if (now_ns - g_last_emit_ns < min_ns) {
            pthread_mutex_lock(&g_mutex);
            g_stats.suppressed_interval++;
            pthread_mutex_unlock(&g_mutex);
            return;
        }
    }
    float scaled = amplitude * ((float)g_intensity / 100.0f);
    if (scaled < 0.06f) return;
    g_last_emit_ns = now_ns;
#if TARGET_OS_OSX
    // Public NSHapticFeedback patterns carry distinct waveforms on Force Touch trackpads. Choose the pattern and
    // a conservative short sequence per interaction category; intensity adjusts pattern strength and sequence.
    int tier = scaled >= 0.72f ? 2 : (scaled >= 0.30f ? 1 : 0);
    uint64_t gap = 28ull * 1000000ull;
    dispatch_block_t seq = NULL;
    switch (category) {
        case MT8TP_WEAPON_LIGHT:
            seq = ^{ tp_dispatch_pattern(tier >= 2 ? NSHapticFeedbackPatternAlignment : NSHapticFeedbackPatternGeneric); };
            break;
        case MT8TP_WEAPON_HEAVY:
            seq = ^{
                tp_dispatch_pattern(NSHapticFeedbackPatternAlignment);
                if (tier >= 1) { usleep(18000); tp_dispatch_pattern(NSHapticFeedbackPatternGeneric); }
            };
            break;
        case MT8TP_WEAPON_SUSTAINED:
            seq = ^{
                tp_dispatch_pattern(NSHapticFeedbackPatternAlignment);
                usleep(24000); tp_dispatch_pattern(NSHapticFeedbackPatternAlignment);
            };
            break;
        case MT8TP_LANDING:
            seq = ^{
                tp_dispatch_pattern(NSHapticFeedbackPatternLevelChange);
                usleep(55000); tp_dispatch_pattern(NSHapticFeedbackPatternGeneric);
            };
            break;
        case MT8TP_SHIELD_IMPACT:
            seq = ^{
                tp_dispatch_pattern(NSHapticFeedbackPatternAlignment);
                usleep(22000); tp_dispatch_pattern(NSHapticFeedbackPatternGeneric);
            };
            break;
        case MT8TP_EXPLOSION:
            seq = ^{
                tp_dispatch_pattern(NSHapticFeedbackPatternLevelChange);
                usleep(36000); tp_dispatch_pattern(NSHapticFeedbackPatternAlignment);
                if (tier >= 1) { usleep(36000); tp_dispatch_pattern(NSHapticFeedbackPatternGeneric); }
            };
            break;
        case MT8TP_MELEE:
            seq = ^{ tp_dispatch_pattern(NSHapticFeedbackPatternGeneric); };
            break;
        default:
            seq = ^{ tp_dispatch_pattern(tier >= 1 ? NSHapticFeedbackPatternAlignment : NSHapticFeedbackPatternGeneric); };
            break;
    }
    // Execute the short waveform on a private utility queue so the main queue stays free for rendering/UI.
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), seq);
#endif
    (void)gap;
    pthread_mutex_lock(&g_mutex);
    g_stats.emitted_patterns++;
    if (category >= 0 && category < MT8TP_CATEGORY_COUNT) g_stats.category_counts[category]++;
    snprintf(g_stats.last_category, sizeof g_stats.last_category, "%s", mt8_tp_category_name(category));
    pthread_mutex_unlock(&g_mutex);
    if (g_trace) tp_log("[trackpad] cue category=%s amplitude=%.2f intensity=%d tier=%d\n",
                        mt8_tp_category_name(category), amplitude, g_intensity, scaled >= 0.72f ? 2 : (scaled >= 0.30f ? 1 : 0));
}

static void tp_process_event(const MT8TPRawEvent *ev, uint64_t *next_stats_ns, uint64_t *next_decide_ns) {
    int slot = ev->slot & 3;
    MT8TPEpisode *ep = &g_episodes[slot];
    uint64_t now = ev->timestamp_ns;
    bool nonzero = (ev->left != 0 || ev->right != 0);
    if (nonzero) {
        if (!ep->active) {
            ep->active = true;
            ep->emitted = false;
            ep->long_emitted = false;
            ep->start_ns = now;
            ep->decide_at_ns = now + 26000000ull; // 26 ms: enough to see a firing/impact transient without lag
            ep->samples = 0;
            ep->peak_left = ev->left;
            ep->peak_right = ev->right;
            ep->first_left = ev->left;
            ep->first_right = ev->right;
        }
        ep->last_nonzero_ns = now;
        ep->samples++;
        if (ev->left > ep->peak_left) ep->peak_left = ev->left;
        if (ev->right > ep->peak_right) ep->peak_right = ev->right;
        if (!ep->emitted && now >= ep->decide_at_ns) {
            MT8TPCategory cat = tp_classify_peak(ep->peak_left, ep->peak_right);
            float amp = (float)(ep->peak_left > ep->peak_right ? ep->peak_left : ep->peak_right) / 65535.0f;
            ep->emitted = true;
            if (cat == MT8TP_EXPLOSION || cat == MT8TP_LANDING || cat == MT8TP_WEAPON_SUSTAINED) ep->long_emitted = true;
            tp_emit_cue(cat, amp, now);
        }
        if (ep->emitted && !ep->long_emitted && now - ep->start_ns >= 220000000ull) {
            uint32_t dur = (uint32_t)((now - ep->start_ns) / 1000000ull);
            MT8TPCategory cat = mt8_tp_classify_for_test(ep->peak_left, ep->peak_right, dur);
            float amp = (float)(ep->peak_left > ep->peak_right ? ep->peak_left : ep->peak_right) / 65535.0f;
            ep->long_emitted = true;
            tp_emit_cue(cat, amp, now);
        }
        if (now + 2000000ull < *next_decide_ns || *next_decide_ns == 0) *next_decide_ns = now + 2000000ull;
    } else if (ep->active && !ep->emitted && now - ep->start_ns >= 12000000ull) {
        uint32_t dur = (uint32_t)((now - ep->start_ns) / 1000000ull);
        MT8TPCategory cat = mt8_tp_classify_for_test(ep->peak_left, ep->peak_right, dur);
        float amp = (float)(ep->peak_left > ep->peak_right ? ep->peak_left : ep->peak_right) / 65535.0f;
        ep->emitted = true;
        tp_emit_cue(cat, amp, now);
    }
    (void)next_stats_ns;
}

static void *tp_worker(void *arg) {
    (void)arg;
    uint64_t next_stats_ns = tp_now_ns() + (uint64_t)(g_stats_seconds > 0 ? g_stats_seconds * 1e9 : 5e9);
    uint64_t next_wake_ns = 0;
    bool stopping = false;
    while (!stopping) {
        @autoreleasepool {
            int processed = 0;
            uint64_t now = tp_now_ns();
            for (;;) {
                uint32_t head = atomic_load_explicit(&g_ring_head, memory_order_acquire);
                if (g_ring_tail == head) break;
                MT8TPRawEvent ev = g_ring[g_ring_tail % MT8TP_RING_CAP];
                g_ring_tail++;
                tp_process_event(&ev, &next_stats_ns, &next_wake_ns);
                processed++;
                if (processed >= 64) break;
            }
            // If an episode is waiting for its short decision window, wake soon to classify it even if no
            // further vibration samples arrive.
            bool pending = false;
            for (int i = 0; i < 4; i++) {
                if (g_episodes[i].active && !g_episodes[i].emitted) {
                    pending = true;
                    uint64_t due = g_episodes[i].decide_at_ns;
                    if (due < now) due = now + 1000000ull;
                    if (next_wake_ns == 0 || due < next_wake_ns) next_wake_ns = due;
                }
            }
            // End active episodes after silence.
            for (int i = 0; i < 4; i++) {
                MT8TPEpisode *ep = &g_episodes[i];
                if (ep->active && now > ep->last_nonzero_ns + 65000000ull) {
                    if (!ep->emitted) {
                        uint32_t dur = (uint32_t)((ep->last_nonzero_ns - ep->start_ns) / 1000000ull);
                        MT8TPCategory cat = mt8_tp_classify_for_test(ep->peak_left, ep->peak_right, dur);
                        float amp = (float)(ep->peak_left > ep->peak_right ? ep->peak_left : ep->peak_right) / 65535.0f;
                        ep->emitted = true;
                        tp_emit_cue(cat, amp, now);
                    }
                    ep->active = false;
                }
            }
            if (now >= next_stats_ns) {
                next_stats_ns = now + (uint64_t)(g_stats_seconds > 0 ? g_stats_seconds * 1e9 : 5e9);
                if (g_trace) {
                    pthread_mutex_lock(&g_mutex);
                    MT8TPStats st = g_stats;
                    pthread_mutex_unlock(&g_mutex);
                    tp_log("[trackpad] STAT calls=%llu queued=%llu dropped=%llu episodes=%llu emitted=%llu suppressed=%llu intensity=%d last=%s\n",
                           (unsigned long long)atomic_load(&g_calls), (unsigned long long)atomic_load(&g_queued_count),
                           (unsigned long long)atomic_load(&g_dropped_count), (unsigned long long)atomic_load(&g_episode_count),
                           (unsigned long long)st.emitted_patterns,
                           (unsigned long long)st.suppressed_interval, st.intensity, st.last_category);
                }
            }
            pthread_mutex_lock(&g_mutex);
            if (g_shutdown) { stopping = true; pthread_mutex_unlock(&g_mutex); break; }
            if (processed == 0) {
                struct timespec ts;
                uint64_t now2 = tp_now_ns();
                if (pending && next_wake_ns > now2 && next_wake_ns - now2 > 2000000ull) next_wake_ns = now2 + 2000000ull;
                if (next_wake_ns == 0 || next_wake_ns > now2 + 25000000ull) next_wake_ns = now2 + 25000000ull;
                uint64_t wait_ns = next_wake_ns > now2 ? next_wake_ns - now2 : 1000000ull;
                ts.tv_sec = (time_t)(wait_ns / 1000000000ull);
                ts.tv_nsec = (long)(wait_ns % 1000000000ull);
                pthread_cond_timedwait_relative_np(&g_cond, &g_mutex, &ts);
            }
            pthread_mutex_unlock(&g_mutex);
        }
    }
    return NULL;
}

void mt8_tp_start(void) {
    tp_ensure();
    pthread_mutex_lock(&g_mutex);
    if (!g_enabled || g_intensity <= 0 || g_worker_running || g_shutdown) {
        pthread_mutex_unlock(&g_mutex);
        return;
    }
    g_shutdown = false;
    atomic_store(&g_ring_head, 0);
    g_ring_tail = 0;
    memset(g_episodes, 0, sizeof g_episodes);
    g_last_emit_ns = 0;
    if (pthread_create(&g_thread, NULL, tp_worker, NULL) == 0) {
        g_worker_running = true;
        tp_log("[trackpad] haptics enabled intensity=%d min_interval_ms=%u backend=public NSHapticFeedbackManager\n",
               g_intensity, g_min_interval_ms);
    } else {
        tp_log("[trackpad] ERROR could not start worker thread; trackpad haptics disabled\n");
    }
    pthread_mutex_unlock(&g_mutex);
}

void mt8_tp_shutdown(void) {
    tp_ensure();
    pthread_mutex_lock(&g_mutex);
    bool running = g_worker_running;
    g_shutdown = true;
    g_worker_running = false;
    pthread_cond_broadcast(&g_cond);
    pthread_mutex_unlock(&g_mutex);
    if (running) pthread_join(g_thread, NULL);
}

void mt8_tp_note_rumble(int slot, uint16_t left, uint16_t right) {
    atomic_fetch_add_explicit(&g_calls, 1, memory_order_relaxed);
    if (!g_enabled || g_intensity <= 0) return;
    if (slot < 0) slot = 0;
    uint32_t head = atomic_load_explicit(&g_ring_head, memory_order_relaxed);
    if (head - g_ring_tail >= MT8TP_RING_CAP) {
        atomic_fetch_add_explicit(&g_dropped_count, 1, memory_order_relaxed);
        return;
    }
    MT8TPRawEvent *e = &g_ring[head % MT8TP_RING_CAP];
    e->timestamp_ns = tp_now_ns();
    e->left = left;
    e->right = right;
    e->slot = slot;
    atomic_store_explicit(&g_ring_head, head + 1, memory_order_release);
    atomic_fetch_add_explicit(&g_queued_count, 1, memory_order_relaxed);
    if (left != 0 || right != 0) atomic_fetch_add_explicit(&g_episode_count, 1, memory_order_relaxed);
    pthread_cond_broadcast(&g_cond);
}

void mt8_tp_get_stats(MT8TPStats *out) {
    if (!out) return;
    tp_ensure();
    pthread_mutex_lock(&g_mutex);
    g_stats.calls = atomic_load(&g_calls);
    g_stats.queued = atomic_load(&g_queued_count);
    g_stats.dropped = atomic_load(&g_dropped_count);
    g_stats.episodes = atomic_load(&g_episode_count);
    *out = g_stats;
    out->enabled = g_enabled;
    out->intensity = g_intensity;
    pthread_mutex_unlock(&g_mutex);
}

__attribute__((destructor)) static void mt8_tp_destructor(void) {
    // Only stop a worker that was actually started; avoid initializing state during teardown.
    if (g_worker_running) mt8_tp_shutdown();
}
