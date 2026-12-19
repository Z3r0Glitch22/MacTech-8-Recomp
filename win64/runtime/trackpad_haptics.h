// Optional native Force Touch trackpad haptics driven by genuine game vibration events.
//
// The game's existing XInputSetState vibration stream is classified off the game thread into interaction
// categories (weapon light/heavy/sustained, heavy landing, shield impact, explosion, melee/general) and mapped
// to distinct public NSHapticFeedbackManager patterns. The feature is off by default and has no game-thread
// blocking work: when disabled, mt8_tp_note_rumble() is a single atomic check.
//
// Environment controls:
//   RT_TRACKPAD_HAPTICS=1            enable (default off; 0/off/unset disables)
//   RT_TRACKPAD_INTENSITY=0..100     overall intensity / sensitivity (default 65; 0 disables output)
//   RT_TRACKPAD_TRACE=1              log classified cues (bounded)
//   RT_TRACKPAD_STATS_SECONDS=N      periodic status log interval (default 5; 0 disables)
//   RT_TRACKPAD_MIN_INTERVAL_MS=N    minimum interval between cues (default 45)
#pragma once
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum MT8TPCategory {
    MT8TP_NONE = 0,
    MT8TP_WEAPON_LIGHT = 1,      // fast, low-amplitude right-biased firing pulses (sidearm/SMG/rifle class)
    MT8TP_WEAPON_HEAVY = 2,      // strong, short left/dual-biased firing pulses (shotgun/heavy weapon class)
    MT8TP_WEAPON_SUSTAINED = 3,  // sustained/ramping dual-motor firing (chaingun/beam/charge class)
    MT8TP_LANDING = 4,           // heavy landing: long left-heavy low-frequency pulse
    MT8TP_SHIELD_IMPACT = 5,     // round shield taking a hit: asymmetric sharp transient
    MT8TP_EXPLOSION = 6,         // explosion: maximum dual-motor burst with tail
    MT8TP_MELEE = 7,             // short melee/impact transient
    MT8TP_GENERAL = 8,           // fallback interaction
    MT8TP_CATEGORY_COUNT = 9
} MT8TPCategory;

typedef struct MT8TPStats {
    uint64_t calls;
    uint64_t queued;
    uint64_t dropped;
    uint64_t episodes;
    uint64_t emitted_patterns;
    uint64_t suppressed_interval;
    uint64_t category_counts[MT8TP_CATEGORY_COUNT];
    bool enabled;
    int intensity;
    char last_category[32];
    char backend[24];
} MT8TPStats;

void mt8_tp_start(void);
void mt8_tp_shutdown(void);
void mt8_tp_note_rumble(int slot, uint16_t left, uint16_t right);
void mt8_tp_get_stats(MT8TPStats *out);
const char *mt8_tp_category_name(MT8TPCategory category);
MT8TPCategory mt8_tp_classify_for_test(uint16_t peak_left, uint16_t peak_right, uint32_t duration_ms);
