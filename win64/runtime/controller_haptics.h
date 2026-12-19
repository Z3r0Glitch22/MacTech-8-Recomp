// Native controller capability detection and haptics for Mac Tech 8.
//
// The runtime's XInput layer (gamepad.m / input.c) passes the game's original wLeftMotorSpeed /
// wRightMotorSpeed values to this module. Haptic output is queued off the game thread, preserves
// each distinct left/right command with its timestamp, and picks a backend per controller:
//
//   - Raw HID output reports for controllers whose public GameController/CoreHaptics view does
//     not expose working force feedback (8BitDo Ultimate 2 Wireless, Xbox Bluetooth / USB / 360,
//     Sony DualSense and DualShock 4 over USB or Bluetooth).
//   - GameController + CoreHaptics fallback for controllers that expose GCDeviceHaptics but do
//     not have a raw HID protocol here, guarded by a gamecontrollerd CPU watchdog.
//   - Input-only (backend UNSUPPORTED / NONE) never disables GameController input.
//
// This module has no game-specific dependencies so the generated app and the standalone controller
// diagnostics utility can compile the same implementation.
//
// 8BitDo Ultimate 2 Wireless: every nonzero request drives the active motor channel at 100% (255).
// Each channel's hold duration scales with its game-requested intensity: low footstep ticks get short
// taps, medium events get medium pulses, and high falls/slams get long tails. Tunables:
// RT_HAPTICS_8BITDO_HOLD_MIN_MS (default 35), RT_HAPTICS_8BITDO_HOLD_MAX_MS (default 600), and
// RT_HAPTICS_8BITDO_HOLD_MS (fixed override for all events; 0 disables hold).
#import <Foundation/Foundation.h>
#import <stdint.h>
#import <stdbool.h>

#ifdef __OBJC__
@class GCController;
#endif

#define MT8_CH_MAX_SLOTS 4
#define MT8_CH_EVENT_RING_CAPACITY 4096

typedef NS_ENUM(int, MT8CHBackend) {
    MT8CH_BACKEND_NONE = 0,          // no controller bound / no slot
    MT8CH_BACKEND_UNSUPPORTED = 1,   // connected for input; no haptics backend available
    MT8CH_BACKEND_HID_8BITDO_U2W = 2, // 8BitDo Ultimate 2 Wireless raw output report 5
    MT8CH_BACKEND_HID_XBOX_BT = 3,   // Xbox wireless controller over Bluetooth, PID report 3
    MT8CH_BACKEND_HID_XBOX_USB = 4,  // Xbox One/Series over USB, GIP rumble via output report 1
    MT8CH_BACKEND_HID_XBOX360 = 5,   // Xbox 360 wired HID rumble packet
    MT8CH_BACKEND_COREHAPTICS = 6,   // GameController/CoreHaptics fallback
    MT8CH_BACKEND_HID_DUALSENSE = 7, // Sony DualSense / DualSense Edge raw HID effects reports (USB 0x02 / BT 0x31)
    MT8CH_BACKEND_HID_DS4 = 8,       // Sony DualShock 4 raw HID effects reports (USB 0x05 / BT 0x11)
};

// Human-readable log line ending in '\n' is passed to this callback. It may be called from the
// haptics worker thread; implementations must be thread-safe.
typedef void (*MT8CHLogFn)(const char *line);

typedef struct {
    int slot;
    bool bound;
    bool gc_recognized;
    bool haptics_supported;
    bool independent_motors;
    bool trigger_motors;
    bool single_intensity_fallback;
    bool disabled;
    bool corehaptics_tripped;
    bool hid_present;
    bool is_virtual;
    MT8CHBackend backend;
    uint16_t vendor_id;
    uint16_t product_id;
    uint16_t max_magnitude;
    uint32_t min_interval_us;
    uint64_t generation;
    char name[128];
    char transport[32];
    char unique_id[96];
    char reason[200];
    uint64_t calls;
    uint64_t events_queued;
    uint64_t events_sent;
    uint64_t events_coalesced;
    uint64_t hold_reports;       // synthetic hold-release reports sent after the per-motor hold expires
    uint64_t report_errors;
    uint64_t corehaptics_errors;
    uint64_t max_latency_us;
    uint64_t last_latency_us;
    uint16_t last_left;
    uint16_t last_right;
    uint16_t last_sent_left;
    uint16_t last_sent_right;
    int last_io_return;
    double gamecontrollerd_cpu;
} MT8CHInfo;

typedef struct {
    uint64_t seq;
    uint64_t timestamp_ns;
    int slot;
    uint16_t left;       // original XInput wLeftMotorSpeed (0..65535)
    uint16_t right;      // original XInput wRightMotorSpeed (0..65535)
    uint8_t left_mag;    // backend magnitude (0..max_magnitude)
    uint8_t right_mag;
    uint8_t backend;     // MT8CHBackend active when the event was queued
    uint8_t flags;       // reserved
} MT8CHEvent;

typedef struct {
    char name[128];
    char transport[32];
    char unique_id[96];
    uint16_t vendor_id;
    uint16_t product_id;
    uint16_t version_number;
    bool is_virtual;
    bool gc_matched;
    int gc_slot;
    MT8CHBackend backend;
    int report_id;
    uint16_t max_magnitude;
    uint32_t min_interval_us;
    bool independent_motors;
    bool trigger_motors;
    int max_output_report_size;
    bool has_pid_report_3;
    bool has_pid_report_5;
    bool has_vendor_report_1;
    char capability[200];
} MT8CHHidInfo;

void mt8_ch_set_log_callback(MT8CHLogFn fn);
// Call on the main thread during app startup (schedules the IOHIDManager on the main run loop and
// starts the haptics worker thread). Safe to call more than once.
void mt8_ch_start(void);

#ifdef __OBJC__
void mt8_ch_bind_gc(int slot, GCController *controller);
#endif
void mt8_ch_unbind_gc(int slot);
void mt8_ch_set_rumble(int slot, uint16_t left, uint16_t right);
bool mt8_ch_slot_haptics_supported(int slot);

void mt8_ch_get_info(int slot, MT8CHInfo *out);
int mt8_ch_get_all_info(MT8CHInfo *out, int capacity);
int mt8_ch_copy_events(MT8CHEvent *out, int capacity);
int mt8_ch_list_hid_devices(MT8CHHidInfo *out, int capacity);
void mt8_ch_shutdown(void);

uint64_t mt8_ch_monotonic_ns(void);
double mt8_ch_sample_gamecontrollerd_cpu(void);
double mt8_ch_last_gamecontrollerd_cpu(void);
const char *mt8_ch_backend_name(MT8CHBackend backend);

// Encodes a raw HID rumble output report buffer. For numbered reports the buffer includes the report ID
// as its first byte (matching IOHIDDeviceSetReport's macOS convention and SDL/hidapi), and report_id_out
// carries the same ID for the reportID argument. The Xbox USB GIP pass-through is the exception the
// Apple driver expects: report ID 1 with a 13-byte GIP packet buffer (starting 0x09). Returns 0 on
// success, -1 for non-HID/invalid backends.
int mt8_ch_encode_rumble(MT8CHBackend backend, uint16_t left, uint16_t right, uint8_t sequence,
                         uint8_t *report_id_out, uint8_t *payload, int payload_capacity,
                         int *payload_len_out, const char **description_out);
