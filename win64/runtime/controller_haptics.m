// Native controller capability detection and haptics for Mac Tech 8.
// See controller_haptics.h for the public interface and design summary.
#import "controller_haptics.h"
#import <GameController/GameController.h>
#import <CoreHaptics/CoreHaptics.h>
#import <pthread.h>
#import <stdatomic.h>
#import <string.h>
#import <stdlib.h>
#import <stdarg.h>
#import <math.h>
#import <stdio.h>
#import <unistd.h>
#import <time.h>
#import <TargetConditionals.h>
#import <fcntl.h>
#if TARGET_OS_OSX
#import <IOKit/hid/IOHIDManager.h>
#import <IOKit/hid/IOHIDDevice.h>
#import <IOKit/hid/IOHIDElement.h>
#import <IOKit/hid/IOHIDKeys.h>
#import <libproc.h>
#import <spawn.h>
#import <sys/wait.h>
#endif

// ---------------------------------------------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------------------------------------------

static uint64_t monotonic_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0)
        return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
    return (uint64_t)(ts.tv_sec * 1000000000ll + ts.tv_nsec);
}

uint64_t mt8_ch_monotonic_ns(void) { return monotonic_ns(); }

static void copy_string(char *dst, size_t cap, const char *src) {
    if (!dst || cap == 0) return;
    if (!src) src = "";
    snprintf(dst, cap, "%s", src);
}

static void log_line(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static MT8CHLogFn g_log_fn;
static void log_line(const char *fmt, ...) {
    MT8CHLogFn fn = g_log_fn;
    if (!fn) return;
    char line[768];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(line, sizeof line, fmt, ap);
    va_end(ap);
    fn(line);
}

const char *mt8_ch_backend_name(MT8CHBackend backend) {
    switch (backend) {
        case MT8CH_BACKEND_HID_8BITDO_U2W: return "hid_8bitdo_u2w";
        case MT8CH_BACKEND_HID_XBOX_BT: return "hid_xbox_bt";
        case MT8CH_BACKEND_HID_XBOX_USB: return "hid_xbox_usb";
        case MT8CH_BACKEND_HID_XBOX360: return "hid_xbox360";
        case MT8CH_BACKEND_HID_DUALSENSE: return "hid_dualsense";
        case MT8CH_BACKEND_HID_DS4: return "hid_ds4";
        case MT8CH_BACKEND_COREHAPTICS: return "corehaptics";
        case MT8CH_BACKEND_UNSUPPORTED: return "unsupported";
        case MT8CH_BACKEND_NONE:
        default: return "none";
    }
}

static bool backend_is_hid(MT8CHBackend b) {
    return b == MT8CH_BACKEND_HID_8BITDO_U2W || b == MT8CH_BACKEND_HID_XBOX_BT ||
           b == MT8CH_BACKEND_HID_XBOX_USB || b == MT8CH_BACKEND_HID_XBOX360 ||
           b == MT8CH_BACKEND_HID_DUALSENSE || b == MT8CH_BACKEND_HID_DS4;
}
static bool backend_is_haptic(MT8CHBackend b) { return backend_is_hid(b) || b == MT8CH_BACKEND_COREHAPTICS; }

static uint8_t scale_u16_to(uint16_t value, uint16_t max) {
    if (value == 0 || max == 0) return 0;
    uint32_t v = ((uint32_t)value * (uint32_t)max + 32767u) / 65535u;
    if (v > max) v = max;
    return (uint8_t)v;
}

// Aggressive vibration profile for the 8BitDo Ultimate 2 Wireless: every nonzero game request drives the
// active motor channel at 100% (byte 255). Left/right channels remain independent (zero stays off); every
// original 16-bit event and its timestamp still appears in the trace/ring.
//
// Hold duration scales with that channel's game-requested intensity so the game's own event values remain
// expressive even though motor strength is always 100%:
//   1-2% (775-1330, footstep/light ticks) -> ~42-47 ms minor taps at the game's cadence
//   20% (13107) -> ~148 ms medium pulse (the prior fixed hold)
//   50% (32767) -> ~318 ms
//   65% (42597) -> ~402 ms
//   100% (65535) -> ~600 ms long tail (high falls / ground slams; sustained chains extend from their last event)
// Defaults: RT_HAPTICS_8BITDO_HOLD_MIN_MS=35, RT_HAPTICS_8BITDO_HOLD_MAX_MS=600. Setting
// RT_HAPTICS_8BITDO_HOLD_MS fixes one hold for all events (0 disables the hold).
static double g_8bitdo_hold_min_ms = 35.0;
static double g_8bitdo_hold_max_ms = 600.0;
static double g_8bitdo_hold_fixed_ms = -1.0; // <0: intensity-scaled; >=0: fixed hold (RT_HAPTICS_8BITDO_HOLD_MS)

static double hold_ms_for_value(uint16_t value) {
    if (value == 0) return 0.0;
    if (g_8bitdo_hold_fixed_ms >= 0.0) return g_8bitdo_hold_fixed_ms;
    double x = (double)value / 65535.0;
    double ms = g_8bitdo_hold_min_ms + (g_8bitdo_hold_max_ms - g_8bitdo_hold_min_ms) * x;
    if (ms < 0.0) ms = 0.0;
    if (ms > 5000.0) ms = 5000.0;
    return ms;
}

static uint8_t boost_8bitdo_magnitude(uint16_t value) {
    return value ? 255 : 0;
}

static uint8_t backend_magnitude(MT8CHBackend b, uint16_t v) {
    if (b == MT8CH_BACKEND_HID_8BITDO_U2W) return boost_8bitdo_magnitude(v);
    if (b == MT8CH_BACKEND_HID_XBOX360) return (uint8_t)(v >> 8);
    return scale_u16_to(v, 100);
}

static uint32_t sony_crc32(uint8_t initial, const uint8_t *data, size_t length) {
    uint32_t crc = 0xFFFFFFFFu ^ (uint32_t)initial;
    for (size_t i = 0; i < length; i++) {
        crc ^= data[i];
        for (int bit = 0; bit < 8; bit++)
            crc = (crc >> 1) ^ (0xEDB88320u & (uint32_t)(-(int32_t)(crc & 1u)));
    }
    return crc ^ 0xFFFFFFFFu;
}

int mt8_ch_encode_rumble(MT8CHBackend backend, uint16_t left, uint16_t right, uint8_t sequence,
                         uint8_t *report_id_out, uint8_t *payload, int payload_capacity,
                         int *payload_len_out, const char **description_out) {
    if (!report_id_out || !payload || !payload_len_out || payload_capacity <= 0) return -1;
    uint8_t lm = scale_u16_to(left, 100);
    uint8_t rm = scale_u16_to(right, 100);
    uint8_t lm255 = boost_8bitdo_magnitude(left);
    uint8_t rm255 = boost_8bitdo_magnitude(right);
    switch (backend) {
        case MT8CH_BACKEND_HID_8BITDO_U2W:
            if (payload_capacity < 5) return -1;
            *report_id_out = 5;
            // SDL sends the full 0..255 byte range (low/high >> 8). Every nonzero request maps to 255
            // (100%) on the active motor channel; zero maps to 0. The worker holds each active channel for
            // a duration scaled from that channel's game value (35..600 ms by default; see hold_ms_for_value).
            payload[0] = 0x05; payload[1] = lm255; payload[2] = rm255; payload[3] = 0; payload[4] = 0;
            *payload_len_out = 5;
            if (description_out) *description_out = "8BitDo Ultimate 2 Wireless output report 5 [05,left,right,00,00] 0..255";
            return 0;
        case MT8CH_BACKEND_HID_XBOX_BT:
            if (payload_capacity < 9) return -1;
            *report_id_out = 3;
            // SDL HIDAPI Xbox Bluetooth rumble: report ID 03, enable 0F, LT/RT 0, strong, weak, FF, 00, EB.
            payload[0] = 0x03; payload[1] = 0x0F; payload[2] = 0x00; payload[3] = 0x00;
            payload[4] = lm; payload[5] = rm; payload[6] = 0xFF; payload[7] = 0x00; payload[8] = 0xEB;
            *payload_len_out = 9;
            if (description_out) *description_out = "Xbox Bluetooth PID output report 3 [03,0F,LT,RT,strong,weak,FF,00,EB]";
            return 0;
        case MT8CH_BACKEND_HID_XBOX_USB:
            if (payload_capacity < 13) return -1;
            *report_id_out = 0x01;
            // Apple's wired Xbox DriverKit dext accepts report ID 0x01 with this 13-byte GIP packet as the
            // buffer (it passes the buffer to the USB OUT pipe unchanged; first byte 0x09 is GIP RUMBLE).
            payload[0] = 0x09; payload[1] = 0x00; payload[2] = sequence; payload[3] = 0x09;
            payload[4] = 0x00; payload[5] = 0x0F; payload[6] = 0x00; payload[7] = 0x00;
            payload[8] = lm; payload[9] = rm; payload[10] = 0xFF; payload[11] = 0x00; payload[12] = 0xEB;
            *payload_len_out = 13;
            if (description_out) *description_out = "Xbox USB GIP rumble packet passed through report ID 0x01 (13 bytes)";
            return 0;
        case MT8CH_BACKEND_HID_XBOX360:
            if (payload_capacity < 8) return -1;
            *report_id_out = 0;
            payload[0] = 0x00; payload[1] = 0x08; payload[2] = 0x00;
            payload[3] = (uint8_t)(left >> 8); payload[4] = (uint8_t)(right >> 8);
            payload[5] = 0; payload[6] = 0; payload[7] = 0;
            *payload_len_out = 8;
            if (description_out) *description_out = "Xbox 360 wired HID rumble report [00 08 00 strong weak 00 00 00]";
            return 0;
        case MT8CH_BACKEND_HID_DUALSENSE: {
            uint8_t weak = (uint8_t)(right >> 9);   // high-frequency / small motor
            uint8_t strong = (uint8_t)(left >> 9);  // low-frequency / large motor
            if (sequence & 0x80) {
                // Bluetooth: output report 0x31, 78 bytes, CRC32 over HIDP header 0xA2 + packet prefix.
                if (payload_capacity < 78) return -1;
                memset(payload, 0, 78);
                payload[0] = 0x31; payload[1] = 0x00; payload[2] = 0x10;
                payload[3] = (weak || strong) ? 0x03 : 0x00; // valid flags 0: rumble emulation + disable audio haptics
                payload[5] = weak; payload[6] = strong;
                uint32_t crc = sony_crc32(0xA2, payload, 74);
                payload[74] = (uint8_t)(crc & 0xFF); payload[75] = (uint8_t)((crc >> 8) & 0xFF);
                payload[76] = (uint8_t)((crc >> 16) & 0xFF); payload[77] = (uint8_t)((crc >> 24) & 0xFF);
                *report_id_out = 0x31;
                *payload_len_out = 78;
                if (description_out) *description_out = "DualSense Bluetooth HID output report 0x31 (78 bytes, CRC32)";
            } else {
                // USB: output report 0x02, 48 bytes; effects state starts at byte 1.
                if (payload_capacity < 48) return -1;
                memset(payload, 0, 48);
                payload[0] = 0x02;
                payload[1] = (weak || strong) ? 0x03 : 0x00; // emulated rumble enable + disable audio haptics
                payload[3] = weak; payload[4] = strong;
                *report_id_out = 0x02;
                *payload_len_out = 48;
                if (description_out) *description_out = "DualSense USB HID output report 0x02 [02,flags,00,weak,strong,...]";
            }
            return 0;
        }
        case MT8CH_BACKEND_HID_DS4: {
            uint8_t weak = (uint8_t)(right >> 8);   // high-frequency / small right motor
            uint8_t strong = (uint8_t)(left >> 8);  // low-frequency / large left motor
            if (sequence & 0x80) {
                // Bluetooth: output report 0x11, 78 bytes, CRC32 over HIDP header 0xA2 + packet prefix.
                if (payload_capacity < 78) return -1;
                memset(payload, 0, 78);
                payload[0] = 0x11; payload[1] = 0xC4; payload[3] = 0x07; // HID+CRC magic, 4ms report interval, rumble/LED mask
                payload[6] = weak; payload[7] = strong;
                uint32_t crc = sony_crc32(0xA2, payload, 74);
                payload[74] = (uint8_t)(crc & 0xFF); payload[75] = (uint8_t)((crc >> 8) & 0xFF);
                payload[76] = (uint8_t)((crc >> 16) & 0xFF); payload[77] = (uint8_t)((crc >> 24) & 0xFF);
                *report_id_out = 0x11;
                *payload_len_out = 78;
                if (description_out) *description_out = "DualShock 4 Bluetooth HID output report 0x11 (78 bytes, CRC32)";
            } else {
                // USB: output report 0x05, 32 bytes; effects state starts at byte 4.
                if (payload_capacity < 32) return -1;
                memset(payload, 0, 32);
                payload[0] = 0x05;
                payload[1] = (weak || strong) ? 0x01 : 0x00; // rumble valid flag
                payload[4] = weak; payload[5] = strong;
                *report_id_out = 0x05;
                *payload_len_out = 32;
                if (description_out) *description_out = "DualShock 4 USB HID output report 0x05 [05,flags,00,00,weak,strong,...]";
            }
            return 0;
        }
        default:
            return -1;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Logging / worker-state helpers
// ---------------------------------------------------------------------------------------------------------------

static void core_stop_player_obj(id<CHHapticPatternPlayer> p) {
    if (!p) return;
    NSError *error = nil;
    [p stopAtTime:CHHapticTimeImmediate error:&error];
}

static NSString *core_error_text(NSString *prefix, NSError *error) {
    if (!error) return prefix ?: @"failed";
    return [NSString stringWithFormat:@"%@: %@ (code %ld)", prefix ?: @"failed",
                                      error.localizedDescription ?: @"error", (long)error.code];
}

// ---------------------------------------------------------------------------------------------------------------
// Raw HID device record (macOS). Built once when IOHIDManager reports a gamepad; the capability fields are
// derived from the HID descriptor/properties so the diagnostic utility and runtime share one detection path.
// ---------------------------------------------------------------------------------------------------------------

@interface MT8CHHidDevice : NSObject
@property (nonatomic, assign) void *device;   // CFRetained IOHIDDeviceRef on macOS
@property (nonatomic, copy) NSString *name;
@property (nonatomic, copy) NSString *transport;
@property (nonatomic, copy) NSString *uniqueID;
@property (nonatomic, assign) uint16_t vendorID;
@property (nonatomic, assign) uint16_t productID;
@property (nonatomic, assign) uint16_t versionNumber;
@property (nonatomic, assign) bool isVirtual;
@property (nonatomic, assign) MT8CHBackend candidateBackend;
@property (nonatomic, assign) int reportID;
@property (nonatomic, assign) uint16_t maxMagnitude;
@property (nonatomic, assign) uint32_t minIntervalUs;
@property (nonatomic, assign) bool independentMotors;
@property (nonatomic, assign) bool triggerMotors;
@property (nonatomic, assign) int maxOutputReportSize;
@property (nonatomic, assign) bool hasPIDReport3;
@property (nonatomic, assign) bool hasPIDReport5;
@property (nonatomic, assign) bool hasVendorReport1;
@property (nonatomic, copy) NSString *capability;
@end

@implementation MT8CHHidDevice
- (void)dealloc {
#if TARGET_OS_OSX
    if (_device) CFRelease((IOHIDDeviceRef)_device);
#endif
}
@end

#if TARGET_OS_OSX
static NSString *hid_prop_string(IOHIDDeviceRef device, CFStringRef key) {
    CFTypeRef value = IOHIDDeviceGetProperty(device, key);
    if (!value) return @"";
    if (CFGetTypeID(value) == CFStringGetTypeID())
        return [NSString stringWithString:(__bridge NSString *)value];
    if (CFGetTypeID(value) == CFNumberGetTypeID())
        return [NSString stringWithFormat:@"%@", (__bridge NSNumber *)value];
    return [NSString stringWithFormat:@"%@", (__bridge id)value];
}

static uint32_t hid_prop_uint(IOHIDDeviceRef device, CFStringRef key) {
    CFTypeRef value = IOHIDDeviceGetProperty(device, key);
    if (!value || CFGetTypeID(value) != CFNumberGetTypeID()) return 0;
    return [(__bridge NSNumber *)value unsignedIntValue];
}

static NSString *normalize_name(NSString *name) {
    if (!name) return @"";
    NSString *lower = name.lowercaseString;
    NSMutableString *out = [NSMutableString stringWithCapacity:lower.length];
    for (NSUInteger i = 0; i < lower.length; i++) {
        unichar c = [lower characterAtIndex:i];
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) [out appendFormat:@"%C", c];
    }
    return out;
}

static void configure_hid_device(MT8CHHidDevice *h) {
    h.candidateBackend = MT8CH_BACKEND_NONE;
    h.capability = @"unrecognized HID gamepad";
    if (h.isVirtual) {
        h.capability = @"virtual HID device (not a physical controller)";
        return;
    }
    BOOL bluetooth = [h.transport.lowercaseString containsString:@"bluetooth"];
    BOOL usb = [h.transport.lowercaseString containsString:@"usb"];
    BOOL is8BitDoU2W = (h.vendorID == 0x2DC8 && h.productID == 0x6012);
    BOOL isMicrosoft = (h.vendorID == 0x045E);
    BOOL xboxNameHint = [h.name.lowercaseString containsString:@"xbox"];
    // Xbox Bluetooth PIDs observed by SDL/hidapi (Xbox One S, Series X|S, Elite 2, etc.). The report
    // descriptor's PID output collection (report 3, four magnitudes) is preferred; known PIDs cover firmware
    // whose descriptor is synthesized by the OS.
    static const uint16_t xbox_bt_pids[] = {
        0x02E0, 0x02FD, 0x0B13, 0x0B20, 0x0B21, 0x0B22, 0x0B0A, 0x0B30
    };
    BOOL knownXboxBT = NO;
    for (size_t i = 0; i < sizeof(xbox_bt_pids) / sizeof(xbox_bt_pids[0]); i++)
        if (h.productID == xbox_bt_pids[i]) knownXboxBT = YES;

    if (is8BitDoU2W) {
        if (h.hasPIDReport5) {
            h.candidateBackend = MT8CH_BACKEND_HID_8BITDO_U2W;
            h.reportID = 5;
            h.maxMagnitude = 255; // match SDL's 0..255 byte scaling; descriptor logical max 100 is conservative
            h.minIntervalUs = 0;
            h.independentMotors = true;
            h.triggerMotors = true;
            NSString *hold_desc = g_8bitdo_hold_fixed_ms >= 0.0
                ? [NSString stringWithFormat:@"fixed %.0f ms hold", g_8bitdo_hold_fixed_ms]
                : [NSString stringWithFormat:@"hold %.0f-%.0f ms scaled by request intensity",
                                             g_8bitdo_hold_min_ms, g_8bitdo_hold_max_ms];
            h.capability = [NSString stringWithFormat:@"8BitDo Ultimate 2 Wireless: raw HID output report 5 present (any nonzero request -> 100%% / 255; %@; RT_HAPTICS_8BITDO_HOLD_MIN_MS/MAX_MS tunable)", hold_desc];
        } else {
            h.capability = @"8BitDo Ultimate 2 Wireless: HID output report 5 absent in this connection mode";
        }
        return;
    }

    if (h.vendorID == 0x054C) {
        // Sony DualSense / DualShock 4 raw HID effect reports. USB uses a compact report; Bluetooth wraps the
        // same effect block in a 78-byte report with a HIDP CRC32. The caller marks Bluetooth with bit 0x80 in
        // the encoder sequence byte.
        BOOL isDualSense = (h.productID == 0x0CE6 || h.productID == 0x0DF2 || h.productID == 0x0CE7);
        BOOL isDS4 = (h.productID == 0x05C4 || h.productID == 0x05C5 || h.productID == 0x09CC || h.productID == 0x0BA0);
        if (isDualSense) {
            h.candidateBackend = MT8CH_BACKEND_HID_DUALSENSE;
            h.reportID = bluetooth ? 0x31 : 0x02;
            h.maxMagnitude = 255;
            h.minIntervalUs = bluetooth ? 4000 : 1000;
            h.independentMotors = true;
            h.triggerMotors = true;
            h.capability = bluetooth
                ? @"Sony DualSense: Bluetooth HID output report 0x31 (effect block + CRC32; independent left/right motors)"
                : @"Sony DualSense: USB HID output report 0x02 (48-byte effect report; independent left/right motors)";
            return;
        }
        if (isDS4) {
            h.candidateBackend = MT8CH_BACKEND_HID_DS4;
            h.reportID = bluetooth ? 0x11 : 0x05;
            h.maxMagnitude = 255;
            h.minIntervalUs = bluetooth ? 4000 : 1000;
            h.independentMotors = true;
            h.triggerMotors = false;
            h.capability = bluetooth
                ? @"Sony DualShock 4: Bluetooth HID output report 0x11 (effect block + CRC32; independent left/right motors)"
                : @"Sony DualShock 4: USB HID output report 0x05 (32-byte effect report; independent left/right motors)";
            return;
        }
        h.capability = [NSString stringWithFormat:@"Sony controller PID 0x%04x: no raw HID rumble backend (GameController/CoreHaptics fallback if exposed)", h.productID];
        return;
    }

    if (isMicrosoft) {
        if (h.productID == 0x028E) {
            // Xbox 360 wired pads use a classic HID output report. Exclude Bluetooth devices with the same PID
            // if one ever appears; the 360 wireless receiver is not a HID gamepad.
            if (usb) {
                h.candidateBackend = MT8CH_BACKEND_HID_XBOX360;
                h.reportID = 762; // special sentinel replaced by encoder: reportID 0 with 8-byte packet
                h.maxMagnitude = 255;
                h.minIntervalUs = 0;
                h.independentMotors = true;
                h.triggerMotors = false;
                h.capability = @"Xbox 360 wired: classic HID rumble output report";
            } else {
                h.capability = @"Microsoft 0x028e gamepad is not on USB (possibly a virtual/compatibility endpoint)";
            }
            return;
        }
        if (bluetooth) {
            // Microsoft's wireless Xbox controllers all use the PID Set Effect output report 3 over
            // Bluetooth (Xbox One S / Series X|S, model 1708/1914 and Elite). The descriptor confirms
            // it when present; known PIDs/name cover firmware whose descriptor is synthesized.
            h.candidateBackend = MT8CH_BACKEND_HID_XBOX_BT;
            h.reportID = 3;
            h.maxMagnitude = 100;
            h.minIntervalUs = 50000; // Bluetooth controllers pace rumble writes at ~20 Hz (SDL HIDAPI)
            h.independentMotors = true;
            h.triggerMotors = true;
            h.capability = h.hasPIDReport3
                ? @"Xbox Bluetooth: PID output report 3 present (0x0F enable + four 0..100 magnitudes)"
                : (knownXboxBT || xboxNameHint)
                    ? @"Xbox Bluetooth: Microsoft wireless gamepad using PID output report 3"
                    : @"Xbox Bluetooth: Microsoft gamepad (PID output report 3 requested; descriptor not exposing it)";
            return;
        }
        if (usb) {
            // On macOS 15+ Apple's XboxUSBDevice/XboxGamepad DriverKit extension exposes wired Xbox
            // One/Series controllers as vendor-defined HID (report 01 = GIP OUT, passthrough 13 bytes).
            h.candidateBackend = MT8CH_BACKEND_HID_XBOX_USB;
            h.reportID = 1;
            h.maxMagnitude = 100;
            h.minIntervalUs = 10000; // wired GIP writes are paced at 10 ms (SDL HIDAPI)
            h.independentMotors = true;
            h.triggerMotors = true;
            h.capability = h.hasVendorReport1
                ? @"Xbox USB: Apple Gamepad dext vendor output report 1 (13-byte GIP rumble packet)"
                : @"Xbox USB: Microsoft wired gamepad (GIP rumble via output report 1)";
            return;
        }
        h.capability = @"Microsoft gamepad on an unrecognized transport";
        return;
    }
}

static MT8CHHidDevice *create_hid_device(IOHIDDeviceRef device) {
    MT8CHHidDevice *h = [MT8CHHidDevice new];
    h.device = (void *)CFRetain(device);
    h.name = hid_prop_string(device, CFSTR(kIOHIDProductKey));
    if (h.name.length == 0) h.name = @"HID gamepad";
    h.transport = hid_prop_string(device, CFSTR(kIOHIDTransportKey));
    NSString *serial = hid_prop_string(device, CFSTR(kIOHIDSerialNumberKey));
    NSString *unique = hid_prop_string(device, CFSTR("UniqueID"));
    if (unique.length == 0) unique = serial;
    if (unique.length == 0)
        unique = [NSString stringWithFormat:@"%04x:%04x:%@:%08x", hid_prop_uint(device, CFSTR(kIOHIDVendorIDKey)),
                                                hid_prop_uint(device, CFSTR(kIOHIDProductIDKey)), h.transport,
                                                hid_prop_uint(device, CFSTR(kIOHIDLocationIDKey))];
    h.uniqueID = unique;
    h.vendorID = (uint16_t)hid_prop_uint(device, CFSTR(kIOHIDVendorIDKey));
    h.productID = (uint16_t)hid_prop_uint(device, CFSTR(kIOHIDProductIDKey));
    h.versionNumber = (uint16_t)hid_prop_uint(device, CFSTR(kIOHIDVersionNumberKey));
    h.isVirtual = [h.transport.lowercaseString containsString:@"virtual"];
    h.maxOutputReportSize = (int)hid_prop_uint(device, CFSTR(kIOHIDMaxOutputReportSizeKey));

    CFArrayRef elements = IOHIDDeviceCopyMatchingElements(device, (__bridge CFDictionaryRef)@{
        @kIOHIDElementTypeKey : @(kIOHIDElementTypeOutput)
    }, kIOHIDOptionsTypeNone);
    if (elements) {
        CFIndex count = CFArrayGetCount(elements);
        for (CFIndex i = 0; i < count; i++) {
            IOHIDElementRef e = (IOHIDElementRef)CFArrayGetValueAtIndex(elements, i);
            uint32_t page = IOHIDElementGetUsagePage(e);
            CFIndex rid = IOHIDElementGetReportID(e);
            if (page == 0x000F && rid == 3) h.hasPIDReport3 = true;
            if (page == 0x000F && rid == 5) h.hasPIDReport5 = true;
            if (page == 0xFF00 && rid == 1) h.hasVendorReport1 = true;
        }
        CFRelease(elements);
    }
    configure_hid_device(h);
    return h;
}
#endif

// ---------------------------------------------------------------------------------------------------------------
// CoreHaptics fallback worker state (one per XInput slot; touched only on the haptics worker thread).
// ---------------------------------------------------------------------------------------------------------------

@interface MT8CHCoreWorkerState : NSObject
@property (nonatomic, assign) int slotNumber; // 1-based for log lines
@property (nonatomic, assign) uint64_t generation;
@property (nonatomic, strong) GCController *controller;
@property (nonatomic, assign) void *activeHidDevice; // CFRetained IOHIDDeviceRef on macOS
@property (nonatomic, assign) MT8CHBackend activeBackend;
@property (nonatomic, assign) int reportID;
@property (nonatomic, assign) uint8_t gipSequence;
@property (nonatomic, assign) BOOL workerInitialized;
@property (nonatomic, assign) BOOL disabled;
@property (nonatomic, assign) BOOL separateLocality;
@property (nonatomic, assign) uint16_t lastLeft;
@property (nonatomic, assign) uint16_t lastRight;
@property (nonatomic, strong) CHHapticEngine *engine;
@property (nonatomic, strong) id<CHHapticPatternPlayer> player;
@property (nonatomic, strong) CHHapticEngine *leftEngine;
@property (nonatomic, strong) id<CHHapticPatternPlayer> leftPlayer;
@property (nonatomic, strong) CHHapticEngine *rightEngine;
@property (nonatomic, strong) id<CHHapticPatternPlayer> rightPlayer;
@property (nonatomic, assign) float levelCombined;
@property (nonatomic, assign) float levelLeft;
@property (nonatomic, assign) float levelRight;
@property (nonatomic, assign) uint64_t pulseDeadlineNs;
@property (nonatomic, assign) uint64_t coreIdleSinceNs;
@property (nonatomic, copy) NSString *lastCoreError;
@end

static const double kMT8CHCorePulseSeconds = 0.40;
static const double kMT8CHCorePulseRefreshSeconds = 0.27;
static const double kMT8CHCoreIdleEngineSeconds = 1.5;

@implementation MT8CHCoreWorkerState

- (BOOL)coreHasAnyEngine {
    return self.engine != nil || self.leftEngine != nil || self.rightEngine != nil;
}

- (BOOL)coreHasAnyPlayer {
    return self.player != nil || self.leftPlayer != nil || self.rightPlayer != nil;
}

- (void)stopAllPlayers {
    if (self.player) { core_stop_player_obj(self.player); self.player = nil; }
    if (self.leftPlayer) { core_stop_player_obj(self.leftPlayer); self.leftPlayer = nil; }
    if (self.rightPlayer) { core_stop_player_obj(self.rightPlayer); self.rightPlayer = nil; }
    self.levelCombined = 0; self.levelLeft = 0; self.levelRight = 0;
    self.pulseDeadlineNs = 0;
    self.coreIdleSinceNs = 1; // let the worker idle cleanup stop engines on the next pass
}

- (void)stopAllCoreWithReason:(const char *)reason slot:(int)slot {
    [self stopAllPlayers];
    if (self.engine) { [self.engine stopWithCompletionHandler:nil]; self.engine = nil; }
    if (self.leftEngine) { [self.leftEngine stopWithCompletionHandler:nil]; self.leftEngine = nil; }
    if (self.rightEngine) { [self.rightEngine stopWithCompletionHandler:nil]; self.rightEngine = nil; }
    self.coreIdleSinceNs = 0;
    if (reason && reason[0]) log_line("[haptics] slot=%d corehaptics %s\n", slot, reason);
}

- (id<CHHapticPatternPlayer>)newPulsePlayerForEngine:(CHHapticEngine *)engine level:(float)level errorText:(NSString **)errOut {
    NSError *error = nil;
    CHHapticEvent *event = [[CHHapticEvent alloc]
        initWithEventType:CHHapticEventTypeHapticContinuous
               parameters:@[ [[CHHapticEventParameter alloc] initWithParameterID:CHHapticEventParameterIDHapticIntensity
                                                                            value:1.0f] ]
             relativeTime:0
                 duration:kMT8CHCorePulseSeconds];
    CHHapticPattern *pattern = [[CHHapticPattern alloc] initWithEvents:@[ event ] parameters:@[] error:&error];
    if (!pattern) {
        if (errOut) *errOut = core_error_text(@"pattern", error);
        return nil;
    }
    id<CHHapticPatternPlayer> player = [engine createPlayerWithPattern:pattern error:&error];
    if (!player) {
        if (errOut) *errOut = core_error_text(@"createPlayer", error);
        return nil;
    }
    if (![player startAtTime:CHHapticTimeImmediate error:&error]) {
        if (errOut) *errOut = core_error_text(@"player start", error);
        return nil;
    }
    CHHapticDynamicParameter *intensity =
        [[CHHapticDynamicParameter alloc] initWithParameterID:CHHapticDynamicParameterIDHapticIntensityControl
                                                        value:level
                                                 relativeTime:0];
    if (![player sendParameters:@[ intensity ] atTime:CHHapticTimeImmediate error:&error]) {
        if (errOut) *errOut = core_error_text(@"initial sendParameters", error);
        core_stop_player_obj(player);
        return nil;
    }
    return player;
}

- (BOOL)ensureSingleEngine:(GCDeviceHaptics *)haptics {
    if (self.engine) return YES;
    CHHapticEngine *e = [haptics createEngineWithLocality:GCHapticsLocalityDefault];
    if (!e) { self.lastCoreError = @"createEngineWithLocality(Default) returned nil"; return NO; }
    e.playsHapticsOnly = YES;
    e.autoShutdownEnabled = NO;
    NSError *error = nil;
    if (![e startAndReturnError:&error]) {
        self.lastCoreError = core_error_text(@"engine start", error);
        return NO;
    }
    self.engine = e;
    return YES;
}

- (BOOL)ensureLeftEngine:(GCDeviceHaptics *)haptics {
    if (self.leftEngine) return YES;
    CHHapticEngine *e = [haptics createEngineWithLocality:GCHapticsLocalityLeftHandle];
    if (!e) { self.lastCoreError = @"createEngineWithLocality(LeftHandle) returned nil"; return NO; }
    e.playsHapticsOnly = YES;
    e.autoShutdownEnabled = NO;
    NSError *error = nil;
    if (![e startAndReturnError:&error]) {
        self.lastCoreError = core_error_text(@"left engine start", error);
        return NO;
    }
    self.leftEngine = e;
    return YES;
}

- (BOOL)ensureRightEngine:(GCDeviceHaptics *)haptics {
    if (self.rightEngine) return YES;
    CHHapticEngine *e = [haptics createEngineWithLocality:GCHapticsLocalityRightHandle];
    if (!e) { self.lastCoreError = @"createEngineWithLocality(RightHandle) returned nil"; return NO; }
    e.playsHapticsOnly = YES;
    e.autoShutdownEnabled = NO;
    NSError *error = nil;
    if (![e startAndReturnError:&error]) {
        self.lastCoreError = core_error_text(@"right engine start", error);
        return NO;
    }
    self.rightEngine = e;
    return YES;
}

// Applies independent heavy (left) and light (right) motor intensities on the worker thread. The
// CoreHaptics fallback uses finite continuous pulses refreshed by the worker instead of a long-lived
// advanced continuous player, and the CPU watchdog stops it if gamecontrollerd starts spinning.
- (BOOL)applyCoreLeft:(uint16_t)left right:(uint16_t)right slot:(int)slot nowNs:(uint64_t)now refresh:(BOOL)refresh {
    self.lastCoreError = nil;
    GCController *controller = self.controller;
    if (!controller) { self.lastCoreError = @"controller released"; return NO; }
    GCDeviceHaptics *haptics = controller.haptics;
    if (!haptics) { self.lastCoreError = @"controller exposes no GCDeviceHaptics"; return NO; }
    float lf = (float)left / 65535.0f;
    float rf = (float)right / 65535.0f;
    uint64_t refresh_delay = (uint64_t)(kMT8CHCorePulseRefreshSeconds * 1e9);

    if (!self.separateLocality) {
        float level = lf > rf ? lf : rf;
        if (refresh) {
            if (self.player) { core_stop_player_obj(self.player); self.player = nil; }
            self.pulseDeadlineNs = 0;
        }
        if (level <= 0.0f) {
            if (self.player) { core_stop_player_obj(self.player); self.player = nil; }
            self.levelCombined = 0.0f;
            self.pulseDeadlineNs = 0;
            if (self.coreIdleSinceNs == 0) self.coreIdleSinceNs = now ? now : 1;
            self.lastLeft = left; self.lastRight = right;
            return YES;
        }
        if (![self ensureSingleEngine:haptics]) { [self stopAllPlayers]; return NO; }
        if (!self.player) {
            NSString *msg = nil;
            id<CHHapticPatternPlayer> p = [self newPulsePlayerForEngine:self.engine level:level errorText:&msg];
            if (!p) {
                self.lastCoreError = msg ?: @"player creation failed";
                [self.engine stopWithCompletionHandler:nil];
                self.engine = nil;
                [self stopAllPlayers];
                return NO;
            }
            self.player = p;
            uint64_t deadline = now + refresh_delay;
            if (self.pulseDeadlineNs == 0 || deadline < self.pulseDeadlineNs) self.pulseDeadlineNs = deadline;
        } else {
            NSError *error = nil;
            CHHapticDynamicParameter *intensity =
                [[CHHapticDynamicParameter alloc] initWithParameterID:CHHapticDynamicParameterIDHapticIntensityControl
                                                                value:level
                                                         relativeTime:0];
            if (![self.player sendParameters:@[ intensity ] atTime:CHHapticTimeImmediate error:&error]) {
                self.lastCoreError = core_error_text(@"sendParameters", error);
                core_stop_player_obj(self.player);
                self.player = nil;
                [self stopAllPlayers];
                return NO;
            }
        }
        self.levelCombined = level;
        self.coreIdleSinceNs = 0;
        self.lastLeft = left; self.lastRight = right;
        return YES;
    }

    // Independent left/right handle localities (controllers that advertise both).
    BOOL leftActive = lf > 0.0f;
    BOOL rightActive = rf > 0.0f;
    if (refresh) {
        if (self.leftPlayer) { core_stop_player_obj(self.leftPlayer); self.leftPlayer = nil; }
        if (self.rightPlayer) { core_stop_player_obj(self.rightPlayer); self.rightPlayer = nil; }
        self.pulseDeadlineNs = 0;
    }
    if (!leftActive) {
        if (self.leftPlayer) { core_stop_player_obj(self.leftPlayer); self.leftPlayer = nil; }
        self.levelLeft = 0;
    } else {
        if (![self ensureLeftEngine:haptics]) { [self stopAllPlayers]; return NO; }
        if (!self.leftPlayer) {
            NSString *msg = nil;
            id<CHHapticPatternPlayer> p = [self newPulsePlayerForEngine:self.leftEngine level:lf errorText:&msg];
            if (!p) {
                self.lastCoreError = msg ?: @"left player creation failed";
                [self.leftEngine stopWithCompletionHandler:nil];
                self.leftEngine = nil;
                [self stopAllPlayers];
                return NO;
            }
            self.leftPlayer = p;
            uint64_t deadline = now + refresh_delay;
            if (self.pulseDeadlineNs == 0 || deadline < self.pulseDeadlineNs) self.pulseDeadlineNs = deadline;
        } else {
            NSError *error = nil;
            CHHapticDynamicParameter *intensity =
                [[CHHapticDynamicParameter alloc] initWithParameterID:CHHapticDynamicParameterIDHapticIntensityControl
                                                                value:lf
                                                         relativeTime:0];
            if (![self.leftPlayer sendParameters:@[ intensity ] atTime:CHHapticTimeImmediate error:&error]) {
                self.lastCoreError = core_error_text(@"left sendParameters", error);
                core_stop_player_obj(self.leftPlayer);
                self.leftPlayer = nil;
                [self stopAllPlayers];
                return NO;
            }
        }
        self.levelLeft = lf;
    }
    if (!rightActive) {
        if (self.rightPlayer) { core_stop_player_obj(self.rightPlayer); self.rightPlayer = nil; }
        self.levelRight = 0;
    } else {
        if (![self ensureRightEngine:haptics]) { [self stopAllPlayers]; return NO; }
        if (!self.rightPlayer) {
            NSString *msg = nil;
            id<CHHapticPatternPlayer> p = [self newPulsePlayerForEngine:self.rightEngine level:rf errorText:&msg];
            if (!p) {
                self.lastCoreError = msg ?: @"right player creation failed";
                [self.rightEngine stopWithCompletionHandler:nil];
                self.rightEngine = nil;
                [self stopAllPlayers];
                return NO;
            }
            self.rightPlayer = p;
            uint64_t deadline = now + refresh_delay;
            if (self.pulseDeadlineNs == 0 || deadline < self.pulseDeadlineNs) self.pulseDeadlineNs = deadline;
        } else {
            NSError *error = nil;
            CHHapticDynamicParameter *intensity =
                [[CHHapticDynamicParameter alloc] initWithParameterID:CHHapticDynamicParameterIDHapticIntensityControl
                                                                value:rf
                                                         relativeTime:0];
            if (![self.rightPlayer sendParameters:@[ intensity ] atTime:CHHapticTimeImmediate error:&error]) {
                self.lastCoreError = core_error_text(@"right sendParameters", error);
                core_stop_player_obj(self.rightPlayer);
                self.rightPlayer = nil;
                [self stopAllPlayers];
                return NO;
            }
        }
        self.levelRight = rf;
    }
    BOOL any = leftActive || rightActive;
    if (!any) self.pulseDeadlineNs = 0;
    if (any) self.coreIdleSinceNs = 0;
    else if (self.coreIdleSinceNs == 0) self.coreIdleSinceNs = now ? now : 1;
    self.lastLeft = left; self.lastRight = right;
    return YES;
}

- (void)idleCleanupAtNs:(uint64_t)now slot:(int)slot {
    if (![self coreHasAnyEngine]) return;
    if ([self coreHasAnyPlayer]) return;
    if (self.coreIdleSinceNs == 0) { self.coreIdleSinceNs = now ? now : 1; return; }
    uint64_t idle_ns = (uint64_t)(kMT8CHCoreIdleEngineSeconds * 1e9);
    if (now < self.coreIdleSinceNs + idle_ns) return;
    if (self.engine) { [self.engine stopWithCompletionHandler:nil]; self.engine = nil; }
    if (self.leftEngine) { [self.leftEngine stopWithCompletionHandler:nil]; self.leftEngine = nil; }
    if (self.rightEngine) { [self.rightEngine stopWithCompletionHandler:nil]; self.rightEngine = nil; }
    self.coreIdleSinceNs = 0;
    (void)slot;
}
@end

// ---------------------------------------------------------------------------------------------------------------
// Shared runtime state
// ---------------------------------------------------------------------------------------------------------------

typedef struct {
    bool bound;
    CFTypeRef gc_ref;                  // +1 CFBridgingRetain of GCController
    bool gc_has_haptics;
    bool gc_independent;
    bool resolved;
    void *hid_device;                  // +1 CFRetain of IOHIDDeviceRef on macOS (only when raw backend chosen)
    bool hid_present;                  // a supported physical HID gamepad was associated with this slot
    MT8CHBackend backend;
    int report_id;
    uint16_t max_magnitude;
    uint32_t min_interval_us;
    bool independent_motors;
    bool trigger_motors;
    uint16_t vendor_id;
    uint16_t product_id;
    uint64_t generation;
    char name[128];
    char transport[32];
    char unique_id[96];
    char reason[200];

    // Pending command mailbox (written by XInput thread, read by worker).
    uint64_t desired_seq;
    uint64_t sent_seq;
    uint16_t desired_left;
    uint16_t desired_right;
    uint64_t hold_left_until_ns;
    uint64_t hold_right_until_ns;
    uint16_t last_request_left;
    uint16_t last_request_right;
    uint64_t desired_time_ns;
    uint64_t next_send_ns;
    uint64_t retry_count;
    uint64_t consecutive_errors;

    // Diagnostics/counters.
    uint64_t calls;
    uint64_t events_queued;
    uint64_t events_sent;
    uint64_t events_coalesced;
    uint64_t hold_reports;
    uint64_t report_errors;
    uint64_t corehaptics_errors;
    uint64_t max_latency_us;
    uint64_t last_latency_us;
    uint16_t last_left;
    uint16_t last_right;
    uint16_t last_sent_left;
    uint16_t last_sent_right;
    int last_io_return;
} SlotState;

static pthread_once_t g_once = PTHREAD_ONCE_INIT;
static pthread_mutex_t g_mutex;
static pthread_cond_t g_cond;
static pthread_mutex_t g_cpu_mutex;
static SlotState g_slots[MT8_CH_MAX_SLOTS];
static MT8CHEvent g_events[MT8_CH_EVENT_RING_CAPACITY];
static uint64_t g_event_next_seq;
static uint64_t g_trace_next_seq;
static NSMutableArray<MT8CHHidDevice *> *gHidDevices;
static NSMutableArray<MT8CHCoreWorkerState *> *gWorkerStates;

static bool g_started;
static bool g_shutdown_flag;
static bool g_shutdown_done;
static bool g_worker_running;
static pthread_t g_worker_thread;

static bool g_haptics_off;
static bool g_raw_only;
static bool g_prefer_core;
static bool g_trace_enabled;
static double g_stat_seconds = 5.0;
static double g_daemon_cpu_limit = 30.0;
static int g_daemon_cpu_samples_limit = 2;
static bool g_corehaptics_tripped;
static bool g_env_parsed;

static double g_gamecontrollerd_cpu;
static pid_t g_cpu_pid;

#if TARGET_OS_OSX
static IOHIDManagerRef gHidManager;
#endif

static void global_init(void) {
    pthread_mutex_init(&g_mutex, NULL);
    pthread_cond_init(&g_cond, NULL);
    pthread_mutex_init(&g_cpu_mutex, NULL);
    gHidDevices = [NSMutableArray array];
    gWorkerStates = [NSMutableArray arrayWithCapacity:MT8_CH_MAX_SLOTS];
    for (int i = 0; i < MT8_CH_MAX_SLOTS; i++) {
        MT8CHCoreWorkerState *ws = [MT8CHCoreWorkerState new];
        ws.slotNumber = i + 1;
        [gWorkerStates addObject:ws];
    }
}

static void ensure_globals(void) { pthread_once(&g_once, global_init); }

static void release_controller_ref(CFTypeRef ref) {
    if (!ref) return;
    id object = CFBridgingRelease(ref);
    (void)object;
}

static void parse_env_once_locked(void) {
    if (g_env_parsed) return;
    g_env_parsed = true;
    const char *mode = getenv("RT_HAPTICS");
    if (mode && mode[0]) {
        if (!strcmp(mode, "off") || !strcmp(mode, "0") || !strcmp(mode, "false")) g_haptics_off = true;
        else if (!strcmp(mode, "raw") || !strcmp(mode, "hid")) g_raw_only = true;
        else if (!strcmp(mode, "corehaptics") || !strcmp(mode, "core")) g_prefer_core = true;
    }
    const char *trace = getenv("RT_HAPTICS_TRACE");
    if (trace && trace[0] && strcmp(trace, "0") && strcmp(trace, "off")) g_trace_enabled = true;
    const char *hold_min = getenv("RT_HAPTICS_8BITDO_HOLD_MIN_MS");
    if (hold_min && atof(hold_min) >= 0.0) g_8bitdo_hold_min_ms = atof(hold_min);
    const char *hold_max = getenv("RT_HAPTICS_8BITDO_HOLD_MAX_MS");
    if (hold_max && atof(hold_max) >= 0.0) g_8bitdo_hold_max_ms = atof(hold_max);
    if (g_8bitdo_hold_max_ms < g_8bitdo_hold_min_ms) g_8bitdo_hold_max_ms = g_8bitdo_hold_min_ms;
    if (g_8bitdo_hold_max_ms > 5000.0) g_8bitdo_hold_max_ms = 5000.0;
    if (g_8bitdo_hold_min_ms > 5000.0) g_8bitdo_hold_min_ms = 5000.0;
    const char *hold_fixed = getenv("RT_HAPTICS_8BITDO_HOLD_MS");
    if (hold_fixed && atof(hold_fixed) >= 0.0) {
        g_8bitdo_hold_fixed_ms = atof(hold_fixed);
        if (g_8bitdo_hold_fixed_ms > 5000.0) g_8bitdo_hold_fixed_ms = 5000.0;
    }
    const char *stat = getenv("MT8_HAPTICS_STAT_SECONDS");
    if (stat && atof(stat) >= 0.5) g_stat_seconds = atof(stat);
    const char *limit = getenv("MT8_HAPTICS_DAEMON_CPU_LIMIT");
    if (limit && atof(limit) > 0) g_daemon_cpu_limit = atof(limit);
    const char *samples = getenv("MT8_HAPTICS_DAEMON_CPU_SAMPLES");
    if (samples && atoi(samples) >= 1) g_daemon_cpu_samples_limit = atoi(samples);
}

static void fill_info_locked(int slot, MT8CHInfo *info, double daemon_cpu) {
    memset(info, 0, sizeof *info);
    info->slot = slot + 1;
    info->gamecontrollerd_cpu = daemon_cpu;
    if (slot < 0 || slot >= MT8_CH_MAX_SLOTS) return;
    SlotState *s = &g_slots[slot];
    info->bound = s->bound;
    info->gc_recognized = s->bound;
    info->backend = s->backend;
    info->haptics_supported = backend_is_haptic(s->backend);
    info->independent_motors = s->independent_motors;
    info->trigger_motors = s->trigger_motors;
    info->single_intensity_fallback = (s->backend == MT8CH_BACKEND_COREHAPTICS && !s->independent_motors);
    info->disabled = g_haptics_off || (s->backend == MT8CH_BACKEND_COREHAPTICS && g_corehaptics_tripped);
    info->corehaptics_tripped = g_corehaptics_tripped;
    info->hid_present = s->hid_present;
    info->is_virtual = false;
    info->vendor_id = s->vendor_id;
    info->product_id = s->product_id;
    info->max_magnitude = s->max_magnitude;
    info->min_interval_us = s->min_interval_us;
    info->generation = s->generation;
    copy_string(info->name, sizeof info->name, s->name);
    copy_string(info->transport, sizeof info->transport, s->transport);
    copy_string(info->unique_id, sizeof info->unique_id, s->unique_id);
    copy_string(info->reason, sizeof info->reason, s->reason);
    info->calls = s->calls;
    info->events_queued = s->events_queued;
    info->events_sent = s->events_sent;
    info->events_coalesced = s->events_coalesced;
    info->hold_reports = s->hold_reports;
    info->report_errors = s->report_errors;
    info->corehaptics_errors = s->corehaptics_errors;
    info->max_latency_us = s->max_latency_us;
    info->last_latency_us = s->last_latency_us;
    info->last_left = s->last_left;
    info->last_right = s->last_right;
    info->last_sent_left = s->last_sent_left;
    info->last_sent_right = s->last_sent_right;
    info->last_io_return = s->last_io_return;
}

// ---------------------------------------------------------------------------------------------------------------
// gamecontrollerd CPU sampler (libproc; no subprocesses). The worker calls this twice a second; the diagnostic
// utility can call it too. Values are percent of one CPU core (0..100; >100 on the old busy-loop bug).
// ---------------------------------------------------------------------------------------------------------------

#if TARGET_OS_OSX
extern char **environ;

static pid_t find_process_by_name(const char *want) {
    int capacity = 4096;
    pid_t *pids = calloc((size_t)capacity, sizeof(pid_t));
    if (!pids) return 0;
    int got = proc_listallpids(pids, capacity * (int)sizeof(pid_t));
    pid_t found = 0;
    for (int i = 0; i < got && i < capacity; i++) {
        char name[64] = {0};
        if (proc_name(pids[i], name, sizeof name) > 0 && strcmp(name, want) == 0) {
            found = pids[i];
            break;
        }
        // Some launchd daemons (including gamecontrollerd on macOS 26/27) return an empty
        // proc_name; resolve the executable basename from proc_pidpath as the fallback.
        char path[1024] = {0};
        if (proc_pidpath(pids[i], path, sizeof path) > 0) {
            const char *base = strrchr(path, '/');
            base = base ? base + 1 : path;
            if (strcmp(base, want) == 0) {
                found = pids[i];
                break;
            }
        }
    }
    free(pids);
    return found;
}

// Returns -1 on error; otherwise the current %CPU of pid as reported by /bin/ps (setuid root on
// macOS; direct proc_pid_rusage calls fail with EPERM for the _gamecontrollerd daemon). Only invoked
// from the haptics worker while the CoreHaptics fallback is live, at STAT time, or by diagnostics.
static double ps_cpu_percent_for_pid(pid_t pid) {
    if (pid <= 0) return -1.0;
    char pid_text[24];
    snprintf(pid_text, sizeof pid_text, "%d", (int)pid);
    int fds[2];
    if (pipe(fds) != 0) return -1.0;
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions, fds[1], STDOUT_FILENO);
    posix_spawn_file_actions_addclose(&actions, fds[0]);
    posix_spawn_file_actions_addclose(&actions, fds[1]);
    char *argv[] = { (char *)"ps", (char *)"-p", pid_text, (char *)"-o", (char *)"%cpu=", NULL };
    pid_t child = 0;
    int spawn_rc = posix_spawn(&child, "/bin/ps", &actions, NULL, argv, environ);
    posix_spawn_file_actions_destroy(&actions);
    close(fds[1]);
    if (spawn_rc != 0) {
        close(fds[0]);
        return -1.0;
    }
    char buffer[64] = {0};
    ssize_t total = 0;
    while (total < (ssize_t)sizeof(buffer) - 1) {
        ssize_t n = read(fds[0], buffer + total, (size_t)((ssize_t)sizeof(buffer) - 1 - total));
        if (n <= 0) break;
        total += n;
    }
    close(fds[0]);
    int status = 0;
    waitpid(child, &status, 0);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0 || total <= 0) return -1.0;
    char *end = NULL;
    double value = strtod(buffer, &end);
    if (end == buffer || value < 0) return -1.0;
    if (value > 999.0) value = 999.0;
    return value;
}

double mt8_ch_sample_gamecontrollerd_cpu(void) {
    ensure_globals();
    pthread_mutex_lock(&g_cpu_mutex);
    if (g_cpu_pid <= 0) g_cpu_pid = find_process_by_name("gamecontrollerd");
    double value = ps_cpu_percent_for_pid(g_cpu_pid);
    if (value < 0.0 && g_cpu_pid > 0) {
        // The daemon may have restarted; look it up once more.
        g_cpu_pid = find_process_by_name("gamecontrollerd");
        value = ps_cpu_percent_for_pid(g_cpu_pid);
    }
    if (value >= 0.0) g_gamecontrollerd_cpu = value;
    double result = g_gamecontrollerd_cpu;
    pthread_mutex_unlock(&g_cpu_mutex);
    return result;
}

double mt8_ch_last_gamecontrollerd_cpu(void) {
    ensure_globals();
    pthread_mutex_lock(&g_cpu_mutex);
    double result = g_gamecontrollerd_cpu;
    pthread_mutex_unlock(&g_cpu_mutex);
    return result;
}
#else
double mt8_ch_sample_gamecontrollerd_cpu(void) { return 0.0; }
double mt8_ch_last_gamecontrollerd_cpu(void) { return 0.0; }
#endif

// ---------------------------------------------------------------------------------------------------------------
// Raw HID discovery and GC-controller <-> HID-device pairing
// ---------------------------------------------------------------------------------------------------------------

// Resolves backend/capability fields for every bound slot. Must be called with g_mutex held.
static void resolve_slots_locked(void) {
    bool used[64] = {0};
    int assigned[MT8_CH_MAX_SLOTS] = { -1, -1, -1, -1 };
    NSUInteger dev_count = gHidDevices.count;
    if (dev_count > 64) dev_count = 64;

    // Pass 1: exact normalized names and protocol-family hints.
    for (int slot = 0; slot < MT8_CH_MAX_SLOTS; slot++) {
        SlotState *s = &g_slots[slot];
        if (!s->bound) continue;
        NSString *slot_norm = normalize_name([NSString stringWithUTF8String:s->name]);
        NSString *slot_lower = [NSString stringWithUTF8String:s->name].lowercaseString;
        BOOL slot_is_8bitdo = [slot_lower containsString:@"8bitdo"];
        BOOL slot_is_xbox = [slot_lower containsString:@"xbox"];
        BOOL slot_is_dualsense = [slot_lower containsString:@"dualsense"] || [slot_lower containsString:@"ps5"];
        BOOL slot_is_ds4 = [slot_lower containsString:@"dualshock"] || [slot_lower containsString:@"ps4"] || [slot_lower containsString:@"wireless controller"];
        NSInteger best = -1;
        int best_score = 0;
        for (NSUInteger i = 0; i < dev_count; i++) {
            if (used[i]) continue;
            MT8CHHidDevice *dev = gHidDevices[i];
            if (dev.candidateBackend == MT8CH_BACKEND_NONE || dev.isVirtual) continue;
            NSString *dev_norm = normalize_name(dev.name);
            NSString *dev_lower = dev.name.lowercaseString;
            int score = 0;
            if (slot_norm.length && [slot_norm isEqualToString:dev_norm]) score = 100;
            else if (slot_norm.length && dev_norm.length && ([slot_norm containsString:dev_norm] || [dev_norm containsString:slot_norm])) score = 80;
            if (slot_is_8bitdo && dev.candidateBackend == MT8CH_BACKEND_HID_8BITDO_U2W) score = score > 70 ? score : 70;
            if (slot_is_xbox && (dev.candidateBackend == MT8CH_BACKEND_HID_XBOX_BT ||
                                 dev.candidateBackend == MT8CH_BACKEND_HID_XBOX_USB ||
                                 dev.candidateBackend == MT8CH_BACKEND_HID_XBOX360)) score = score > 70 ? score : 70;
            if (slot_is_xbox && [dev_lower containsString:@"xbox"]) score = score > 60 ? score : 60;
            if (slot_is_8bitdo && [dev_lower containsString:@"8bitdo"]) score = score > 60 ? score : 60;
            if (slot_is_dualsense && dev.candidateBackend == MT8CH_BACKEND_HID_DUALSENSE) score = score > 70 ? score : 70;
            if (slot_is_ds4 && dev.candidateBackend == MT8CH_BACKEND_HID_DS4) score = score > 70 ? score : 70;
            if (slot_is_dualsense && [dev_lower containsString:@"dualsense"]) score = score > 60 ? score : 60;
            if (slot_is_ds4 && ([dev_lower containsString:@"dualshock"] || [dev_lower containsString:@"ps4"])) score = score > 60 ? score : 60;
            if (score > best_score) { best_score = score; best = (NSInteger)i; }
        }
        if (best >= 0) {
            assigned[slot] = (int)best;
            used[best] = true;
        }
    }
    // Pass 2: pair leftover supported physical HID devices with leftover bound slots. Prefer slots
    // whose GameController object has no haptics (typically devices GameController cannot rumble).
    for (NSUInteger i = 0; i < dev_count; i++) {
        if (used[i]) continue;
        MT8CHHidDevice *dev = gHidDevices[i];
        if (dev.candidateBackend == MT8CH_BACKEND_NONE || dev.isVirtual) continue;
        int chosen = -1;
        for (int pass = 0; pass < 2 && chosen < 0; pass++) {
            for (int slot = 0; slot < MT8_CH_MAX_SLOTS; slot++) {
                SlotState *s = &g_slots[slot];
                if (!s->bound || assigned[slot] >= 0) continue;
                if (pass == 0 && s->gc_has_haptics) continue;
                chosen = slot;
                break;
            }
        }
        if (chosen >= 0) {
            assigned[chosen] = (int)i;
            used[i] = true;
        }
    }

    for (int slot = 0; slot < MT8_CH_MAX_SLOTS; slot++) {
        SlotState *s = &g_slots[slot];
        if (!s->bound) continue;
        MT8CHHidDevice *dev = assigned[slot] >= 0 ? gHidDevices[assigned[slot]] : nil;
        MT8CHBackend new_backend = MT8CH_BACKEND_UNSUPPORTED;
        int new_report_id = 0;
        uint16_t new_max = 0;
        uint32_t new_interval = 0;
        bool new_independent = false;
        bool new_trigger = false;
        uint16_t new_vendor = 0, new_product = 0;
        char new_transport[32] = {0};
        char new_unique[96] = {0};
        char new_reason[200] = {0};
        bool use_raw = dev != nil && !g_prefer_core;

        if (use_raw) {
            new_backend = dev.candidateBackend;
            new_report_id = (dev.candidateBackend == MT8CH_BACKEND_HID_XBOX360) ? 0 : (int)dev.reportID;
            new_max = dev.maxMagnitude;
            new_interval = dev.minIntervalUs;
            new_independent = dev.independentMotors;
            new_trigger = dev.triggerMotors;
            new_vendor = dev.vendorID;
            new_product = dev.productID;
            copy_string(new_transport, sizeof new_transport, dev.transport.UTF8String);
            copy_string(new_unique, sizeof new_unique, dev.uniqueID.UTF8String);
            copy_string(new_reason, sizeof new_reason, dev.capability.UTF8String);
        } else if (s->gc_has_haptics && !g_raw_only) {
            new_backend = MT8CH_BACKEND_COREHAPTICS;
            new_report_id = 0;
            new_max = 100;
            new_interval = 0;
            new_independent = s->gc_independent;
            new_trigger = false;
            snprintf(new_reason, sizeof new_reason,
                     "GameController/CoreHaptics fallback (%s; guarded by gamecontrollerd CPU watchdog%s)",
                     s->gc_independent ? "independent left/right handle localities" : "single combined intensity",
                     g_prefer_core ? "; preferred by RT_HAPTICS=corehaptics" : "");
        } else {
            new_backend = MT8CH_BACKEND_UNSUPPORTED;
            if (dev && g_prefer_core)
                snprintf(new_reason, sizeof new_reason,
                         "raw HID backend skipped by RT_HAPTICS=corehaptics (controller has no GCDeviceHaptics); input active");
            else if (g_raw_only)
                snprintf(new_reason, sizeof new_reason,
                         "CoreHaptics fallback disabled by RT_HAPTICS=raw; input active");
            else
                snprintf(new_reason, sizeof new_reason,
                         "no supported haptics backend for this controller; input remains active");
        }

        void *old_hid = s->hid_device;
        void *new_hid = NULL;
        bool old_had_hid = old_hid != NULL;
        bool new_has_hid = (use_raw && dev != nil && backend_is_hid(new_backend));
#if TARGET_OS_OSX
        if (new_has_hid)
            new_hid = (void *)CFRetain((IOHIDDeviceRef)dev.device);
#else
        (void)new_has_hid;
#endif
        bool was_resolved = s->resolved;
        MT8CHBackend old_backend = s->backend;
        bool changed = !was_resolved || old_backend != new_backend || old_hid != new_hid ||
                       s->report_id != new_report_id || s->min_interval_us != new_interval ||
                       s->max_magnitude != new_max;
        s->resolved = true;
        s->hid_present = dev != nil;
        s->backend = new_backend;
        s->report_id = new_report_id;
        s->max_magnitude = new_max;
        s->min_interval_us = new_interval;
        s->independent_motors = new_independent;
        s->trigger_motors = new_trigger;
        s->vendor_id = new_vendor;
        s->product_id = new_product;
        copy_string(s->transport, sizeof s->transport, new_transport);
        copy_string(s->unique_id, sizeof s->unique_id, new_unique);
        copy_string(s->reason, sizeof s->reason, new_reason);
        if (new_hid && old_had_hid && old_hid == new_hid) {
            // We retained the same device again; drop the duplicate retain and keep the existing one.
#if TARGET_OS_OSX
            CFRelease((IOHIDDeviceRef)new_hid);
#endif
            s->hid_device = old_hid;
        } else {
            if (old_had_hid) {
#if TARGET_OS_OSX
                CFRelease((IOHIDDeviceRef)old_hid);
#endif
            }
            s->hid_device = new_hid;
        }
        if (changed) {
            s->generation++;
            s->desired_seq = 0;
            s->sent_seq = 0;
            s->desired_left = 0;
            s->desired_right = 0;
            s->hold_left_until_ns = 0;
            s->hold_right_until_ns = 0;
            s->last_request_left = 0;
            s->last_request_right = 0;
            s->desired_time_ns = 0;
            s->next_send_ns = 0;
            s->retry_count = 0;
            s->consecutive_errors = 0;
        }
    }
}

#if TARGET_OS_OSX
static void add_hid_device_on_main(IOHIDDeviceRef device) {
    // Deduplicate by device pointer first.
    pthread_mutex_lock(&g_mutex);
    for (NSUInteger i = 0; i < gHidDevices.count; i++) {
        if (gHidDevices[i].device == (void *)device) {
            pthread_mutex_unlock(&g_mutex);
            return;
        }
    }
    pthread_mutex_unlock(&g_mutex);

    MT8CHHidDevice *h = create_hid_device(device);

    pthread_mutex_lock(&g_mutex);
    for (NSUInteger i = 0; i < gHidDevices.count; i++) {
        if (gHidDevices[i].device == (void *)device) {
            pthread_mutex_unlock(&g_mutex);
            return;
        }
    }
    [gHidDevices addObject:h];
    resolve_slots_locked();
    pthread_cond_broadcast(&g_cond);
    pthread_mutex_unlock(&g_mutex);
}

static void hid_device_matching_cb(void *context, IOReturn result, void *sender, IOHIDDeviceRef device) {
    (void)context; (void)result; (void)sender;
    add_hid_device_on_main(device);
}

static void hid_device_removal_cb(void *context, IOReturn result, void *sender, IOHIDDeviceRef device) {
    (void)context; (void)result; (void)sender;
    pthread_mutex_lock(&g_mutex);
    for (NSUInteger i = 0; i < gHidDevices.count; i++) {
        if (gHidDevices[i].device == (void *)device) {
            [gHidDevices removeObjectAtIndex:i];
            break;
        }
    }
    resolve_slots_locked();
    pthread_cond_broadcast(&g_cond);
    pthread_mutex_unlock(&g_mutex);
}

static void hid_manager_setup_main(void) {
    if (gHidManager) return;
    IOHIDManagerRef manager = IOHIDManagerCreate(kCFAllocatorDefault, kIOHIDOptionsTypeNone);
    if (!manager) {
        log_line("[haptics] ERROR could not create IOHIDManager; raw HID backends unavailable\n");
        return;
    }
    gHidManager = manager;
    NSArray *matching = @[
        @{ @kIOHIDDeviceUsagePageKey : @(0x01), @kIOHIDDeviceUsageKey : @(0x04) },
        @{ @kIOHIDDeviceUsagePageKey : @(0x01), @kIOHIDDeviceUsageKey : @(0x05) },
        @{ @kIOHIDDeviceUsagePageKey : @(0x01), @kIOHIDDeviceUsageKey : @(0x08) },
    ];
    IOHIDManagerSetDeviceMatchingMultiple(manager, (__bridge CFArrayRef)matching);
    IOHIDManagerRegisterDeviceMatchingCallback(manager, hid_device_matching_cb, NULL);
    IOHIDManagerRegisterDeviceRemovalCallback(manager, hid_device_removal_cb, NULL);
    IOHIDManagerScheduleWithRunLoop(manager, CFRunLoopGetMain(), kCFRunLoopDefaultMode);
    IOReturn opened = IOHIDManagerOpen(manager, kIOHIDOptionsTypeNone);
    if (opened != kIOReturnSuccess)
        log_line("[haptics] ERROR IOHIDManagerOpen failed rc=0x%x; raw HID backends unavailable\n", opened);
    CFSetRef devices = IOHIDManagerCopyDevices(manager);
    if (devices) {
        CFIndex count = CFSetGetCount(devices);
        const void **values = calloc((size_t)(count > 0 ? count : 1), sizeof(void *));
        if (values) {
            CFSetGetValues(devices, values);
            for (CFIndex i = 0; i < count; i++)
                add_hid_device_on_main((IOHIDDeviceRef)values[i]);
            free(values);
        }
        CFRelease(devices);
    }
}
#else
static void add_hid_device_on_main(void *device) { (void)device; }
static void hid_manager_setup_main(void) {}
#endif

// ---------------------------------------------------------------------------------------------------------------
// Worker thread
// ---------------------------------------------------------------------------------------------------------------

#if TARGET_OS_OSX
static IOReturn hid_set_report_raw(IOHIDDeviceRef device, uint8_t report_id, const uint8_t *payload, int length) {
    if (!device) return kIOReturnNotOpen;
    return IOHIDDeviceSetReport(device, kIOHIDReportTypeOutput, report_id, payload, length);
}
#endif

static bool worker_hid_send(MT8CHCoreWorkerState *ws, uint16_t left, uint16_t right, int *io_result) {
    *io_result = -1;
#if TARGET_OS_OSX
    if (!ws.activeHidDevice) { *io_result = -2; return false; }
    if (ws.activeBackend == MT8CH_BACKEND_HID_XBOX_USB) {
        ws.gipSequence++;
        if (ws.gipSequence == 0) ws.gipSequence = 1;
    }
    uint8_t payload[128] = {0};
    uint8_t report_id = 0;
    int length = 0;
    const char *desc = NULL;
    uint8_t encoder_sequence = ws.gipSequence;
    if (ws.activeBackend == MT8CH_BACKEND_HID_DUALSENSE || ws.activeBackend == MT8CH_BACKEND_HID_DS4) {
        // Sony USB report IDs (0x02/0x05) vs Bluetooth wrappers (0x31/0x11) are selected by the transport
        // marker bit in the encoder sequence byte; ws.reportID carries the same distinction.
        encoder_sequence = (ws.reportID == 0x31 || ws.reportID == 0x11) ? 0x80 : 0x00;
    }
    if (mt8_ch_encode_rumble(ws.activeBackend, left, right, encoder_sequence, &report_id, payload,
                             (int)sizeof payload, &length, &desc) != 0) {
        *io_result = -3;
        return false;
    }
    IOReturn rc = hid_set_report_raw((IOHIDDeviceRef)ws.activeHidDevice, report_id, payload, length);
    *io_result = (int)rc;
    return rc == kIOReturnSuccess;
#else
    (void)ws; (void)left; (void)right;
    *io_result = -4;
    return false;
#endif
}

// Stops the old backend for a worker state, sends an explicit zero report to a previously active raw HID
// device (the 8BitDo keeps its last rumble value if a stop is lost), and releases the retained HID reference.
static void worker_cleanup_state(MT8CHCoreWorkerState *ws, int slot) {
    (void)slot;
    if ([ws coreHasAnyEngine] || [ws coreHasAnyPlayer])
        [ws stopAllCoreWithReason:NULL slot:ws.slotNumber];
    if (ws.activeHidDevice && backend_is_hid(ws.activeBackend)) {
        int rc = 0;
        worker_hid_send(ws, 0, 0, &rc);
    }
#if TARGET_OS_OSX
    if (ws.activeHidDevice) {
        CFRelease((IOHIDDeviceRef)ws.activeHidDevice);
        ws.activeHidDevice = NULL;
    }
#endif
    ws.controller = nil;
    ws.activeBackend = MT8CH_BACKEND_NONE;
    ws.reportID = 0;
    ws.gipSequence = 0;
    ws.workerInitialized = NO;
    ws.disabled = YES;
    ws.separateLocality = NO;
    ws.lastLeft = 0;
    ws.lastRight = 0;
    ws.levelCombined = 0;
    ws.levelLeft = 0;
    ws.levelRight = 0;
    ws.pulseDeadlineNs = 0;
    ws.coreIdleSinceNs = 0;
    ws.lastCoreError = nil;
    ws.generation = 0;
}

static void worker_sync_slot(int slot, MT8CHCoreWorkerState *ws) {
    uint64_t gen = 0;
    bool bound = false;
    MT8CHBackend backend = MT8CH_BACKEND_NONE;
    void *hid = NULL;
    GCController *controller = nil;
    int report_id = 0;
    uint16_t max_magnitude = 0;
    uint32_t min_interval = 0;
    bool independent = false;
    char name[128] = {0};
    char reason[200] = {0};

    pthread_mutex_lock(&g_mutex);
    SlotState *s = &g_slots[slot];
    gen = s->generation;
    bound = s->bound;
    if (bound) {
        backend = s->backend;
        hid = s->hid_device;
#if TARGET_OS_OSX
        if (hid) CFRetain((IOHIDDeviceRef)hid);
#endif
        controller = (__bridge GCController *)s->gc_ref;
        report_id = s->report_id;
        max_magnitude = s->max_magnitude;
        min_interval = s->min_interval_us;
        independent = s->independent_motors;
        copy_string(name, sizeof name, s->name);
        copy_string(reason, sizeof reason, s->reason);
    }
    pthread_mutex_unlock(&g_mutex);

    worker_cleanup_state(ws, slot);
    ws.generation = gen;
    if (!bound) {
        ws.controller = nil;
        ws.disabled = YES;
        return;
    }
    ws.controller = controller;
    ws.activeBackend = backend;
    ws.reportID = report_id;
    ws.activeHidDevice = hid;
    ws.separateLocality = independent ? YES : NO;
    ws.disabled = NO;
    ws.workerInitialized = YES;
    ws.lastLeft = 0;
    ws.lastRight = 0;
    ws.gipSequence = 0;
    ws.lastCoreError = nil;

    log_line("[haptics] slot=%d backend=%s name=\"%s\" haptics=%s independent=%s max_magnitude=%u interval_us=%u reason=\"%s\"\n",
             slot + 1, mt8_ch_backend_name(backend), name, backend_is_haptic(backend) ? "yes" : "no",
             independent ? "yes" : "no", max_magnitude, min_interval, reason);

    if (backend_is_hid(backend) && hid) {
        bool off = false;
        pthread_mutex_lock(&g_mutex);
        off = g_haptics_off;
        pthread_mutex_unlock(&g_mutex);
        if (!off) {
            int rc = 0;
            worker_hid_send(ws, 0, 0, &rc); // explicit zero stop; clear any stale rumble state from a previous client
        }
    }
    (void)max_magnitude; (void)min_interval;
}

static void worker_log_stats(int slot, MT8CHCoreWorkerState *ws) {
    MT8CHInfo info;
    double cpu = mt8_ch_last_gamecontrollerd_cpu();
    pthread_mutex_lock(&g_mutex);
    fill_info_locked(slot, &info, cpu);
    pthread_mutex_unlock(&g_mutex);
    if (!info.bound) return;
    log_line("[haptics] STAT slot=%d backend=%s name=\"%s\" haptics=%d disabled=%d tripped=%d calls=%llu events=%llu sent=%llu coalesced=%llu hold=%llu errors=%llu core_errors=%llu last_left=%u last_right=%u last_sent=%u/%u max_latency_us=%llu daemon_cpu=%.1f%% active=%d\n",
             info.slot, mt8_ch_backend_name(info.backend), info.name, info.haptics_supported ? 1 : 0,
             info.disabled ? 1 : 0, info.corehaptics_tripped ? 1 : 0,
             (unsigned long long)info.calls, (unsigned long long)info.events_queued,
             (unsigned long long)info.events_sent, (unsigned long long)info.events_coalesced,
             (unsigned long long)info.hold_reports,
             (unsigned long long)info.report_errors, (unsigned long long)info.corehaptics_errors,
             info.last_left, info.last_right, info.last_sent_left, info.last_sent_right,
             (unsigned long long)info.max_latency_us, info.gamecontrollerd_cpu,
             (ws.player || ws.leftPlayer || ws.rightPlayer || ws.engine || ws.leftEngine || ws.rightEngine) ? 1 : 0);
}

static bool worker_any_core_live(void) {
    for (int i = 0; i < MT8_CH_MAX_SLOTS; i++) {
        MT8CHCoreWorkerState *ws = gWorkerStates[i];
        if ([ws coreHasAnyEngine] || [ws coreHasAnyPlayer]) return true;
    }
    return false;
}

static void worker_stop_all_core_now(void) {
    for (int i = 0; i < MT8_CH_MAX_SLOTS; i++) {
        MT8CHCoreWorkerState *ws = gWorkerStates[i];
        if ([ws coreHasAnyEngine] || [ws coreHasAnyPlayer])
            [ws stopAllCoreWithReason:NULL slot:ws.slotNumber];
    }
}

static void worker_wait_relative(uint64_t ns) {
    if (ns == 0) return;
    struct timespec rel;
    rel.tv_sec = (time_t)(ns / 1000000000ull);
    rel.tv_nsec = (long)(ns % 1000000000ull);
    pthread_cond_timedwait_relative_np(&g_cond, &g_mutex, &rel);
}

static void *worker_entry(void *arg) {
    (void)arg;
    uint64_t next_cpu_ns = 0;
    uint64_t next_stat_ns = 0;
    uint64_t next_trace_ns = 0;
    int over_cpu_samples = 0;
    bool exit_worker = false;
    while (!exit_worker) {
        @autoreleasepool {
            uint64_t now = monotonic_ns();
            if (next_cpu_ns == 0) next_cpu_ns = now; // sample immediately, second sample one interval later
            if (next_stat_ns == 0) next_stat_ns = now + (uint64_t)(g_stat_seconds * 1e9);
            if (next_trace_ns == 0) next_trace_ns = now;

            // --- Trace drain (does not take the lock while logging) ---
            {
                bool more = true;
                while (more) {
                    MT8CHEvent batch[32];
                    int count = 0;
                    pthread_mutex_lock(&g_mutex);
                    while (count < 32 && g_trace_next_seq < g_event_next_seq) {
                        uint64_t seq = g_trace_next_seq;
                        if (g_event_next_seq - seq > MT8_CH_EVENT_RING_CAPACITY) {
                            // Ring overwritten while trace logging was disabled or extremely delayed: skip old.
                            g_trace_next_seq = g_event_next_seq - MT8_CH_EVENT_RING_CAPACITY;
                            break;
                        }
                        MT8CHEvent *entry = &g_events[seq % MT8_CH_EVENT_RING_CAPACITY];
                        g_trace_next_seq = seq + 1;
                        if (entry->seq != seq) continue;
                        batch[count++] = *entry;
                    }
                    more = (count == 32);
                    pthread_mutex_unlock(&g_mutex);
                    if (g_trace_enabled) {
                        for (int i = 0; i < count; i++) {
                            MT8CHEvent *e = &batch[i];
                            double t_ms = (double)e->timestamp_ns / 1e6;
                            log_line("[haptics] EVENT seq=%llu slot=%d t_ms=%.3f left=%u right=%u backend=%s left_mag=%u right_mag=%u\n",
                                     (unsigned long long)e->seq, e->slot, t_ms, e->left, e->right,
                                     mt8_ch_backend_name((MT8CHBackend)e->backend), e->left_mag, e->right_mag);
                        }
                    }
                }
            }

            // --- Shutdown check + CPU watchdog ---
            now = monotonic_ns();
            if (now >= next_cpu_ns) {
                next_cpu_ns = now + 500000000ull;
                bool core_live = worker_any_core_live();
                bool already_tripped = false;
                pthread_mutex_lock(&g_mutex);
                already_tripped = g_corehaptics_tripped;
                pthread_mutex_unlock(&g_mutex);
                double daemon_cpu = 0.0;
                if (core_live && !already_tripped) {
                    daemon_cpu = mt8_ch_sample_gamecontrollerd_cpu();
                    if (daemon_cpu > g_daemon_cpu_limit) {
                        over_cpu_samples++;
                    } else {
                        over_cpu_samples = 0;
                    }
                } else {
                    over_cpu_samples = 0;
                }
                if (!already_tripped && core_live && over_cpu_samples >= g_daemon_cpu_samples_limit) {
                        pthread_mutex_lock(&g_mutex);
                        g_corehaptics_tripped = true;
                        // Drain/neutralize pending CoreHaptics commands so they are skipped.
                        for (int slot = 0; slot < MT8_CH_MAX_SLOTS; slot++) {
                            SlotState *s = &g_slots[slot];
                            if (s->bound && s->backend == MT8CH_BACKEND_COREHAPTICS) {
                                s->sent_seq = s->desired_seq;
                                s->desired_left = 0;
                                s->desired_right = 0;
                                s->last_request_left = 0;
                                s->last_request_right = 0;
                                s->next_send_ns = 0;
                            }
                        }
                        pthread_mutex_unlock(&g_mutex);
                        worker_stop_all_core_now();
                    log_line("[haptics] ERROR watchdog: gamecontrollerd CPU %.1f%% exceeded %.1f%% while CoreHaptics fallback was active; disabling CoreHaptics fallback for this session (controller input and raw HID haptics remain active)\n",
                             daemon_cpu, g_daemon_cpu_limit);
                }
            }

            // --- Process each slot ---
            bool shutdown_seen = false;
            pthread_mutex_lock(&g_mutex);
            shutdown_seen = g_shutdown_flag;
            pthread_mutex_unlock(&g_mutex);
            if (shutdown_seen) {
                for (int slot = 0; slot < MT8_CH_MAX_SLOTS; slot++)
                    worker_cleanup_state(gWorkerStates[slot], slot);
                exit_worker = true;
                continue;
            }

            for (int slot = 0; slot < MT8_CH_MAX_SLOTS; slot++) {
                MT8CHCoreWorkerState *ws = gWorkerStates[slot];
                ws.slotNumber = slot + 1;
                uint64_t slot_gen = 0;
                pthread_mutex_lock(&g_mutex);
                slot_gen = g_slots[slot].generation;
                pthread_mutex_unlock(&g_mutex);
                if (slot_gen != ws.generation) {
                    worker_sync_slot(slot, ws);
                }

                // Read slot mailbox + metadata under one short lock.
                bool bound = false, pending = false, slot_off = false, slot_tripped = false;
                uint64_t pend_seq = 0, old_sent_seq = 0, pend_time = 0, pend_next_ns = 0;
                uint64_t gen = 0;
                uint16_t pend_l = 0, pend_r = 0, pend_out_l = 0, pend_out_r = 0;
                MT8CHBackend backend = MT8CH_BACKEND_NONE;
                pthread_mutex_lock(&g_mutex);
                SlotState *s = &g_slots[slot];
                gen = s->generation;
                bound = s->bound && (gen == ws.generation);
                backend = s->backend;
                slot_off = g_haptics_off;
                slot_tripped = g_corehaptics_tripped;
                if (bound && s->desired_seq != s->sent_seq) {
                    pending = true;
                    pend_seq = s->desired_seq;
                    old_sent_seq = s->sent_seq;
                    pend_l = s->desired_left;
                    pend_r = s->desired_right;
                    pend_out_l = pend_l;
                    pend_out_r = pend_r;
                    if (backend == MT8CH_BACKEND_HID_8BITDO_U2W) {
                        // All nonzero requests drive 100%; a per-channel hold keeps a short pulse active.
                        pend_out_l = (pend_l > 0 || now < s->hold_left_until_ns) ? 65535 : 0;
                        pend_out_r = (pend_r > 0 || now < s->hold_right_until_ns) ? 65535 : 0;
                    }
                    pend_time = s->desired_time_ns;
                    pend_next_ns = s->next_send_ns;
                    if (now < pend_next_ns) pending = false; // not due yet
                }
                pthread_mutex_unlock(&g_mutex);
                if (!bound) continue;
                if (gen != ws.generation) { continue; } // changed during read; next loop syncs

                bool core_tripped_here = (backend == MT8CH_BACKEND_COREHAPTICS && slot_tripped);
                if (core_tripped_here) {
                    if ([ws coreHasAnyEngine] || [ws coreHasAnyPlayer])
                        [ws stopAllCoreWithReason:NULL slot:slot + 1];
                    if (pending) {
                        pthread_mutex_lock(&g_mutex);
                        if (s->generation == ws.generation) {
                            s->sent_seq = s->desired_seq;
                            s->desired_left = 0;
                            s->desired_right = 0;
                            s->last_request_left = 0;
                            s->last_request_right = 0;
                            s->next_send_ns = 0;
                        }
                        pthread_mutex_unlock(&g_mutex);
                        pending = false;
                    }
                } else if (backend == MT8CH_BACKEND_COREHAPTICS) {
                    // Refresh finite continuous pulses before they expire, and stop idle CoreHaptics engines.
                    if (ws.pulseDeadlineNs && now >= ws.pulseDeadlineNs && [ws coreHasAnyPlayer]) {
                        uint16_t l = ws.lastLeft, r = ws.lastRight;
                        if (![ws applyCoreLeft:l right:r slot:slot + 1 nowNs:now refresh:YES]) {
                            NSString *err = ws.lastCoreError ?: @"pulse refresh failed";
                            bool should_log = false;
                            pthread_mutex_lock(&g_mutex);
                            if (g_slots[slot].generation == ws.generation) {
                                g_slots[slot].corehaptics_errors++;
                                should_log = g_slots[slot].corehaptics_errors <= 3;
                            }
                            pthread_mutex_unlock(&g_mutex);
                            if (should_log)
                                log_line("[haptics] ERROR slot=%d corehaptics refresh: %s\n", slot + 1,
                                         err ? err.UTF8String : "failed");
                            ws.pulseDeadlineNs = 0;
                        }
                    }
                    [ws idleCleanupAtNs:now slot:slot + 1];
                }

                bool log_error = false;
                char error_buffer[256] = {0};
                if (pending) {
                    if (slot_off || core_tripped_here) {
                        pthread_mutex_lock(&g_mutex);
                        if (s->generation == ws.generation) {
                            s->sent_seq = s->desired_seq;
                            s->next_send_ns = 0;
                        }
                        pthread_mutex_unlock(&g_mutex);
                        pending = false;
                    } else {
                        // Perform the actual output off the lock.
                        uint64_t send_start_ns = monotonic_ns();
                        int io_result = 0;
                        bool ok = false;
                        NSString *core_error = nil;
                        if (backend_is_hid(backend)) {
                            ok = worker_hid_send(ws, pend_out_l, pend_out_r, &io_result);
                            if (ok) { ws.lastLeft = pend_out_l; ws.lastRight = pend_out_r; }
                        } else if (backend == MT8CH_BACKEND_COREHAPTICS) {
                            ok = [ws applyCoreLeft:pend_l right:pend_r slot:slot + 1 nowNs:send_start_ns refresh:NO];
                            io_result = ok ? 0 : -4;
                            if (ok) { ws.lastLeft = pend_l; ws.lastRight = pend_r; }
                            else core_error = ws.lastCoreError ?: @"CoreHaptics send failed";
                        } else {
                            io_result = -5;
                            ok = false;
                        }
                        uint64_t send_end_ns = monotonic_ns();
                        uint64_t latency_us = (send_end_ns > pend_time) ? (send_end_ns - pend_time) / 1000ull : 0;
                        uint16_t sent_l = backend_is_hid(backend) ? pend_out_l : pend_l;
                        uint16_t sent_r = backend_is_hid(backend) ? pend_out_r : pend_r;

                        pthread_mutex_lock(&g_mutex);
                        s = &g_slots[slot];
                        if (s->generation == ws.generation && s->bound) {
                            uint64_t delta = (pend_seq >= old_sent_seq) ? (pend_seq - old_sent_seq) : 0;
                            if (ok) {
                                s->events_sent++;
                                if (delta > 1) s->events_coalesced += delta - 1;
                                s->sent_seq = pend_seq;
                                s->last_sent_left = sent_l;
                                s->last_sent_right = sent_r;
                                s->last_io_return = io_result;
                                s->last_latency_us = latency_us;
                                if (latency_us > s->max_latency_us) s->max_latency_us = latency_us;
                                s->retry_count = 0;
                                s->consecutive_errors = 0;
                                s->next_send_ns = send_end_ns + (uint64_t)s->min_interval_us * 1000ull;
                            } else {
                                s->consecutive_errors++;
                                s->last_io_return = io_result;
                                if (backend == MT8CH_BACKEND_COREHAPTICS) {
                                    s->corehaptics_errors++;
                                    s->sent_seq = pend_seq;
                                    s->retry_count = 0;
                                    if (delta > 1) s->events_coalesced += delta - 1;
                                    s->next_send_ns = send_end_ns + 10000000ull;
                                    if (s->corehaptics_errors <= 3 || (s->corehaptics_errors % 100) == 0) {
                                        log_error = true;
                                        snprintf(error_buffer, sizeof error_buffer, "corehaptics %s",
                                                 core_error ? core_error.UTF8String : "send failed");
                                    }
                                } else {
                                    s->report_errors++;
                                    if (s->retry_count < 2) {
                                        s->retry_count++;
                                        s->next_send_ns = send_end_ns + 5000000ull; // retry same event in 5 ms
                                    } else {
                                        if (delta > 1) s->events_coalesced += delta - 1;
                                        s->sent_seq = pend_seq;
                                        s->retry_count = 0;
                                        s->next_send_ns = send_end_ns + 10000000ull;
                                    }
                                    if (s->report_errors <= 3 || (s->report_errors % 100) == 0) {
                                        log_error = true;
                                        snprintf(error_buffer, sizeof error_buffer,
                                                 "%s raw HID report failed rc=0x%x", mt8_ch_backend_name(backend), (unsigned)io_result);
                                    }
                                }
                            }
                        }
                        pthread_mutex_unlock(&g_mutex);
                        if (log_error) log_line("[haptics] ERROR slot=%d %s\n", slot + 1, error_buffer);
                    }
                }

                // 8BitDo per-channel 100% hold: keep active motors at 100% for the hold window after the last
                // nonzero request, then send an explicit zero report when the hold expires. This also makes a
                // short game pulse followed immediately by zero produce a full-strength 150 ms burst.
                if (bound && backend == MT8CH_BACKEND_HID_8BITDO_U2W && !slot_off) {
                    uint16_t target_l = 0, target_r = 0;
                    bool mailbox_empty = false;
                    pthread_mutex_lock(&g_mutex);
                    s = &g_slots[slot];
                    if (s->generation == ws.generation && s->bound) {
                        mailbox_empty = (s->desired_seq == s->sent_seq);
                        target_l = (s->desired_left > 0 || now < s->hold_left_until_ns) ? 65535 : 0;
                        target_r = (s->desired_right > 0 || now < s->hold_right_until_ns) ? 65535 : 0;
                    }
                    pthread_mutex_unlock(&g_mutex);
                    if (mailbox_empty && (target_l != ws.lastLeft || target_r != ws.lastRight)) {
                        int hold_rc = 0;
                        bool hold_ok = worker_hid_send(ws, target_l, target_r, &hold_rc);
                        bool hold_log = false;
                        char hold_error[160] = {0};
                        pthread_mutex_lock(&g_mutex);
                        s = &g_slots[slot];
                        if (s->generation == ws.generation && s->bound) {
                            if (hold_ok) {
                                s->hold_reports++;
                                s->last_sent_left = target_l;
                                s->last_sent_right = target_r;
                                s->last_io_return = hold_rc;
                                s->last_latency_us = 0;
                                s->consecutive_errors = 0;
                            } else {
                                s->report_errors++;
                                s->last_io_return = hold_rc;
                                if (s->report_errors <= 3 || (s->report_errors % 100) == 0) {
                                    hold_log = true;
                                    snprintf(hold_error, sizeof hold_error,
                                             "%s hold report failed rc=0x%x",
                                             mt8_ch_backend_name(backend), (unsigned)hold_rc);
                                }
                            }
                        }
                        pthread_mutex_unlock(&g_mutex);
                        ws.lastLeft = target_l;
                        ws.lastRight = target_r;
                        if (hold_log) log_line("[haptics] ERROR slot=%d %s\n", slot + 1, hold_error);
                    }
                }
            }

            // --- Periodic stats ---
            now = monotonic_ns();
            if (now >= next_stat_ns) {
                next_stat_ns = now + (uint64_t)(g_stat_seconds * 1e9);
                mt8_ch_sample_gamecontrollerd_cpu();
                for (int slot = 0; slot < MT8_CH_MAX_SLOTS; slot++)
                    worker_log_stats(slot, gWorkerStates[slot]);
            }

            // --- Wait for the next mailbox change, throttle deadline, pulse refresh, CPU sample or stats ---
            pthread_mutex_lock(&g_mutex);
            if (g_shutdown_flag) {
                pthread_mutex_unlock(&g_mutex);
                continue; // shutdown handler at top cleans up and exits
            }
            now = monotonic_ns();
            uint64_t min_wait = now + 200000000ull; // 200 ms default wake
            for (int slot = 0; slot < MT8_CH_MAX_SLOTS; slot++) {
                SlotState *s = &g_slots[slot];
                if (!s->bound) continue;
                if (s->desired_seq == s->sent_seq) {
                    if (s->backend == MT8CH_BACKEND_HID_8BITDO_U2W) {
                        MT8CHCoreWorkerState *ws = gWorkerStates[slot];
                        if (ws.generation == s->generation) {
                            uint16_t target_l = (s->desired_left > 0 || now < s->hold_left_until_ns) ? 65535 : 0;
                            uint16_t target_r = (s->desired_right > 0 || now < s->hold_right_until_ns) ? 65535 : 0;
                            if (target_l != ws.lastLeft || target_r != ws.lastRight) {
                                min_wait = now;
                                break;
                            }
                            if (s->desired_left == 0 && now < s->hold_left_until_ns &&
                                s->hold_left_until_ns < min_wait)
                                min_wait = s->hold_left_until_ns;
                            if (s->desired_right == 0 && now < s->hold_right_until_ns &&
                                s->hold_right_until_ns < min_wait)
                                min_wait = s->hold_right_until_ns;
                        }
                    }
                    continue;
                }
                uint64_t due = s->next_send_ns ? s->next_send_ns : now;
                if (due <= now) { min_wait = now; break; }
                if (due < min_wait) min_wait = due;
            }
            // Pulse refresh / idle cleanup deadlines are worker-owned; clamp wait accordingly.
            for (int slot = 0; slot < MT8_CH_MAX_SLOTS; slot++) {
                MT8CHCoreWorkerState *ws = gWorkerStates[slot];
                if (ws.pulseDeadlineNs && ws.pulseDeadlineNs < min_wait) min_wait = ws.pulseDeadlineNs;
                if (ws.coreIdleSinceNs && !ws.pulseDeadlineNs) {
                    uint64_t idle_due = ws.coreIdleSinceNs + (uint64_t)(kMT8CHCoreIdleEngineSeconds * 1e9);
                    if (idle_due < min_wait) min_wait = idle_due;
                }
            }
            if (next_cpu_ns < min_wait) min_wait = next_cpu_ns;
            if (next_stat_ns < min_wait) min_wait = next_stat_ns;
            if (min_wait > now)
                worker_wait_relative(min_wait - now);
            pthread_mutex_unlock(&g_mutex);
        }
    }
    return NULL;
}

// ---------------------------------------------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------------------------------------------

void mt8_ch_set_log_callback(MT8CHLogFn fn) {
    ensure_globals();
    g_log_fn = fn;
}

static void start_on_main(void) {
    ensure_globals();
    pthread_mutex_lock(&g_mutex);
    if (g_started) {
        pthread_mutex_unlock(&g_mutex);
        return;
    }
    parse_env_once_locked();
    g_started = true;
    g_shutdown_flag = false;
    g_shutdown_done = false;
    if (pthread_create(&g_worker_thread, NULL, worker_entry, NULL) == 0) {
        g_worker_running = true;
    } else {
        g_worker_running = false;
        log_line("[haptics] ERROR could not start haptics worker thread; haptics disabled, input unaffected\n");
    }
    pthread_mutex_unlock(&g_mutex);
    hid_manager_setup_main();
}

void mt8_ch_start(void) {
    ensure_globals();
    if ([NSThread isMainThread]) {
        start_on_main();
    } else {
        dispatch_async(dispatch_get_main_queue(), ^{
            start_on_main();
        });
    }
}

void mt8_ch_bind_gc(int slot, GCController *controller) {
    if (slot < 0 || slot >= MT8_CH_MAX_SLOTS || !controller) return;
    ensure_globals();
    CFTypeRef new_ref = CFBridgingRetain(controller);
    const char *name = controller.vendorName.UTF8String ?: "GameController";
    GCDeviceHaptics *gc_haptics = controller.haptics;
    BOOL has_gc_haptics = gc_haptics != nil;
    BOOL gc_independent = NO;
    if (has_gc_haptics) {
        NSSet *localities = gc_haptics.supportedLocalities;
        gc_independent = [localities containsObject:GCHapticsLocalityLeftHandle] &&
                         [localities containsObject:GCHapticsLocalityRightHandle];
    }
    pthread_mutex_lock(&g_mutex);
    SlotState *s = &g_slots[slot];
    if (s->bound && s->gc_ref == new_ref) {
        pthread_mutex_unlock(&g_mutex);
        release_controller_ref(new_ref);
        return;
    }
    CFTypeRef old_ref = s->gc_ref;
    void *old_hid = s->hid_device;
    uint64_t generation = s->generation + 1;
    memset(s, 0, sizeof *s);
    s->generation = generation;
    s->bound = true;
    s->gc_ref = new_ref;
    s->gc_has_haptics = has_gc_haptics ? true : false;
    s->gc_independent = gc_independent ? true : false;
    s->resolved = false;
    s->backend = MT8CH_BACKEND_NONE;
    s->hid_present = false;
    copy_string(s->name, sizeof s->name, name);
    copy_string(s->reason, sizeof s->reason, "resolving controller capabilities");
    if (old_hid) {
#if TARGET_OS_OSX
        CFRelease((IOHIDDeviceRef)old_hid);
#endif
    }
    resolve_slots_locked();
    pthread_cond_broadcast(&g_cond);
    pthread_mutex_unlock(&g_mutex);
    if (old_ref) release_controller_ref(old_ref);
}

void mt8_ch_unbind_gc(int slot) {
    if (slot < 0 || slot >= MT8_CH_MAX_SLOTS) return;
    ensure_globals();
    pthread_mutex_lock(&g_mutex);
    SlotState *s = &g_slots[slot];
    if (!s->bound && !s->gc_ref && !s->hid_device) {
        pthread_mutex_unlock(&g_mutex);
        return;
    }
    CFTypeRef old_ref = s->gc_ref;
    void *old_hid = s->hid_device;
    uint64_t generation = s->generation + 1;
    memset(s, 0, sizeof *s);
    s->generation = generation;
    s->backend = MT8CH_BACKEND_NONE;
    copy_string(s->reason, sizeof s->reason, "controller disconnected");
    resolve_slots_locked();
    pthread_cond_broadcast(&g_cond);
    pthread_mutex_unlock(&g_mutex);
    if (old_hid) {
#if TARGET_OS_OSX
        CFRelease((IOHIDDeviceRef)old_hid);
#endif
    }
    if (old_ref) release_controller_ref(old_ref);
}

void mt8_ch_set_rumble(int slot, uint16_t left, uint16_t right) {
    if (slot < 0 || slot >= MT8_CH_MAX_SLOTS) return;
    ensure_globals();
    uint64_t now = monotonic_ns();
    pthread_mutex_lock(&g_mutex);
    SlotState *s = &g_slots[slot];
    s->calls++;
    s->last_left = left;
    s->last_right = right;
    if (!s->bound) {
        pthread_mutex_unlock(&g_mutex);
        return;
    }
    bool disabled = g_haptics_off || !backend_is_haptic(s->backend) ||
                    (s->backend == MT8CH_BACKEND_COREHAPTICS && g_corehaptics_tripped);
    if (left == s->last_request_left && right == s->last_request_right) {
        pthread_mutex_unlock(&g_mutex);
        return;
    }
    s->last_request_left = left;
    s->last_request_right = right;
    if (disabled) {
        pthread_mutex_unlock(&g_mutex);
        return;
    }
    s->desired_left = left;
    s->desired_right = right;
    s->desired_seq++;
    s->desired_time_ns = now;
    if (s->backend == MT8CH_BACKEND_HID_8BITDO_U2W) {
        // Hold each motor for a duration proportional to that channel's game-requested intensity. Keep the
        // furthest deadline so a peak early in a decaying fall/slam (e.g. 65535 -> ... -> 0) still yields the
        // long hold its peak asked for, while low footstep ticks only hold for a short tap.
        double hold_left_ms = hold_ms_for_value(left);
        if (hold_left_ms > 0.0) {
            uint64_t until = now + (uint64_t)(hold_left_ms * 1e6);
            if (until > s->hold_left_until_ns) s->hold_left_until_ns = until;
        }
        double hold_right_ms = hold_ms_for_value(right);
        if (hold_right_ms > 0.0) {
            uint64_t until = now + (uint64_t)(hold_right_ms * 1e6);
            if (until > s->hold_right_until_ns) s->hold_right_until_ns = until;
        }
    }
    s->events_queued++;
    uint64_t seq = g_event_next_seq++;
    MT8CHEvent *e = &g_events[seq % MT8_CH_EVENT_RING_CAPACITY];
    memset(e, 0, sizeof *e);
    e->seq = seq;
    e->timestamp_ns = now;
    e->slot = slot + 1;
    e->left = left;
    e->right = right;
    e->left_mag = backend_magnitude(s->backend, left);
    e->right_mag = backend_magnitude(s->backend, right);
    e->backend = (uint8_t)s->backend;
    pthread_cond_broadcast(&g_cond);
    pthread_mutex_unlock(&g_mutex);
}

bool mt8_ch_slot_haptics_supported(int slot) {
    if (slot < 0 || slot >= MT8_CH_MAX_SLOTS) return false;
    ensure_globals();
    bool result = false;
    pthread_mutex_lock(&g_mutex);
    SlotState *s = &g_slots[slot];
    if (s->bound && backend_is_haptic(s->backend)) {
        if (g_haptics_off) result = false;
        else if (s->backend == MT8CH_BACKEND_COREHAPTICS && g_corehaptics_tripped) result = false;
        else result = true;
    }
    pthread_mutex_unlock(&g_mutex);
    return result;
}

void mt8_ch_get_info(int slot, MT8CHInfo *out) {
    if (!out) return;
    ensure_globals();
    double cpu = mt8_ch_last_gamecontrollerd_cpu();
    if (slot < 0 || slot >= MT8_CH_MAX_SLOTS) {
        memset(out, 0, sizeof *out);
        out->gamecontrollerd_cpu = cpu;
        return;
    }
    pthread_mutex_lock(&g_mutex);
    fill_info_locked(slot, out, cpu);
    pthread_mutex_unlock(&g_mutex);
}

int mt8_ch_get_all_info(MT8CHInfo *out, int capacity) {
    if (!out || capacity <= 0) return 0;
    ensure_globals();
    double cpu = mt8_ch_last_gamecontrollerd_cpu();
    int n = capacity < MT8_CH_MAX_SLOTS ? capacity : MT8_CH_MAX_SLOTS;
    pthread_mutex_lock(&g_mutex);
    for (int i = 0; i < n; i++)
        fill_info_locked(i, &out[i], cpu);
    pthread_mutex_unlock(&g_mutex);
    return n;
}

int mt8_ch_copy_events(MT8CHEvent *out, int capacity) {
    if (!out || capacity <= 0) return 0;
    ensure_globals();
    pthread_mutex_lock(&g_mutex);
    uint64_t total = g_event_next_seq;
    uint64_t available = total < MT8_CH_EVENT_RING_CAPACITY ? total : MT8_CH_EVENT_RING_CAPACITY;
    int to_copy = available < (uint64_t)capacity ? (int)available : capacity;
    uint64_t start = total - (uint64_t)to_copy;
    for (int i = 0; i < to_copy; i++) {
        MT8CHEvent *e = &g_events[(start + (uint64_t)i) % MT8_CH_EVENT_RING_CAPACITY];
        out[i] = *e;
    }
    pthread_mutex_unlock(&g_mutex);
    return to_copy;
}

int mt8_ch_list_hid_devices(MT8CHHidInfo *out, int capacity) {
    if (!out || capacity <= 0) return 0;
    ensure_globals();
    int count = 0;
    pthread_mutex_lock(&g_mutex);
    for (NSUInteger i = 0; i < gHidDevices.count && count < capacity; i++) {
        MT8CHHidDevice *dev = gHidDevices[i];
        MT8CHHidInfo *info = &out[count];
        memset(info, 0, sizeof *info);
        copy_string(info->name, sizeof info->name, dev.name.UTF8String);
        copy_string(info->transport, sizeof info->transport, dev.transport.UTF8String);
        copy_string(info->unique_id, sizeof info->unique_id, dev.uniqueID.UTF8String);
        info->vendor_id = dev.vendorID;
        info->product_id = dev.productID;
        info->version_number = dev.versionNumber;
        info->is_virtual = dev.isVirtual ? true : false;
        info->backend = dev.candidateBackend;
        info->report_id = dev.candidateBackend == MT8CH_BACKEND_HID_XBOX360 ? 0 : (int)dev.reportID;
        info->max_magnitude = dev.maxMagnitude;
        info->min_interval_us = dev.minIntervalUs;
        info->independent_motors = dev.independentMotors ? true : false;
        info->trigger_motors = dev.triggerMotors ? true : false;
        info->max_output_report_size = dev.maxOutputReportSize;
        info->has_pid_report_3 = dev.hasPIDReport3 ? true : false;
        info->has_pid_report_5 = dev.hasPIDReport5 ? true : false;
        info->has_vendor_report_1 = dev.hasVendorReport1 ? true : false;
        copy_string(info->capability, sizeof info->capability, dev.capability.UTF8String);
        info->gc_slot = -1;
        info->gc_matched = false;
        for (int slot = 0; slot < MT8_CH_MAX_SLOTS; slot++) {
            if (g_slots[slot].bound && g_slots[slot].hid_device == dev.device) {
                info->gc_matched = true;
                info->gc_slot = slot + 1;
                break;
            }
        }
        count++;
    }
    pthread_mutex_unlock(&g_mutex);
    return count;
}

void mt8_ch_shutdown(void) {
    ensure_globals();
    pthread_mutex_lock(&g_mutex);
    if (g_shutdown_done) {
        pthread_mutex_unlock(&g_mutex);
        return;
    }
    bool running = g_worker_running;
    g_shutdown_flag = true;
    pthread_cond_broadcast(&g_cond);
    pthread_mutex_unlock(&g_mutex);
    if (running) {
        pthread_join(g_worker_thread, NULL);
        pthread_mutex_lock(&g_mutex);
        g_worker_running = false;
    }
    g_started = false;
    g_shutdown_done = true;
    for (int slot = 0; slot < MT8_CH_MAX_SLOTS; slot++) {
        SlotState *s = &g_slots[slot];
        if (s->hid_device) {
#if TARGET_OS_OSX
            CFRelease((IOHIDDeviceRef)s->hid_device);
#endif
            s->hid_device = NULL;
        }
        if (s->gc_ref) {
            CFTypeRef ref = s->gc_ref;
            s->gc_ref = NULL;
            pthread_mutex_unlock(&g_mutex);
            release_controller_ref(ref);
            pthread_mutex_lock(&g_mutex);
        }
        s->bound = false;
        s->resolved = false;
        s->backend = MT8CH_BACKEND_NONE;
    }
    pthread_mutex_unlock(&g_mutex);
}

__attribute__((destructor)) static void mt8_ch_destructor(void) {
    // Do not initialize manager state during process teardown; only stop a worker that was actually started.
    if (!g_started && !g_worker_running) return;
    mt8_ch_shutdown();
}
