// Mac Tech 8 Controller Diagnostics — standalone capability viewer and motor test utility.
//
// This app compiles the same win64/runtime/controller_haptics.m implementation that the converted game
// embeds. It shows native capability detection (GameController + raw IOHID descriptors), lets you drive
// the heavy/light motors independently, and displays live input, counters, haptic errors and the
// gamecontrollerd CPU percentage (the old CoreHaptics busy-loop metric).
//
// GUI:    launch with no arguments (or --gui)
// CLI:
//   --list [--json] [--wait SECONDS]      print controllers, backends, raw HID capabilities and CPU
//   --pulse [--slot N] [--left PCT] [--right PCT] [--ms MS]   drive selected slot then stop
//   --selftest                            verify raw HID packet encoding without hardware
#import <Foundation/Foundation.h>
#import <AppKit/AppKit.h>
#import <GameController/GameController.h>
#import "controller_haptics.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static NSLock *gLogLock;
static NSMutableArray<NSString *> *gLogLines;
static BOOL gGUIMode = NO;
static BOOL gLogToStderr = NO;

static void diag_log_callback(const char *line) {
    if (!line) return;
    if (gGUIMode) {
        NSString *s = [NSString stringWithUTF8String:line] ?: @"";
        [gLogLock lock];
        [gLogLines addObject:s];
        while (gLogLines.count > 160) [gLogLines removeObjectAtIndex:0];
        [gLogLock unlock];
        return;
    }
    FILE *out = gLogToStderr ? stderr : stdout;
    flockfile(out);
    fputs(line, out);
    fflush(out);
    funlockfile(out);
}

static NSArray<NSString *> *copy_recent_logs(NSUInteger max_lines) {
    [gLogLock lock];
    NSUInteger count = gLogLines.count;
    NSUInteger start = count > max_lines ? count - max_lines : 0;
    NSArray<NSString *> *result = [gLogLines subarrayWithRange:NSMakeRange(start, count - start)];
    [gLogLock unlock];
    return result;
}

// ---------------------------------------------------------------------------------------------------------------
// GameController observation for the diagnostic utility (mirrors the runtime's slot assignment: slots 0-3 in
// connection order, extended gamepads only).
// ---------------------------------------------------------------------------------------------------------------

static NSObject *gWatchLock;
static NSMutableArray *gSlotControllers; // GCController or NSNull, 4 entries
static NSMutableArray<id> *gObservers;

static void diag_bind_existing_locked(void) {
    for (GCController *controller in GCController.controllers) {
        if (!controller.extendedGamepad) continue;
        BOOL already = NO;
        for (int i = 0; i < MT8_CH_MAX_SLOTS; i++) {
            id slot = gSlotControllers[i];
            if (slot != [NSNull null] && slot == controller) { already = YES; break; }
        }
        if (already) continue;
        for (int i = 0; i < MT8_CH_MAX_SLOTS; i++) {
            if (gSlotControllers[i] == [NSNull null]) {
                gSlotControllers[i] = controller;
                mt8_ch_bind_gc(i, controller);
                break;
            }
        }
    }
}

static void diag_poll_controllers(void) {
    @synchronized(gWatchLock) {
        diag_bind_existing_locked();
        // Drop controllers that are no longer present or no longer expose an extended gamepad.
        NSSet *current = [NSSet setWithArray:GCController.controllers];
        for (int i = 0; i < MT8_CH_MAX_SLOTS; i++) {
            id slot = gSlotControllers[i];
            if (slot == [NSNull null]) continue;
            GCController *controller = (GCController *)slot;
            if (![current containsObject:controller] || !controller.extendedGamepad) {
                gSlotControllers[i] = [NSNull null];
                mt8_ch_unbind_gc(i);
            }
        }
    }
}

static GCController *diag_controller_for_slot(int slot) {
    if (slot < 0 || slot >= MT8_CH_MAX_SLOTS) return nil;
    @synchronized(gWatchLock) {
        id value = gSlotControllers[slot];
        return value == [NSNull null] ? nil : (GCController *)value;
    }
}

static void diag_watch_start(void) {
    GCController.shouldMonitorBackgroundEvents = YES;
    @synchronized(gWatchLock) {
        if (gObservers.count > 0) { diag_bind_existing_locked(); return; }
        gSlotControllers = [NSMutableArray arrayWithObjects:[NSNull null], [NSNull null], [NSNull null], [NSNull null], nil];
        gObservers = [NSMutableArray array];
        NSNotificationCenter *center = NSNotificationCenter.defaultCenter;
        id connected = [center addObserverForName:GCControllerDidConnectNotification
                                           object:nil
                                            queue:nil
                                       usingBlock:^(NSNotification *note) {
            GCController *controller = (GCController *)note.object;
            if (!controller.extendedGamepad) return;
            @synchronized(gWatchLock) {
                for (int i = 0; i < MT8_CH_MAX_SLOTS; i++)
                    if (gSlotControllers[i] != [NSNull null] && gSlotControllers[i] == controller) return;
                for (int i = 0; i < MT8_CH_MAX_SLOTS; i++) {
                    if (gSlotControllers[i] == [NSNull null]) {
                        gSlotControllers[i] = controller;
                        mt8_ch_bind_gc(i, controller);
                        return;
                    }
                }
            }
        }];
        id disconnected = [center addObserverForName:GCControllerDidDisconnectNotification
                                              object:nil
                                               queue:nil
                                          usingBlock:^(NSNotification *note) {
            GCController *controller = (GCController *)note.object;
            @synchronized(gWatchLock) {
                for (int i = 0; i < MT8_CH_MAX_SLOTS; i++) {
                    if (gSlotControllers[i] != [NSNull null] && gSlotControllers[i] == controller) {
                        gSlotControllers[i] = [NSNull null];
                        mt8_ch_unbind_gc(i);
                    }
                }
            }
        }];
        [gObservers addObject:connected];
        [gObservers addObject:disconnected];
        diag_bind_existing_locked();
    }
}

static void diag_wait(double seconds) {
    NSDate *end = [NSDate dateWithTimeIntervalSinceNow:seconds];
    while ([end timeIntervalSinceNow] > 0) {
        diag_poll_controllers();
        [[NSRunLoop currentRunLoop] runMode:NSDefaultRunLoopMode beforeDate:[NSDate dateWithTimeIntervalSinceNow:0.05]];
    }
    diag_poll_controllers();
}

// ---------------------------------------------------------------------------------------------------------------
// Formatting helpers
// ---------------------------------------------------------------------------------------------------------------

static NSString *backend_string(MT8CHBackend backend) {
    return [NSString stringWithUTF8String:mt8_ch_backend_name(backend)] ?: @"none";
}
static NSString *diag_cstr(const char *s) {
    if (!s || !s[0]) return @"";
    return [NSString stringWithUTF8String:s] ?: @"";
}

static NSString *controller_gc_summary(GCController *controller) {
    if (!controller) return @"(none)";
    NSMutableString *out = [NSMutableString string];
    [out appendFormat:@"vendorName=\"%@\" category=%@ extendedGamepad=%@ haptics=%@",
                      controller.vendorName ?: @"(nil)", controller.productCategory ?: @"(nil)",
                      controller.extendedGamepad ? @"yes" : @"no", controller.haptics ? @"yes" : @"no"];
    GCDeviceHaptics *h = controller.haptics;
    if (h) {
        NSMutableArray *locs = [NSMutableArray array];
        for (NSString *loc in h.supportedLocalities) [locs addObject:loc];
        [locs sortUsingSelector:@selector(compare:)];
        [out appendFormat:@" localities=[%@]", [locs componentsJoinedByString:@","]];
    }
    GCDeviceBattery *b = controller.battery;
    if (b) [out appendFormat:@" battery=state:%ld/level:%.2f", (long)b.batteryState, b.batteryLevel];
    else [out appendString:@" battery=no"];
    [out appendFormat:@" playerIndex=%ld attached=%d", (long)controller.playerIndex, controller.isAttachedToDevice ? 1 : 0];
    return out;
}

static NSString *controller_input_summary(GCController *controller) {
    GCExtendedGamepad *g = controller.extendedGamepad;
    if (!g) return @"(no extended gamepad)";
    NSMutableArray *pressed = [NSMutableArray array];
    if (g.buttonA.pressed) [pressed addObject:@"A"];
    if (g.buttonB.pressed) [pressed addObject:@"B"];
    if (g.buttonX.pressed) [pressed addObject:@"X"];
    if (g.buttonY.pressed) [pressed addObject:@"Y"];
    if (g.leftShoulder.pressed) [pressed addObject:@"LB"];
    if (g.rightShoulder.pressed) [pressed addObject:@"RB"];
    if (g.leftThumbstickButton.pressed) [pressed addObject:@"L3"];
    if (g.rightThumbstickButton.pressed) [pressed addObject:@"R3"];
    if (g.buttonMenu.pressed) [pressed addObject:@"Start"];
    if (g.buttonOptions.pressed) [pressed addObject:@"Back"];
    if (g.buttonHome.pressed) [pressed addObject:@"Guide"];
    if (g.dpad.up.pressed) [pressed addObject:@"D-Up"];
    if (g.dpad.down.pressed) [pressed addObject:@"D-Down"];
    if (g.dpad.left.pressed) [pressed addObject:@"D-Left"];
    if (g.dpad.right.pressed) [pressed addObject:@"D-Right"];
    return [NSString stringWithFormat:@"L=(% .2f,% .2f) R=(% .2f,% .2f) LT=%.2f RT=%.2f buttons=[%@]",
                                      g.leftThumbstick.xAxis.value, g.leftThumbstick.yAxis.value,
                                      g.rightThumbstick.xAxis.value, g.rightThumbstick.yAxis.value,
                                      g.leftTrigger.value, g.rightTrigger.value,
                                      [pressed componentsJoinedByString:@","]];
}

static NSString *slot_description(int slot_index, MT8CHInfo *info, GCController *controller) {
    NSMutableString *out = [NSMutableString string];
    [out appendFormat:@"Slot %d: %@\n", info->slot, info->bound ? diag_cstr(info->name) : @"(empty)"];
    if (!info->bound && !controller) return out;
    [out appendFormat:@"  GC controller: %@\n", controller_gc_summary(controller)];
    [out appendFormat:@"  Input: %@\n", controller_input_summary(controller)];
    [out appendFormat:@"  Backend: %@  haptics=%s  independent_motors=%s  trigger_motors=%s  single_fallback=%s  disabled=%s\n",
                      backend_string(info->backend), info->haptics_supported ? "YES" : "no",
                      info->independent_motors ? "YES" : "no", info->trigger_motors ? "YES" : "no",
                      info->single_intensity_fallback ? "YES" : "no", info->disabled ? "YES" : "NO"];
    [out appendFormat:@"  Transport: %@  VID:PID=%04x:%04x  unique=%@  max_magnitude=%u  interval_us=%u  hid_present=%s\n",
                      info->transport[0] ? diag_cstr(info->transport) : @"(none)", info->vendor_id, info->product_id,
                      diag_cstr(info->unique_id), info->max_magnitude, info->min_interval_us, info->hid_present ? "yes" : "no"];
    [out appendFormat:@"  Capability: %@\n", diag_cstr(info->reason)];
    [out appendFormat:@"  Counters: calls=%llu queued=%llu sent=%llu coalesced=%llu hold=%llu errors=%llu core_errors=%llu last_rc=0x%x\n",
                      (unsigned long long)info->calls, (unsigned long long)info->events_queued,
                      (unsigned long long)info->events_sent, (unsigned long long)info->events_coalesced,
                      (unsigned long long)info->hold_reports, (unsigned long long)info->report_errors,
                      (unsigned long long)info->corehaptics_errors, (unsigned)info->last_io_return];
    [out appendFormat:@"  Motors: last_requested=%u/%u last_sent=%u/%u max_latency_us=%llu last_latency_us=%llu corehaptics_tripped=%s\n",
                      info->last_left, info->last_right, info->last_sent_left, info->last_sent_right,
                      (unsigned long long)info->max_latency_us, (unsigned long long)info->last_latency_us,
                      info->corehaptics_tripped ? "YES" : "no"];
    return out;
}

static NSDictionary *slot_json(int index, MT8CHInfo *info, GCController *controller) {
    GCExtendedGamepad *g = controller.extendedGamepad;
    NSMutableDictionary *d = [NSMutableDictionary dictionary];
    d[@"slot"] = @(info->slot);
    d[@"bound"] = @(info->bound);
    d[@"name"] = diag_cstr(info->name);
    d[@"backend"] = backend_string(info->backend);
    d[@"haptics_supported"] = @(info->haptics_supported);
    d[@"independent_motors"] = @(info->independent_motors);
    d[@"trigger_motors"] = @(info->trigger_motors);
    d[@"single_intensity_fallback"] = @(info->single_intensity_fallback);
    d[@"disabled"] = @(info->disabled);
    d[@"corehaptics_tripped"] = @(info->corehaptics_tripped);
    d[@"hid_present"] = @(info->hid_present);
    d[@"vendor_id"] = @(info->vendor_id);
    d[@"product_id"] = @(info->product_id);
    d[@"transport"] = diag_cstr(info->transport);
    d[@"unique_id"] = diag_cstr(info->unique_id);
    d[@"max_magnitude"] = @(info->max_magnitude);
    d[@"min_interval_us"] = @(info->min_interval_us);
    d[@"reason"] = diag_cstr(info->reason);
    d[@"calls"] = @(info->calls);
    d[@"events_queued"] = @(info->events_queued);
    d[@"events_sent"] = @(info->events_sent);
    d[@"events_coalesced"] = @(info->events_coalesced);
    d[@"hold_reports"] = @(info->hold_reports);
    d[@"report_errors"] = @(info->report_errors);
    d[@"corehaptics_errors"] = @(info->corehaptics_errors);
    d[@"last_left"] = @(info->last_left);
    d[@"last_right"] = @(info->last_right);
    d[@"last_sent_left"] = @(info->last_sent_left);
    d[@"last_sent_right"] = @(info->last_sent_right);
    d[@"last_latency_us"] = @(info->last_latency_us);
    d[@"max_latency_us"] = @(info->max_latency_us);
    d[@"last_io_return"] = @(info->last_io_return);
    d[@"gamecontrollerd_cpu"] = @(info->gamecontrollerd_cpu);
    NSMutableDictionary *gc = [NSMutableDictionary dictionary];
    gc[@"present"] = @(controller != nil);
    if (controller) {
        gc[@"vendor_name"] = controller.vendorName ?: @"";
        gc[@"product_category"] = controller.productCategory ?: @"";
        gc[@"has_haptics"] = @(controller.haptics != nil);
        gc[@"has_extended_gamepad"] = @(g != nil);
        if (controller.haptics) {
            NSMutableArray *locs = [NSMutableArray array];
            for (NSString *loc in controller.haptics.supportedLocalities) [locs addObject:loc];
            [locs sortUsingSelector:@selector(compare:)];
            gc[@"localities"] = locs;
        }
        if (controller.battery) {
            gc[@"battery_state"] = @(controller.battery.batteryState);
            gc[@"battery_level"] = @(controller.battery.batteryLevel);
        }
        if (g) {
            gc[@"input"] = @{
                @"left_x": @(g.leftThumbstick.xAxis.value), @"left_y": @(g.leftThumbstick.yAxis.value),
                @"right_x": @(g.rightThumbstick.xAxis.value), @"right_y": @(g.rightThumbstick.yAxis.value),
                @"left_trigger": @(g.leftTrigger.value), @"right_trigger": @(g.rightTrigger.value),
                @"a": @(g.buttonA.pressed), @"b": @(g.buttonB.pressed), @"x": @(g.buttonX.pressed), @"y": @(g.buttonY.pressed),
                @"lb": @(g.leftShoulder.pressed), @"rb": @(g.rightShoulder.pressed),
                @"menu": @(g.buttonMenu.pressed), @"options": @(g.buttonOptions.pressed),
                @"guide": @(g.buttonHome.pressed),
            };
        }
    }
    d[@"gc_controller"] = gc;
    return d;
}

static void print_list(BOOL json, MT8CHInfo *infos) {
    int hid_count = 0;
    MT8CHHidInfo hids[32];
    hid_count = mt8_ch_list_hid_devices(hids, 32);
    if (json) {
        NSMutableArray *slots = [NSMutableArray array];
        for (int i = 0; i < MT8_CH_MAX_SLOTS; i++)
            [slots addObject:slot_json(i, &infos[i], diag_controller_for_slot(i))];
        NSMutableArray *devices = [NSMutableArray array];
        for (int i = 0; i < hid_count; i++) {
            MT8CHHidInfo *h = &hids[i];
            [devices addObject:@{
                @"name": diag_cstr(h->name), @"transport": diag_cstr(h->transport), @"unique_id": diag_cstr(h->unique_id),
                @"vendor_id": @(h->vendor_id), @"product_id": @(h->product_id), @"version": @(h->version_number),
                @"virtual": @(h->is_virtual), @"gc_matched": @(h->gc_matched), @"gc_slot": @(h->gc_slot),
                @"backend": backend_string(h->backend), @"report_id": @(h->report_id),
                @"max_magnitude": @(h->max_magnitude), @"min_interval_us": @(h->min_interval_us),
                @"independent_motors": @(h->independent_motors), @"trigger_motors": @(h->trigger_motors),
                @"max_output_report_size": @(h->max_output_report_size),
                @"has_pid_report_3": @(h->has_pid_report_3), @"has_pid_report_5": @(h->has_pid_report_5),
                @"has_vendor_report_1": @(h->has_vendor_report_1), @"capability": diag_cstr(h->capability),
            }];
        }
        NSDictionary *root = @{
            @"timestamp": [[NSISO8601DateFormatter new] stringFromDate:[NSDate date]],
            @"gamecontrollerd_cpu_percent": @(mt8_ch_last_gamecontrollerd_cpu()),
            @"gc_controller_count": @(GCController.controllers.count),
            @"slots": slots,
            @"hid_devices": devices,
        };
        NSData *data = [NSJSONSerialization dataWithJSONObject:root options:NSJSONWritingPrettyPrinted | NSJSONWritingSortedKeys error:NULL];
        if (data) {
            fwrite(data.bytes, 1, data.length, stdout);
            fputc('\n', stdout);
        }
        return;
    }

    printf("GCController.controllers count: %lu\n", (unsigned long)GCController.controllers.count);
    printf("gamecontrollerd CPU: %.1f%%\n", mt8_ch_last_gamecontrollerd_cpu());
    for (int i = 0; i < MT8_CH_MAX_SLOTS; i++) {
        NSString *s = slot_description(i, &infos[i], diag_controller_for_slot(i));
        printf("%s", s.UTF8String);
    }
    printf("Raw HID gamepads (%d):\n", hid_count);
    for (int i = 0; i < hid_count; i++) {
        MT8CHHidInfo *h = &hids[i];
        printf("  [%d] %s  vid:pid=%04x:%04x  transport=%s  virtual=%s  backend=%s  matched_slot=%d\n",
               i, h->name, h->vendor_id, h->product_id, h->transport, h->is_virtual ? "yes" : "no",
               mt8_ch_backend_name(h->backend), h->gc_matched ? h->gc_slot : -1);
        printf("      report_id=%d max_mag=%u interval_us=%u independent=%s trigger=%s max_output_report_size=%d pid3=%d pid5=%d vendor1=%d\n",
               h->report_id, h->max_magnitude, h->min_interval_us, h->independent_motors ? "yes" : "no",
               h->trigger_motors ? "yes" : "no", h->max_output_report_size, h->has_pid_report_3 ? 1 : 0,
               h->has_pid_report_5 ? 1 : 0, h->has_vendor_report_1 ? 1 : 0);
        printf("      capability: %s\n", h->capability);
    }
}

static int expected_payload_eq(const uint8_t *got, const uint8_t *want, int length) {
    for (int i = 0; i < length; i++) if (got[i] != want[i]) return 0;
    return 1;
}

static int run_selftest(void) {
    int failures = 0;
    struct {
        const char *name;
        MT8CHBackend backend;
        uint16_t left, right;
        uint8_t sequence;
        uint8_t want_id;
        const uint8_t *want_payload;
        int want_len;
    } tests[] = {
        { "8bitdo any-nonzero=100%", MT8CH_BACKEND_HID_8BITDO_U2W, 65535, 775, 0, 5, (const uint8_t[]){0x05, 255, 255, 0, 0}, 5 },
        { "8bitdo single-channel=100%", MT8CH_BACKEND_HID_8BITDO_U2W, 5000, 0, 0, 5, (const uint8_t[]){0x05, 255, 0, 0, 0}, 5 },
        { "8bitdo zero stop", MT8CH_BACKEND_HID_8BITDO_U2W, 0, 0, 0, 5, (const uint8_t[]){0x05, 0, 0, 0, 0}, 5 },
        { "xbox bt full/50%", MT8CH_BACKEND_HID_XBOX_BT, 65535, 32768, 0, 3,
          (const uint8_t[]){0x03, 0x0F, 0x00, 0x00, 100, 50, 0xFF, 0x00, 0xEB}, 9 },
        { "xbox bt zero stop", MT8CH_BACKEND_HID_XBOX_BT, 0, 0, 0, 3,
          (const uint8_t[]){0x03, 0x0F, 0x00, 0x00, 0, 0, 0xFF, 0x00, 0xEB}, 9 },
        { "xbox usb gip seq 0x42", MT8CH_BACKEND_HID_XBOX_USB, 65535, 32768, 0x42, 0x01,
          (const uint8_t[]){0x09, 0x00, 0x42, 0x09, 0x00, 0x0F, 0x00, 0x00, 100, 50, 0xFF, 0x00, 0xEB}, 13 },
        { "xbox usb gip zero stop", MT8CH_BACKEND_HID_XBOX_USB, 0, 0, 0x05, 0x01,
          (const uint8_t[]){0x09, 0x00, 0x05, 0x09, 0x00, 0x0F, 0x00, 0x00, 0, 0, 0xFF, 0x00, 0xEB}, 13 },
        { "xbox 360 packet", MT8CH_BACKEND_HID_XBOX360, 0x1234, 0xABCD, 0, 0,
          (const uint8_t[]){0x00, 0x08, 0x00, 0x12, 0xAB, 0x00, 0x00, 0x00}, 8 },
        { "dualsense usb full/50%", MT8CH_BACKEND_HID_DUALSENSE, 65535, 32768, 0, 0x02,
          (const uint8_t[48]){0x02, 0x03, 0x00, 0x40, 0x7F}, 48 },
        { "dualsense usb zero stop", MT8CH_BACKEND_HID_DUALSENSE, 0, 0, 0, 0x02,
          (const uint8_t[48]){0x02, 0x00, 0x00, 0x00, 0x00}, 48 },
        { "dualshock4 usb full/50%", MT8CH_BACKEND_HID_DS4, 65535, 32768, 0, 0x05,
          (const uint8_t[32]){0x05, 0x01, 0x00, 0x00, 0x80, 0xFF}, 32 },
        { "dualshock4 usb zero stop", MT8CH_BACKEND_HID_DS4, 0, 0, 0, 0x05,
          (const uint8_t[32]){0x05, 0x00, 0x00, 0x00, 0x00, 0x00}, 32 },
    };
    for (size_t i = 0; i < sizeof tests / sizeof tests[0]; i++) {
        uint8_t payload[128]; memset(payload, 0xA5, sizeof payload);
        uint8_t report_id = 0xEE; int len = -1; const char *desc = NULL;
        int rc = mt8_ch_encode_rumble(tests[i].backend, tests[i].left, tests[i].right, tests[i].sequence,
                                      &report_id, payload, (int)sizeof payload, &len, &desc);
        BOOL ok = (rc == 0 && report_id == tests[i].want_id && len == tests[i].want_len &&
                   expected_payload_eq(payload, tests[i].want_payload, tests[i].want_len));
        printf("%s %s (id=%u len=%d)\n", ok ? "PASS" : "FAIL", tests[i].name, report_id, len);
        if (!ok) failures++;
    }
    // Non-HID backends must decline raw encoding.
    uint8_t payload[128]; uint8_t rid = 0; int len = 0;
    BOOL core_declined = mt8_ch_encode_rumble(MT8CH_BACKEND_COREHAPTICS, 0, 0, 0, &rid, payload, 128, &len, NULL) != 0;
    BOOL unsupported_declined = mt8_ch_encode_rumble(MT8CH_BACKEND_UNSUPPORTED, 0, 0, 0, &rid, payload, 128, &len, NULL) != 0;
    printf("%s non-HID backends decline raw encoding\n", (core_declined && unsupported_declined) ? "PASS" : "FAIL");
    if (!(core_declined && unsupported_declined)) failures++;
    printf("selftest %s (failures=%d)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures ? 1 : 0;
}

// ---------------------------------------------------------------------------------------------------------------
// GUI
// ---------------------------------------------------------------------------------------------------------------

static uint16_t percent_to_motor(NSInteger percent) {
    if (percent < 0) percent = 0;
    if (percent > 100) percent = 100;
    return (uint16_t)((percent * 65535 + 50) / 100);
}

@interface DiagAppDelegate : NSObject <NSApplicationDelegate, NSWindowDelegate>
@property (nonatomic, strong) NSWindow *window;
@property (nonatomic, strong) NSTextView *textView;
@property (nonatomic, strong) NSPopUpButton *slotPopup;
@property (nonatomic, strong) NSSlider *leftSlider;
@property (nonatomic, strong) NSSlider *rightSlider;
@property (nonatomic, strong) NSTextField *leftLabel;
@property (nonatomic, strong) NSTextField *rightLabel;
@property (nonatomic, strong) NSTextField *statusLabel;
@property (nonatomic, strong) NSTimer *timer;
@property (nonatomic, assign) int pulseToken;
@property (nonatomic, assign) int activeSlotZeroBased;
@property (nonatomic, assign) double lastCpuSample;
@end

@implementation DiagAppDelegate

- (NSTextField *)labelWithString:(NSString *)text font:(NSFont *)font {
    NSTextField *label = [NSTextField labelWithString:text];
    label.font = font;
    label.lineBreakMode = NSLineBreakByTruncatingTail;
    return label;
}

- (void)applicationDidFinishLaunching:(NSNotification *)notification {
    (void)notification;
    NSRect frame = NSMakeRect(0, 0, 960, 740);
    self.window = [[NSWindow alloc] initWithContentRect:frame styleMask:(NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                                                                          NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable)
                                                backing:NSBackingStoreBuffered defer:NO];
    self.window.title = @"Mac Tech 8 Controller Diagnostics";
    self.window.delegate = self;
    self.window.minSize = NSMakeSize(820, 600);
    NSView *content = self.window.contentView;

    NSTextField *title = [self labelWithString:@"Mac Tech 8 Controller Diagnostics"
                                          font:[NSFont boldSystemFontOfSize:18]];
    title.frame = NSMakeRect(18, 700, 700, 24); title.autoresizingMask = NSViewWidthSizable | NSViewMinYMargin;
    [content addSubview:title];
    NSTextField *subtitle = [self labelWithString:@"Native capability detection (GameController + raw HID) and independent motor test. Move the controller or press buttons to verify live input; use Stop to silence all motors."
                                            font:[NSFont systemFontOfSize:11]];
    subtitle.textColor = NSColor.secondaryLabelColor;
    subtitle.frame = NSMakeRect(18, 678, 920, 18); subtitle.autoresizingMask = NSViewWidthSizable | NSViewMinYMargin;
    [content addSubview:subtitle];

    NSScrollView *scroll = [[NSScrollView alloc] initWithFrame:NSMakeRect(18, 190, 924, 478)];
    scroll.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
    scroll.hasVerticalScroller = YES; scroll.borderType = NSBezelBorder;
    self.textView = [[NSTextView alloc] initWithFrame:scroll.bounds];
    self.textView.editable = NO; self.textView.selectable = YES;
    self.textView.font = [NSFont monospacedSystemFontOfSize:11 weight:NSFontWeightRegular];
    self.textView.textContainerInset = NSMakeSize(6, 6);
    self.textView.autoresizingMask = NSViewWidthSizable;
    scroll.documentView = self.textView;
    [content addSubview:scroll];

    // Fixed bottom control panel using a flipped container so frames are straightforward.
    NSView *panel = [[NSView alloc] initWithFrame:NSMakeRect(18, 18, 924, 164)];
    panel.autoresizingMask = NSViewWidthSizable | NSViewMaxYMargin;
    [content addSubview:panel];

    NSTextField *slotLabel = [self labelWithString:@"Slot:" font:[NSFont systemFontOfSize:12]];
    slotLabel.frame = NSMakeRect(0, 126, 40, 20); [panel addSubview:slotLabel];
    self.slotPopup = [[NSPopUpButton alloc] initWithFrame:NSMakeRect(42, 122, 130, 26) pullsDown:NO];
    for (int i = 1; i <= MT8_CH_MAX_SLOTS; i++) [self.slotPopup addItemWithTitle:[NSString stringWithFormat:@"XInput slot %d", i]];
    self.slotPopup.target = self; self.slotPopup.action = @selector(slotChanged:);
    [panel addSubview:self.slotPopup];

    NSButton *apply = [NSButton buttonWithTitle:@"Apply (hold)" target:self action:@selector(applyPressed:)];
    apply.frame = NSMakeRect(186, 122, 108, 28); [panel addSubview:apply];
    NSButton *pulse05 = [NSButton buttonWithTitle:@"Pulse 0.5s" target:self action:@selector(pulseHalfPressed:)];
    pulse05.frame = NSMakeRect(300, 122, 96, 28); [panel addSubview:pulse05];
    NSButton *pulse15 = [NSButton buttonWithTitle:@"Pulse 1.5s" target:self action:@selector(pulseLongPressed:)];
    pulse15.frame = NSMakeRect(402, 122, 96, 28); [panel addSubview:pulse15];
    NSButton *stop = [NSButton buttonWithTitle:@"Stop" target:self action:@selector(stopPressed:)];
    stop.frame = NSMakeRect(504, 122, 76, 28); stop.keyEquivalent = @"\e"; [panel addSubview:stop];
    NSButton *stopAll = [NSButton buttonWithTitle:@"Stop All Slots" target:self action:@selector(stopAllPressed:)];
    stopAll.frame = NSMakeRect(586, 122, 120, 28); [panel addSubview:stopAll];

    self.leftLabel = [self labelWithString:@"Left (heavy) 0%" font:[NSFont systemFontOfSize:12]];
    self.leftLabel.frame = NSMakeRect(0, 86, 180, 20); [panel addSubview:self.leftLabel];
    self.leftSlider = [[NSSlider alloc] initWithFrame:NSMakeRect(184, 82, 300, 24)];
    self.leftSlider.minValue = 0; self.leftSlider.maxValue = 100; self.leftSlider.integerValue = 50;
    self.leftSlider.target = self; self.leftSlider.action = @selector(sliderChanged:);
    [panel addSubview:self.leftSlider];

    self.rightLabel = [self labelWithString:@"Right (light) 0%" font:[NSFont systemFontOfSize:12]];
    self.rightLabel.frame = NSMakeRect(496, 86, 180, 20); [panel addSubview:self.rightLabel];
    self.rightSlider = [[NSSlider alloc] initWithFrame:NSMakeRect(680, 82, 240, 24)];
    self.rightSlider.minValue = 0; self.rightSlider.maxValue = 100; self.rightSlider.integerValue = 50;
    self.rightSlider.target = self; self.rightSlider.action = @selector(sliderChanged:);
    [panel addSubview:self.rightSlider];

    NSButton *leftTest = [NSButton buttonWithTitle:@"Left 50% (0.5s)" target:self action:@selector(testLeftPressed:)];
    leftTest.frame = NSMakeRect(0, 40, 150, 28); [panel addSubview:leftTest];
    NSButton *rightTest = [NSButton buttonWithTitle:@"Right 50% (0.5s)" target:self action:@selector(testRightPressed:)];
    rightTest.frame = NSMakeRect(158, 40, 156, 28); [panel addSubview:rightTest];
    NSButton *bothTest = [NSButton buttonWithTitle:@"Both 100% (0.5s)" target:self action:@selector(testBothPressed:)];
    bothTest.frame = NSMakeRect(322, 40, 160, 28); [panel addSubview:bothTest];

    self.statusLabel = [self labelWithString:@"Ready. Select a slot and use Stop if any motor remains active."
                                       font:[NSFont systemFontOfSize:11]];
    self.statusLabel.textColor = NSColor.secondaryLabelColor;
    self.statusLabel.frame = NSMakeRect(0, 8, 924, 20); self.statusLabel.autoresizingMask = NSViewWidthSizable;
    [panel addSubview:self.statusLabel];

    [self updateSliderLabels];
    [self.window center];
    [self.window makeKeyAndOrderFront:nil];
    [NSApp activateIgnoringOtherApps:YES];

    [gLogLock lock]; gLogLines = [NSMutableArray array]; [gLogLock unlock];
    mt8_ch_set_log_callback(diag_log_callback);
    mt8_ch_start();
    diag_watch_start();
    self.timer = [NSTimer scheduledTimerWithTimeInterval:0.1 target:self selector:@selector(tick:) userInfo:nil repeats:YES];
    [self tick:nil];
}

- (void)windowWillClose:(NSNotification *)notification {
    (void)notification;
    [self stopAllSlots];
    [self.timer invalidate];
}
- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication *)sender {
    (void)sender;
    return YES;
}

- (void)applicationWillTerminate:(NSNotification *)notification {
    (void)notification;
    [self stopAllSlots];
    mt8_ch_shutdown();
}

- (void)updateSliderLabels {
    self.leftLabel.stringValue = [NSString stringWithFormat:@"Left (heavy) %ld%%", (long)self.leftSlider.integerValue];
    self.rightLabel.stringValue = [NSString stringWithFormat:@"Right (light) %ld%%", (long)self.rightSlider.integerValue];
}
- (void)sliderChanged:(id)sender { [self updateSliderLabels]; }

- (void)slotChanged:(id)sender {
    [self stopAllSlots];
    self.activeSlotZeroBased = (int)self.slotPopup.indexOfSelectedItem;
    if (self.activeSlotZeroBased < 0) self.activeSlotZeroBased = 0;
    self.statusLabel.stringValue = [NSString stringWithFormat:@"Selected XInput slot %d. Sliders are not applied until you press a motor button.",
                                    self.activeSlotZeroBased + 1];
}

- (void)setStatus:(NSString *)text { self.statusLabel.stringValue = text; }

- (void)applyPressed:(id)sender {
    (void)sender;
    self.pulseToken++;
    int slot = self.activeSlotZeroBased;
    uint16_t l = percent_to_motor(self.leftSlider.integerValue);
    uint16_t r = percent_to_motor(self.rightSlider.integerValue);
    mt8_ch_set_rumble(slot, l, r);
    MT8CHInfo info; mt8_ch_get_info(slot, &info);
    if (info.haptics_supported && !info.disabled)
        [self setStatus:[NSString stringWithFormat:@"Holding slot %d left=%ld%% right=%ld%% (backend %@). Press Stop to end.",
                          slot + 1, (long)self.leftSlider.integerValue, (long)self.rightSlider.integerValue, backend_string(info.backend)]];
    else
        [self setStatus:[NSString stringWithFormat:@"Slot %d has no active haptics (%@); input/controller state is unaffected.",
                          slot + 1, backend_string(info.backend)]];
    [self tick:nil];
}

- (void)sendPulseLeft:(uint16_t)left right:(uint16_t)right ms:(double)ms label:(NSString *)label {
    self.pulseToken++;
    int token = self.pulseToken;
    int slot = self.activeSlotZeroBased;
    MT8CHInfo info; mt8_ch_get_info(slot, &info);
    if (!info.haptics_supported || info.disabled) {
        [self setStatus:[NSString stringWithFormat:@"Slot %d has no active haptics (%@); %@ skipped.",
                          slot + 1, backend_string(info.backend), label]];
        return;
    }
    mt8_ch_set_rumble(slot, left, right);
    [self setStatus:[NSString stringWithFormat:@"Pulsing slot %d %@ for %.1fs (backend %@)…",
                      slot + 1, label, ms / 1000.0, backend_string(info.backend)]];
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(ms * NSEC_PER_MSEC)), dispatch_get_main_queue(), ^{
        if (token != self.pulseToken) return;
        MT8CHInfo nowInfo; mt8_ch_get_info(slot, &nowInfo);
        if (nowInfo.haptics_supported && nowInfo.report_errors == 0 && nowInfo.corehaptics_errors == 0)
            [self setStatus:[NSString stringWithFormat:@"Pulse complete on slot %d (%@). sent=%llu errors=%llu.",
                              slot + 1, backend_string(nowInfo.backend),
                              (unsigned long long)nowInfo.events_sent, (unsigned long long)nowInfo.report_errors]];
        else
            [self setStatus:[NSString stringWithFormat:@"Pulse finished with haptic errors on slot %d: raw=%llu core=%llu (input unaffected).",
                              slot + 1, (unsigned long long)nowInfo.report_errors, (unsigned long long)nowInfo.corehaptics_errors]];
        mt8_ch_set_rumble(slot, 0, 0);
    });
}

- (void)pulseHalfPressed:(id)sender { (void)sender;
    int slot = self.activeSlotZeroBased;
    [self pulseOnSlot:slot left:percent_to_motor(self.leftSlider.integerValue) right:percent_to_motor(self.rightSlider.integerValue)
                   ms:500 label:@"slider pulse"]; }
- (void)pulseLongPressed:(id)sender { (void)sender;
    int slot = self.activeSlotZeroBased;
    [self pulseOnSlot:slot left:percent_to_motor(self.leftSlider.integerValue) right:percent_to_motor(self.rightSlider.integerValue)
                   ms:1500 label:@"slider pulse"]; }

- (void)pulseOnSlot:(int)slot left:(uint16_t)left right:(uint16_t)right ms:(double)ms label:(NSString *)label {
    self.pulseToken++;
    int token = self.pulseToken;
    MT8CHInfo info; mt8_ch_get_info(slot, &info);
    if (!info.haptics_supported || info.disabled) {
        [self setStatus:[NSString stringWithFormat:@"Slot %d has no active haptics (%@); %@ skipped.", slot + 1, backend_string(info.backend), label]];
        return;
    }
    mt8_ch_set_rumble(slot, left, right);
    [self setStatus:[NSString stringWithFormat:@"Pulsing slot %d %@ %.0fms left=%u right=%u (backend %@)…",
                      slot + 1, label, ms, left, right, backend_string(info.backend)]];
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(ms * NSEC_PER_MSEC)), dispatch_get_main_queue(), ^{
        if (token != self.pulseToken) { return; }
        mt8_ch_set_rumble(slot, 0, 0);
        MT8CHInfo nowInfo; mt8_ch_get_info(slot, &nowInfo);
        [self setStatus:[NSString stringWithFormat:@"Pulse complete on slot %d (%@): sent=%llu raw_errors=%llu core_errors=%llu coalesced=%llu.",
                          slot + 1, backend_string(nowInfo.backend),
                          (unsigned long long)nowInfo.events_sent, (unsigned long long)nowInfo.report_errors,
                          (unsigned long long)nowInfo.corehaptics_errors, (unsigned long long)nowInfo.events_coalesced]];
    });
}

- (void)testLeftPressed:(id)sender { (void)sender; [self pulseOnSlot:self.activeSlotZeroBased left:percent_to_motor(50) right:0 ms:500 label:@"left 50%"]; }
- (void)testRightPressed:(id)sender { (void)sender; [self pulseOnSlot:self.activeSlotZeroBased left:0 right:percent_to_motor(50) ms:500 label:@"right 50%"]; }
- (void)testBothPressed:(id)sender { (void)sender; [self pulseOnSlot:self.activeSlotZeroBased left:percent_to_motor(100) right:percent_to_motor(100) ms:500 label:@"both 100%"]; }

- (void)stopPressed:(id)sender {
    (void)sender;
    self.pulseToken++;
    int slot = self.activeSlotZeroBased;
    mt8_ch_set_rumble(slot, 0, 0);
    [self setStatus:[NSString stringWithFormat:@"Stop sent to slot %d.", slot + 1]];
    [self tick:nil];
}
- (void)stopAllSlots {
    for (int i = 0; i < MT8_CH_MAX_SLOTS; i++) mt8_ch_set_rumble(i, 0, 0);
}
- (void)stopAllPressed:(id)sender {
    (void)sender;
    self.pulseToken++;
    [self stopAllSlots];
    [self setStatus:@"Stop sent to all slots."];
    [self tick:nil];
}

- (void)tick:(NSTimer *)timer {
    (void)timer;
    diag_poll_controllers();
    NSTimeInterval now = [NSDate timeIntervalSinceReferenceDate];
    if (now - self.lastCpuSample >= 0.5) {
        self.lastCpuSample = now;
        mt8_ch_sample_gamecontrollerd_cpu();
    }
    MT8CHInfo infos[MT8_CH_MAX_SLOTS];
    mt8_ch_get_all_info(infos, MT8_CH_MAX_SLOTS);
    int hid_count = 0;
    MT8CHHidInfo hids[32];
    hid_count = mt8_ch_list_hid_devices(hids, 32);
    NSMutableString *out = [NSMutableString string];
    [out appendFormat:@"gamecontrollerd CPU: %.1f%%   (old continuous-CoreHaptics busy-loop symptom was ~190%%; raw HID backends do not use CoreHaptics)\n",
                      mt8_ch_last_gamecontrollerd_cpu()];
    [out appendFormat:@"GCController.controllers: %lu   selected slot: %d\n\n", (unsigned long)GCController.controllers.count,
                      self.activeSlotZeroBased + 1];
    for (int i = 0; i < MT8_CH_MAX_SLOTS; i++)
        [out appendString:slot_description(i, &infos[i], diag_controller_for_slot(i))];
    [out appendFormat:@"\nRaw HID gamepads (%d):\n", hid_count];
    for (int i = 0; i < hid_count; i++) {
        MT8CHHidInfo *h = &hids[i];
        [out appendFormat:@"  [%d] %@  vid:pid=%04x:%04x  transport=%@  virtual=%s  backend=%s  matched_slot=%d  report_id=%d  max_mag=%u  interval_us=%u  independent=%s  max_output=%d  pid3=%d pid5=%d vendor1=%d\n      %@\n",
                          i, diag_cstr(h->name), h->vendor_id, h->product_id, diag_cstr(h->transport),
                          h->is_virtual ? "yes" : "no", mt8_ch_backend_name(h->backend),
                          h->gc_matched ? h->gc_slot : -1, h->report_id, h->max_magnitude, h->min_interval_us,
                          h->independent_motors ? "yes" : "no", h->max_output_report_size,
                          h->has_pid_report_3 ? 1 : 0, h->has_pid_report_5 ? 1 : 0,
                          h->has_vendor_report_1 ? 1 : 0, diag_cstr(h->capability)];
    }
    [out appendString:@"\nRecent haptics log:\n"];
    NSArray<NSString *> *logs = copy_recent_logs(18);
    if (logs.count == 0) [out appendString:@"  (none yet)\n"];
    for (NSString *line in logs) [out appendString:line];
    NSString *existing = self.textView.string;
    if (![existing isEqualToString:out]) {
        self.textView.string = out;
        [self.textView scrollToEndOfDocument:nil];
    }
}
@end

// ---------------------------------------------------------------------------------------------------------------
// CLI entry point
// ---------------------------------------------------------------------------------------------------------------

static void print_usage(void) {
    printf("Mac Tech 8 Controller Diagnostics\n"
           "Usage:\n"
           "  ControllerDiagnostics [--gui]                         launch the GUI\n"
           "  ControllerDiagnostics --list [--json] [--wait SEC]    dump slots, raw HID capabilities, CPU\n"
           "  ControllerDiagnostics --pulse [--slot N] [--left PCT] [--right PCT] [--ms MS]\n"
           "                                                         drive selected slot and stop\n"
           "  ControllerDiagnostics --selftest                       verify raw HID packet encoding\n"
           "Environment: RT_HAPTICS=off|raw|corehaptics|auto, RT_HAPTICS_TRACE=1 (log every event),\n"
           "             MT8_HAPTICS_STAT_SECONDS=5, MT8_HAPTICS_DAEMON_CPU_LIMIT=30\n");
}

static NSDictionary *parse_flags(NSArray<NSString *> *args) {
    NSMutableDictionary *flags = [NSMutableDictionary dictionary];
    for (NSUInteger i = 0; i < args.count; i++) {
        NSString *a = args[i];
        if ([a isEqualToString:@"--json"] || [a isEqualToString:@"--gui"] || [a isEqualToString:@"--list"] ||
            [a isEqualToString:@"--pulse"] || [a isEqualToString:@"--selftest"] || [a isEqualToString:@"--help"] ||
            [a isEqualToString:@"-h"]) {
            flags[a] = @YES;
            continue;
        }
        if (i + 1 < args.count) { flags[a] = args[i + 1]; i++; }
    }
    return flags;
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        gLogLock = [NSLock new];
        gLogLines = [NSMutableArray array];
        gWatchLock = [NSObject new];
        gSlotControllers = [NSMutableArray arrayWithObjects:[NSNull null], [NSNull null], [NSNull null], [NSNull null], nil];
        gObservers = [NSMutableArray array];
        NSArray<NSString *> *args = [[NSProcessInfo processInfo] arguments];
        NSArray<NSString *> *tail = args.count > 1 ? [args subarrayWithRange:NSMakeRange(1, args.count - 1)] : @[];
        NSDictionary *flags = parse_flags(tail);

        if (flags[@"--selftest"]) {
            return run_selftest();
        }
        if (flags[@"--help"] || flags[@"-h"]) { print_usage(); return 0; }

        BOOL runList = flags[@"--list"] != nil;
        BOOL runPulse = flags[@"--pulse"] != nil;
        BOOL runGUI = !runList && !runPulse;

        if (runGUI) {
            gGUIMode = YES;
            NSApplication *app = [NSApplication sharedApplication];
            app.activationPolicy = NSApplicationActivationPolicyRegular;
            DiagAppDelegate *delegate = [DiagAppDelegate new];
            app.delegate = delegate;
            [app run];
            return 0;
        }

        gGUIMode = NO;
        gLogToStderr = flags[@"--json"] != nil;
        mt8_ch_set_log_callback(diag_log_callback);
        mt8_ch_start();
        diag_watch_start();
        double wait_seconds = flags[@"--wait"] ? [flags[@"--wait"] doubleValue] : 2.2;
        if (wait_seconds < 0.2) wait_seconds = 0.2;
        diag_wait(wait_seconds);
        // Perform a second CPU sample after the worker had time to run.
        mt8_ch_sample_gamecontrollerd_cpu();
        diag_wait(0.6);
        mt8_ch_sample_gamecontrollerd_cpu();

        if (runList) {
            MT8CHInfo infos[MT8_CH_MAX_SLOTS];
            mt8_ch_get_all_info(infos, MT8_CH_MAX_SLOTS);
            print_list(flags[@"--json"] != nil, infos);
            mt8_ch_shutdown();
            return 0;
        }

        if (runPulse) {
            int slot = flags[@"--slot"] ? [flags[@"--slot"] intValue] - 1 : 0;
            if (slot < 0 || slot >= MT8_CH_MAX_SLOTS) {
                fprintf(stderr, "error: --slot must be 1..%d\n", MT8_CH_MAX_SLOTS);
                mt8_ch_shutdown();
                return 2;
            }
            int left_pct = flags[@"--left"] ? [flags[@"--left"] intValue] : 50;
            int right_pct = flags[@"--right"] ? [flags[@"--right"] intValue] : 0;
            double ms = flags[@"--ms"] ? [flags[@"--ms"] doubleValue] : 600.0;
            if (left_pct < 0) left_pct = 0; if (left_pct > 100) left_pct = 100;
            if (right_pct < 0) right_pct = 0; if (right_pct > 100) right_pct = 100;
            if (ms < 50) ms = 50; if (ms > 10000) ms = 10000;
            MT8CHInfo info;
            mt8_ch_get_info(slot, &info);
            printf("Pulse slot %d: backend=%s name=\"%s\" haptics=%d disabled=%d left=%d%% right=%d%% duration=%.0fms\n",
                   slot + 1, mt8_ch_backend_name(info.backend), info.name, info.haptics_supported ? 1 : 0,
                   info.disabled ? 1 : 0, left_pct, right_pct, ms);
            if (!info.haptics_supported || info.disabled) {
                fprintf(stderr, "error: selected slot has no active haptics backend (input is unaffected)\n");
                mt8_ch_shutdown();
                return 3;
            }
            uint16_t left = percent_to_motor(left_pct);
            uint16_t right = percent_to_motor(right_pct);
            mt8_ch_set_rumble(slot, left, right);
            diag_wait(ms / 1000.0);
            mt8_ch_set_rumble(slot, 0, 0);
            diag_wait(0.35);
            mt8_ch_get_info(slot, &info);
            printf("Result: sent=%llu errors=%llu core_errors=%llu coalesced=%llu last_rc=0x%x max_latency_us=%llu gamecontrollerd_cpu=%.1f%%\n",
                   (unsigned long long)info.events_sent, (unsigned long long)info.report_errors,
                   (unsigned long long)info.corehaptics_errors, (unsigned long long)info.events_coalesced,
                   (unsigned)info.last_io_return, (unsigned long long)info.max_latency_us,
                   mt8_ch_last_gamecontrollerd_cpu());
            int rc = (info.report_errors == 0 && info.corehaptics_errors == 0) ? 0 : 4;
            mt8_ch_shutdown();
            return rc;
        }
        return 0;
    }
}
