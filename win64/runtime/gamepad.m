// Game controllers for XInput, on Apple's GameController framework (Xbox, PlayStation, Switch Pro and MFi
// controllers, wired or Bluetooth). Up to four controllers take the XInput slots 0-3 in connection order.
// Buttons and axes are mapped to the Xbox layout XInput reports. Haptics are handled off-thread by the
// shared controller_haptics module (raw HID backends for 8BitDo/Xbox, guarded CoreHaptics fallback);
// input remains on GameController even when a controller has no supported haptics backend.
#import <GameController/GameController.h>
#include "rt.h"
#include "controller_haptics.h"
#include "trackpad_haptics.h"
#include <pthread.h>
#include <stdatomic.h>

enum {   // XINPUT_GAMEPAD buttons
    XB_UP = 0x0001,
    XB_DOWN = 0x0002,
    XB_LEFT = 0x0004,
    XB_RIGHT = 0x0008,
    XB_START = 0x0010,
    XB_BACK = 0x0020,
    XB_LTHUMB = 0x0040,
    XB_RTHUMB = 0x0080,
    XB_LSHOULDER = 0x0100,
    XB_RSHOULDER = 0x0200,
    XB_GUIDE = 0x0400,
    XB_A = 0x1000,
    XB_B = 0x2000,
    XB_X = 0x4000,
    XB_Y = 0x8000,
};

typedef struct {
    GCController *controller;
    uint32_t packet_number;   // XINPUT_STATE.dwPacketNumber: changes whenever the state does
    uint8_t last_state[12];   // XINPUT_GAMEPAD as last reported
} Pad;
#define MAX_PADS 4   // XInput's user slots
static Pad pads[MAX_PADS];
static pthread_mutex_t pads_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t start_once = PTHREAD_ONCE_INIT;

// Windows tells programs about new devices with WM_DEVICECHANGE (DBT_DEVNODES_CHANGED), and games rescan
// XInput when they get it: send it to the game's window on every connect and disconnect.
#define WM_DEVICECHANGE 0x0219
#define DBT_DEVNODES_CHANGED 0x0007
extern uint64_t rt_last_surface_hwnd;
void win_from_cocoa(uint64_t h, uint32_t msg, uint64_t wp, uint64_t lp);
static atomic_int change_pending;   // a change seen before the game window existed
static void device_change(void) {
    if (rt_last_surface_hwnd) {
        change_pending = 0;
        win_from_cocoa(rt_last_surface_hwnd, WM_DEVICECHANGE, DBT_DEVNODES_CHANGED, 0);
    } else
        change_pending = 1;
}
static void controller_connected(GCController *controller) {
    pthread_mutex_lock(&pads_mutex);
    int slot = -1;
    for (int i = 0; i < MAX_PADS; i++)
        if (pads[i].controller == controller)
            slot = i;
    for (int i = 0; slot < 0 && i < MAX_PADS; i++)
        if (!pads[i].controller)
            slot = i;
    if (slot >= 0 && !pads[slot].controller && controller.extendedGamepad) {
        pads[slot] = (Pad){ .controller = controller };
        controller.playerIndex = (GCControllerPlayerIndex)slot;
        mt8_ch_bind_gc(slot, controller);
        rt_log("[gamepad] %s connected as player %d\n", controller.vendorName.UTF8String ?: "controller", slot + 1);
    }
    pthread_mutex_unlock(&pads_mutex);
    device_change();
}
static void controller_disconnected(GCController *controller) {
    pthread_mutex_lock(&pads_mutex);
    for (int i = 0; i < MAX_PADS; i++)
        if (pads[i].controller == controller) {
            pads[i] = (Pad){ 0 };
            mt8_ch_unbind_gc(i);
            rt_log("[gamepad] player %d disconnected\n", i + 1);
        }
    pthread_mutex_unlock(&pads_mutex);
    device_change();
}
static void start_watching(void) {
    dispatch_block_t setup = ^{
        // keep reading controllers while another app is in front (the game polls; macOS would drop input)
        GCController.shouldMonitorBackgroundEvents = YES;
        NSNotificationCenter *notifications = NSNotificationCenter.defaultCenter;
        [notifications addObserverForName:GCControllerDidConnectNotification
                                   object:nil
                                    queue:nil
                               usingBlock:^(NSNotification *notification) {
                                   controller_connected(notification.object);
                               }];
        [notifications addObserverForName:GCControllerDidDisconnectNotification
                                   object:nil
                                    queue:nil
                               usingBlock:^(NSNotification *notification) {
                                   controller_disconnected(notification.object);
                               }];
        for (GCController *controller in GCController.controllers)
            controller_connected(controller);
    };
    if ([NSThread isMainThread])
        setup();
    else
        dispatch_async(dispatch_get_main_queue(), setup);
}

static int16_t thumbstick_axis(float value) {
    value = value < -1 ? -1 : value > 1 ? 1 : value;
    return (int16_t)(value < 0 ? value * 32768.0f : value * 32767.0f);
}

// XINPUT_STATE: dwPacketNumber +0, wButtons +4, bLeftTrigger +6, bRightTrigger +7, sThumbLX/LY/RX/RY +8..+14
static void haptics_log_bridge(const char *line) {
    rt_log("%s", line);
}
void gamepad_start(void) {   // cocoa.c, at app start (main thread)
    mt8_ch_set_log_callback(haptics_log_bridge);
    mt8_ch_start();
    mt8_tp_start();
    pthread_once(&start_once, start_watching);
}

int gamepad_state(int user, uint8_t out[16], int guide) {
    pthread_once(&start_once, start_watching);
    if (change_pending && rt_last_surface_hwnd)
        device_change();
    if (user < 0 || user >= MAX_PADS)
        return 0;
    pthread_mutex_lock(&pads_mutex);
    Pad *pad = &pads[user];
    GCExtendedGamepad *gamepad = pad->controller.extendedGamepad;
    if (!gamepad) {
        pthread_mutex_unlock(&pads_mutex);
        return 0;
    }
    uint16_t buttons = 0;
    if (gamepad.dpad.up.pressed)
        buttons |= XB_UP;
    if (gamepad.dpad.down.pressed)
        buttons |= XB_DOWN;
    if (gamepad.dpad.left.pressed)
        buttons |= XB_LEFT;
    if (gamepad.dpad.right.pressed)
        buttons |= XB_RIGHT;
    if (gamepad.buttonMenu.pressed)
        buttons |= XB_START;   // Xbox Menu, PlayStation Options, Switch +
    if (gamepad.buttonOptions.pressed)
        buttons |= XB_BACK;   // Xbox View, PlayStation Share/Create, Switch -
    if (gamepad.leftThumbstickButton.pressed)
        buttons |= XB_LTHUMB;
    if (gamepad.rightThumbstickButton.pressed)
        buttons |= XB_RTHUMB;
    if (gamepad.leftShoulder.pressed)
        buttons |= XB_LSHOULDER;
    if (gamepad.rightShoulder.pressed)
        buttons |= XB_RSHOULDER;
    if (guide && gamepad.buttonHome.pressed)
        buttons |= XB_GUIDE;
    if (gamepad.buttonA.pressed)
        buttons |= XB_A;   // bottom face button (Cross on PlayStation)
    if (gamepad.buttonB.pressed)
        buttons |= XB_B;
    if (gamepad.buttonX.pressed)
        buttons |= XB_X;
    if (gamepad.buttonY.pressed)
        buttons |= XB_Y;
    uint8_t state[12];
    memcpy(state, &buttons, 2);
    state[2] = (uint8_t)(gamepad.leftTrigger.value * 255.0f + 0.5f);
    state[3] = (uint8_t)(gamepad.rightTrigger.value * 255.0f + 0.5f);
    int16_t thumbsticks[4] = { thumbstick_axis(gamepad.leftThumbstick.xAxis.value),
                               thumbstick_axis(gamepad.leftThumbstick.yAxis.value),
                               thumbstick_axis(gamepad.rightThumbstick.xAxis.value),
                               thumbstick_axis(gamepad.rightThumbstick.yAxis.value) };
    memcpy(state + 4, thumbsticks, 8);
    if (memcmp(state, pad->last_state, sizeof state)) {   // the packet number changes with the state
        memcpy(pad->last_state, state, sizeof state);
        pad->packet_number++;
    }
    memcpy(out, &pad->packet_number, 4);
    memcpy(out + 4, state, 12);
    pthread_mutex_unlock(&pads_mutex);
    return 1;
}

int gamepad_connected(int user) {
    pthread_once(&start_once, start_watching);
    if (change_pending && rt_last_surface_hwnd)
        device_change();
    if (user < 0 || user >= MAX_PADS)
        return 0;
    pthread_mutex_lock(&pads_mutex);
    int connected = pads[user].controller.extendedGamepad != nil;
    pthread_mutex_unlock(&pads_mutex);
    return connected;
}

// XInputSetState: the two motors (0-65535) are passed unchanged and independently to the haptics manager.
// The game thread never touches CoreHaptics or IOHID directly: it only timestamps and queues the command
// (and the worker applies it on its own thread). Every distinct left/right pair is preserved in the event
// ring; RT_HAPTICS_TRACE=1 logs each original event with its timestamp. XInputSetState still returns success
// for any connected controller even if the haptics backend is unsupported or disabled, so input is never
// coupled to haptics availability.
static atomic_int xinput_enabled = 1;
void gamepad_enable(int enable) {
    xinput_enabled = enable ? 1 : 0;
    if (!enable) {
        for (int i = 0; i < MAX_PADS; i++)
            mt8_ch_set_rumble(i, 0, 0);
    }
}
int gamepad_rumble(int user, uint16_t left, uint16_t right) {
    pthread_once(&start_once, start_watching);
    if (user < 0 || user >= MAX_PADS)
        return 0;
    if (!xinput_enabled)
        left = right = 0;
    // Optional trackpad cues observe the game's genuine vibration stream independently of controller backend
    // and of whether a controller is attached. When RT_TRACKPAD_HAPTICS is off this is a single atomic check.
    mt8_tp_note_rumble(user, left, right);
    pthread_mutex_lock(&pads_mutex);
    int connected = pads[user].controller.extendedGamepad != nil;
    pthread_mutex_unlock(&pads_mutex);
    if (!connected)
        return 0;
    mt8_ch_set_rumble(user, left, right);
    return 1;
}
int gamepad_haptics_supported(int user) {
    if (user < 0 || user >= MAX_PADS)
        return 0;
    return mt8_ch_slot_haptics_supported(user) ? 1 : 0;
}

// XINPUT_BATTERY_INFORMATION { BatteryType, BatteryLevel }
enum { BATTERY_TYPE_WIRED = 1, BATTERY_TYPE_ALKALINE = 2 };
enum { BATTERY_LEVEL_EMPTY, BATTERY_LEVEL_LOW, BATTERY_LEVEL_MEDIUM, BATTERY_LEVEL_FULL };
static uint8_t battery_level(float charge) {
    if (charge < 0.05f)
        return BATTERY_LEVEL_EMPTY;
    if (charge < 0.35f)
        return BATTERY_LEVEL_LOW;
    if (charge < 0.7f)
        return BATTERY_LEVEL_MEDIUM;
    return BATTERY_LEVEL_FULL;
}
void gamepad_battery(int user, uint8_t *type, uint8_t *level) {
    *type = BATTERY_TYPE_WIRED;
    *level = BATTERY_LEVEL_FULL;
    pthread_mutex_lock(&pads_mutex);
    GCDeviceBattery *battery = (user >= 0 && user < MAX_PADS) ? pads[user].controller.battery : nil;
    if (battery && battery.batteryState != GCDeviceBatteryStateUnknown &&
        battery.batteryState != GCDeviceBatteryStateFull) {
        *type = BATTERY_TYPE_ALKALINE;   // any battery
        *level = battery_level(battery.batteryLevel);
    }
    pthread_mutex_unlock(&pads_mutex);
}
