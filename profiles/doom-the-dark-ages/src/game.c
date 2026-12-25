// DOOM: The Dark Ages — game settings for the native ARM64 macOS recompilation.
//
// Game-specific configuration only: no game assets or translated code live here. The native Metal 4
// renderer is selected by default; setting MT8_RENDERER_MODE=historical or RT_GRAPHICS=kosmickrisp selects
// the original Vulkan/KosmicKrisp runtime path when that driver is available.
#include <stdlib.h>
#include <string.h>
#include "game.h"

/* P18: cap the engine's sampled-image streaming pool at 2048 MiB (4 x 512 MiB placement
 * pools). A 1536 MiB experiment lowered peak memory to ~7.3 GB but caused 800k image binds /
 * 768k destroys in a 16-minute soak and a guest abort, so 4 pools are required for streaming
 * stability and visual parity. The explicit 1024 MiB minimum preserves the tested behaviour;
 * user +is_poolSize / +is_poolSizeMin arguments take precedence in boot.c. */
static const char *const mt8_extra_args[] = {
    "+is_poolSizeMin", "1024", "+is_poolSize", "2048", NULL
};

const RtGame rt_game = {
    .name = "DOOM: The Dark Ages",
    .exe = "DOOMTheDarkAges.exe",
    .win_dir = "C:\\Games\\DOOMTheDarkAges",
    .data_name = "MacTech8",
    .log_name = "MacTech8",
    .env_prefix = "MT8",
    .steam_folder = "DOOMTheDarkAges",
    .steam_app_id = 3017860,
    .computer_name = "MacTech8",
    .pick_folder_msg = "Select your owned DOOM: The Dark Ages installation (the folder containing DOOMTheDarkAges.exe).",
    .exe_sha256 = "80ae52b96b0060122a8b4ea402490b838e5b791c5d5d2f161d970556e3d86d6f",
    .extra_args = mt8_extra_args,
    .check_game_files = 1,
    .steam_require_ownership = 1,
    .windows_env = 1,
    .steam_remote_storage = 1,
    .raw_mouse_hid = 1,
    .virtual_cursor = 1,
    // The preserved checkpoint reports SSE4.2 as the newest CPUID feature set (rt.c's default); the translator's
    // AVX/EVEX lowering still handles vector instructions used by the engine without advertising AVX2 to it.
    .cpu_avx2 = 0,
};

__attribute__((constructor)) static void mt8_game_environment_defaults(void) {
    // Native controller haptics are enabled by default through the off-thread controller_haptics module:
    // 8BitDo Ultimate 2 Wireless and Xbox raw HID backends avoid CoreHaptics/gamecontrollerd entirely; other
    // GameController pads use a finite-pulse CoreHaptics fallback guarded by a gamecontrollerd CPU watchdog.
    // RT_HAPTICS=off remains an explicit kill switch (controller input is never coupled to haptics).

    const char *graphics = getenv("RT_GRAPHICS");
    const int wants_vulkan = graphics && (!strcmp(graphics, "kosmickrisp") || !strcmp(graphics, "vulkan") ||
                                          !strcmp(graphics, "historical"));
    if (wants_vulkan) {
        setenv("MT8_RENDERER_MODE", "historical", 1);
        setenv("MT8_NATIVE_GUEST", "0", 1);
        return;
    }
    // Native Metal 4 is the default. Explicit MT8_RENDERER_MODE or MT8_NATIVE_GUEST settings always win.
    if (!getenv("MT8_RENDERER_MODE") && !getenv("MT8_NATIVE_GUEST")) {
        setenv("MT8_RENDERER_MODE", "native", 0);
        setenv("MT8_NATIVE_GUEST", "1", 0);
    }
}
