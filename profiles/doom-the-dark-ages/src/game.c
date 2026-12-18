// DOOM: The Dark Ages — game settings for the native ARM64 macOS recompilation.
//
// Game-specific configuration only: no game assets or translated code live here. The native Metal 4
// renderer is selected by default; setting MT8_RENDERER_MODE=historical or RT_GRAPHICS=kosmickrisp selects
// the original Vulkan/KosmicKrisp runtime path when that driver is available.
#include <stdlib.h>
#include <string.h>
#include "game.h"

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
    // Keep the macOS gamecontrollerd CoreHaptics busy-loop guard from the verified checkpoint; pad input is
    // unaffected and RT_HAPTICS=on remains available to opt back in.
    setenv("RT_HAPTICS", "off", 0);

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
