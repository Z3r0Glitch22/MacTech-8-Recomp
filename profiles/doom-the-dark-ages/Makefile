# DOOM: The Dark Ages on Recomp-Framework (win64 -> native arm64 macOS).
# This profile is driven by scripts/build.sh (or the Mac Tech 8 converter app), which translates the
# user's own game copy, prepares the engine overrides, generates the guest AOT shader library and packages
# the app. Nothing derived from the game is stored in this project directory.

FW        ?= framework
BUILD     ?= build
GAME_EXE  ?= orig.exe
APP_NAME  ?= DoomTheDarkAges
APP_DISPLAY ?= DOOM: The Dark Ages
APP_FILE  ?= DOOM The Dark Ages
BUNDLE_ID ?= org.mactech8.doomthedarkages
APP_CATEGORY ?= public.app-category.games
GAME_SRC  ?= src/game.c \
             src/native/MT8NativeFast.c \
             src/native/MT8NativeEngine.c \
             src/native/MT8EngineOverrides.c \
             src/native/MT8NativeEngineCompat.c
NATIVE    ?=
PATCHES   ?=

# The preserved checkpoint's AVX/EVEX translator and compatibility headers.
TRANSLATE = "$(PYTHON)" "$(FW)/win64/tools/mt8/recomp64.py"
EXTRA_GEN_CFLAGS ?= -O1 -fno-fast-math -ffp-contract=off -std=gnu11 \
                    -I"$(FW)/win64/runtime/mt8" -I"$(FW)/win64/tools/mt8"
EXTRA_CFLAGS ?= -I"$(FW)/win64/runtime/native" -I"$(FW)/win64/runtime/mt8" \
                -I"$(FW)/win64/tools/mt8" -I"$(CURDIR)/payload_lift"

-include modules.mk
# payload.mk is generated locally by scripts/build.sh once the Steam DRM payload has been dumped and translated:
#   GAME_SRC += PayloadAdopt.c payload_lift/code_0000.c ... payload_lift/tables.c
-include payload.mk
include $(FW)/win64/win64.mk

# Generated MT8 code (the Steam DRM payload lift) uses the same strict floating-point and GNU C settings as the main
# translated game.
$(BUILD)/game/payload_lift/%.o: CFLAGS += -O1 -fno-fast-math -ffp-contract=off -std=gnu11 -Wno-parentheses-equality

# `build` is the conventional project target; the framework's own target is `boot`.
build: $(BUILD)/boot
package: app

.PHONY: build package
