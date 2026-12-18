# Mac Tech 8

Native Apple Silicon recompilation of **DOOM: The Dark Ages (id Tech 8)**, built on NightSightProductions' Recomp-Framework.

![DOOM Slayer — development capture](assets/screenshots/IMG_0667.png)

## Features

- Native ARM64 ahead-of-time recompilation.
- Native Metal 4 rendering and hardware ray tracing.
- Native Steam authentication, ownership checks and executable validation.
- MetalFX temporal upscaling and Apple Silicon-specific optimizations.

## Performance

Developer-reported results on an Apple M4 Pro with 24 GB unified memory:

| Milestone | Observed performance |
| --- | ---: |
| Early native gameplay | 4 FPS |
| Renderer and submission optimizations | 27–34 FPS |
| Recent native gameplay | 48–50 FPS |
| Balanced upscaling | 53–54 FPS |

Results vary by scene, settings and build. These are development measurements, not independent full-game benchmarks. The target is sustained 60 rendered FPS; experimental runs that skip required acceleration-structure updates are excluded.

## Public beta and roadmap

**Public beta is now available!** Download the latest release from [GitHub Releases](https://github.com/Z3r0Glitch22/MacTech-8-Recomp/releases). This is an experimental, playable build; performance and compatibility may vary.

- Further performance and stability improvements.
- HDR, variable-rate shading and native MetalFX frame generation.
- Enhanced controller and Force Touch trackpad haptics.

Requires an Apple Silicon Mac, a legitimately owned Steam copy of the game, and [NotProton](https://github.com/NotProtonNot/NotProton) for the current Steam integration. NotProton is a required dependency, not an optional compatibility layer. Broader hardware compatibility is not yet established. This is an unofficial project, unaffiliated with id Software, Bethesda or Valve.

[Releases](https://github.com/Z3r0Glitch22/MacTech-8-Recomp/releases) · [Issues](https://github.com/Z3r0Glitch22/MacTech-8-Recomp/issues)

## Development captures

![DOOM: The Dark Ages title screen](assets/screenshots/IMG_2672.jpeg)

*Title screen — 51 FPS observed.*

![In-game rendering capture](assets/screenshots/IMG_2671.jpeg)

*Gameplay development capture.*

## Upstream framework

This project builds on [NightSightProductions/Recomp-Framework](https://github.com/NightSightProductions/Recomp-Framework), an ahead-of-time recompilation framework for bringing games to Apple Silicon. Its original documentation remains useful for understanding the inherited tooling:

- [Getting started](docs/getting-started.md)
- [SDK documentation](docs/sdk.md)
- [Architecture](docs/how-it-works.md)
- [Diagnostics](docs/diagnostics.md)
- [Steam integration](docs/steam-play.md)

These upstream guides are not a verified installation guide for Mac Tech 8.

## Thanks

Recomp-Framework stands on the work of these projects:

- [Capstone](https://www.capstone-engine.org) decodes the games' machine code, and
  [LIEF](https://lief.re) reads their executables
- [Mesa](https://mesa3d.org)'s [KosmicKrisp](https://docs.mesa3d.org/drivers/kosmickrisp.html) runs Vulkan on Metal
- [DXMT](https://github.com/3Shain/dxmt) runs Direct3D 11 on Metal, built with [LLVM](https://llvm.org)
- [DXVK](https://github.com/doitsujin/dxvk) runs Direct3D 9 games' rendering on Vulkan, and
  [dxbc-spirv](https://github.com/doitsujin/dxbc-spirv) and [SPIRV-Cross](https://github.com/KhronosGroup/SPIRV-Cross)
  turn their shaders into Metal for native renderers
- [FFmpeg](https://ffmpeg.org) decodes the games' videos
- [Dear ImGui](https://github.com/ocornut/imgui) and [SDL](https://libsdl.org) make Recomp Studio, with the Roboto
  and Cousine fonts
- The [Vulkan headers](https://github.com/KhronosGroup/Vulkan-Headers) (Khronos) and
  [stb_vorbis](https://github.com/nothings/stb) (Sean Barrett)
- [NotProton](https://github.com/NotProtonNot/NotProton) switches on Steam Play for Mac, which NSR uses
- yoshisuga's iOS port of DOOM, the start of the iOS KosmicKrisp build

## License

Recomp-Framework is NightSightProductions' own tool, and MIT licensed: see [LICENSE](LICENSE). The projects above
keep their own licences: the Vulkan headers (Apache-2.0 or MIT) and stb_vorbis (public domain or MIT) are bundled,
Mesa is MIT, and DXMT (LGPL 2.1) ships as separate libraries in the apps that use it.
