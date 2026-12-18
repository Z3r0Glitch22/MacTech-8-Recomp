# Mac Tech 8

Experimental native Apple Silicon porting research for **DOOM: The Dark Ages (id Tech 8)**, building on NightSightProductions' Recomp-Framework.

![DOOM Slayer — development capture](assets/screenshots/IMG_0667.png)

## Project goals

- Native ARM64 execution on macOS through ahead-of-time recompilation.
- A native Metal 4 rendering path, including hardware-accelerated ray tracing.
- Improved CPU submission efficiency, shader translation and resource management.
- A reproducible path toward playable performance on Apple Silicon.

## Development status

This branch is an experimental development branch, not a finished game port. The `mactech8-native-50fps` branch name identifies a performance-oriented development track; it is not a verified end-to-end gameplay benchmark. Native ARM64 Steam integration, including account authentication, game ownership verification and executable validation, is reported complete in the current development build. No public release or installation procedure is claimed here.

The primary development target is Apple Silicon macOS. Players must supply their own legally obtained game files. This is an independent, unofficial project and is not affiliated with id Software, Bethesda or Valve.

## Development captures

![DOOM: The Dark Ages title screen](assets/screenshots/IMG_2672.jpeg)

*Photograph of the title screen showing 51 FPS at the time of capture; not a gameplay benchmark.*

![In-game rendering capture](assets/screenshots/IMG_2671.jpeg)

*In-game development capture. Performance varies by scene and build.*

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
