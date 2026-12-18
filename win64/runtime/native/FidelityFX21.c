// FidelityFX host shim for the native guest Metal 4 renderer.
//
// The retail engine imports amd_fidelityfx_loader_vk.dll!ffx*; guest calls
// arrive through FidelityFXGuest21.c. When the native guest driver is active,
// forward them to its temporal MetalFX bridge. Otherwise keep the historical
// renderer-dylib bridge (MT8_HISTORICAL_METAL4_LIBRARY) or its old error codes,
// so a project that does not select the native renderer sees no change.
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>

#include "renderer/MT8NativeGuestFFX.h"

typedef uint32_t (*FfxCreateFn)(uint64_t *handle, const void *desc, const void *callbacks);
typedef uint32_t (*FfxDestroyFn)(uint64_t *handle, const void *callbacks);
typedef uint32_t (*FfxQueryFn)(uint64_t *handle, void *desc);
typedef uint32_t (*FfxConfigureFn)(uint64_t *handle, void *desc);
typedef uint32_t (*FfxDispatchFn)(uint64_t *handle, void *desc);

typedef struct RendererFfx {
    void *handle;
    FfxCreateFn create;
    FfxDestroyFn destroy;
    FfxQueryFn query;
    FfxConfigureFn configure;
    FfxDispatchFn dispatch;
} RendererFfx;

static RendererFfx g_renderer_ffx;
static pthread_once_t g_renderer_ffx_once = PTHREAD_ONCE_INIT;

static void load_renderer_ffx(void) {
    const char *path = getenv("MT8_HISTORICAL_METAL4_LIBRARY");
    if (!path || !*path) {
        return;
    }
    void *handle = dlopen(path, RTLD_NOW | RTLD_NOLOAD);
    if (!handle) {
        handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    }
    if (!handle) {
        return;
    }
    g_renderer_ffx.handle = handle;
    g_renderer_ffx.create = (FfxCreateFn)dlsym(handle, "mt8_mvk_ffx_create");
    g_renderer_ffx.destroy = (FfxDestroyFn)dlsym(handle, "mt8_mvk_ffx_destroy");
    g_renderer_ffx.query = (FfxQueryFn)dlsym(handle, "mt8_mvk_ffx_query");
    g_renderer_ffx.configure = (FfxConfigureFn)dlsym(handle, "mt8_mvk_ffx_configure");
    g_renderer_ffx.dispatch = (FfxDispatchFn)dlsym(handle, "mt8_mvk_ffx_dispatch");
}

static RendererFfx *renderer_ffx(void) {
    pthread_once(&g_renderer_ffx_once, load_renderer_ffx);
    return &g_renderer_ffx;
}

uint32_t mt8_ffx_create(uint64_t *handle, void *device, void *callbacks) {
    if (mt8_native_guest_ffx_active()) {
        return mt8_native_guest_ffx_create(handle, device, callbacks);
    }
    RendererFfx *renderer = renderer_ffx();
    return renderer->create ? renderer->create(handle, device, callbacks) : 3;
}

uint32_t mt8_ffx_destroy(uint64_t *handle, void *callbacks) {
    if (mt8_native_guest_ffx_active()) {
        return mt8_native_guest_ffx_destroy(handle, callbacks);
    }
    RendererFfx *renderer = renderer_ffx();
    return renderer->destroy ? renderer->destroy(handle, callbacks) : 6;
}

uint32_t mt8_ffx_query(uint64_t *handle, void *desc) {
    if (mt8_native_guest_ffx_active()) {
        return mt8_native_guest_ffx_query(handle, desc);
    }
    RendererFfx *renderer = renderer_ffx();
    if (renderer->query) {
        return renderer->query(handle, desc);
    }
    // Legacy renderer: preserve the historical "no provider" result.
    return (handle && *handle) ? 6 : 2;
}

uint32_t mt8_ffx_configure(uint64_t *handle, void *desc) {
    if (mt8_native_guest_ffx_active()) {
        return mt8_native_guest_ffx_configure(handle, desc);
    }
    RendererFfx *renderer = renderer_ffx();
    return renderer->configure ? renderer->configure(handle, desc) : 6;
}

uint32_t mt8_ffx_dispatch(uint64_t *handle, void *desc) {
    if (mt8_native_guest_ffx_active()) {
        return mt8_native_guest_ffx_dispatch(handle, desc);
    }
    RendererFfx *renderer = renderer_ffx();
    return renderer->dispatch ? renderer->dispatch(handle, desc) : 6;
}
