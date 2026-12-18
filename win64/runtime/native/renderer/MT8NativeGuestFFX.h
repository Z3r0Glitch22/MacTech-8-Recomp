/* Native guest driver hooks for FidelityFX host API (temporal MetalFX bridge),
 * native presentation screenshots, and runtime snapshot requests. */
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifdef HOST_IOS
/* The native Metal 4 guest driver is macOS-only; iOS builds keep the original Vulkan path. */
static inline int mt8_native_guest_ffx_active(void) { return 0; }
static inline uint32_t mt8_native_guest_ffx_create(uint64_t *handle, const void *desc, const void *callbacks) {
    (void)handle; (void)desc; (void)callbacks; return 3;
}
static inline uint32_t mt8_native_guest_ffx_destroy(uint64_t *handle, const void *callbacks) {
    (void)handle; (void)callbacks; return 6;
}
static inline uint32_t mt8_native_guest_ffx_query(uint64_t *handle, void *desc) {
    (void)handle; (void)desc; return 2;
}
static inline uint32_t mt8_native_guest_ffx_configure(uint64_t *handle, void *desc) {
    (void)handle; (void)desc; return 6;
}
static inline uint32_t mt8_native_guest_ffx_dispatch(uint64_t *handle, void *desc) {
    (void)handle; (void)desc; return 6;
}
static inline int mt8_native_guest_request_screenshot(const char *path) { (void)path; return 0; }
static inline int mt8_native_guest_snapshot_request(void) { return 0; }
#else
int mt8_native_guest_ffx_active(void);
uint32_t mt8_native_guest_ffx_create(uint64_t *handle, const void *desc, const void *alloc_callbacks);
uint32_t mt8_native_guest_ffx_destroy(uint64_t *handle, const void *alloc_callbacks);
uint32_t mt8_native_guest_ffx_query(uint64_t *handle, void *desc);
uint32_t mt8_native_guest_ffx_configure(uint64_t *handle, void *desc);
uint32_t mt8_native_guest_ffx_dispatch(uint64_t *handle, void *desc);

int mt8_native_guest_request_screenshot(const char *path);
int mt8_native_guest_snapshot_request(void);
#endif

#ifdef __cplusplus
}
#endif
