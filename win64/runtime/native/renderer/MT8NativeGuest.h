/* V14A168 native guest renderer mode selection and dispatch. */
#pragma once
#include <stdbool.h>
#include <stdint.h>
#include "cpu.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifdef HOST_IOS
/* The native Metal 4 guest driver is macOS-only; iOS builds keep the original Vulkan path. */
static inline bool mt8_native_guest_mode(void) { return false; }
static inline uint64_t mt8_native_guest_lookup(const char *name) { (void)name; return 0; }
static inline void mt8_native_guest_invoke(const char *name, CPU *c) { (void)name; (void)c; }
#else
/* True when the engine guest Vulkan ABI is served by the independent native
 * Metal 4 guest driver. In this mode historical MoltenVK loading is disabled
 * and unimplemented operations produce explicit diagnostics (no fallback). */
bool mt8_native_guest_mode(void);
/* Return a host-trampoline guest function address for an operation name, or 0. */
uint64_t mt8_native_guest_lookup(const char *name);
/* Invoke an operation by name for direct-import wrappers (slower path). */
void mt8_native_guest_invoke(const char *name, CPU *c);
#endif

#ifdef __cplusplus
}
#endif
