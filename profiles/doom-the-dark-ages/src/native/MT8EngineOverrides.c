/* V14A158 engine hub entry overrides. The generated engine object is rebuilt
 * with the hub definitions renamed to mt8_orig_F_*; every caller resolves to these
 * wrappers, which bracket the original hub body with thread-local native capture-
 * context entry/exit. See MT8NativeEngine.c. */
#include "rt.h"
#include <stdio.h>
#include <string.h>
#include <stdatomic.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>

extern void mt8_engine_hub_enter(uint64_t hubId);
extern void mt8_engine_hub_leave(uint64_t hubId);

extern void mt8_orig_F_140b68ad0(CPU *c);
extern void mt8_orig_F_140b69390(CPU *c);
extern void mt8_orig_F_140b69c80(CPU *c);
extern void mt8_orig_F_140b6a500(CPU *c);
extern void mt8_orig_F_140b6df30(CPU *c);

void F_140b68ad0(CPU *c) {
    mt8_engine_hub_enter(0x140b68ad0ull);
    mt8_orig_F_140b68ad0(c);
    mt8_engine_hub_leave(0x140b68ad0ull);
}
void F_140b69390(CPU *c) {
    mt8_engine_hub_enter(0x140b69390ull);
    mt8_orig_F_140b69390(c);
    mt8_engine_hub_leave(0x140b69390ull);
}
void F_140b69c80(CPU *c) {
    mt8_engine_hub_enter(0x140b69c80ull);
    mt8_orig_F_140b69c80(c);
    mt8_engine_hub_leave(0x140b69c80ull);
}
void F_140b6a500(CPU *c) {
    mt8_engine_hub_enter(0x140b6a500ull);
    mt8_orig_F_140b6a500(c);
    mt8_engine_hub_leave(0x140b6a500ull);
}
void F_140b6df30(CPU *c) {
    mt8_engine_hub_enter(0x140b6df30ull);
    mt8_orig_F_140b6df30(c);
    mt8_engine_hub_leave(0x140b6df30ull);
}

/* Mac Tech 8 native expansion: Apple MetalFX presentation strings.
 *
 * Video settings text is stored in idDeclString objects; each decl keeps up to 32
 * localized sentence entries starting at decl+0x98 (entry stride 0x18, entry+0x00 points
 * to a string-pointer array, count at +0x08). A decl's full name is a C string pointer at
 * decl+0x08 ("ui/settings/video/render_upscaler_option_taa", ...). We rewrite every loaded
 * decl copy whose name is one of the upscaler/FSR rows/descriptions to honest MetalFX
 * wording across all loaded languages so the active UI language always matches. */
static int mt8_addr_readable(uint64_t p, uint64_t len) {
    if (p < 0x10000 || p > 0x7fffffffffffULL || !len) return 0;
    mach_vm_address_t ra = (mach_vm_address_t)p; mach_vm_size_t rs = 0;
    vm_region_basic_info_data_64_t info; mach_port_t obj = MACH_PORT_NULL;
    mach_msg_type_number_t ic = VM_REGION_BASIC_INFO_COUNT_64;
    if (mach_vm_region(mach_task_self(), &ra, &rs, VM_REGION_BASIC_INFO_64, (vm_region_info_t)&info, &ic, &obj) != KERN_SUCCESS) return 0;
    if (obj != MACH_PORT_NULL) mach_port_deallocate(mach_task_self(), obj);
    return (p >= ra && p + len <= ra + rs) ? 1 : 0;
}

/* Fault-safe guest memory helpers: the decl scan runs while engine worker threads keep
 * mutating heap regions, so never dereference guess pointers directly. mach_vm_read_overwrite
 * copies mapped bytes and fails cleanly instead of raising SIGBUS/SIGSEGV. */
static size_t mt8_safe_read(uint64_t addr, void *out, size_t len) {
    if (!out || !len || addr < 0x10000 || addr > 0x7fffffffffffULL) return 0;
    uint8_t *dst = (uint8_t *)out;
    size_t done = 0;
    while (done < len) {
        uint64_t cur = addr + done;
        size_t pageRem = (size_t)(0x1000 - (cur & 0xfffULL));
        size_t chunk = len - done;
        if (chunk > pageRem) chunk = pageRem;
        mach_vm_size_t got = 0;
        kern_return_t kr = mach_vm_read_overwrite(mach_task_self(), (mach_vm_address_t)cur, (mach_vm_size_t)chunk,
                                                  (mach_vm_address_t)(uintptr_t)(dst + done), &got);
        if (kr != KERN_SUCCESS || got == 0) break;
        done += (size_t)got;
        if (got < chunk) break;
    }
    return done;
}

static int mt8_safe_write64(uint64_t addr, uint64_t val) {
    if (addr < 0x10000 || addr > 0x7fffffffffffULL) return 0;
    kern_return_t kr = mach_vm_write(mach_task_self(), (mach_vm_address_t)addr, (vm_offset_t)(uintptr_t)&val, (mach_msg_type_number_t)sizeof val);
    return kr == KERN_SUCCESS ? 1 : 0;
}

static int mt8_read_cstr(uint64_t p, char *out, size_t cap) {
    if (!out || cap < 2 || p < 0x10000 || p > 0x7fffffffffffULL) return 0;
    size_t maxlen = cap - 1;
    if (maxlen > 255) maxlen = 255;
    char tmp[256];
    size_t got = mt8_safe_read(p, tmp, maxlen);
    if (!got) return 0;
    void *nul = memchr(tmp, 0, got);
    if (!nul) return 0;
    size_t n = (size_t)((char *)nul - tmp);
    memcpy(out, tmp, n); out[n] = 0;
    return 1;
}

static const char *mt8_upscaler_label_for_decl(const char *name) {
    if (!name) return NULL;
    if (!strcmp(name, "ui/settings/video/render_upscaler_option_taa")) return "Native rendering";
    if (!strcmp(name, "ui/settings/video/render_upscaler_option_fsr")) return "Apple MetalFX";
    if (!strcmp(name, "ui/settings/video/amd_fsr_mode_title")) return "MetalFX Quality";
    if (!strcmp(name, "ui/settings/video/amd_fsr_sharpness_title")) return "Upscaler Sharpness";
    if (!strcmp(name, "ui/settings/video/amd_fsr_frame_gen_title")) return "MetalFX Frame Generation";
    if (!strcmp(name, "ui/settings/video/amd_fsr_mode_desc")) return "Selects the Apple MetalFX temporal upscaling quality preset.";
    if (!strcmp(name, "ui/settings/video/amd_fsr_sharpness_desc")) return "Adjusts sharpness of the Apple MetalFX upscaled image.";
    if (!strcmp(name, "ui/settings/video/amd_fsr_frame_gen_desc")) return "Uses native Apple MetalFX frame interpolation to generate additional frames.";
    if (!strcmp(name, "ui/settings/video/render_upscaler_desc")) return "Selects Apple MetalFX temporal upscaling or native rendering.";
    if (!strcmp(name, "ui/settings/video/framegen_fsr")) return "MetalFX Frame Generation";
    if (!strcmp(name, "ghost/ui/settings/video/amdfsr_title")) return "MetalFX Quality";
    if (!strcmp(name, "ghost/ui/settings/video/amdfsr_desc")) return "Selects the Apple MetalFX temporal upscaling quality preset.";
    if (!strcmp(name, "ghost/ui/settings/video/amdfsr_sharpness_title")) return "Upscaler Sharpness";
    if (!strcmp(name, "ghost/ui/settings/video/amdfsr_sharpness_desc")) return "Adjusts sharpness of the Apple MetalFX upscaled image.";
    if (!strcmp(name, "ghost/ui/settings/video/upscaler_fsr")) return "Apple MetalFX";
    if (!strcmp(name, "ghost/ui/settings/video/upscaler_taa")) return "Native rendering";
    return NULL;
}

static int mt8_decl_set_label(uint64_t decl, const char *label) {
    if (!decl || decl < 0x10000 || !label) return 0;
    uint64_t list = 0;
    if (mt8_safe_read(decl + 0x98, &list, 8) != 8 || !list) return 0;
    int nentry = 0;
    for (int k = 0; k < 32; k++) {
        uint64_t entry[2] = { 0, 0 };
        if (mt8_safe_read(list + (uint64_t)k * 0x18, entry, 16) != 16) break;
        uint64_t arr = entry[0], cntcap = entry[1];
        uint32_t cnt = (uint32_t)cntcap;
        if (!arr || cnt == 0 || cnt > 16) break;
        int any = 0;
        for (uint32_t c = 0; c < cnt && c < 8; c++) {
            uint64_t sp = 0;
            if (mt8_safe_read(arr + (uint64_t)c * 8, &sp, 8) != 8 || !sp) continue;
            if (mt8_safe_write64(arr + (uint64_t)c * 8, (uint64_t)(uintptr_t)label)) any = 1;
        }
        if (!any) break;
        nentry++;
    }
    return nentry;
}

static uint64_t mt8_load64_le(const uint8_t *p) {
    uint64_t v; memcpy(&v, p, 8); return v;
}

static void mt8_decl_patch_all_once(void) {
    static int done = 0;
    if (done) return;
    done = 1;
    const uint64_t declVt = 0x143438cd8ULL;
    const size_t CHUNK = 1u << 20;
    uint8_t *buf = (uint8_t *)malloc(CHUNK + 0x200);
    if (!buf) return;
    mach_vm_address_t addr = 0x10000;
    unsigned long patched = 0, scannedRegions = 0;
    for (int guard = 0; guard < 500000; guard++) {
        mach_vm_address_t rs = 0; vm_region_basic_info_data_64_t info; mach_port_t obj = MACH_PORT_NULL;
        mach_msg_type_number_t ic = VM_REGION_BASIC_INFO_COUNT_64;
        kern_return_t kr = mach_vm_region(mach_task_self(), &addr, &rs, VM_REGION_BASIC_INFO_64, (vm_region_info_t)&info, &ic, &obj);
        if (obj != MACH_PORT_NULL) mach_port_deallocate(mach_task_self(), obj);
        if (kr != KERN_SUCCESS || !rs) break;
        mach_vm_address_t next = addr + rs;
        if ((info.protection & (VM_PROT_READ | VM_PROT_WRITE)) == (VM_PROT_READ | VM_PROT_WRITE) && rs >= 0x10000 && rs <= 0x80000000ULL) {
            scannedRegions++;
            uint64_t pos = (uint64_t)addr, end = (uint64_t)addr + rs;
            while (pos + 0xb0 <= end) {
                size_t remain = (size_t)(end - pos);
                size_t want = remain < CHUNK + 0x200 ? remain : CHUNK + 0x200;
                mach_vm_size_t got = 0;
                kern_return_t rkr = mach_vm_read_overwrite(mach_task_self(), (mach_vm_address_t)pos, (mach_vm_size_t)want,
                                                           (mach_vm_address_t)(uintptr_t)buf, &got);
                if (rkr != KERN_SUCCESS || got < 0xb0) {
                    size_t adv = got ? (size_t)got : (remain < 0x1000 ? remain : 0x1000);
                    if (adv < 0x1000) adv = remain < 0x1000 ? remain : 0x1000;
                    if (adv == 0) break;
                    pos += adv;
                    continue;
                }
                size_t g = (size_t)got;
                size_t scanMax = g > CHUNK ? CHUNK : g;
                size_t startOff = (size_t)((0x10 - (pos & 0xfULL)) & 0xfULL);
                for (size_t off = startOff; off < scanMax && off + 0xb0 <= g; off += 0x10) {
                    if (mt8_load64_le(buf + off) != declVt) continue;
                    uint64_t cand = pos + (uint64_t)off;
                    uint64_t namep = 0;
                    if (mt8_safe_read(cand + 8, &namep, 8) != 8 || !namep) continue;
                    char name[160];
                    if (!mt8_read_cstr(namep, name, sizeof name)) continue;
                    const char *rep = mt8_upscaler_label_for_decl(name);
                    if (!rep) continue;
                    if (mt8_decl_set_label(cand, rep) > 0) patched++;
                }
                if (g < want) {
                    pos += g;
                    pos = (pos + 0xfffULL) & ~0xfffULL;
                } else {
                    pos += scanMax > 0 ? scanMax : g;
                    if (g <= scanMax) pos = end;
                }
            }
        }
        if (next <= addr) break;
        addr = next;
    }
    free(buf);
    if (patched) fprintf(stderr, "[MT8-UI] Apple MetalFX settings labels applied (%lu decls, %lu regions)\n", patched, scannedRegions);
}

/* Localized-string fallback by 32-bit handle hash (h = h * 0x1f + byte, seed 0x5bd1e995). */
extern void mt8_orig_F_1421d7060(CPU *c);

static const char *mt8_metalfx_ui_label(uint32_t h) {
    switch (h) {
        case 0xbec97277u: return "Native rendering";   /* render_upscaler_option_taa */
        case 0xbec94028u: return "Apple MetalFX";      /* render_upscaler_option_fsr */
        case 0x160b81e3u: return "Apple MetalFX";
        case 0x160bb432u: return "Native rendering";
        case 0xaf38d237u: return "MetalFX Quality";    /* amd_fsr_mode_title */
        case 0x08b173bcu: return "MetalFX Frame Generation";
        case 0x310c413fu: return "Upscaler Sharpness";
        case 0xab639db3u: return "Apple MetalFX temporal upscaling or native rendering.";
        default: return NULL;
    }
}

void F_1421d7060(CPU *c) {
    uint32_t h = A0 ? rd32(A0) : 0;
    mt8_orig_F_1421d7060(c);
    const char *label = mt8_metalfx_ui_label(h);
    if (label) RET((uint64_t)(uintptr_t)label);
}

/* Upscaler dropdown filter: the platform-filtered engine list contains TAA=1, FSR=3 and
 * XeSS=4 (XeSS has no backend and crashes when chosen). Expose two entries:
 *   index 0: value 3 "Apple MetalFX"    (engine FSR slot -> native MTL4FXTemporalScaler)
 *   index 1: value 1 "Native rendering" (engine TAA slot)
 * Vector at model+0x438 (data, count, capacity); entries are 0x38 bytes, decl pointer at
 * +0x00 and numeric value at +0x20. */
extern void mt8_orig_F_141f796b0(CPU *c);

void F_141f796b0(CPU *c) {
    uint64_t self = A0;
    mt8_orig_F_141f796b0(c);
    if (!self) return;
    mt8_decl_patch_all_once();
    uint64_t data = rd64(self + 0x438);
    uint32_t count = (uint32_t)rd32(self + 0x440);
    if (!data || count < 2) return;
    int idx_taa = -1, idx_fsr = -1;
    for (uint32_t i = 0; i < count && i < 16; i++) {
        uint64_t it = data + (uint64_t)i * 0x38;
        uint64_t value = rd64(it + 0x20);
        if (value == 1) {
            mt8_decl_set_label(rd64(it), "Native rendering");
            if (idx_taa < 0) idx_taa = (int)i;
        } else if (value == 3) {
            mt8_decl_set_label(rd64(it), "Apple MetalFX");
            if (idx_fsr < 0) idx_fsr = (int)i;
        }
    }
    if (idx_taa < 0 || idx_fsr < 0) return;
    if (idx_fsr != 0) {
        unsigned char apple_item[0x38], native_item[0x38];
        memcpy(apple_item, (const void *)(uintptr_t)(data + (uint64_t)idx_fsr * 0x38), 0x38);
        memcpy(native_item, (const void *)(uintptr_t)(data + (uint64_t)idx_taa * 0x38), 0x38);
        memcpy((void *)(uintptr_t)data, apple_item, 0x38);
        memcpy((void *)(uintptr_t)(data + 0x38), native_item, 0x38);
    } else if (idx_taa != 1) {
        unsigned char native_item[0x38];
        memcpy(native_item, (const void *)(uintptr_t)(data + (uint64_t)idx_taa * 0x38), 0x38);
        memcpy((void *)(uintptr_t)(data + 0x38), native_item, 0x38);
    }
    wr32(self + 0x440, 2);
}

/* ---- Upscaler selection persistence -------------------------------------------------
 * Engine-native values are kept end to end: 3 = Apple MetalFX (engine FSR slot -> native
 * MetalFX temporal scaler) and 1 = Native rendering (engine TAA slot).
 *
 * Legacy profiles carry render_upscaler=1 (the engine default TAA slot). Without a per-user
 * native-choice marker, a stored 1 is treated as Apple MetalFX: the renderer working copy
 * is remapped 1 -> 3, the render view presents legacy 1 as 3, and if the UI datastore still
 * holds 1 when the setting checks run it is rewritten in place to 3. Once the datastore has
 * reported Apple MetalFX (3) and later reports 1 again, that is an explicit Native pick;
 * applying settings then writes the marker file and lets engine value 1 pass through as
 * native TAA. Subsequent launches read values literally (1 = Native, 3 = Apple MetalFX), so
 * both choices persist across restarts. */
static _Atomic int g_mt8Marker = -1;          /* -1 unknown, 0 absent, 1 present */
static _Atomic int g_mt8Saw3 = 0;             /* UI datastore reported stored 3 (Apple) */
static _Atomic int g_mt8UserPickedNative = 0;

static const char *mt8_choice_marker_path(char *buf, size_t cap) {
    const char *home = getenv("HOME");
    if (!home || !*home) return NULL;
    snprintf(buf, cap, "%s/Library/Application Support/MacTech8/.mt8_upscaler_native_choice", home);
    return buf;
}
static int mt8_marker_present(void) {
    int v = atomic_load(&g_mt8Marker);
    if (v >= 0) return v;
    char path[1024];
    v = 0;
    if (mt8_choice_marker_path(path, sizeof path)) {
        FILE *f = fopen(path, "r");
        if (f) { v = 1; fclose(f); }
    }
    atomic_store(&g_mt8Marker, v);
    return v;
}
static void mt8_marker_write(void) {
    if (atomic_load(&g_mt8Marker) == 1) return;
    char path[1024];
    if (!mt8_choice_marker_path(path, sizeof path)) return;
    FILE *f = fopen(path, "w");
    if (f) { fputs("native\n", f); fclose(f); atomic_store(&g_mt8Marker, 1); }
}

static int mt8_check_is_render_upscaler(uint64_t self) {
    uint64_t A = self ? rd64(self + 0x10) : 0;
    if (!A || !mt8_addr_readable(A + 8, 8)) return 0;
    uint64_t p = rd64(A + 8);
    if (!p || !mt8_addr_readable(p, 22)) return 0;
    const char *path = (const char *)(uintptr_t)p;
    return (memcmp(path, "video/render_upscaler", 21) == 0 && path[21] == 0) ? 1 : 0;
}

/* Rewrite the UI datastore value slot of video/render_upscaler (r14 = [A+0xe0], slot
 * pointer at r14+0x30) from fromVal to toVal. Returns the old value or -1. */
static int mt8_datastore_exchange(uint64_t A, uint32_t fromVal, uint32_t toVal) {
    if (!A || !mt8_addr_readable(A + 0xe0, 8)) return -1;
    uint64_t r14 = rd64(A + 0xe0);
    if (!r14 || !mt8_addr_readable(r14 + 0x30, 8)) return -1;
    uint64_t valp = rd64(r14 + 0x30);
    if (!valp || !mt8_addr_readable(valp, 4)) return -1;
    int old = (int)rd32(valp);
    if ((uint32_t)old == fromVal) wr32(valp, toVal);
    return old;
}

static int64_t mt8_upscaler_check_sync(uint64_t self, uint32_t actual) {
    if (mt8_marker_present()) return (int64_t)(actual == 5u ? 3u : actual);
    uint64_t A = self ? rd64(self + 0x10) : 0;
    if (actual == 5u) { mt8_datastore_exchange(A, 5u, 3u); return 3; }
    if (actual == 3u) {
        atomic_store(&g_mt8Saw3, 1);
        atomic_store(&g_mt8UserPickedNative, 0);
        return 3;
    }
    if (actual == 1u) {
        if (atomic_load(&g_mt8Saw3)) {
            /* Apple MetalFX was active and the datastore now reports 1: explicit pick. */
            atomic_store(&g_mt8UserPickedNative, 1);
            return 1;
        }
        mt8_datastore_exchange(A, 1u, 3u);
        atomic_store(&g_mt8Saw3, 1);
        return 3;
    }
    return (int64_t)actual;
}

static uint8_t mt8_eval_cmp(uint32_t op, int64_t a, int64_t b) {
    switch (op) {
        case 0: return a == b;
        case 1: return a < b;
        case 2: return a > b;
        case 3: return a <= b;
        case 4: return a >= b;
        case 5: return a != b;
        default: return 0;
    }
}

extern void mt8_orig_F_142801ec0(CPU *c);
extern void mt8_orig_F_141f700d0(CPU *c);

void F_142801ec0(CPU *c) {
    uint64_t self = A0, S = c->rsp;
    int is_up = mt8_check_is_render_upscaler(self);
    int have_up = 0; uint32_t op = 0; int64_t exp = 0, actual = 0;
    if (is_up && self && S) {
        have_up = 1; op = rd32(self + 0x18); exp = (int64_t)rd64(self + 0x20);
    }
    mt8_orig_F_142801ec0(c);
    if (have_up) {
        actual = (int64_t)rd64(S + 8);
        int64_t present = mt8_upscaler_check_sync(self, (uint32_t)actual);
        if (actual == 1 || actual == 3 || actual == 5) {
            uint8_t res = mt8_eval_cmp(op, present, exp);
            c->rax = ((uint64_t)exp & ~0xFFULL) | res;
        }
    }
}

void F_141f700d0(CPU *c) {
    uint64_t self = A0, S = c->rsp;
    int is_up = mt8_check_is_render_upscaler(self);
    int have_up = 0; uint32_t op = 0; int64_t exp = 0, actual = 0;
    if (is_up && self && S) {
        have_up = 1; op = rd32(self + 0x18); exp = (int64_t)(int32_t)rd32(self + 0x20);
    }
    mt8_orig_F_141f700d0(c);
    if (have_up) {
        actual = (int64_t)(int32_t)rd32(S + 8);
        int64_t present = mt8_upscaler_check_sync(self, (uint32_t)actual);
        if (actual == 1 || actual == 3 || actual == 5) {
            uint8_t res = mt8_eval_cmp(op, present, exp);
            c->rax = ((uint64_t)(uint32_t)exp & ~0xFFULL) | res;
        }
    }
}

extern void mt8_orig_F_140c4c3e0(CPU *c);
extern void mt8_native_guest_framegen_set_request(int on);

void F_140c4c3e0(CPU *c) {
    uint64_t settings = A0;
    if (!settings) { mt8_orig_F_140c4c3e0(c); return; }
    uint32_t stored_up = (uint32_t)rd32(settings + 0x3a8);
    int marker = mt8_marker_present();
    uint32_t eng_up = stored_up;
    /* Diagnostic launch override: MT8_FORCE_UPSCALER=1 boots Native rendering (TAA, no
     * MetalFX) and MT8_FORCE_UPSCALER=3 boots Apple MetalFX, without changing the stored
     * profile value. Unset keeps the normal persisted-selection behavior below. */
    const char *force_up_env = getenv("MT8_FORCE_UPSCALER");
    if (force_up_env && *force_up_env) {
        if (strcmp(force_up_env, "1") == 0 || strcmp(force_up_env, "native") == 0) {
            eng_up = 1u;
        } else if (strcmp(force_up_env, "3") == 0 || strcmp(force_up_env, "metalfx") == 0) {
            eng_up = 3u;
        }
    } else if (marker) {
        if (stored_up != 1u && stored_up != 3u) eng_up = 3u;
    } else if (stored_up == 1u) {
        if (atomic_load(&g_mt8UserPickedNative)) {
            mt8_marker_write(); /* explicit Native choice: persists across launches */
            eng_up = 1u;
        } else {
            eng_up = 3u;        /* legacy/default alias -> Apple MetalFX */
        }
    } else {
        eng_up = 3u;            /* 3 Apple MetalFX; unsupported legacy slots -> Apple */
    }
    if (eng_up != stored_up) wr32(settings + 0x3a8, eng_up);
    int32_t q = (int32_t)rd32(settings + 0x398);
    int32_t fg = (int32_t)rd32(settings + 0x39c);
    if (eng_up == 3u) {
        if (q < 0) { q = 2; wr32(settings + 0x398, (uint32_t)q); }   /* Balanced */
        if (fg < 0) { fg = 0; wr32(settings + 0x39c, (uint32_t)fg); } /* Off */
    }
    mt8_native_guest_framegen_set_request((eng_up == 3u && fg > 0) ? 1 : 0);
    mt8_orig_F_140c4c3e0(c);
}

/* Renderer upscale dispatch selector (view mode at A3+0x164: 1 TAA/native, 2 DLSS, 3 FFX,
 * 4 XeSS). Before the user has made an explicit Native choice (marker absent), a legacy
 * view still carrying 1 is presented as Apple MetalFX (3) so the FFX/MetalFX path is
 * created and dispatched; the stored field is restored afterwards. */
extern void mt8_orig_F_140bff6a0(CPU *c);

void F_140bff6a0(CPU *c) {
    uint64_t view = A3;
    uint32_t orig = 0, mapped = 0;
    if (view && mt8_addr_readable(view + 0x164, 4)) {
        orig = (uint32_t)rd32(view + 0x164);
        if (orig == 1u && !mt8_marker_present() && !atomic_load(&g_mt8UserPickedNative)) {
            mapped = 3u;
            wr32(view + 0x164, mapped);
        }
    }
    mt8_orig_F_140bff6a0(c);
    if (mapped != orig) wr32(view + 0x164, orig);
}

/* UI availability probe for asynchronous AMD frame generation. On this native Metal path the
 * engine's Vulkan-queue requirement probe is false, but the MetalFX frame generation row is
 * backed by the native MTL4FXFrameInterpolator implementation, so report the feature usable
 * to the prefab isEnabled command (the engine's own FFX FG scheduler still sees its original
 * queue-requirement flag and stays inactive). */
extern void mt8_orig_F_140b18b00(CPU *c);
void F_140b18b00(CPU *c) { mt8_orig_F_140b18b00(c); }

/* Prefab command UICommand_CheckIfMeetsQueueRequirementsForAsyncAMDFG: its virtual check
 * thunk tail-jumps to F_140b18b00. Both the helper and this thunk intentionally preserve
 * the engine's original result: forcing the queue requirement true enables the MetalFX
 * Frame Generation row on the Video page but reliably corrupts the UI heap during page
 * navigation (engine's unsupported async-AMDFG widget path). Native frame generation is
 * therefore enabled with the documented MT8_FRAME_GEN=1 diagnostic override until a safe
 * UI binding is validated, and the row stays greyed out on this platform. */
extern void mt8_orig_F_141d4bab0(CPU *c);
void F_141d4bab0(CPU *c) { mt8_orig_F_141d4bab0(c); }

