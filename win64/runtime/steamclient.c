// Native bridge for steamclient64.dll. The Steam DRM payload (and Valve's SteamAPI_Init logic) loads the client library
// named in HKCU\Software\Valve\Steam\ActiveProcess\SteamClientDll64 and talks to it through CreateInterface and C++
// interface objects. On this host that library is the real native steamclient.dylib: it is dlopen'ed, and every
// interface object it hands out is wrapped in a guest object whose vtable slots forward the call (Win64 argument
// registers -> AAPCS64) to the native object's own vtable. Interface-returning slots (ISteamClient::GetISteam*) wrap
// their results the same way. Nothing is answered locally: the real client decides ownership and identity.
#include "rt.h"
#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#define NSLOT 64
static void *sc_lib;
static void *(*sc_create)(const char *, int *);
static void (*sc_release_tls)(int);
static uint64_t sc_module;       // header image of Valve's signed Windows steamclient64.dll: the module the DRM verifier reads
static char sc_winpath[520];     // Windows path GetModuleFileName reports for that module
static uint64_t sc_create_addr;  // host-function address GetProcAddress returns for CreateInterface
static int sc_trace(void) { static int t = -1; if (t < 0) t = getenv("MT8_TRACE_STEAMCLIENT") != NULL; return t; }
typedef uint64_t (*nfn)(void *, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
// proxy object: [0] guest vtable, [1] native object, [2] interface name (strdup)
typedef struct { uint64_t vt, native; const char *name; } Proxy;
static uint64_t wrap_native(void *nat, const char *name);
// ISteamClient (any version) slots that return an interface pointer; the interface version is arg index given.
static int returns_iface(const char *owner, int slot, int *verarg) {
    if (strncmp(owner, "SteamClient", 11)) return 0;
    switch (slot) {   // GetISteamUser(5) Server(6) Friends(8) Utils(9) Matchmaking(10) MMServers(11) Generic(12) UserStats(13) GameServerStats(14) Apps(15) Networking(16) RemoteStorage(17) Screenshots(18) GameSearch(19)...
    case 9:
        *verarg = 2; return 1;   // GetISteamUtils(hSteamPipe, pchVersion): two arguments in every client version
    case 5: case 6: case 8: case 10: case 11: case 12: case 13: case 14: case 15: case 16: case 17: case 18: case 19: case 20: case 21: case 22: case 23: case 24:
        *verarg = 3; return 1;   // (hSteamUser, hSteamPipe, pchVersion): version is the fourth Windows argument
    }
    return 0;
}
static void sc_call(CPU *c, int slot) {
    Proxy *p = PTR(A0);
    void *nat = PTR(p->native);
    void **vt = *(void ***)nat;
    int dump_ticket = !strcmp(p->name, "STEAMAPPTICKET_INTERFACE_VERSION001") && slot == 0 && getenv("MT8_DUMP_TICKET");
    uint64_t arg1 = A1, arg2 = A2, arg3 = A3;
    uint64_t out4 = AN(4), out5 = AN(5), out6 = AN(6), out7 = AN(7);
    uint64_t id_before = 0;
    int dump_id = !strcmp(p->name, "SteamUser017") && slot == 2 && getenv("MT8_TRACE_TICKET");
    if (dump_id) id_before = arg1 ? rd64(arg1) : 0;
    uint64_t r = ((nfn)vt[slot])(nat, A1, A2, A3, AN(4), AN(5), AN(6), AN(7));
    // ISteamUser::GetSteamID in the Windows interface returns CSteamID through the caller's output pointer (the
    // payload reads *(CSteamID*)rdx); the native arm64 implementation returns it in x0. Mirror the Windows contract
    // with the genuine value the client just produced.
    if (!strncmp(p->name, "SteamUser", 9) && slot == 2 && arg1 && r) wr64(arg1, r);
    if (dump_ticket) {
        rt_log("[ticket] GetAppOwnershipTicketData(app=%u buf=%llx cb=%llu) -> %llu; out sizes %u %u %u %u\n",
               (unsigned)arg1, (unsigned long long)arg2, (unsigned long long)arg3, (unsigned long long)r,
               (unsigned)rd32(out4), (unsigned)rd32(out5), (unsigned)rd32(out6), (unsigned)rd32(out7));
        const char *path = getenv("MT8_DUMP_TICKET");
        if (path && *path && arg2 && r && r < 0x4000) {
            FILE *f = fopen(path, "wb");
            if (f) { fwrite(PTR(arg2), 1, (size_t)r, f); fclose(f); rt_log("[ticket] wrote %llu bytes to %s\n", (unsigned long long)r, path); }
        }
    }
    if (dump_id) rt_log("[ticket] SteamUser017::GetSteamID -> %llx; *(%llx) before=%llx after=%llx\n",
                        (unsigned long long)r, (unsigned long long)arg1, (unsigned long long)id_before,
                        (unsigned long long)(arg1 ? rd64(arg1) : 0));
    int va;
    if (returns_iface(p->name, slot, &va) && r) {
        const char *ver = (const char *)PTR(va == 3 ? A3 : A2);   // GetISteamXxx(...[, hSteamUser], hSteamPipe, pchVersion)
        if (ver) r = wrap_native((void *)r, strdup(ver));
    }
    if (sc_trace()) rt_log("[steamclient] %s::slot %d -> %llx\n", p->name, slot, (unsigned long long)r);
    RET(r);
}
static void sc_t0(CPU *c) { sc_call(c, 0); }
static void sc_t1(CPU *c) { sc_call(c, 1); }
static void sc_t2(CPU *c) { sc_call(c, 2); }
static void sc_t3(CPU *c) { sc_call(c, 3); }
static void sc_t4(CPU *c) { sc_call(c, 4); }
static void sc_t5(CPU *c) { sc_call(c, 5); }
static void sc_t6(CPU *c) { sc_call(c, 6); }
static void sc_t7(CPU *c) { sc_call(c, 7); }
static void sc_t8(CPU *c) { sc_call(c, 8); }
static void sc_t9(CPU *c) { sc_call(c, 9); }
static void sc_t10(CPU *c) { sc_call(c, 10); }
static void sc_t11(CPU *c) { sc_call(c, 11); }
static void sc_t12(CPU *c) { sc_call(c, 12); }
static void sc_t13(CPU *c) { sc_call(c, 13); }
static void sc_t14(CPU *c) { sc_call(c, 14); }
static void sc_t15(CPU *c) { sc_call(c, 15); }
static void sc_t16(CPU *c) { sc_call(c, 16); }
static void sc_t17(CPU *c) { sc_call(c, 17); }
static void sc_t18(CPU *c) { sc_call(c, 18); }
static void sc_t19(CPU *c) { sc_call(c, 19); }
static void sc_t20(CPU *c) { sc_call(c, 20); }
static void sc_t21(CPU *c) { sc_call(c, 21); }
static void sc_t22(CPU *c) { sc_call(c, 22); }
static void sc_t23(CPU *c) { sc_call(c, 23); }
static void sc_t24(CPU *c) { sc_call(c, 24); }
static void sc_t25(CPU *c) { sc_call(c, 25); }
static void sc_t26(CPU *c) { sc_call(c, 26); }
static void sc_t27(CPU *c) { sc_call(c, 27); }
static void sc_t28(CPU *c) { sc_call(c, 28); }
static void sc_t29(CPU *c) { sc_call(c, 29); }
static void sc_t30(CPU *c) { sc_call(c, 30); }
static void sc_t31(CPU *c) { sc_call(c, 31); }
static void sc_t32(CPU *c) { sc_call(c, 32); }
static void sc_t33(CPU *c) { sc_call(c, 33); }
static void sc_t34(CPU *c) { sc_call(c, 34); }
static void sc_t35(CPU *c) { sc_call(c, 35); }
static void sc_t36(CPU *c) { sc_call(c, 36); }
static void sc_t37(CPU *c) { sc_call(c, 37); }
static void sc_t38(CPU *c) { sc_call(c, 38); }
static void sc_t39(CPU *c) { sc_call(c, 39); }
static void sc_t40(CPU *c) { sc_call(c, 40); }
static void sc_t41(CPU *c) { sc_call(c, 41); }
static void sc_t42(CPU *c) { sc_call(c, 42); }
static void sc_t43(CPU *c) { sc_call(c, 43); }
static void sc_t44(CPU *c) { sc_call(c, 44); }
static void sc_t45(CPU *c) { sc_call(c, 45); }
static void sc_t46(CPU *c) { sc_call(c, 46); }
static void sc_t47(CPU *c) { sc_call(c, 47); }
static void sc_t48(CPU *c) { sc_call(c, 48); }
static void sc_t49(CPU *c) { sc_call(c, 49); }
static void sc_t50(CPU *c) { sc_call(c, 50); }
static void sc_t51(CPU *c) { sc_call(c, 51); }
static void sc_t52(CPU *c) { sc_call(c, 52); }
static void sc_t53(CPU *c) { sc_call(c, 53); }
static void sc_t54(CPU *c) { sc_call(c, 54); }
static void sc_t55(CPU *c) { sc_call(c, 55); }
static void sc_t56(CPU *c) { sc_call(c, 56); }
static void sc_t57(CPU *c) { sc_call(c, 57); }
static void sc_t58(CPU *c) { sc_call(c, 58); }
static void sc_t59(CPU *c) { sc_call(c, 59); }
static void sc_t60(CPU *c) { sc_call(c, 60); }
static void sc_t61(CPU *c) { sc_call(c, 61); }
static void sc_t62(CPU *c) { sc_call(c, 62); }
static void sc_t63(CPU *c) { sc_call(c, 63); }
static gfn sc_fns[NSLOT] = { sc_t0, sc_t1, sc_t2, sc_t3, sc_t4, sc_t5, sc_t6, sc_t7, sc_t8, sc_t9, sc_t10, sc_t11, sc_t12, sc_t13, sc_t14, sc_t15, sc_t16, sc_t17, sc_t18, sc_t19, sc_t20, sc_t21, sc_t22, sc_t23, sc_t24, sc_t25, sc_t26, sc_t27, sc_t28, sc_t29, sc_t30, sc_t31, sc_t32, sc_t33, sc_t34, sc_t35, sc_t36, sc_t37, sc_t38, sc_t39, sc_t40, sc_t41, sc_t42, sc_t43, sc_t44, sc_t45, sc_t46, sc_t47, sc_t48, sc_t49, sc_t50, sc_t51, sc_t52, sc_t53, sc_t54, sc_t55, sc_t56, sc_t57, sc_t58, sc_t59, sc_t60, sc_t61, sc_t62, sc_t63 };
static uint64_t wrap_native(void *nat, const char *name) {
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    static struct { void *nat; const char *name; uint64_t obj; } cache[256]; static int n;
    pthread_mutex_lock(&mu);
    for (int i = 0; i < n; i++) if (cache[i].nat == nat && !strcmp(cache[i].name, name)) { uint64_t o = cache[i].obj; pthread_mutex_unlock(&mu); return o; }
    uint64_t *vt = calloc(NSLOT, 8);
    for (int s = 0; s < NSLOT; s++) { char *nm = malloc(64); snprintf(nm, 64, "%s#%d", name, s); vt[s] = rt_host_fn(sc_fns[s], nm); }
    Proxy *p = calloc(1, sizeof *p); p->vt = G(vt); p->native = (uint64_t)(uintptr_t)nat; p->name = name;
    if (n < 256) { cache[n].nat = nat; cache[n].name = name; cache[n].obj = G(p); n++; }
    pthread_mutex_unlock(&mu);
    return G(p);
}
// CreateInterface(const char *name, int *returnCode)
static void sc_CreateInterface(CPU *c) {
    int rc = 0; const char *nm = PTR(A0);
    void *nat = sc_create ? sc_create(nm, &rc) : NULL;
    if (sc_trace()) rt_log("[steamclient] CreateInterface(%s) -> %p rc=%d\n", nm, nat, rc);
    if (A1) wr32(A1, (uint32_t)rc);
    RET(nat ? wrap_native(nat, strdup(nm)) : 0);
}
static void sc_ReleaseTLS(CPU *c) { if (sc_release_tls) sc_release_tls((int)A0); RET(0); }
// Valve's Steam DRM payload validates the file behind the module that exports CreateInterface: it looks for the
// "VLV" block carried by Valve-signed Windows binaries. A Mach-O (the native steamclient.dylib) has none, and the
// game's SteamStub-wrapped exe has none either. The interfaces here are served by the genuine native client, so the
// module identity names the genuine Windows client that Steam for Mac ships under legacycompat/: that file is read
// from disk and verified by Valve's own code, and this image only carries its headers (with ImageBase relocated).
static const char *sc_client64_host(void) {
    static char p[PATH_MAX]; static int init;
    if (!init) {
        init = 1;
        const char *e = getenv("MT8_STEAM_CLIENT64_HOST");
        if (e && *e) snprintf(p, sizeof p, "%s", e);
        else snprintf(p, sizeof p, "%s/Library/Application Support/Steam/Steam.AppBundle/Steam/Contents/MacOS/legacycompat/steamclient64.dll",
                      getenv("HOME") ? getenv("HOME") : "");
    }
    return p;
}
static int sc_identity_image(void) {
    if (sc_module) return 1;
    const char *host = sc_client64_host();
    FILE *f = fopen(host, "rb");
    if (!f) { rt_log("[steamclient] identity file missing: %s\n", host); return 0; }
    unsigned char hdr[0x1000]; size_t got = fread(hdr, 1, sizeof hdr, f); fclose(f);
    if (got < 0x100 || hdr[0] != 'M' || hdr[1] != 'Z') { rt_log("[steamclient] identity file is not a PE: %s\n", host); return 0; }
    uint32_t lfanew = *(uint32_t *)(hdr + 0x3c);
    if (lfanew < 0x40 || lfanew + 0x60 > got) return 0;
    uint16_t magic = *(uint16_t *)(hdr + lfanew + 0x18);
    if (magic != 0x20b && magic != 0x10b) return 0;
    uint32_t hsize = *(uint32_t *)(hdr + lfanew + 0x18 + 0x3c);   // SizeOfHeaders
    if (hsize < 0x200 || hsize > got) hsize = (uint32_t)got;
    size_t alloc = ((size_t)hsize + 0xfff) & ~(size_t)0xfff;
    void *p = mmap(NULL, alloc, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (p == MAP_FAILED) { rt_log("[steamclient] identity mmap failed\n"); return 0; }
    memcpy(p, hdr, hsize);
    uintptr_t base = (uintptr_t)p;
    if (magic == 0x20b) *(uint64_t *)((unsigned char *)p + lfanew + 0x18 + 0x18) = (uint64_t)base;
    else *(uint32_t *)((unsigned char *)p + lfanew + 0x18 + 0x1c) = (uint32_t)base;
    mprotect(p, alloc, PROT_READ);
    sc_module = (uint64_t)base;
    const char *win = getenv("MT8_STEAM_CLIENT64_WIN");
    snprintf(sc_winpath, sizeof sc_winpath, "%s", win && *win ? win : "C:\\Program Files (x86)\\Steam\\steamclient64.dll");
    rt_log("[steamclient] module identity %p (headers of %s)\n", p, host);
    return 1;
}
uint64_t rt_steamclient_load(const char *path) {
    if (!sc_lib) {
        sc_lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!sc_lib) { rt_log("[steamclient] dlopen(%s) failed: %s\n", path, dlerror()); return 0; }
        sc_create = (void *(*)(const char *, int *))dlsym(sc_lib, "CreateInterface");
        sc_release_tls = (void (*)(int))dlsym(sc_lib, "Steam_ReleaseThreadLocalMemory");
        rt_log("[steamclient] loaded native client (CreateInterface %s)\n", sc_create ? "found" : "MISSING");
    }
    if (!sc_create) return 0;
    if (!sc_identity_image()) return 0;   // fail closed: Valve's verifier needs a genuine client file to inspect
    if (!sc_create_addr) sc_create_addr = rt_host_fn(sc_CreateInterface, "steamclient!CreateInterface");
    return sc_module;
}
uint64_t rt_steamclient_proc(uint64_t h, const char *name) {
    if (!sc_module || h != sc_module) return 0;
    if (!strcmp(name, "CreateInterface")) return sc_create_addr;
    if (!strcmp(name, "Steam_ReleaseThreadLocalMemory") && sc_release_tls) return rt_host_fn(sc_ReleaseTLS, "steamclient!Steam_ReleaseThreadLocalMemory");
    return 0;
}
int rt_is_steamclient_handle(uint64_t h) { return sc_module && h == sc_module; }
uint64_t rt_steamclient_loaded(void) { return sc_module && sc_create ? sc_module : 0; }
uint64_t rt_steamclient_fn_module(uint64_t fn) { return sc_create_addr && fn == sc_create_addr ? sc_module : 0; }
uint64_t rt_steamclient_module(void) { return sc_module; }
const char *rt_steamclient_path(void) { return sc_winpath; }
