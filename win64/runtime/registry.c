// advapi32 registry emulation: a process-lifetime registry seeded from the host Steam client's registry.vdf,
// including the ActiveProcess values the Steam DRM payload reads to locate and validate the native Steam client.
#include "rt.h"
#include <ctype.h>
#include <signal.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define ERROR_FILE_NOT_FOUND 2
#define ERROR_INVALID_HANDLE 6
#define ERROR_ACCESS_DENIED 5
#define ERROR_MORE_DATA 234
#define ERROR_NO_MORE_ITEMS 259
// ---------------- advapi32: the registry ----------------
// A process-lifetime registry the guest can read and write (Steam.exe keeps its state here, including HKCU\Software\Valve\
// Steam\ActiveProcess that the game's Steam DRM payload and the Steam client library look for). It starts empty plus the
// host Steam client's registry.vdf values (read-only seed) and is saved to ~/Library/Application Support/MacTech8/registry.txt
// on RegFlushKey / RegCloseKey / exit so Steam's settings persist between runs. With MT8_STEAM_HOST the host-client
// ActiveProcess values are NOT synthesized: the co-resident Windows Steam creates them itself.
#include <ctype.h>
#include <signal.h>
#include <pthread.h>
#include <stdlib.h>
typedef struct { char *key; char *name; uint32_t type; uint8_t *data; uint32_t len; } RegVal;   // key and name lower-cased
static RegVal *rvals; static int nrvals, capvals;
static char **rkeysx; static int nrkeysx, caprk;   // explicitly created keys (lower-case paths), so empty keys exist
static pthread_mutex_t rg_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t reg_once = PTHREAD_ONCE_INIT;
static char reg_file[1024]; static int reg_dirty;
static char *lc(const char *s) { char *r = strdup(s); for (char *p = r; *p; p++) *p = (char)tolower((unsigned char)*p); return r; }
static RegVal *rv_find(const char *key, const char *name) {
    for (int i = 0; i < nrvals; i++) if (!strcmp(rvals[i].key, key) && !strcmp(rvals[i].name, name)) return &rvals[i];
    return NULL;
}
static void rv_set(const char *key, const char *name, uint32_t type, const void *data, uint32_t len) {   // caller holds rg_mu
    char *k = lc(key), *n = lc(name); RegVal *v = rv_find(k, n);
    if (!v) { if (nrvals == capvals) { capvals = capvals ? capvals * 2 : 64; rvals = realloc(rvals, capvals * sizeof *rvals); } v = &rvals[nrvals++]; v->key = k; v->name = n; v->data = NULL; }
    else { free(k); free(n); free(v->data); }
    v->type = type; v->len = len; v->data = malloc(len ? len : 1); memcpy(v->data, data, len); reg_dirty = 1;
}
static void rk_add(const char *path) {   // caller holds rg_mu
    char *p = lc(path); for (int i = 0; i < nrkeysx; i++) if (!strcmp(rkeysx[i], p)) { free(p); return; }
    if (nrkeysx == caprk) { caprk = caprk ? caprk * 2 : 32; rkeysx = realloc(rkeysx, caprk * sizeof *rkeysx); } rkeysx[nrkeysx++] = p; reg_dirty = 1;
}
static void rv_add_sz(const char *key, const char *name, const char *utf8) {   // REG_SZ stored as UTF-16LE with the terminator
    size_t n = strlen(utf8) + 1; uint16_t *w = malloc(n * 2); for (size_t i = 0; i < n; i++) w[i] = (unsigned char)utf8[i]; rv_set(key, name, 1, w, (uint32_t)(n * 2)); free(w);
}
static void rv_add_dw(const char *key, const char *name, uint32_t v) { rv_set(key, name, 4, &v, 4); }
static int reg_is_dword(const char *n) {
    static const char *d[] = { "pid", "steampid", "activeuser", "rate", "alreadyretriedofflinemode", "completedoobestage1", "startupmodetmpisvalid", "clientlaunchertype", NULL };
    for (int i = 0; d[i]; i++) if (!strcasecmp(n, d[i])) return 1;
    return 0;
}
static const char *vdf_tok(const char *p, char *out, size_t cap, int *kind) {
    while (*p && isspace((unsigned char)*p)) p++;
    if (!*p) { *kind = 0; return p; }
    if (*p == '{') { *kind = 2; return p + 1; }
    if (*p == '}') { *kind = 3; return p + 1; }
    if (*p == '"') { size_t n = 0; p++; while (*p && *p != '"') { if (*p == '\\' && p[1]) p++; if (n + 1 < cap) out[n++] = *p; p++; } out[n] = 0; if (*p) p++; *kind = 1; return p; }
    *kind = 0; return p;
}
static const char *vdf_walk(const char *p, const char *path) {
    char k[512], v[1024]; int kind;
    for (;;) {
        p = vdf_tok(p, k, sizeof k, &kind); if (kind == 0 || kind == 3) return p; if (kind != 1) continue;
        const char *q = vdf_tok(p, v, sizeof v, &kind);
        if (kind == 2) { char sub[1024]; snprintf(sub, sizeof sub, "%s%s%s", path, *path ? "\\" : "", k); rk_add(sub); p = vdf_walk(q, sub); }
        else if (kind == 1) { if (*path) { if (reg_is_dword(k)) rv_add_dw(path, k, (uint32_t)strtoul(v, NULL, 10)); else rv_add_sz(path, k, v); } p = q; }
        else return q;
    }
}
static void reg_save(void) {   // caller holds rg_mu
    if (!reg_dirty || !reg_file[0]) return;
    char tmp[1100]; snprintf(tmp, sizeof tmp, "%s.tmp", reg_file); FILE *f = fopen(tmp, "w"); if (!f) return;
    for (int i = 0; i < nrkeysx; i++) fprintf(f, "K\t%s\n", rkeysx[i]);
    for (int i = 0; i < nrvals; i++) { fprintf(f, "V\t%s\t%s\t%u\t", rvals[i].key, rvals[i].name, rvals[i].type); for (uint32_t j = 0; j < rvals[i].len; j++) fprintf(f, "%02x", rvals[i].data[j]); fputc('\n', f); }
    fclose(f); rename(tmp, reg_file); reg_dirty = 0;
}
static void reg_load(void) {
    FILE *f = fopen(reg_file, "r"); if (!f) return; char *line = NULL; size_t cap = 0;
    while (getline(&line, &cap, f) > 0) {
        size_t L = strlen(line); while (L && (line[L - 1] == '\n' || line[L - 1] == '\r')) line[--L] = 0;
        if (line[0] == 'K' && line[1] == '\t') rk_add(line + 2);
        else if (line[0] == 'V' && line[1] == '\t') {
            char *t[5]; int n = 0; char *p = line + 2; t[n++] = p; while (*p && n < 4) { if (*p == '\t') { *p = 0; t[n++] = p + 1; } p++; }
            if (n < 4) continue; uint32_t len = (uint32_t)(strlen(t[3]) / 2); uint8_t *d = malloc(len ? len : 1); for (uint32_t j = 0; j < len; j++) { unsigned v; sscanf(t[3] + 2 * j, "%2x", &v); d[j] = (uint8_t)v; }
            rv_set(t[0], t[1], (uint32_t)atoi(t[2]), d, len); free(d);
        }
    }
    free(line); fclose(f); reg_dirty = 0;
}

static void reg_atexit(void) { pthread_mutex_lock(&rg_mu); reg_save(); pthread_mutex_unlock(&rg_mu); }
static void reg_init(void) {
    const char *home = getenv("HOME") ? getenv("HOME") : "";
    snprintf(reg_file, sizeof reg_file, "%s/Library/Application Support/MacTech8/registry.txt", home);
    pthread_mutex_lock(&rg_mu);
    char path[1024];
    snprintf(path, sizeof path, "%s/Library/Application Support/Steam/registry.vdf", home);
    FILE *f = fopen(path, "rb");
    char *buf = NULL;
    if (f) {
        fseek(f, 0, SEEK_END);
        long n = ftell(f);
        fseek(f, 0, SEEK_SET);
        buf = calloc(1, (size_t)n + 1);
        if (buf && fread(buf, 1, (size_t)n, f) != (size_t)n)
            buf[0] = 0;
        fclose(f);
    }
    if (buf) {
        char k[256];
        int kind;
        const char *p = vdf_tok(buf, k, sizeof k, &kind);
        if (kind == 1) {
            p = vdf_tok(p, k, sizeof k, &kind);
            if (kind == 2)
                vdf_walk(p, "");
        }
    }
    free(buf);
    // The Steam DRM payload and the Steam client library look in HKCU\Software\Valve\Steam\ActiveProcess for the
    // running client and its native steamclient.dylib. Answer from the host Steam client's registry.vdf when its
    // SteamPID is alive (the same values the verified checkpoint runtime exposed).
    RegVal *sp = rv_find("hklm\\software\\valve\\steam", "steampid");
    uint32_t pid = sp && sp->len == 4 ? *(uint32_t *)sp->data : 0;
    if (pid && kill((pid_t)pid, 0) == 0) {
        char dll[1024];
        snprintf(dll, sizeof dll,
                 "%s/Library/Application Support/Steam/Steam.AppBundle/Steam/Contents/MacOS/steamclient.dylib", home);
        rv_add_dw("hkcu\\software\\valve\\steam\\activeprocess", "pid", pid);
        rv_add_sz("hkcu\\software\\valve\\steam\\activeprocess", "SteamClientDll", dll);
        rv_add_sz("hkcu\\software\\valve\\steam\\activeprocess", "SteamClientDll64", dll);
        char steam_path[1024];
        snprintf(steam_path, sizeof steam_path, "%s/Library/Application Support/Steam", home);
        rv_add_sz("hkcu\\software\\valve\\steam", "SteamPath", steam_path);
    }
    atexit(reg_atexit);
    pthread_mutex_unlock(&rg_mu);
}
static int reg_trace(void) { static int t = -1; if (t < 0) t = getenv("MT8_TRACE_REG") != NULL; return t; }
#define MAXKEYS 1024
static struct { int used; char path[300]; } rkeys[MAXKEYS];
static pthread_mutex_t rk_mu = PTHREAD_MUTEX_INITIALIZER;
static const char *root_name(uint64_t h) {
    if ((h >> 32) == 0xFFFFFFFFull) h &= 0xFFFFFFFFull;
    switch (h) { case 0x80000000ull: return "hkcr"; case 0x80000001ull: return "hkcu"; case 0x80000002ull: return "hklm"; case 0x80000003ull: return "hku"; }
    return NULL;
}
static int key_path_of(uint64_t h, char *out, size_t cap) {
    const char *r = root_name(h); if (r) { snprintf(out, cap, "%s", r); return 1; }
    if (h >= 0x7000 && h < 0x7000 + MAXKEYS * 4 && !(h & 3)) { pthread_mutex_lock(&rk_mu); int i = (int)((h - 0x7000) / 4), ok = rkeys[i].used; if (ok) snprintf(out, cap, "%s", rkeys[i].path); pthread_mutex_unlock(&rk_mu); return ok; }
    return 0;
}
static void norm_join(const char *base, const char *sub, char *out, size_t cap) {
    char t[700]; snprintf(t, sizeof t, "%s%s%s", base, sub && *sub ? "\\" : "", sub ? sub : ""); size_t n = 0;
    for (const char *p = t; *p && n + 1 < cap; p++) { char ch = *p == '/' ? '\\' : (char)tolower((unsigned char)*p); if (ch == '\\' && (n == 0 || out[n - 1] == '\\')) continue; out[n++] = ch; }
    while (n && out[n - 1] == '\\') n--; out[n] = 0;
    char *w = strstr(out, "\\wow6432node"); if (w && (w[12] == '\\' || !w[12])) memmove(w, w + 12, strlen(w + 12) + 1);
}
static int is_root(const char *p) { return !strcmp(p, "hkcr") || !strcmp(p, "hkcu") || !strcmp(p, "hklm") || !strcmp(p, "hku"); }
static int key_exists_locked(const char *path) {
    if (is_root(path)) return 1; size_t n = strlen(path);
    for (int i = 0; i < nrkeysx; i++) if (!strncmp(rkeysx[i], path, n) && (rkeysx[i][n] == 0 || rkeysx[i][n] == '\\')) return 1;
    for (int i = 0; i < nrvals; i++) if (!strncmp(rvals[i].key, path, n) && (rvals[i].key[n] == 0 || rvals[i].key[n] == '\\')) return 1;
    return 0;
}
static uint64_t key_handle_new(const char *path) {
    uint64_t h = 0; pthread_mutex_lock(&rk_mu);
    for (int i = 0; i < MAXKEYS; i++) if (!rkeys[i].used) { rkeys[i].used = 1; snprintf(rkeys[i].path, sizeof rkeys[i].path, "%s", path); h = 0x7000 + 4 * (uint64_t)i; break; }
    pthread_mutex_unlock(&rk_mu); return h;
}
// open / create. create: 0 open only, 1 create. *disp: 1 created new, 2 opened existing
static void reg_open_common(CPU *c, uint64_t hkey, const char *sub, uint64_t out, int create, uint64_t disp) {
    pthread_once(&reg_once, reg_init);
    char base[300], path[300];
    if (!key_path_of(hkey, base, sizeof base)) { if (out) wr64(out, 0); RET(ERROR_INVALID_HANDLE); return; }
    norm_join(base, sub, path, sizeof path);
    pthread_mutex_lock(&rg_mu);
    int ex = key_exists_locked(path);
    if (!ex && create) { rk_add(path); ex = 1; if (disp) wr32(disp, 1); } else if (disp) wr32(disp, 2);
    pthread_mutex_unlock(&rg_mu);
    if (reg_trace()) rt_log("[reg] %s %s -> %s\n", create ? "create" : "open", path, ex ? "ok" : "not found");
    if (!ex) { if (out) wr64(out, 0); RET(ERROR_FILE_NOT_FOUND); return; }
    uint64_t h = key_handle_new(path); if (!h) { if (out) wr64(out, 0); RET(8); return; }
    if (out) wr64(out, h); RET(0);
}
void I_advapi32_dll_RegOpenKeyExA(CPU *c) { reg_open_common(c, A0, A1 ? (const char *)PTR(A1) : "", AN(4), 0, 0); }
void I_advapi32_dll_RegOpenKeyExW(CPU *c) { char *s = A1 ? w16_to_utf8(PTR(A1)) : strdup(""); reg_open_common(c, A0, s, AN(4), 0, 0); free(s); }
void I_advapi32_dll_RegOpenKeyA(CPU *c) { reg_open_common(c, A0, A1 ? (const char *)PTR(A1) : "", A2, 0, 0); }
void I_advapi32_dll_RegCreateKeyA(CPU *c) { reg_open_common(c, A0, A1 ? (const char *)PTR(A1) : "", A2, 1, 0); }
void I_advapi32_dll_RegCreateKeyExA(CPU *c) { reg_open_common(c, A0, A1 ? (const char *)PTR(A1) : "", AN(7), 1, AN(8)); }
void I_advapi32_dll_RegCreateKeyExW(CPU *c) { char *s = A1 ? w16_to_utf8(PTR(A1)) : strdup(""); reg_open_common(c, A0, s, AN(7), 1, AN(8)); free(s); }
void I_advapi32_dll_RegCloseKey(CPU *c) {
    if (A0 >= 0x7000 && A0 < 0x7000 + MAXKEYS * 4 && !(A0 & 3)) { pthread_mutex_lock(&rk_mu); rkeys[(A0 - 0x7000) / 4].used = 0; pthread_mutex_unlock(&rk_mu); pthread_mutex_lock(&rg_mu); reg_save(); pthread_mutex_unlock(&rg_mu); RET(0); return; }
    RET(root_name(A0) ? 0 : ERROR_INVALID_HANDLE);
}
void I_advapi32_dll_RegFlushKey(CPU *c) { pthread_mutex_lock(&rg_mu); reg_save(); pthread_mutex_unlock(&rg_mu); RET(0); }
// string value conversion between the API's character width and the stored UTF-16
static uint32_t to_stored(int wide, uint32_t type, const void *in, uint32_t len, uint8_t **out) {
    if (wide || (type != 1 && type != 2 && type != 7)) { *out = malloc(len ? len : 1); memcpy(*out, in, len); return len; }
    uint16_t *w = malloc((len ? len : 1) * 2); for (uint32_t i = 0; i < len; i++) w[i] = ((const unsigned char *)in)[i]; *out = (uint8_t *)w; return len * 2;
}
static uint32_t from_stored(int wide, const RegVal *v, uint8_t *tmp, uint32_t cap) {   // converts into tmp (cap bytes); returns the needed size
    if (wide || (v->type != 1 && v->type != 2 && v->type != 7)) { if (v->len <= cap) memcpy(tmp, v->data, v->len); return v->len; }
    uint32_t n = v->len / 2; if (n <= cap) for (uint32_t i = 0; i < n; i++) { uint16_t w = ((uint16_t *)v->data)[i]; tmp[i] = w < 0x80 ? (uint8_t)w : '?'; } return n;
}
static char *name_arg(int wide, uint64_t p) { return p ? (wide ? w16_to_utf8(PTR(p)) : strdup(PTR(p))) : strdup(""); }
// RegQueryValueEx(hkey, name, reserved, *type, data, *cb)
static void reg_query(CPU *c, int wide) {
    pthread_once(&reg_once, reg_init);
    char kp[300]; if (!key_path_of(A0, kp, sizeof kp)) { RET(ERROR_INVALID_HANDLE); return; }
    char *nm = name_arg(wide, A1); char *ln = lc(nm); free(nm);
    uint64_t ptype = c->r9, pdata = AN(4), pcb = AN(5);
    pthread_mutex_lock(&rg_mu); RegVal *v = rv_find(kp, ln);
    if (reg_trace()) rt_log("[reg] query %s\\%s -> %s\n", kp, ln, v ? "found" : "not found");
    if (!v) { pthread_mutex_unlock(&rg_mu); free(ln); RET(ERROR_FILE_NOT_FOUND); return; }
    uint32_t have = pcb ? rd32(pcb) : 0; uint8_t *tmp = malloc(v->len * 2 + 4); uint32_t need = from_stored(wide, v, tmp, v->len * 2 + 4);
    if (ptype) wr32(ptype, v->type);
    uint32_t rc = 0;
    if (pdata) { if (!pcb) rc = 87; else if (have < need) rc = 234; else memcpy(PTR(pdata), tmp, need); }
    if (pcb && rc != 87) wr32(pcb, need);
    pthread_mutex_unlock(&rg_mu); free(tmp); free(ln); RET(rc);
}
void I_advapi32_dll_RegQueryValueExA(CPU *c) { reg_query(c, 0); }
void I_advapi32_dll_RegQueryValueExW(CPU *c) { reg_query(c, 1); }
// RegGetValueW(hkey, subkey, value, flags, *type, data, *cb): a query on an optional subkey (type restrictions are not enforced)
void I_advapi32_dll_RegGetValueW(CPU *c) {
    pthread_once(&reg_once, reg_init);
    char base[300], path[300]; if (!key_path_of(A0, base, sizeof base)) { RET(ERROR_INVALID_HANDLE); return; }
    char *sub = A1 ? w16_to_utf8(PTR(A1)) : strdup(""); norm_join(base, sub, path, sizeof path); free(sub);
    char *nm = A2 ? w16_to_utf8(PTR(A2)) : strdup(""); char *ln = lc(nm); free(nm);
    uint64_t ptype = AN(4), pdata = AN(5), pcb = AN(6);
    pthread_mutex_lock(&rg_mu); RegVal *v = rv_find(path, ln);
    if (!v) { pthread_mutex_unlock(&rg_mu); free(ln); RET(ERROR_FILE_NOT_FOUND); return; }
    uint32_t have = pcb ? rd32(pcb) : 0, need = v->len; if (ptype) wr32(ptype, v->type);
    uint32_t rc = 0; if (pdata) { if (have < need) rc = 234; else memcpy(PTR(pdata), v->data, need); } if (pcb) wr32(pcb, need);
    pthread_mutex_unlock(&rg_mu); free(ln); RET(rc);
}
// RegSetValueEx(hkey, name, reserved, type, data, cb)
static void reg_set(CPU *c, int wide) {
    pthread_once(&reg_once, reg_init);
    char kp[300]; if (!key_path_of(A0, kp, sizeof kp) || is_root(kp)) { RET(ERROR_INVALID_HANDLE); return; }
    char *nm = name_arg(wide, A1); uint32_t type = (uint32_t)c->r9; uint64_t pdata = AN(4); uint32_t cb = (uint32_t)AN(5);
    uint8_t *st = NULL; uint32_t sl = to_stored(wide, type, pdata ? PTR(pdata) : "", pdata ? cb : 0, &st);
    pthread_mutex_lock(&rg_mu); rv_set(kp, nm, type, st, sl); pthread_mutex_unlock(&rg_mu);
    if (reg_trace()) rt_log("[reg] set %s\\%s type=%u len=%u\n", kp, nm, type, sl);
    free(st); free(nm); RET(0);
}
void I_advapi32_dll_RegSetValueExA(CPU *c) { reg_set(c, 0); }
void I_advapi32_dll_RegSetValueExW(CPU *c) { reg_set(c, 1); }
static void reg_delete_value(CPU *c, int wide) {
    pthread_once(&reg_once, reg_init);
    char kp[300]; if (!key_path_of(A0, kp, sizeof kp)) { RET(ERROR_INVALID_HANDLE); return; }
    char *nm = name_arg(wide, A1); char *ln = lc(nm); free(nm); int found = 0;
    pthread_mutex_lock(&rg_mu); for (int i = 0; i < nrvals; i++) if (!strcmp(rvals[i].key, kp) && !strcmp(rvals[i].name, ln)) { free(rvals[i].key); free(rvals[i].name); free(rvals[i].data); rvals[i] = rvals[--nrvals]; found = 1; reg_dirty = 1; break; }
    pthread_mutex_unlock(&rg_mu); free(ln); RET(found ? 0 : ERROR_FILE_NOT_FOUND);
}
void I_advapi32_dll_RegDeleteValueA(CPU *c) { reg_delete_value(c, 0); }
void I_advapi32_dll_RegDeleteValueW(CPU *c) { reg_delete_value(c, 1); }
static void reg_delete_tree(CPU *c, const char *sub, int recurse_only_values) {
    char base[300], path[300]; if (!key_path_of(A0, base, sizeof base)) { RET(ERROR_INVALID_HANDLE); return; }
    norm_join(base, sub, path, sizeof path); size_t n = strlen(path); int found = 0;
    pthread_mutex_lock(&rg_mu);
    for (int i = 0; i < nrvals;) { if (!strncmp(rvals[i].key, path, n) && (rvals[i].key[n] == 0 || rvals[i].key[n] == '\\')) { free(rvals[i].key); free(rvals[i].name); free(rvals[i].data); rvals[i] = rvals[--nrvals]; found = 1; } else i++; }
    for (int i = 0; i < nrkeysx;) { if (!strncmp(rkeysx[i], path, n) && (rkeysx[i][n] == 0 || rkeysx[i][n] == '\\')) { free(rkeysx[i]); rkeysx[i] = rkeysx[--nrkeysx]; found = 1; } else i++; }
    reg_dirty = 1; pthread_mutex_unlock(&rg_mu); (void)recurse_only_values; RET(found ? 0 : ERROR_FILE_NOT_FOUND);
}
void I_advapi32_dll_RegDeleteTreeA(CPU *c) { reg_delete_tree(c, A1 ? (const char *)PTR(A1) : "", 0); }
void I_advapi32_dll_RegDeleteTreeW(CPU *c) { char *s = A1 ? w16_to_utf8(PTR(A1)) : strdup(""); reg_delete_tree(c, s, 0); free(s); }
void I_advapi32_dll_RegDeleteKeyA(CPU *c) { reg_delete_tree(c, A1 ? (const char *)PTR(A1) : "", 0); }
void I_advapi32_dll_RegDeleteKeyW(CPU *c) { char *s = A1 ? w16_to_utf8(PTR(A1)) : strdup(""); reg_delete_tree(c, s, 0); free(s); }
// enumeration: immediate subkeys / values of a key
static int child_keys(const char *path, char names[][128], int max) {   // caller holds rg_mu
    size_t n = strlen(path); int cnt = 0;
    #define CONSIDER(full) do { const char *f = (full); if (!strncmp(f, path, n) && f[n] == '\\') { const char *r = f + n + 1; size_t l = strcspn(r, "\\"); int dup = 0; for (int j = 0; j < cnt; j++) if (strlen(names[j]) == l && !strncmp(names[j], r, l)) dup = 1; if (!dup && cnt < max && l < 127) { memcpy(names[cnt], r, l); names[cnt][l] = 0; cnt++; } } } while (0)
    for (int i = 0; i < nrkeysx; i++) CONSIDER(rkeysx[i]);
    for (int i = 0; i < nrvals; i++) CONSIDER(rvals[i].key);
    return cnt;
}
static void reg_enum_key(CPU *c, int wide) {   // (hkey, index, name, *cchName, reserved, class, *cchClass, *lastwrite)
    pthread_once(&reg_once, reg_init);
    char kp[300]; if (!key_path_of(A0, kp, sizeof kp)) { RET(ERROR_INVALID_HANDLE); return; }
    static __thread char names[256][128]; pthread_mutex_lock(&rg_mu); int n = child_keys(kp, names, 256); pthread_mutex_unlock(&rg_mu);
    uint32_t idx = (uint32_t)A1; if (idx >= (uint32_t)n) { RET(259); return; }
    uint32_t l = (uint32_t)strlen(names[idx]); uint64_t pn = A2, pc = A3; if (rd32(pc) < l + 1) { RET(234); return; }
    if (wide) { for (uint32_t i = 0; i <= l; i++) wr16(pn + 2 * i, (uint16_t)(unsigned char)names[idx][i]); } else memcpy(PTR(pn), names[idx], l + 1);
    wr32(pc, l); RET(0);
}
void I_advapi32_dll_RegEnumKeyExA(CPU *c) { reg_enum_key(c, 0); }
void I_advapi32_dll_RegEnumKeyExW(CPU *c) { reg_enum_key(c, 1); }
void win32more_RegEnumValueW(CPU *c);   // the display monitor's EDID key (a runtime-private handle, win32_more.c)
static void reg_enum_value(CPU *c, int wide) {   // (hkey, index, name, *cchName, reserved, *type, data, *cbData)
    pthread_once(&reg_once, reg_init);
    char kp[300]; if (!key_path_of(A0, kp, sizeof kp)) { if (wide) { win32more_RegEnumValueW(c); return; } RET(ERROR_INVALID_HANDLE); return; }
    uint32_t want = (uint32_t)A1, seen = 0; pthread_mutex_lock(&rg_mu); RegVal *v = NULL;
    for (int i = 0; i < nrvals; i++) if (!strcmp(rvals[i].key, kp)) { if (seen == want) { v = &rvals[i]; break; } seen++; }
    if (!v) { pthread_mutex_unlock(&rg_mu); RET(259); return; }
    uint32_t l = (uint32_t)strlen(v->name); uint64_t pn = A2, pc = A3, ptype = AN(5), pdata = AN(6), pcb = AN(7); uint32_t rc = 0;
    if (rd32(pc) < l + 1) rc = 234; else { if (wide) { for (uint32_t i = 0; i <= l; i++) wr16(pn + 2 * i, (uint16_t)(unsigned char)v->name[i]); } else memcpy(PTR(pn), v->name, l + 1); wr32(pc, l); }
    if (!rc) { if (ptype) wr32(ptype, v->type); uint8_t *tmp = malloc(v->len * 2 + 4); uint32_t need = from_stored(wide, v, tmp, v->len * 2 + 4);
        if (pdata && pcb) { if (rd32(pcb) < need) rc = 234; else memcpy(PTR(pdata), tmp, need); } if (pcb) wr32(pcb, need); free(tmp); }
    pthread_mutex_unlock(&rg_mu); RET(rc);
}
void I_advapi32_dll_RegEnumValueA(CPU *c) { reg_enum_value(c, 0); }
void I_advapi32_dll_RegEnumValueW(CPU *c) { reg_enum_value(c, 1); }
// RegQueryInfoKey(key, class, *cchClass, reserved, *subkeys, *maxSubkeyLen, *maxClassLen, *values, *maxValueNameLen, *maxValueLen, *secDescLen, *lastWrite)
static void reg_query_info(CPU *c) {
    pthread_once(&reg_once, reg_init);
    char kp[300]; if (!key_path_of(A0, kp, sizeof kp)) { RET(ERROR_INVALID_HANDLE); return; }
    static __thread char names[256][128]; pthread_mutex_lock(&rg_mu); int nk = child_keys(kp, names, 256), nv = 0; uint32_t mk = 0, mvn = 0, mvl = 0;
    for (int i = 0; i < nk; i++) { uint32_t l = (uint32_t)strlen(names[i]); if (l > mk) mk = l; }
    for (int i = 0; i < nrvals; i++) if (!strcmp(rvals[i].key, kp)) { nv++; uint32_t l = (uint32_t)strlen(rvals[i].name); if (l > mvn) mvn = l; if (rvals[i].len > mvl) mvl = rvals[i].len; }
    pthread_mutex_unlock(&rg_mu);
    if (A2) wr32(A2, 0);
    if (AN(4)) wr32(AN(4), (uint32_t)nk); if (AN(5)) wr32(AN(5), mk); if (AN(6)) wr32(AN(6), 0); if (AN(7)) wr32(AN(7), (uint32_t)nv);
    if (AN(8)) wr32(AN(8), mvn); if (AN(9)) wr32(AN(9), mvl); if (AN(10)) wr32(AN(10), 0); if (AN(11)) wr64(AN(11), 0); RET(0);
}
void I_advapi32_dll_RegQueryInfoKeyA(CPU *c) { reg_query_info(c); }
void I_advapi32_dll_RegQueryInfoKeyW(CPU *c) { reg_query_info(c); }
