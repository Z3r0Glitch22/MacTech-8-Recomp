/*
 * V14A163/V14A165 native ARM64 engine function replacements (Objective B/D).
 *
 * F_14217fe50: hot 4x4 matrix multiply (measured 60 exclusive samples in the
 * V162 retail sample, ~0.85% of active CPU; descendant of the F_142188030
 * frame-logic chain). See V14A163 report.
 *
 * F_14217eb10 (V14A165): top exclusive engine function in the V162 retail
 * profile (222 self samples, 3.15% of active CPU; descendant of F_142188030).
 * The generated x86-translated body transforms four input vectors through a
 * 4x4 matrix, compares lanes against constant masks (selected by r9 low byte)
 * and reduces to a 6-bit clip/test mask written as one byte to [r8] with a
 * boolean in rax. This native ARM64 C/NEON implementation performs the same
 * operations in the same order (identical float multiply/add ordering,
 * identical shuffle/compare/AND/OR semantics, same guest memory reads of
 * input vectors and constant vectors, same rcx/rax/rsp/r10/r11 results),
 * without loading/saving all 16 XMM registers or guest stack spills. Guest
 * XMM6-15 callee-saved state is left untouched. Selectable fallback:
 * MT8_NATIVE_FAST_FUNCS=0 calls the original translated functions (renamed
 * mt8_orig_F_* in the rebuilt chunks).
 */
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include "rt.h"

extern void mt8_orig_F_14217fe50(CPU *c);
extern void mt8_orig_F_14217eb10(CPU *c);

static int mt8_fast_enabled = 1;
__attribute__((constructor)) static void mt8_fast_env_init(void) {
    const char *v = getenv("MT8_NATIVE_FAST_FUNCS");
    mt8_fast_enabled = (!v || !*v || v[0] != '0') ? 1 : 0;
}
static inline __attribute__((always_inline)) int mt8_fast_funcs_enabled(void) {
    return __builtin_expect(mt8_fast_enabled != 0, 1);
}

static inline v4f mt8_splat4(float x) {
    return (v4f){x, x, x, x};
}

/* Aligned fast-path guest vector accesses without the per-access alignment
 * test; callers guarantee (address & 7) == 0. The batch transforms issue
 * these loads in a contiguous group followed by one acquire fence (the same
 * TSO load-before-store ordering rdx()'s aligned path provides per access);
 * stores keep per-half release ordering via RT_FP_ST_ORDER like wrx(). */
#if RT_TSO
static inline __attribute__((always_inline)) XMM mt8_rdx_relaxed(uint64_t a) {
    XMM v;
    v.q[0] = __atomic_load_n((uint64_t *)(uintptr_t)a, __ATOMIC_RELAXED);
    v.q[1] = __atomic_load_n((uint64_t *)(uintptr_t)(a + 8), __ATOMIC_RELAXED);
    return v;
}
static inline __attribute__((always_inline)) void mt8_wrx_aligned(uint64_t a, XMM v) {
    __atomic_store_n((uint64_t *)(uintptr_t)a, v.q[0], RT_FP_ST_ORDER);
    __atomic_store_n((uint64_t *)(uintptr_t)(a + 8), v.q[1], RT_FP_ST_ORDER);
}
#else
static inline __attribute__((always_inline)) XMM mt8_rdx_relaxed(uint64_t a) {
    XMM v; memcpy(&v, (const void *)(uintptr_t)a, 16); return v;
}
static inline __attribute__((always_inline)) void mt8_wrx_aligned(uint64_t a, XMM v) {
    memcpy((void *)(uintptr_t)a, &v, 16);
}
#endif


/* Pure memory-in/memory-out core of the V14A163 F_14217fe50 replacement.
 * It touches no CPU state, so F_140c088e0 can invoke it directly without the
 * 16-GPR/16-XMM guest-state sync the translated call sequence performed. */
static __attribute__((noinline)) void mt8_fe50_core(uint64_t A, uint64_t B, uint64_t O) {
    XMM a0, a1, a2, a3, b0, b1, b2, b3;
    const int aligned = ((A | B | O) & 7u) == 0;
    if (__builtin_expect(aligned, 1)) {
        /* Grouped relaxed loads + single acquire fence before the release
         * stores preserves rdx()/wrx() TSO ordering on the aligned path. */
        a0 = mt8_rdx_relaxed(A + 0x00ull);
        a1 = mt8_rdx_relaxed(A + 0x10ull);
        a2 = mt8_rdx_relaxed(A + 0x20ull);
        a3 = mt8_rdx_relaxed(A + 0x30ull);
        b0 = mt8_rdx_relaxed(B + 0x00ull);
        b1 = mt8_rdx_relaxed(B + 0x10ull);
        b2 = mt8_rdx_relaxed(B + 0x20ull);
        b3 = mt8_rdx_relaxed(B + 0x30ull);
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
    } else {
        a0 = rdx(A + 0x00ull);
        a1 = rdx(A + 0x10ull);
        a2 = rdx(A + 0x20ull);
        a3 = rdx(A + 0x30ull);
        b0 = rdx(B + 0x00ull);
        b1 = rdx(B + 0x10ull);
        b2 = rdx(B + 0x20ull);
        b3 = rdx(B + 0x30ull);
    }
    const v4f v0 = b0.vf, v1 = b1.vf, v2 = b2.vf, v3 = b3.vf;

    /* Exact operand order from the translated function: each output row is a
     * linear combination of B's rows, with the two initial products added in
     * the original (a.y*b1 + a.x*b0) or (a.x*b0 + a.y*b1) order, then +z*b2,
     * then +w*b3. -ffp-contract=off preserves separate multiply/add rounding. */
    v4f r0 = (mt8_splat4(a0.f[1]) * v1) + (mt8_splat4(a0.f[0]) * v0);
    r0 = r0 + (mt8_splat4(a0.f[2]) * v2);
    r0 = r0 + (mt8_splat4(a0.f[3]) * v3);

    v4f r1 = (mt8_splat4(a1.f[1]) * v1) + (mt8_splat4(a1.f[0]) * v0);
    r1 = r1 + (mt8_splat4(a1.f[2]) * v2);
    r1 = r1 + (mt8_splat4(a1.f[3]) * v3);

    v4f r2 = (mt8_splat4(a2.f[1]) * v1) + (mt8_splat4(a2.f[0]) * v0);
    r2 = r2 + (mt8_splat4(a2.f[2]) * v2);
    r2 = r2 + (mt8_splat4(a2.f[3]) * v3);

    v4f r3 = (mt8_splat4(a3.f[0]) * v0) + (mt8_splat4(a3.f[1]) * v1);
    r3 = r3 + (mt8_splat4(a3.f[2]) * v2);
    r3 = r3 + (mt8_splat4(a3.f[3]) * v3);

    XMM o0, o1, o2, o3;
    o0.vf = r0; o1.vf = r1; o2.vf = r2; o3.vf = r3;
    if (__builtin_expect(aligned, 1)) {
        mt8_wrx_aligned(O + 0x00ull, o0);
        mt8_wrx_aligned(O + 0x10ull, o1);
        mt8_wrx_aligned(O + 0x20ull, o2);
        mt8_wrx_aligned(O + 0x30ull, o3);
    } else {
        wrx(O + 0x00ull, o0);
        wrx(O + 0x10ull, o1);
        wrx(O + 0x20ull, o2);
        wrx(O + 0x30ull, o3);
    }
}

void F_14217fe50(CPU *c) {
    static int s_reported = 0;
    if (!mt8_fast_funcs_enabled()) {
        if (!s_reported && getenv("MT8_NATIVE_FAST_STATS") && getenv("MT8_NATIVE_FAST_STATS")[0] == '1') {
            s_reported = 1; fprintf(stderr, "[MT8-NATIVE-FAST] F_14217fe50 native=0 fallback=orig\n");
        }
        mt8_orig_F_14217fe50(c);
        return;
    }
    if (!s_reported) {
        s_reported = 1;
        const char *sv = getenv("MT8_NATIVE_FAST_STATS");
        if (sv && sv[0] == '1' && sv[1] == '\0') {
            fprintf(stderr, "[MT8-NATIVE-FAST] F_14217fe50 native=1 arm64_neon=1 fallback_env=MT8_NATIVE_FAST_FUNCS\n");
        }
    }
    const uint64_t old_rsp = C.rsp;
    mt8_fe50_core(C.rcx, C.rdx, C.r8);
    C.rax = old_rsp;
    C.rsp = old_rsp + 8ull;
    C.r11 = old_rsp;
}


/* V14A165 native ARM64/NEON replacement for F_14217eb10. */
static __attribute__((noinline)) uint32_t mt8_eb10_core(uint64_t rcx, uint64_t rdxp,
                                                        uint64_t r8, uint64_t sel) {
    XMM X_0 = {0}, X_1 = {0}, X_2 = {0}, X_3 = {0}, X_4 = {0}, X_5 = {0}, X_6 = {0}, X_7 = {0};
    XMM X_8 = {0}, X_9 = {0}, X_10 = {0}, X_11 = {0}, X_12 = {0}, X_13 = {0}, X_14 = {0}, X_15 = {0};
    XMM X_spill0 = {0}, X_spill10 = {0};
    /* Selection vector and comparison masks are read-only engine constants:
     * plain 16-byte loads (rdcx) match the original SSE loads and avoid
     * 2x acquire-half loads + alignment tests per constant vector. */
    const XMM sel_v = rdcx(sel);

    /* The translated body assembled six consecutive 32-bit input floats at
     * rdxp[0..5] with overlapping movss/movhps-style 8-byte loads. Only those
     * six lanes survive the shuffle chain, so load them directly as aligned
     * 32-bit acquire loads (identical values and ordering; avoids the
     * unaligned 64-bit fence path taken whenever rdxp is 8-byte aligned).
     * A single alignment test hoists the per-load check; the unaligned
     * fallback keeps the exact rdf() fence semantics. */
    float m0, m4, m8, m12, m16, m20;
    if (__builtin_expect((rdxp & 7u) == 0, 1)) {
        /* One acquire fence after three 64-bit loads is equivalent to
         * per-load acquire ordering for these read-only inputs and matches
         * the rdx() aligned/un-aligned TSO fence convention at lower cost. */
        const uint64_t *p64 = (const uint64_t *)(uintptr_t)rdxp;
        const uint64_t w0 = __atomic_load_n(&p64[0], __ATOMIC_RELAXED);
        const uint64_t w1 = __atomic_load_n(&p64[1], __ATOMIC_RELAXED);
        const uint64_t w2 = __atomic_load_n(&p64[2], __ATOMIC_RELAXED);
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        uint32_t u0 = (uint32_t)w0, u1 = (uint32_t)(w0 >> 32);
        uint32_t u2 = (uint32_t)w1, u3 = (uint32_t)(w1 >> 32);
        uint32_t u4 = (uint32_t)w2, u5 = (uint32_t)(w2 >> 32);
        memcpy(&m0, &u0, 4); memcpy(&m4, &u1, 4); memcpy(&m8, &u2, 4);
        memcpy(&m12, &u3, 4); memcpy(&m16, &u4, 4); memcpy(&m20, &u5, 4);
    } else {
        m0 = rdf(rdxp); m4 = rdf(rdxp + 0x4ull); m8 = rdf(rdxp + 0x8ull);
        m12 = rdf(rdxp + 0xcull); m16 = rdf(rdxp + 0x10ull); m20 = rdf(rdxp + 0x14ull);
    }
    if (__builtin_expect((rcx & 7u) == 0, 1)) {
        X_10 = mt8_rdx_relaxed(rcx);
        X_12 = mt8_rdx_relaxed(rcx + 0x10ull);
        X_14 = mt8_rdx_relaxed(rcx + 0x20ull);
        X_15 = mt8_rdx_relaxed(rcx + 0x30ull);
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
    } else {
        X_10 = rdx(rcx);
        X_12 = rdx(rcx + 0x10ull);
        X_14 = rdx(rcx + 0x20ull);
        X_15 = rdx(rcx + 0x30ull);
    }
    XMM row3_lane2;
    { XMM s_ = X_15; s_.vu = __builtin_shufflevector(s_.vu, s_.vu, 2, 2, 2, 2); row3_lane2 = s_; }
    X_8.vf = mt8_splat4(m8);
    { XMM s_ = X_10; s_.vu = __builtin_shufflevector(s_.vu, s_.vu, 0, 0, 0, 0); X_7 = s_; }
    { XMM s_ = X_12; s_.vu = __builtin_shufflevector(s_.vu, s_.vu, 0, 0, 0, 0); X_9 = s_; }
    X_0.vf = (v4f){m0, m12, m4, m16};
    X_5.vf = (v4f){m0, m12, m0, m12};
    X_6.vf = (v4f){m4, m4, m16, m16};
    X_spill0.vf = mt8_splat4(m20);
    { XMM b = X_5, a = X_7; a.vf = a.vf * b.vf; X_7 = a; }
    { XMM b = X_5, a = X_9; a.vf = a.vf * b.vf; X_9 = a; }
    { XMM s_ = X_12; s_.vu = __builtin_shufflevector(s_.vu, s_.vu, 3, 3, 3, 3); X_2 = s_; }
    { XMM s_ = X_15; s_.vu = __builtin_shufflevector(s_.vu, s_.vu, 0, 0, 0, 0); X_13 = s_; }
    { XMM b = X_5, a = X_13; a.vf = a.vf * b.vf; X_13 = a; }
    { XMM s_ = X_15; s_.vu = __builtin_shufflevector(s_.vu, s_.vu, 3, 3, 3, 3); X_4 = s_; }
    { XMM b = X_2, a = X_9; a.vf = a.vf + b.vf; X_9 = a; }
    { XMM s_ = X_10; s_.vu = __builtin_shufflevector(s_.vu, s_.vu, 3, 3, 3, 3); X_1 = s_; }
    { XMM b = X_4, a = X_13; a.vf = a.vf + b.vf; X_13 = a; }
    { XMM s_ = X_10; s_.vu = __builtin_shufflevector(s_.vu, s_.vu, 1, 1, 1, 1); X_0 = s_; }
    { XMM b = X_1, a = X_7; a.vf = a.vf + b.vf; X_7 = a; }
    { XMM b = X_6, a = X_0; a.vf = a.vf * b.vf; X_0 = a; }
    { XMM s_ = X_14; s_.vu = __builtin_shufflevector(s_.vu, s_.vu, 3, 3, 3, 3); X_3 = s_; }
    { XMM s_ = X_14; s_.vu = __builtin_shufflevector(s_.vu, s_.vu, 0, 0, 0, 0); X_11 = s_; }
    { XMM b = X_5, a = X_11; a.vf = a.vf * b.vf; X_11 = a; }
    { XMM b = X_0, a = X_7; a.vf = a.vf + b.vf; X_7 = a; }
    { XMM s_ = X_12; s_.vu = __builtin_shufflevector(s_.vu, s_.vu, 2, 2, 2, 2); X_5 = s_; }
    { XMM s_ = X_12; s_.vu = __builtin_shufflevector(s_.vu, s_.vu, 1, 1, 1, 1); X_0 = s_; }
    { XMM b = X_6, a = X_0; a.vf = a.vf * b.vf; X_0 = a; }
    { XMM b = X_3, a = X_11; a.vf = a.vf + b.vf; X_11 = a; }
    { XMM s_ = X_14; s_.vu = __builtin_shufflevector(s_.vu, s_.vu, 2, 2, 2, 2); X_12 = s_; }
    X_3 = X_5;
    X_spill10 = X_12;
    { XMM b = X_8, a = X_3; a.vf = a.vf * b.vf; X_3 = a; }
    { XMM b = X_0, a = X_9; a.vf = a.vf + b.vf; X_9 = a; }
    { XMM b = X_8, a = X_12; a.vf = a.vf * b.vf; X_12 = a; }
    { XMM s_ = X_14; s_.vu = __builtin_shufflevector(s_.vu, s_.vu, 1, 1, 1, 1); X_0 = s_; }
    { XMM b = X_6, a = X_0; a.vf = a.vf * b.vf; X_0 = a; }
    { XMM b = X_9, a = X_3; a.vf = a.vf + b.vf; X_3 = a; }
    { XMM b = X_0, a = X_11; a.vf = a.vf + b.vf; X_11 = a; }
    { XMM s_ = X_15; s_.vu = __builtin_shufflevector(s_.vu, s_.vu, 1, 1, 1, 1); X_0 = s_; }
    { XMM b = X_6, a = X_0; a.vf = a.vf * b.vf; X_0 = a; }
    { XMM s_ = X_10; s_.vu = __builtin_shufflevector(s_.vu, s_.vu, 2, 2, 2, 2); X_15 = s_; }
    X_6 = X_15;
    { XMM b = X_8, a = X_6; a.vf = a.vf * b.vf; X_6 = a; }
    { XMM b = X_11, a = X_12; a.vf = a.vf + b.vf; X_12 = a; }
    { XMM b = X_0, a = X_13; a.vf = a.vf + b.vf; X_13 = a; }
    { XMM b = X_7, a = X_6; a.vf = a.vf + b.vf; X_6 = a; }
    X_14 = row3_lane2;
    X_0 = X_spill0;
    X_10 = X_14;
    { XMM b = X_8, a = X_10; a.vf = a.vf * b.vf; X_10 = a; }
    { XMM b = X_0, a = X_15; a.vf = a.vf * b.vf; X_15 = a; }
    { XMM b = X_0, a = X_5; a.vf = a.vf * b.vf; X_5 = a; }
    { XMM b = X_13, a = X_10; a.vf = a.vf + b.vf; X_10 = a; }
    { XMM b = X_7, a = X_15; a.vf = a.vf + b.vf; X_15 = a; }
    { XMM b = X_9, a = X_5; a.vf = a.vf + b.vf; X_5 = a; }
    X_7 = X_spill10;
    X_1 = X_10;
    { XMM b = sel_v, a = X_1; a.vf = a.vf * b.vf; X_1 = a; }
    { XMM b = X_0, a = X_7; a.vf = a.vf * b.vf; X_7 = a; }
    { XMM b = X_0, a = X_14; a.vf = a.vf * b.vf; X_14 = a; }
    X_0 = X_1;
    { XMM s_ = X_6, d_ = X_1; v4f a = d_.vf, b = s_.vf; d_.vi = (v4i)(a < b); X_1 = d_; }
    { XMM s_ = X_3, d_ = X_0; v4f a = d_.vf, b = s_.vf; d_.vi = (v4i)(a < b); X_0 = d_; }
    { XMM b = X_11, a = X_7; a.vf = a.vf + b.vf; X_7 = a; }
    { XMM b = X_13, a = X_14; a.vf = a.vf + b.vf; X_14 = a; }
    { XMM s_ = X_10, d_ = X_6; v4f a = d_.vf, b = s_.vf; d_.vi = (v4i)(a < b); X_6 = d_; }
    { XMM s_ = X_10, d_ = X_3; v4f a = d_.vf, b = s_.vf; d_.vi = (v4i)(a < b); X_3 = d_; }
    X_2 = X_14;
    { XMM b = sel_v, a = X_2; a.vf = a.vf * b.vf; X_2 = a; }
    X_4 = X_2;
    { XMM s_ = X_5, d_ = X_4; v4f a = d_.vf, b = s_.vf; d_.vi = (v4i)(a < b); X_4 = d_; }
    { XMM b = X_0, a = X_4; a.vq = a.vq | b.vq; X_4 = a; }
    X_0 = rdcx(0x143986100ull);
    { XMM b = rdcx(0x14aa5c5e0ull), a = X_4; a.vq = a.vq & b.vq; X_4 = a; }
    { XMM s_ = X_15, d_ = X_2; v4f a = d_.vf, b = s_.vf; d_.vi = (v4i)(a < b); X_2 = d_; }
    { XMM b = X_1, a = X_2; a.vq = a.vq | b.vq; X_2 = a; }
    X_1 = X_0;
    { XMM b = rdcx(0x14aa5c5c0ull), a = X_2; a.vq = a.vq & b.vq; X_2 = a; }
    { XMM s_ = X_7, d_ = X_1; v4f a = d_.vf, b = s_.vf; d_.vi = (v4i)(a < b); X_1 = d_; }
    { XMM s_ = X_12, d_ = X_0; v4f a = d_.vf, b = s_.vf; d_.vi = (v4i)(a < b); X_0 = d_; }
    { XMM b = X_0, a = X_1; a.vq = a.vq | b.vq; X_1 = a; }
    { XMM b = rdcx(0x14aa5c600ull), a = X_1; a.vq = a.vq & b.vq; X_1 = a; }
    { XMM s_ = X_14, d_ = X_15; v4f a = d_.vf, b = s_.vf; d_.vi = (v4i)(a < b); X_15 = d_; }
    { XMM s_ = X_14, d_ = X_7; v4f a = d_.vf, b = s_.vf; d_.vi = (v4i)(a < b); X_7 = d_; }
    { XMM s_ = X_14, d_ = X_5; v4f a = d_.vf, b = s_.vf; d_.vi = (v4i)(a < b); X_5 = d_; }
    { XMM b = X_6, a = X_15; a.vq = a.vq | b.vq; X_15 = a; }
    { XMM b = rdcx(0x14aa5c5d0ull), a = X_15; a.vq = a.vq & b.vq; X_15 = a; }
    { XMM b = X_3, a = X_5; a.vq = a.vq | b.vq; X_5 = a; }
    { XMM b = rdcx(0x14aa5c5f0ull), a = X_5; a.vq = a.vq & b.vq; X_5 = a; }
    { XMM b = X_15, a = X_2; a.vq = a.vq | b.vq; X_2 = a; }
    { XMM b = X_5, a = X_4; a.vq = a.vq | b.vq; X_4 = a; }
    { XMM b = X_2, a = X_4; a.vq = a.vq | b.vq; X_4 = a; }
    { XMM s_ = X_10, d_ = X_12; v4f a = d_.vf, b = s_.vf; d_.vi = (v4i)(a < b); X_12 = d_; }
    { XMM b = X_12, a = X_7; a.vq = a.vq | b.vq; X_7 = a; }
    { XMM b = rdcx(0x14aa5c610ull), a = X_7; a.vq = a.vq & b.vq; X_7 = a; }
    { XMM b = X_7, a = X_1; a.vq = a.vq | b.vq; X_1 = a; }
    { XMM b = X_1, a = X_4; a.vq = a.vq | b.vq; X_4 = a; }
    { XMM s_ = X_4; s_.vu = __builtin_shufflevector(s_.vu, s_.vu, 2, 3, 0, 1); X_1 = s_; }
    { XMM b = X_4, a = X_1; a.vq = a.vq | b.vq; X_1 = a; }
    { XMM s_ = X_1; s_.vu = __builtin_shufflevector(s_.vu, s_.vu, 1, 0, 1, 0); X_0 = s_; }
    { XMM b = X_1, a = X_0; a.vq = a.vq | b.vq; X_0 = a; }
    const uint32_t mask = X_0.u[0];
    wr8(r8, (uint8_t)((uint8_t)mask ^ 0x3fu));
    return mask;
}

void F_14217eb10(CPU *c) {
    static int s_reported = 0;
    if (!mt8_fast_funcs_enabled()) {
        if (!s_reported) {
            s_reported = 1;
            const char *sv = getenv("MT8_NATIVE_FAST_STATS");
            if (sv && sv[0] == '1' && sv[1] == '\0') {
                fprintf(stderr, "[MT8-NATIVE-FAST] F_14217eb10 native=0 fallback=orig\n");
            }
        }
        mt8_orig_F_14217eb10(c);
        return;
    }
    if (!s_reported) {
        s_reported = 1;
        const char *sv = getenv("MT8_NATIVE_FAST_STATS");
        if (sv && sv[0] == '1' && sv[1] == '\0') {
            fprintf(stderr, "[MT8-NATIVE-FAST] F_14217eb10 native=1 arm64_neon=1 fallback_env=MT8_NATIVE_FAST_FUNCS\n");
        }
    }
    C.fn = 0x14217eb10ull;
    const uint64_t old_rsp = C.rsp;
    /* Original: r10 = 0x143986100; sel = (low byte of r9 != 0) ? r10 : 0x143986130 */
    const uint64_t sel = ((uint8_t)C.r9 == 0) ? 0x143986130ull : 0x143986100ull;
    const uint32_t mask = mt8_eb10_core(C.rcx, C.rdx, C.r8, sel);
    C.rax = (mask == 0x3fu) ? 0ull : 1ull;
    C.rcx = (uint64_t)mask;
    C.rsp = old_rsp + 8ull;
    C.r10 = 0x143986100ull;
    C.r11 = old_rsp;
}


/* V14A166 native ARM64/NEON replacement for F_1424b8270 (131 exclusive
 * samples in the V162 profile).  This is a 4-row/4-lane float matrix-block
 * helper: it optionally zero-pads rows (calling the guest memset), then
 * processes blocks of four rows with fused multiply-add (VFMADD231PS),
 * then two-row and one-row residual transforms.  The generated body kept
 * every GPR in the CPU struct, saved/restored XMM6-14 and a 0x130-byte frame
 * on the guest stack, and spilled temporaries to stack slots.  This native
 * rewrite keeps all GPRs and XMM0-15 in host locals, removes the dead frame
 * saves/spills, preserves the exact VEX-128 FMA/shuffle/load/store order of
 * the original, and only calls the guest memset and cookie-check helpers with
 * the original guest ABI stack/return-address convention. */
extern void mt8_orig_F_1424b8270(CPU *c) __attribute__((weak_import));
extern void mt8_orig_F_140c088e0(CPU *c) __attribute__((weak_import));
extern void F_143289930(CPU *c) __attribute__((weak_import));
extern void F_1432861b0(CPU *c) __attribute__((weak_import));
extern void F_140c5a8a0(CPU *c) __attribute__((weak_import));
extern void F_143286750(CPU *c) __attribute__((weak_import));
extern void F_1432866f0(CPU *c) __attribute__((weak_import));
extern void F_140be2130(CPU *c) __attribute__((weak_import));
extern void F_140be3600(CPU *c) __attribute__((weak_import));

static inline XMM mt8_native_fma231ps(XMM d, XMM a, XMM b) {
    XMM r;
#if defined(__aarch64__) || defined(__ARM_NEON)
    /* VFMADD231PS is a single-rounding packed FMA: one ARM64 FMLA.4S per
     * instruction, bit-identical to per-lane fmaf with the same operand order
     * (d + a*b). */
    r.vf = vfmaq_f32(d.vf, a.vf, b.vf);
#else
    /* VFMADD231PS: each 32-bit lane computes fmaf(a, b, d), matching
     * mt8_v6_fma128(..., 231, 0, 0, 0) which calls fmaf per lane. */
    for (int i = 0; i < 4; ++i) r.f[i] = fmaf(a.f[i], b.f[i], d.f[i]);
#endif
    return r;
}

static inline void mt8_native_vex_upper_zero(CPU *c, uint32_t mask) {
    while (mask) {
        unsigned r = (unsigned)__builtin_ctz(mask);
        mask &= mask - 1u;
        c->ymm_hi[r] = (XMM){0};
        memset(c->mt8_evex.upper[r], 0, sizeof(c->mt8_evex.upper[r]));
    }
}

void F_1424b8270(CPU *c) {
    static int s_reported = 0;
    if (!mt8_fast_funcs_enabled()) {
        if (!s_reported) {
            s_reported = 1;
            const char *sv = getenv("MT8_NATIVE_FAST_STATS");
            if (sv && sv[0] == '1' && sv[1] == '\0') {
                fprintf(stderr, "[MT8-NATIVE-FAST] F_1424b8270 native=0 fallback=orig\n");
            }
        }
        if (mt8_orig_F_1424b8270) mt8_orig_F_1424b8270(c);
        return;
    }
    if (!s_reported) {
        s_reported = 1;
        const char *sv = getenv("MT8_NATIVE_FAST_STATS");
        if (sv && sv[0] == '1' && sv[1] == '\0') {
            fprintf(stderr, "[MT8-NATIVE-FAST] F_1424b8270 native=1 arm64_neon=1 fallback_env=MT8_NATIVE_FAST_FUNCS\n");
        }
    }
    C.fn = 0x1424b8270ull;
    const uint64_t entry_rsp = C.rsp;
    /* Original prologue: 5 pushes (rbx,rbp,rsi,rdi,r14 = 0x28) + sub 0x130. */
    const uint64_t frame_rsp = entry_rsp - 0x158ull;
    const uint64_t save_caller_rbx = C.rbx, save_caller_rbp = C.rbp;
    const uint64_t save_caller_rsi = C.rsi, save_caller_rdi = C.rdi;
    const uint64_t save_caller_r12 = C.r12, save_caller_r13 = C.r13;
    const uint64_t save_caller_r14 = C.r14, save_caller_r15 = C.r15;

    uint64_t R_rax = C.rax, R_rcx = C.rcx, R_rdx = C.rdx, R_rbx = C.rbx;
    uint64_t R_rbp = C.rbp, R_rsi = C.rsi, R_rdi = C.rdi;
    uint64_t R_r8 = C.r8, R_r9 = C.r9, R_r10 = C.r10, R_r11 = entry_rsp;
    uint64_t R_r12 = C.r12, R_r13 = C.r13, R_r14 = C.r14, R_r15 = C.r15;
    XMM X_0 = C.xmm[0], X_1 = C.xmm[1], X_2 = C.xmm[2], X_3 = C.xmm[3];
    XMM X_4 = C.xmm[4], X_5 = C.xmm[5], X_6 = {0}, X_7 = {0};
    XMM X_8 = {0}, X_9 = {0}, X_10 = {0}, X_11 = {0};
    XMM X_12 = {0}, X_13 = {0}, X_14 = {0};
    XMM S20 = {0}, S30 = {0}, S40 = {0}, S50 = {0};
    uint32_t vex_mask = 0;
    uint64_t cookie_saved;

    /* Original line 17591: C.r11 = C.rsp (entry rsp); line 17597 rsp -= 0x130. */
    R_rax = rd64(0x1476291f8ull);
    R_rax ^= frame_rsp;
    cookie_saved = R_rax;
    R_rax = (uint32_t)R_rdx;
    R_rdi = (uint32_t)R_rdx;
    R_rbx = R_r9;
    R_r9 = (uint32_t)rd32(R_r9 + 0xcull);
    R_rsi = R_r8;
    R_r14 = R_rcx;
    R_rax = (uint32_t)(R_rax & 3u);
    if (R_rax == 0) goto L_1424b8304;
    R_rbp = 4u;
    R_rbp = (uint32_t)((uint32_t)R_rbp - (uint32_t)R_rax);
    if ((uint32_t)R_r9 == 0) goto L_1424b8302;
    {
        uint64_t saved_loop_r12 = R_r12, saved_loop_r13 = R_r13, saved_loop_r15 = R_r15;
        R_r12 = (uint32_t)R_r9;
        R_r15 = R_rcx;
L_1424b82c3:
        R_rax = rd64(R_r15);
        R_rcx = R_rax + R_rdi * 4u;
        if ((uint32_t)R_rbp == 0) goto L_1424b82dc;
        R_r8 = (uint32_t)R_rbp;
        R_rdx = 0;
        R_r8 = R_r8 << 2;
        /* PUSH(c, 0x1424b82dcull); F_143289930(c); (guest memset) */
        wrs64(frame_rsp - 8ull, 0x1424b82dcull);
        C.rax = R_rax; C.rcx = R_rcx; C.rdx = R_rdx; C.rbx = R_rbx;
        C.rsp = frame_rsp - 8ull; C.rbp = R_rbp; C.rsi = R_rsi; C.rdi = R_rdi;
        C.r8 = R_r8; C.r9 = R_r9; C.r10 = R_r10; C.r11 = R_r11; C.r12 = R_r12;
        C.r13 = R_r13; C.r14 = R_r14; C.r15 = R_r15;
        F_143289930(c);
        R_rax = C.rax; R_rcx = C.rcx; R_rdx = C.rdx; R_rbx = C.rbx;
        R_rbp = C.rbp; R_rsi = C.rsi; R_rdi = C.rdi;
        R_r8 = C.r8; R_r9 = C.r9; R_r10 = C.r10; R_r11 = C.r11; R_r12 = C.r12;
        R_r13 = C.r13; R_r14 = C.r14; R_r15 = C.r15;
        X_0 = C.xmm[0]; X_1 = C.xmm[1]; X_2 = C.xmm[2]; X_3 = C.xmm[3];
        X_4 = C.xmm[4]; X_5 = C.xmm[5];
L_1424b82dc:
        R_r15 = R_r15 + 8ull;
        R_r12 = R_r12 - 1ull;
        if (R_r12 != 0) goto L_1424b82c3;
        R_r9 = (uint32_t)rd32(R_rbx + 0xcull);
        R_r15 = saved_loop_r15;
        R_r13 = saved_loop_r13;
        R_r12 = saved_loop_r12;
    }
L_1424b8302:
    R_rdi = (uint32_t)((uint32_t)R_rdi + (uint32_t)R_rbp);
L_1424b8304:
    R_r8 = (uint32_t)rd32(R_rsi + 0xcull);
    R_rdx = rd64(R_rbx);
    R_rax = (uint32_t)R_r8;
    R_rax = (uint32_t)((uint32_t)R_rax >> 2);
    if (((uint8_t)R_rax & 1u) == 0) goto L_1424b8587;
    R_rax = (uint32_t)R_r8;
    R_rax = (uint32_t)((uint32_t)R_rax >> 1);
    R_rax = (uint32_t)(R_rax & 1u);
    R_rcx = R_rax + R_rax * 2u;
    R_rax = (uint32_t)((uint8_t)R_r8);
    R_rax = (uint32_t)(R_rax & 1u);
    R_rcx = R_rcx << 5;
    R_rax = R_rax << 7;
    R_rcx = R_rcx + R_rax;
    R_rcx = R_rcx + rd64(R_rsi);
    if (R_rcx == 0) goto L_1424b8587;
    if ((uint32_t)R_r9 < 4u) goto L_1424b8587;
L_1424b83a0:
    R_r8 = (uint32_t)rd32(R_rsi + 0xcull);
    R_r10 = (uint32_t)rd32(R_rbx + 0xcull);
    R_rax = (uint32_t)R_r8;
    R_rax = (uint32_t)((uint32_t)R_rax >> 2);
    R_r10 = (uint32_t)((uint32_t)R_r10 - (uint32_t)R_r9);
    if (__builtin_expect((R_rdx & 7u) == 0, 1)) {
        X_13 = mt8_rdx_relaxed(R_rdx);
        X_14 = mt8_rdx_relaxed(R_rdx + 0x10ull);
        X_11 = mt8_rdx_relaxed(R_rdx + 0x20ull);
        X_12 = mt8_rdx_relaxed(R_rdx + 0x30ull);
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
    } else {
        X_13 = rdx(R_rdx);
        X_14 = rdx(R_rdx + 0x10ull);
        X_11 = rdx(R_rdx + 0x20ull);
        X_12 = rdx(R_rdx + 0x30ull);
    }
    if (((uint8_t)R_rax & 1u) == 0) goto L_1424b83eb;
    R_rax = (uint32_t)R_r8;
    R_rax = (uint32_t)((uint32_t)R_rax >> 1);
    R_rax = (uint32_t)(R_rax & 1u);
    R_rcx = R_rax + R_rax * 2u;
    R_rax = (uint32_t)((uint8_t)R_r8);
    R_rax = (uint32_t)(R_rax & 1u);
    R_rcx = R_rcx << 5;
    R_rax = R_rax << 7;
    R_rcx = R_rcx + R_rax;
    R_rcx = R_rcx + rd64(R_rsi);
    goto L_1424b83ed;
L_1424b83eb:
    R_rcx = 0;
L_1424b83ed:
    { XMM x = {0}; x.f[0] = rdf(R_rcx); X_6 = x; }
    { XMM x = {0}; x.f[0] = rdf(R_rcx + 0x4ull); X_7 = x; }
    { XMM x = {0}; x.f[0] = rdf(R_rcx + 0x8ull); X_8 = x; }
    { XMM x = {0}; x.f[0] = rdf(R_rcx + 0xcull); X_9 = x; }
    { XMM x = {0}; x.f[0] = rdf(R_rcx + 0x10ull); X_10 = x; }
    R_rcx = 0;
    { XMM s_ = X_6, d_ = X_6; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 0, 0, 4, 4); X_6 = d_; }
    { XMM s_ = X_7, d_ = X_7; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 0, 0, 4, 4); X_7 = d_; }
    { XMM s_ = X_8, d_ = X_8; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 0, 0, 4, 4); X_8 = d_; }
    { XMM s_ = X_9, d_ = X_9; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 0, 0, 4, 4); X_9 = d_; }
    { XMM s_ = X_10, d_ = X_10; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 0, 0, 4, 4); X_10 = d_; }
    if (__builtin_expect((R_r14 & 7u) == 0, 1)) {
        X_0 = mt8_rdx_relaxed(R_r14 + R_r10 * 8u);
        X_1 = mt8_rdx_relaxed(R_r14 + R_r10 * 8u + 0x10ull);
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
    } else {
        X_0 = rdx(R_r14 + R_r10 * 8u);
        X_1 = rdx(R_r14 + R_r10 * 8u + 0x10ull);
    }
    if ((uint32_t)R_rdi == 0) goto L_1424b8562;
    R_r8 = X_1.q[1];
    R_r10 = X_1.q[0];
    R_r11 = X_0.q[1];
    R_rbp = X_0.q[0];
    if (((R_rbp | R_r10 | R_r11 | R_r8) & 7ull) == 0) {
        do {
        X_0 = mt8_rdx_relaxed(R_rbp + R_rcx * 4u);
        X_1 = mt8_rdx_relaxed(R_r10 + R_rcx * 4u);
        X_5 = mt8_rdx_relaxed(R_r11 + R_rcx * 4u);
        X_2 = mt8_rdx_relaxed(R_r8 + R_rcx * 4u);
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        X_3 = X_0;
        X_4 = X_8;
        { XMM b = X_13, a = X_4; a.vf = a.vf * b.vf; X_4 = a; }
        { XMM s_ = X_5, d_ = X_3; d_.vq = __builtin_shufflevector(d_.vq, s_.vq, 0, 2); X_3 = d_; }
        { XMM s_ = X_0, d_ = X_5; d_.vq = __builtin_shufflevector(d_.vq, s_.vq, 3, 1); X_5 = d_; }
        X_0 = X_1;
        { XMM s_ = X_2, d_ = X_0; d_.vq = __builtin_shufflevector(d_.vq, s_.vq, 0, 2); X_0 = d_; }
        { XMM s_ = X_1, d_ = X_2; d_.vq = __builtin_shufflevector(d_.vq, s_.vq, 3, 1); X_2 = d_; }
        X_1 = X_3;
        { XMM s_ = X_0, d_ = X_3; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 1, 3, 5, 7); X_3 = d_; }
        { XMM s_ = X_0, d_ = X_1; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 0, 2, 4, 6); X_1 = d_; }
        X_0 = X_5;
        { XMM s_ = X_2, d_ = X_0; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 0, 2, 4, 6); X_0 = d_; }
        { XMM s_ = X_2, d_ = X_5; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 1, 3, 5, 7); X_5 = d_; }
        X_2 = X_8;
        { XMM b = X_14, a = X_2; a.vf = a.vf * b.vf; X_2 = a; }
        X_14 = X_0;
        X_4 = mt8_native_fma231ps(X_4, X_1, X_7); vex_mask |= 1u << 4;
        X_4 = mt8_native_fma231ps(X_4, X_3, X_6); vex_mask |= 1u << 4;
        X_4 = mt8_native_fma231ps(X_4, X_11, X_10); vex_mask |= 1u << 4;
        X_2 = mt8_native_fma231ps(X_2, X_13, X_7); vex_mask |= 1u << 2;
        X_2 = mt8_native_fma231ps(X_2, X_1, X_6); vex_mask |= 1u << 2;
        X_2 = mt8_native_fma231ps(X_2, X_12, X_10); vex_mask |= 1u << 2;
        X_2 = mt8_native_fma231ps(X_2, X_11, X_9); vex_mask |= 1u << 2;
        X_4 = mt8_native_fma231ps(X_4, X_2, X_9); vex_mask |= 1u << 4;
        X_11 = X_3;
        X_12 = X_1;
        { XMM b = X_8, a = X_12; a.vf = a.vf * b.vf; X_12 = a; }
        X_13 = X_5;
        { XMM b = X_8, a = X_11; a.vf = a.vf * b.vf; X_11 = a; }
        X_12 = mt8_native_fma231ps(X_12, X_3, X_7); vex_mask |= 1u << 12;
        X_12 = mt8_native_fma231ps(X_12, X_0, X_6); vex_mask |= 1u << 12;
        X_11 = mt8_native_fma231ps(X_11, X_0, X_7); vex_mask |= 1u << 11;
        X_3 = X_2;
        { XMM s_ = X_4, d_ = X_3; d_.vq = __builtin_shufflevector(d_.vq, s_.vq, 0, 2); X_3 = d_; }
        X_12 = mt8_native_fma231ps(X_12, X_2, X_10); vex_mask |= 1u << 12;
        X_12 = mt8_native_fma231ps(X_12, X_4, X_9); vex_mask |= 1u << 12;
        X_1 = X_12;
        X_0 = X_3;
        X_11 = mt8_native_fma231ps(X_11, X_5, X_6); vex_mask |= 1u << 11;
        X_11 = mt8_native_fma231ps(X_11, X_4, X_10); vex_mask |= 1u << 11;
        { XMM s_ = X_2, d_ = X_4; d_.vq = __builtin_shufflevector(d_.vq, s_.vq, 3, 1); X_4 = d_; }
        X_11 = mt8_native_fma231ps(X_11, X_12, X_9); vex_mask |= 1u << 11;
        { XMM s_ = X_11, d_ = X_1; d_.vq = __builtin_shufflevector(d_.vq, s_.vq, 0, 2); X_1 = d_; }
        X_2 = X_11;
        { XMM s_ = X_1, d_ = X_0; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 0, 2, 4, 6); X_0 = d_; }
        mt8_wrx_aligned(R_rbp + R_rcx * 4u, X_0);
        X_0 = X_4;
        { XMM s_ = X_12, d_ = X_2; d_.vq = __builtin_shufflevector(d_.vq, s_.vq, 3, 1); X_2 = d_; }
        { XMM s_ = X_1, d_ = X_3; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 1, 3, 5, 7); X_3 = d_; }
        mt8_wrx_aligned(R_r11 + R_rcx * 4u, X_3);
        { XMM s_ = X_2, d_ = X_0; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 0, 2, 4, 6); X_0 = d_; }
        mt8_wrx_aligned(R_r10 + R_rcx * 4u, X_0);
        { XMM s_ = X_2, d_ = X_4; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 1, 3, 5, 7); X_4 = d_; }
        mt8_wrx_aligned(R_r8 + R_rcx * 4u, X_4);
        R_rcx = (uint32_t)((uint32_t)R_rcx + 4u);
        } while ((uint32_t)R_rcx < (uint32_t)R_rdi);
    } else {
L_1424b8460:
    X_0 = rdx(R_rbp + R_rcx * 4u);
    X_1 = rdx(R_r10 + R_rcx * 4u);
    X_5 = rdx(R_r11 + R_rcx * 4u);
    X_2 = rdx(R_r8 + R_rcx * 4u);
    X_3 = X_0;
    X_4 = X_8;
    { XMM b = X_13, a = X_4; a.vf = a.vf * b.vf; X_4 = a; }
    { XMM s_ = X_5, d_ = X_3; d_.vq = __builtin_shufflevector(d_.vq, s_.vq, 0, 2); X_3 = d_; }
    { XMM s_ = X_0, d_ = X_5; d_.vq = __builtin_shufflevector(d_.vq, s_.vq, 3, 1); X_5 = d_; }
    X_0 = X_1;
    { XMM s_ = X_2, d_ = X_0; d_.vq = __builtin_shufflevector(d_.vq, s_.vq, 0, 2); X_0 = d_; }
    { XMM s_ = X_1, d_ = X_2; d_.vq = __builtin_shufflevector(d_.vq, s_.vq, 3, 1); X_2 = d_; }
    X_1 = X_3;
    { XMM s_ = X_0, d_ = X_3; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 1, 3, 5, 7); X_3 = d_; }
    { XMM s_ = X_0, d_ = X_1; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 0, 2, 4, 6); X_1 = d_; }
    X_0 = X_5;
    { XMM s_ = X_2, d_ = X_0; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 0, 2, 4, 6); X_0 = d_; }
    { XMM s_ = X_2, d_ = X_5; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 1, 3, 5, 7); X_5 = d_; }
    X_2 = X_8;
    { XMM b = X_14, a = X_2; a.vf = a.vf * b.vf; X_2 = a; }
    X_14 = X_0;
    X_4 = mt8_native_fma231ps(X_4, X_1, X_7); vex_mask |= 1u << 4;
    X_4 = mt8_native_fma231ps(X_4, X_3, X_6); vex_mask |= 1u << 4;
    X_4 = mt8_native_fma231ps(X_4, X_11, X_10); vex_mask |= 1u << 4;
    X_2 = mt8_native_fma231ps(X_2, X_13, X_7); vex_mask |= 1u << 2;
    X_2 = mt8_native_fma231ps(X_2, X_1, X_6); vex_mask |= 1u << 2;
    X_2 = mt8_native_fma231ps(X_2, X_12, X_10); vex_mask |= 1u << 2;
    X_2 = mt8_native_fma231ps(X_2, X_11, X_9); vex_mask |= 1u << 2;
    X_4 = mt8_native_fma231ps(X_4, X_2, X_9); vex_mask |= 1u << 4;
    X_11 = X_3;
    X_12 = X_1;
    { XMM b = X_8, a = X_12; a.vf = a.vf * b.vf; X_12 = a; }
    X_13 = X_5;
    { XMM b = X_8, a = X_11; a.vf = a.vf * b.vf; X_11 = a; }
    X_12 = mt8_native_fma231ps(X_12, X_3, X_7); vex_mask |= 1u << 12;
    X_12 = mt8_native_fma231ps(X_12, X_0, X_6); vex_mask |= 1u << 12;
    X_11 = mt8_native_fma231ps(X_11, X_0, X_7); vex_mask |= 1u << 11;
    X_3 = X_2;
    { XMM s_ = X_4, d_ = X_3; d_.vq = __builtin_shufflevector(d_.vq, s_.vq, 0, 2); X_3 = d_; }
    X_12 = mt8_native_fma231ps(X_12, X_2, X_10); vex_mask |= 1u << 12;
    X_12 = mt8_native_fma231ps(X_12, X_4, X_9); vex_mask |= 1u << 12;
    X_1 = X_12;
    X_0 = X_3;
    X_11 = mt8_native_fma231ps(X_11, X_5, X_6); vex_mask |= 1u << 11;
    X_11 = mt8_native_fma231ps(X_11, X_4, X_10); vex_mask |= 1u << 11;
    { XMM s_ = X_2, d_ = X_4; d_.vq = __builtin_shufflevector(d_.vq, s_.vq, 3, 1); X_4 = d_; }
    X_11 = mt8_native_fma231ps(X_11, X_12, X_9); vex_mask |= 1u << 11;
    { XMM s_ = X_11, d_ = X_1; d_.vq = __builtin_shufflevector(d_.vq, s_.vq, 0, 2); X_1 = d_; }
    X_2 = X_11;
    { XMM s_ = X_1, d_ = X_0; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 0, 2, 4, 6); X_0 = d_; }
    wrx(R_rbp + R_rcx * 4u, X_0);
    X_0 = X_4;
    { XMM s_ = X_12, d_ = X_2; d_.vq = __builtin_shufflevector(d_.vq, s_.vq, 3, 1); X_2 = d_; }
    { XMM s_ = X_1, d_ = X_3; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 1, 3, 5, 7); X_3 = d_; }
    wrx(R_r11 + R_rcx * 4u, X_3);
    { XMM s_ = X_2, d_ = X_0; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 0, 2, 4, 6); X_0 = d_; }
    wrx(R_r10 + R_rcx * 4u, X_0);
    { XMM s_ = X_2, d_ = X_4; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 1, 3, 5, 7); X_4 = d_; }
    wrx(R_r8 + R_rcx * 4u, X_4);
    R_rcx = (uint32_t)((uint32_t)R_rcx + 4u);
    if ((uint32_t)R_rcx < (uint32_t)R_rdi) goto L_1424b8460;
    }
L_1424b8562:
    if (__builtin_expect((R_rdx & 7u) == 0, 1)) {
        mt8_wrx_aligned(R_rdx, X_13);
        R_r9 = (uint32_t)((uint32_t)R_r9 - 4u);
        mt8_wrx_aligned(R_rdx + 0x10ull, X_14);
        mt8_wrx_aligned(R_rdx + 0x20ull, X_11);
        mt8_wrx_aligned(R_rdx + 0x30ull, X_12);
    } else {
        wrx(R_rdx, X_13);
        R_r9 = (uint32_t)((uint32_t)R_r9 - 4u);
        wrx(R_rdx + 0x10ull, X_14);
        wrx(R_rdx + 0x20ull, X_11);
        wrx(R_rdx + 0x30ull, X_12);
    }
    R_rdx = R_rdx + 0x40ull;
    if ((uint32_t)R_r9 >= 4u) goto L_1424b83a0;
L_1424b8587:
    R_rcx = (uint32_t)rd32(R_rsi + 0xcull);
    R_rax = (uint32_t)R_rcx;
    R_rax = (uint32_t)((uint32_t)R_rax >> 1);
    if (((uint8_t)R_rax & 1u) == 0) goto L_1424b86eb;
    R_r8 = (uint32_t)((uint8_t)R_rcx);
    R_r8 = (uint32_t)(R_r8 & 1u);
    R_r8 = R_r8 << 7;
    R_r8 = R_r8 + rd64(R_rsi);
    if (R_r8 == 0) goto L_1424b86eb;
    if ((uint32_t)R_r9 < 2u) goto L_1424b86eb;
    R_rax = (uint32_t)rd32(R_rbx + 0xcull);
    R_rcx = 0;
    R_rax = (uint32_t)((uint32_t)R_rax - (uint32_t)R_r9);
    if (__builtin_expect(((R_rdx | R_r8 | R_r14) & 7u) == 0, 1)) {
        X_1 = mt8_rdx_relaxed(R_rdx);
        X_8 = mt8_rdx_relaxed(R_r8);
        X_9 = mt8_rdx_relaxed(R_r8 + 0x10ull);
        X_10 = mt8_rdx_relaxed(R_r8 + 0x20ull);
        X_11 = mt8_rdx_relaxed(R_r8 + 0x30ull);
        X_12 = mt8_rdx_relaxed(R_r8 + 0x40ull);
        X_13 = mt8_rdx_relaxed(R_r8 + 0x50ull);
        { XMM s_ = X_1, d_ = X_1; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 0, 4, 1, 5); X_1 = d_; }
        X_0 = mt8_rdx_relaxed(R_r14 + R_rax * 8u);
        X_5 = mt8_rdx_relaxed(R_rdx + 0x10ull);
        X_6 = mt8_rdx_relaxed(R_rdx + 0x20ull);
        { XMM s_ = X_5, d_ = X_5; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 0, 4, 1, 5); X_5 = d_; }
        { XMM s_ = X_6, d_ = X_6; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 0, 4, 1, 5); X_6 = d_; }
        X_7 = mt8_rdx_relaxed(R_rdx + 0x30ull);
        { XMM s_ = X_7, d_ = X_7; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 0, 4, 1, 5); X_7 = d_; }
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
    } else {
        X_1 = rdx(R_rdx);
        X_8 = rdx(R_r8);
        X_9 = rdx(R_r8 + 0x10ull);
        X_10 = rdx(R_r8 + 0x20ull);
        X_11 = rdx(R_r8 + 0x30ull);
        X_12 = rdx(R_r8 + 0x40ull);
        X_13 = rdx(R_r8 + 0x50ull);
        { XMM s_ = X_1, d_ = X_1; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 0, 4, 1, 5); X_1 = d_; }
        X_0 = rdx(R_r14 + R_rax * 8u);
        X_5 = rdx(R_rdx + 0x10ull);
        X_6 = rdx(R_rdx + 0x20ull);
        { XMM s_ = X_5, d_ = X_5; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 0, 4, 1, 5); X_5 = d_; }
        { XMM s_ = X_6, d_ = X_6; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 0, 4, 1, 5); X_6 = d_; }
        X_7 = rdx(R_rdx + 0x30ull);
        { XMM s_ = X_7, d_ = X_7; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 0, 4, 1, 5); X_7 = d_; }
    }
    if ((uint32_t)R_rdi == 0) goto L_1424b86b4;
    R_r8 = X_0.q[1];
    R_r10 = X_0.q[0];
    if (((R_r10 | R_r8) & 7ull) == 0) {
        do {
        X_0 = mt8_rdx_relaxed(R_r10 + R_rcx * 4u);
        X_2 = mt8_rdx_relaxed(R_r8 + R_rcx * 4u);
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        X_4 = X_0;
        X_3 = X_10;
        { XMM b = X_1, a = X_3; a.vf = a.vf * b.vf; X_3 = a; }
        { XMM s_ = X_2, d_ = X_4; d_.vq = __builtin_shufflevector(d_.vq, s_.vq, 0, 2); X_4 = d_; }
        { XMM s_ = X_0, d_ = X_2; d_.vq = __builtin_shufflevector(d_.vq, s_.vq, 3, 1); X_2 = d_; }
        X_0 = X_4;
        { XMM s_ = X_4, d_ = X_0; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 0, 0, 6, 6); X_0 = d_; }
        X_3 = mt8_native_fma231ps(X_3, X_5, X_11); vex_mask |= 1u << 3;
        X_3 = mt8_native_fma231ps(X_3, X_4, X_8); vex_mask |= 1u << 3;
        { XMM s_ = X_4, d_ = X_4; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 1, 1, 7, 7); X_4 = d_; }
        X_5 = X_2;
        { XMM b = X_10, a = X_4; a.vf = a.vf * b.vf; X_4 = a; }
        X_3 = mt8_native_fma231ps(X_3, X_0, X_9); vex_mask |= 1u << 3;
        X_3 = mt8_native_fma231ps(X_3, X_6, X_12); vex_mask |= 1u << 3;
        X_3 = mt8_native_fma231ps(X_3, X_7, X_13); vex_mask |= 1u << 3;
        { XMM s_ = X_2, d_ = X_5; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 0, 0, 6, 6); X_5 = d_; }
        X_1 = X_3;
        X_4 = mt8_native_fma231ps(X_4, X_0, X_11); vex_mask |= 1u << 4;
        X_4 = mt8_native_fma231ps(X_4, X_2, X_8); vex_mask |= 1u << 4;
        X_4 = mt8_native_fma231ps(X_4, X_5, X_9); vex_mask |= 1u << 4;
        { XMM s_ = X_3, d_ = X_1; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 0, 0, 6, 6); X_1 = d_; }
        X_0 = X_3;
        { XMM s_ = X_3, d_ = X_0; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 1, 1, 7, 7); X_0 = d_; }
        X_4 = mt8_native_fma231ps(X_4, X_0, X_12); vex_mask |= 1u << 4;
        X_4 = mt8_native_fma231ps(X_4, X_1, X_13); vex_mask |= 1u << 4;
        X_7 = X_4;
        X_6 = X_4;
        X_0 = X_3;
        { XMM s_ = X_4, d_ = X_7; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 0, 0, 6, 6); X_7 = d_; }
        { XMM s_ = X_4, d_ = X_0; d_.vq = __builtin_shufflevector(d_.vq, s_.vq, 0, 2); X_0 = d_; }
        X_1 = X_2;
        mt8_wrx_aligned(R_r10 + R_rcx * 4u, X_0);
        { XMM s_ = X_4, d_ = X_6; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 1, 1, 7, 7); X_6 = d_; }
        { XMM s_ = X_3, d_ = X_4; d_.vq = __builtin_shufflevector(d_.vq, s_.vq, 3, 1); X_4 = d_; }
        mt8_wrx_aligned(R_r8 + R_rcx * 4u, X_4);
        R_rcx = (uint32_t)((uint32_t)R_rcx + 4u);
        { XMM s_ = X_2, d_ = X_1; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 1, 1, 7, 7); X_1 = d_; }
        } while ((uint32_t)R_rcx < (uint32_t)R_rdi);
    } else {
L_1424b8611:
    X_0 = rdx(R_r10 + R_rcx * 4u);
    X_2 = rdx(R_r8 + R_rcx * 4u);
    X_4 = X_0;
    X_3 = X_10;
    { XMM b = X_1, a = X_3; a.vf = a.vf * b.vf; X_3 = a; }
    { XMM s_ = X_2, d_ = X_4; d_.vq = __builtin_shufflevector(d_.vq, s_.vq, 0, 2); X_4 = d_; }
    { XMM s_ = X_0, d_ = X_2; d_.vq = __builtin_shufflevector(d_.vq, s_.vq, 3, 1); X_2 = d_; }
    X_0 = X_4;
    { XMM s_ = X_4, d_ = X_0; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 0, 0, 6, 6); X_0 = d_; }
    X_3 = mt8_native_fma231ps(X_3, X_5, X_11); vex_mask |= 1u << 3;
    X_3 = mt8_native_fma231ps(X_3, X_4, X_8); vex_mask |= 1u << 3;
    { XMM s_ = X_4, d_ = X_4; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 1, 1, 7, 7); X_4 = d_; }
    X_5 = X_2;
    { XMM b = X_10, a = X_4; a.vf = a.vf * b.vf; X_4 = a; }
    X_3 = mt8_native_fma231ps(X_3, X_0, X_9); vex_mask |= 1u << 3;
    X_3 = mt8_native_fma231ps(X_3, X_6, X_12); vex_mask |= 1u << 3;
    X_3 = mt8_native_fma231ps(X_3, X_7, X_13); vex_mask |= 1u << 3;
    { XMM s_ = X_2, d_ = X_5; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 0, 0, 6, 6); X_5 = d_; }
    X_1 = X_3;
    X_4 = mt8_native_fma231ps(X_4, X_0, X_11); vex_mask |= 1u << 4;
    X_4 = mt8_native_fma231ps(X_4, X_2, X_8); vex_mask |= 1u << 4;
    X_4 = mt8_native_fma231ps(X_4, X_5, X_9); vex_mask |= 1u << 4;
    { XMM s_ = X_3, d_ = X_1; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 0, 0, 6, 6); X_1 = d_; }
    X_0 = X_3;
    { XMM s_ = X_3, d_ = X_0; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 1, 1, 7, 7); X_0 = d_; }
    X_4 = mt8_native_fma231ps(X_4, X_0, X_12); vex_mask |= 1u << 4;
    X_4 = mt8_native_fma231ps(X_4, X_1, X_13); vex_mask |= 1u << 4;
    X_7 = X_4;
    X_6 = X_4;
    X_0 = X_3;
    { XMM s_ = X_4, d_ = X_7; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 0, 0, 6, 6); X_7 = d_; }
    { XMM s_ = X_4, d_ = X_0; d_.vq = __builtin_shufflevector(d_.vq, s_.vq, 0, 2); X_0 = d_; }
    X_1 = X_2;
    wrx(R_r10 + R_rcx * 4u, X_0);
    { XMM s_ = X_4, d_ = X_6; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 1, 1, 7, 7); X_6 = d_; }
    { XMM s_ = X_3, d_ = X_4; d_.vq = __builtin_shufflevector(d_.vq, s_.vq, 3, 1); X_4 = d_; }
    wrx(R_r8 + R_rcx * 4u, X_4);
    R_rcx = (uint32_t)((uint32_t)R_rcx + 4u);
    { XMM s_ = X_2, d_ = X_1; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 1, 1, 7, 7); X_1 = d_; }
    if ((uint32_t)R_rcx < (uint32_t)R_rdi) goto L_1424b8611;
    }
L_1424b86b4:
    wrf(R_rdx, X_1.f[0]);
    R_r9 = (uint32_t)((uint32_t)R_r9 - 2u);
    wrf(R_rdx + 0x10ull, X_5.f[0]);
    wrf(R_rdx + 0x20ull, X_6.f[0]);
    wrf(R_rdx + 0x30ull, X_7.f[0]);
    { XMM s_ = X_1, d_ = X_1; d_.vq = __builtin_shufflevector(d_.vq, s_.vq, 3, 1); X_1 = d_; }
    wrf(R_rdx + 0x4ull, X_1.f[0]);
    { XMM s_ = X_5, d_ = X_5; d_.vq = __builtin_shufflevector(d_.vq, s_.vq, 3, 1); X_5 = d_; }
    wrf(R_rdx + 0x14ull, X_5.f[0]);
    { XMM s_ = X_6, d_ = X_6; d_.vq = __builtin_shufflevector(d_.vq, s_.vq, 3, 1); X_6 = d_; }
    { XMM s_ = X_7, d_ = X_7; d_.vq = __builtin_shufflevector(d_.vq, s_.vq, 3, 1); X_7 = d_; }
    wrf(R_rdx + 0x24ull, X_6.f[0]);
    wrf(R_rdx + 0x34ull, X_7.f[0]);
L_1424b86eb:
    if ((rd8(R_rsi + 0xcull) & 1u) == 0) goto L_1424b891f;
    if (rd64(R_rsi) == 0) goto L_1424b891f;
    if ((uint32_t)R_r9 < 1u) goto L_1424b891f;
L_1424b8710:
    R_rdx = (uint32_t)rd32(R_rbx + 0xcull);
    R_r10 = (uint32_t)R_rdx;
    R_r10 = (uint32_t)((uint32_t)R_r10 - (uint32_t)R_r9);
    R_r8 = (uint32_t)R_r10;
    R_r11 = (uint32_t)R_r10;
    R_r8 = (uint32_t)((uint32_t)R_r8 >> 2);
    R_r11 = (uint32_t)(R_r11 & 3u);
    R_rax = (uint32_t)(R_rdx - 1ull);
    R_rcx = (uint32_t)R_r8;
    if ((uint32_t)R_rax != (uint32_t)R_r10) goto L_1424b8763;
    if (((uint8_t)R_rdx & 1u) == 0) goto L_1424b8763;
    if ((uint32_t)R_rdx == 1u) goto L_1424b8744;
    if ((uint32_t)R_r11 <= 1u) goto L_1424b8744;
    R_rcx = (uint32_t)((uint32_t)R_rcx + 1u);
L_1424b8744:
    R_rax = rd64(R_rbx);
    R_rcx = (uint32_t)((uint32_t)R_rcx << 4);
    { XMM x = {0}; x.f[0] = rdf(R_rax + R_rcx * 4u); X_0 = x; }
    { XMM x = {0}; x.f[0] = rdf(R_rax + R_rcx * 4u + 0x4ull); X_1 = x; }
    { XMM x = {0}; x.f[0] = rdf(R_rax + R_rcx * 4u + 0x8ull); X_2 = x; }
    { XMM x = {0}; x.f[0] = rdf(R_rax + R_rcx * 4u + 0xcull); X_6 = x; }
    goto L_1424b8788;
L_1424b8763:
    R_rcx = (uint32_t)((uint32_t)R_rcx << 4);
    R_rax = (uint32_t)R_r11;
    R_rdx = (uint32_t)R_rcx;
    R_rdx = R_rdx + R_rax;
    R_rax = rd64(R_rbx);
    { XMM x = {0}; x.f[0] = rdf(R_rax + R_rdx * 4u); X_0 = x; }
    { XMM x = {0}; x.f[0] = rdf(R_rax + R_rdx * 4u + 0x10ull); X_1 = x; }
    { XMM x = {0}; x.f[0] = rdf(R_rax + R_rdx * 4u + 0x20ull); X_2 = x; }
    { XMM x = {0}; x.f[0] = rdf(R_rax + R_rdx * 4u + 0x30ull); X_6 = x; }
L_1424b8788:
    {
        int m_bit0 = (rd8(R_rsi + 0xcull) & 1u) != 0;
        X_4 = X_0;
        X_3 = X_1;
        { XMM s_ = X_4, d_ = X_4; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 0, 0, 4, 4); X_4 = d_; }
        X_5 = X_2;
        { XMM s_ = X_3, d_ = X_3; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 0, 0, 4, 4); X_3 = d_; }
        { XMM s_ = X_5, d_ = X_5; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 0, 0, 4, 4); X_5 = d_; }
        { XMM s_ = X_6, d_ = X_6; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 0, 0, 4, 4); X_6 = d_; }
        S20 = X_4; S30 = X_3; S40 = X_5; S50 = X_6;
        if (!m_bit0) { R_rax = 0; }
        else { R_rax = rd64(R_rsi); }
    }
    if (__builtin_expect((R_rax & 7u) == 0, 1)) {
        X_7 = mt8_rdx_relaxed(R_rax);
        X_8 = mt8_rdx_relaxed(R_rax + 0x10ull);
        X_9 = mt8_rdx_relaxed(R_rax + 0x20ull);
        X_10 = mt8_rdx_relaxed(R_rax + 0x30ull);
        X_11 = mt8_rdx_relaxed(R_rax + 0x40ull);
        X_12 = mt8_rdx_relaxed(R_rax + 0x50ull);
        X_13 = mt8_rdx_relaxed(R_rax + 0x60ull);
        X_14 = mt8_rdx_relaxed(R_rax + 0x70ull);
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
    } else {
        X_7 = rdx(R_rax);
        X_8 = rdx(R_rax + 0x10ull);
        X_9 = rdx(R_rax + 0x20ull);
        X_10 = rdx(R_rax + 0x30ull);
        X_11 = rdx(R_rax + 0x40ull);
        X_12 = rdx(R_rax + 0x50ull);
        X_13 = rdx(R_rax + 0x60ull);
        X_14 = rdx(R_rax + 0x70ull);
    }
    R_rdx = 0;
    if ((uint32_t)R_rdi == 0) goto L_1424b8867;
    R_rax = rd64(R_r14 + R_r10 * 8u);
    if (((R_rax) & 7u) == 0) {
        do {
        X_1 = mt8_rdx_relaxed(R_rax + R_rdx * 4u);
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        X_2 = X_1;
        X_0 = X_1;
        { XMM b = X_7, a = X_2; a.vf = a.vf * b.vf; X_2 = a; }
        { XMM s_ = X_1, d_ = X_0; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 1, 1, 5, 5); X_0 = d_; }
        X_2 = mt8_native_fma231ps(X_2, X_4, X_11); vex_mask |= 1u << 2;
        X_2 = mt8_native_fma231ps(X_2, X_3, X_12); vex_mask |= 1u << 2;
        X_3 = X_1;
        X_4 = X_1;
        { XMM s_ = X_1, d_ = X_3; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 2, 2, 6, 6); X_3 = d_; }
        X_2 = mt8_native_fma231ps(X_2, X_3, X_8); vex_mask |= 1u << 2;
        X_2 = mt8_native_fma231ps(X_2, X_0, X_9); vex_mask |= 1u << 2;
        { XMM s_ = X_1, d_ = X_4; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 3, 3, 7, 7); X_4 = d_; }
        { XMM s_ = X_1, d_ = X_1; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 0, 0, 4, 4); X_1 = d_; }
        X_2 = mt8_native_fma231ps(X_2, X_1, X_10); vex_mask |= 1u << 2;
        X_2 = mt8_native_fma231ps(X_2, X_5, X_13); vex_mask |= 1u << 2;
        X_2 = mt8_native_fma231ps(X_2, X_6, X_14); vex_mask |= 1u << 2;
        mt8_wrx_aligned(R_rax + R_rdx * 4u, X_2);
        R_rdx = (uint32_t)((uint32_t)R_rdx + 4u);
        X_5 = X_2;
        X_6 = X_2;
        { XMM s_ = X_2, d_ = X_5; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 3, 3, 7, 7); X_5 = d_; }
        { XMM s_ = X_2, d_ = X_6; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 2, 2, 6, 6); X_6 = d_; }
        } while ((uint32_t)R_rdx < (uint32_t)R_rdi);
    } else {
L_1424b87f0:
    X_1 = rdx(R_rax + R_rdx * 4u);
    X_2 = X_1;
    X_0 = X_1;
    { XMM b = X_7, a = X_2; a.vf = a.vf * b.vf; X_2 = a; }
    { XMM s_ = X_1, d_ = X_0; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 1, 1, 5, 5); X_0 = d_; }
    X_2 = mt8_native_fma231ps(X_2, X_4, X_11); vex_mask |= 1u << 2;
    X_2 = mt8_native_fma231ps(X_2, X_3, X_12); vex_mask |= 1u << 2;
    X_3 = X_1;
    X_4 = X_1;
    { XMM s_ = X_1, d_ = X_3; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 2, 2, 6, 6); X_3 = d_; }
    X_2 = mt8_native_fma231ps(X_2, X_3, X_8); vex_mask |= 1u << 2;
    X_2 = mt8_native_fma231ps(X_2, X_0, X_9); vex_mask |= 1u << 2;
    { XMM s_ = X_1, d_ = X_4; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 3, 3, 7, 7); X_4 = d_; }
    { XMM s_ = X_1, d_ = X_1; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 0, 0, 4, 4); X_1 = d_; }
    X_2 = mt8_native_fma231ps(X_2, X_1, X_10); vex_mask |= 1u << 2;
    X_2 = mt8_native_fma231ps(X_2, X_5, X_13); vex_mask |= 1u << 2;
    X_2 = mt8_native_fma231ps(X_2, X_6, X_14); vex_mask |= 1u << 2;
    wrx(R_rax + R_rdx * 4u, X_2);
    R_rdx = (uint32_t)((uint32_t)R_rdx + 4u);
    X_5 = X_2;
    X_6 = X_2;
    { XMM s_ = X_2, d_ = X_5; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 3, 3, 7, 7); X_5 = d_; }
    { XMM s_ = X_2, d_ = X_6; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 2, 2, 6, 6); X_6 = d_; }
    if ((uint32_t)R_rdx < (uint32_t)R_rdi) goto L_1424b87f0;
    }
    S30 = X_3;
    S20 = X_4;
    S40 = X_5;
    S50 = X_6;
L_1424b8867:
    R_rcx = (uint32_t)rd32(R_rbx + 0xcull);
    R_rax = (uint32_t)(R_rcx - 1ull);
    if ((uint32_t)R_rax != (uint32_t)R_r10) goto L_1424b88ca;
    if (((uint8_t)R_rcx & 1u) == 0) goto L_1424b88ca;
    if ((uint32_t)R_rcx == 1u) goto L_1424b8885;
    if ((uint32_t)R_r11 <= 1u) goto L_1424b8885;
    R_r8 = (uint32_t)((uint32_t)R_r8 + 1u);
L_1424b8885:
    R_rax = rd64(R_rbx);
    { XMM x = {0}; x.f[0] = S20.f[0]; X_0 = x; }
    { XMM x = {0}; x.f[0] = S30.f[0]; X_1 = x; }
    R_r8 = (uint32_t)((uint32_t)R_r8 << 4);
    wrf(R_rax + R_r8 * 4u, X_0.f[0]);
    R_rax = rd64(R_rbx);
    { XMM x = {0}; x.f[0] = S40.f[0]; X_0 = x; }
    wrf(R_rax + R_r8 * 4u + 0x4ull, X_1.f[0]);
    R_rax = rd64(R_rbx);
    { XMM x = {0}; x.f[0] = S50.f[0]; X_1 = x; }
    wrf(R_rax + R_r8 * 4u + 0x8ull, X_0.f[0]);
    R_rax = rd64(R_rbx);
    wrf(R_rax + R_r8 * 4u + 0xcull, X_1.f[0]);
    goto L_1424b8912;
L_1424b88ca:
    { XMM x = {0}; x.f[0] = S20.f[0]; X_0 = x; }
    { XMM x = {0}; x.f[0] = S30.f[0]; X_1 = x; }
    R_r8 = (uint32_t)((uint32_t)R_r8 << 4);
    R_rax = (uint32_t)R_r11;
    R_rdx = (uint32_t)R_r8;
    R_rdx = R_rdx + R_rax;
    R_rax = rd64(R_rbx);
    wrf(R_rax + R_rdx * 4u, X_0.f[0]);
    R_rax = rd64(R_rbx);
    { XMM x = {0}; x.f[0] = S40.f[0]; X_0 = x; }
    wrf(R_rax + R_rdx * 4u + 0x10ull, X_1.f[0]);
    R_rax = rd64(R_rbx);
    { XMM x = {0}; x.f[0] = S50.f[0]; X_1 = x; }
    wrf(R_rax + R_rdx * 4u + 0x20ull, X_0.f[0]);
    R_rax = rd64(R_rbx);
    wrf(R_rax + R_rdx * 4u + 0x30ull, X_1.f[0]);
L_1424b8912:
    R_r9 = (uint32_t)((uint32_t)R_r9 - 1u);
    if ((uint32_t)R_r9 >= 1u) goto L_1424b8710;
L_1424b891f:
    R_rcx = cookie_saved ^ frame_rsp;
    /* Cookie check epilogue: F_1432861b0's translated body only reads rcx/rsp,
     * compares rcx against the security cookie, and on the valid path writes
     * C.rcx = rol64(rcx,16), C.rsp += 8, C.fn = 0x1432861b0 (leaving all other
     * GPR/XMM state untouched). Inline that common valid path so the full
     * 16-GPR/16-XMM sync + helper call is avoided; invalid cookies still use
     * the exact original sync + F_1432861b0 call for identical failure
     * behavior (F_143286894 path). */
    {
        const uint64_t cur_cookie = rd64(0x1476291f8ull);
        const uint64_t rotated = (R_rcx << 16) | (R_rcx >> 48);
        if (__builtin_expect(R_rcx == cur_cookie && (uint16_t)rotated == 0, 1)) {
            C.fn = 0x1432861b0ull;
            C.rax = R_rax; C.rcx = rotated; C.rdx = R_rdx;
            C.r8 = R_r8; C.r9 = R_r9; C.r10 = R_r10; C.r11 = R_r11;
            C.xmm[0] = X_0; C.xmm[1] = X_1; C.xmm[2] = X_2; C.xmm[3] = X_3;
            C.xmm[4] = X_4; C.xmm[5] = X_5;
            mt8_native_vex_upper_zero(c, vex_mask);
        } else {
            /* PUSH(c, 0x1424b897bull); F_1432861b0(c); full sync fallback. */
            wrs64(frame_rsp - 8ull, 0x1424b897bull);
            C.rax = R_rax; C.rcx = R_rcx; C.rdx = R_rdx; C.rbx = R_rbx;
            C.rsp = frame_rsp - 8ull; C.rbp = R_rbp; C.rsi = R_rsi; C.rdi = R_rdi;
            C.r8 = R_r8; C.r9 = R_r9; C.r10 = R_r10; C.r11 = R_r11; C.r12 = R_r12;
            C.r13 = R_r13; C.r14 = R_r14; C.r15 = R_r15;
            C.xmm[0] = X_0; C.xmm[1] = X_1; C.xmm[2] = X_2; C.xmm[3] = X_3;
            C.xmm[4] = X_4; C.xmm[5] = X_5;
            mt8_native_vex_upper_zero(c, vex_mask);
            F_1432861b0(c);
        }
    }
    /* Epilogue: add 0x130, pop r14,rdi,rsi,rbp,rbx, then pop return address. */
    C.rsp = entry_rsp + 8ull;
    C.rbx = save_caller_rbx; C.rbp = save_caller_rbp; C.rsi = save_caller_rsi;
    C.rdi = save_caller_rdi; C.r12 = save_caller_r12; C.r13 = save_caller_r13;
    C.r14 = save_caller_r14; C.r15 = save_caller_r15;
}

/* Direct-call adapters for the internal native F_14217fe50/F_14217eb10 calls
 * inside F_140c088e0. Both callees only read guest memory and the argument
 * registers and leave XMM state untouched, so the translated full 16-GPR/
 * 16-XMM sync blocks plus dead return-address stack pushes can be replaced by
 * the pure core calls and exact local post-call register values. */
static inline void mt8_c088_call_fe50(uint64_t A, uint64_t B, uint64_t O,
                                      uint64_t rsp, uint64_t *out_rax,
                                      uint64_t *out_r11) {
    mt8_fe50_core(A, B, O);
    *out_rax = rsp - 8ull;
    *out_r11 = rsp - 8ull;
}

static inline void mt8_c088_call_eb10(CPU *c, uint64_t rcx, uint64_t rdx,
                                      uint64_t r8, uint64_t r9, uint64_t rsp,
                                      uint64_t *out_rax, uint64_t *out_rcx,
                                      uint64_t *out_r10, uint64_t *out_r11) {
    const uint64_t sel = ((uint8_t)r9 == 0) ? 0x143986130ull : 0x143986100ull;
    c->fn = 0x14217eb10ull;
    const uint32_t mask = mt8_eb10_core(rcx, rdx, r8, sel);
    *out_rax = (mask == 0x3fu) ? 0ull : 1ull;
    *out_rcx = (uint64_t)mask;
    *out_r10 = 0x143986100ull;
    *out_r11 = rsp - 8ull;
}

/* V14A166 native ARM64/NEON replacement for F_140c088e0 (202 exclusive
 * samples in the V162 profile).  The translated body is a visibility/clip
 * evaluation routine: it normalizes vectors with an explicit rsqrt sequence,
 * calls the native F_14217fe50 matrix multiply and F_14217eb10 clip tester,
 * queries engine helpers, and updates a compact command/flag record.  This
 * native rewrite keeps all GPR/XMM values in host locals, removes the 7-reg
 * guest stack pushes, the 0x230-byte frame bookkeeping, the XMM6-15 and R12
 * stack save/restore traffic, and replaces all 12 full 16-GPR/16-XMM call
 * sync blocks with direct guest-ABI calls (all GPRs + XMM0-5 synced, caller
 * saved regs reloaded, return address pushed/popped exactly as before).  The
 * original guest frame addresses for stack objects passed to callees are
 * preserved so callee-visible pointers and results remain identical. */
void F_140c088e0(CPU *c) {
    static int s_reported = 0;
    if (!mt8_fast_funcs_enabled()) {
        if (!s_reported) {
            s_reported = 1;
            const char *sv = getenv("MT8_NATIVE_FAST_STATS");
            if (sv && sv[0] == '1' && sv[1] == '\0') {
                fprintf(stderr, "[MT8-NATIVE-FAST] F_140c088e0 native=0 fallback=orig\n");
            }
        }
        if (mt8_orig_F_140c088e0) mt8_orig_F_140c088e0(c);
        return;
    }
    if (!s_reported) {
        s_reported = 1;
        const char *sv = getenv("MT8_NATIVE_FAST_STATS");
        if (sv && sv[0] == '1' && sv[1] == '\0') {
            fprintf(stderr, "[MT8-NATIVE-FAST] F_140c088e0 native=1 arm64_neon=1 fallback_env=MT8_NATIVE_FAST_FUNCS\n");
        }
    }
    c->fn = 0x140c088e0ull;
    uint64_t cf = 0, zf = 0, sf = 0, of = 0, pr = 0; (void)cf; (void)zf; (void)sf; (void)of; (void)pr;
    uint64_t R_rax = C.rax, R_rcx = C.rcx, R_rdx = C.rdx, R_rbx = C.rbx, R_rsp = C.rsp, R_rbp = C.rbp, R_rsi = C.rsi, R_rdi = C.rdi, R_r8 = C.r8, R_r9 = C.r9, R_r10 = C.r10, R_r11 = C.r11, R_r12 = C.r12, R_r13 = C.r13, R_r14 = C.r14, R_r15 = C.r15;
    XMM X_0 = C.xmm[0], X_1 = C.xmm[1], X_2 = C.xmm[2], X_3 = C.xmm[3], X_4 = C.xmm[4], X_5 = C.xmm[5];
    XMM X_6 = {0}, X_7 = {0}, X_8 = {0}, X_9 = {0}, X_10 = {0}, X_11 = {0}, X_12 = {0}, X_13 = {0}, X_14 = {0}, X_15 = {0};
    const uint64_t entry_rsp = C.rsp;
    const uint64_t save_caller_rbx = C.rbx, save_caller_rbp = C.rbp, save_caller_rsi = C.rsi, save_caller_rdi = C.rdi;
    const uint64_t save_caller_r12 = C.r12, save_caller_r13 = C.r13, save_caller_r14 = C.r14, save_caller_r15 = C.r15;
    /* Skip 7 guest stack pushes + 0x230 sub: keep only resulting R_rsp/R_rbp
     * values so every stack-local offset and callee-visible stack object
     * address matches the original function exactly. */
    R_rsp = entry_rsp - 0x268ull;
    R_rbp = entry_rsp - 0x168ull;
    R_rax = (uint64_t)(rd64(0x1476291f8ull));
    { uint64_t r = (uint64_t)(R_rax ^ R_rsp); cf = 0; of = 0; zf = ((r) & 0xFFFFFFFFFFFFFFFFull) == 0; sf = ((r) >> 63) & 1; pr = (uint8_t)(r); R_rax = (uint64_t)(r); }
    wr64((uint64_t)(R_rbp + 0x80ull), (uint64_t)(R_rax));
    R_rax = (uint64_t)(rd64((uint64_t)(R_rcx + 0x50ull)));
    R_rdi = (uint64_t)(R_rcx);
    R_r13 = (uint64_t)(rd64((uint64_t)(R_rcx + 0x10ull)));
    R_r14 = (uint64_t)(R_rdx);
    R_r8 = (uint64_t)(rd64((uint64_t)(R_rcx + 0x18ull)));
    wrs64((uint64_t)(R_rsp + 0x70ull), (uint64_t)(R_rax));
    wrs64((uint64_t)(R_rsp + 0x50ull), (uint64_t)(R_rcx));
    R_rcx = (uint64_t)((uint64_t)(int64_t)(int32_t)rd32((uint64_t)(R_rdx + 0x70ull)));
    R_r15 = (uint64_t)(rd64((uint64_t)(R_r13 + 0x100028ull)));
    R_r11 = (uint32_t)(rd32((uint64_t)(R_r8 + 0x68ull)));
    R_rsi = (uint32_t)((uint32_t)R_rcx);
    { __int128 p = (__int128)(int64_t)R_rsi * (int64_t)(uint64_t)0x44ull; uint64_t r = (uint64_t)p; cf = of = p != (__int128)(int64_t)r; zf = ((r) & 0xFFFFFFFFFFFFFFFFull) == 0; sf = ((r) >> 63) & 1; pr = (uint8_t)(r); R_rax = (uint64_t)(r); }
    R_r9 = (uint64_t)(rd64((uint64_t)(R_r15 + 0x168ull)));
    R_rbx = (uint64_t)(rd64((uint64_t)(R_r15 + 0xd8ull)));
    wr64((uint64_t)(R_rbp + 0xffffffffffffff80ull), (uint64_t)(R_rax));
    wrs64((uint64_t)(R_rsp + 0x58ull), (uint64_t)(R_r8));
    X_1 = rdx((uint64_t)(R_r9 + R_rax + 0x10ull));
    R_rbx = (uint64_t)(rd64((uint64_t)(R_rbx + R_rsi*8u)));
    wrs32((uint64_t)(R_rsp + 0x34ull), (uint32_t)((uint32_t)R_r11));
    wrx((uint64_t)(R_rbp + 0xffffffffffffffa0ull), X_1);
    wrs32((uint64_t)(R_rsp + 0x68ull), (uint32_t)((uint32_t)R_rcx));
    X_1 = rdx((uint64_t)(R_r9 + R_rax + 0x30ull));
    X_0 = rdx((uint64_t)(R_r9 + R_rax));
    R_rax = (uint64_t)(rd64((uint64_t)(R_r13 + 0x100030ull)));
    wrx((uint64_t)(R_rbp + 0xffffffffffffffc0ull), X_1);
    wrx((uint64_t)(R_rbp + 0xffffffffffffff90ull), X_0);
    wrs64((uint64_t)(R_rsp + 0x78ull), (uint64_t)(R_rax));
    { uint8_t r = (uint8_t)((uint8_t)R_rbx & (uint8_t)0x1ull); cf = 0; of = 0; zf = ((r) & 0xFFu) == 0; sf = ((r) >> 7) & 1; pr = (uint8_t)(r);  }
    if (!zf) goto L_140c089a9;
    { uint64_t v = R_rbx, b = (uint64_t)1 << (24 & 63); cf = (v & b) != 0;  }
    if (!cf) goto L_140c089a2;
    R_rax = (uint64_t)(rd64(0x149a0a1d0ull));
    { uint32_t a = rd32((uint64_t)(R_rax + 0x8ull)), b = (uint32_t)0x0ull, r; uint64_t cf_in = cf; (void)cf_in; r = (uint32_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 31) & 1; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r);  }
    if (!zf) goto L_140c089a9;
L_140c089a2:;
    wrs8((uint64_t)(R_rsp + 0x30ull), (uint8_t)((uint8_t)0x0ull));
    goto L_140c089ae;
L_140c089a9:;
    wrs8((uint64_t)(R_rsp + 0x30ull), (uint8_t)((uint8_t)0x1ull));
L_140c089ae:;
    R_rax = (uint64_t)(rd64((uint64_t)(R_r15 + 0x90ull)));
    R_r10 = (uint64_t)(rd64((uint64_t)(R_r13 + 0x8ull)));
    wrs64((uint64_t)(R_rsp + 0x48ull), (uint64_t)(R_rcx));
    R_rcx = (uint32_t)((uint32_t)rd8((uint64_t)(R_rcx + R_rax)));
    R_rdx = (uint32_t)(rd32((uint64_t)(R_r10 + 0xbbcull)));
    { uint8_t r = (uint8_t)((uint8_t)R_rcx & (uint8_t)R_rdx); cf = 0; of = 0; zf = ((r) & 0xFFu) == 0; sf = ((r) >> 7) & 1; pr = (uint8_t)(r); R_rcx = (R_rcx & ~0xFFull) | (uint8_t)(r); }
    { uint8_t a = (uint8_t)R_rcx, b = (uint8_t)R_rdx, r; uint64_t cf_in = cf; (void)cf_in; r = (uint8_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 7) & 1; zf = ((r) & 0xFFu) == 0; sf = ((r) >> 7) & 1; pr = (uint8_t)(r);  }
    if (!zf) goto L_140c09678;
    R_rax = (uint32_t)(rd32((uint64_t)(R_rbp + 0xffffffffffffffc8ull)));
    X_6 = rdcx(0x143988620ull);
    X_7 = rdcx(0x143988610ull);
    X_8 = rdcx(0x14aa67de0ull);
    { uint32_t a = (uint32_t)R_rax, b = (uint32_t)0xffffffffull, r; uint64_t cf_in = cf; (void)cf_in; r = (uint32_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 31) & 1; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r);  }
    if (zf) goto L_140c08ac3;
    R_rcx = (uint64_t)(rd64((uint64_t)(R_r15 + 0x48ull)));
    R_rdx = (uint64_t)((uint64_t)(R_rax + R_rax*2u));
    { XMM x = {0}; x.d[0] = rdd((uint64_t)(R_r10 + 0xc6cull)); X_0 = x; }
    { __int128 p = (__int128)(int64_t)R_rax * (int64_t)(uint64_t)0x44ull; uint64_t r = (uint64_t)p; cf = of = p != (__int128)(int64_t)r; zf = ((r) & 0xFFFFFFFFFFFFFFFFull) == 0; sf = ((r) >> 63) & 1; pr = (uint8_t)(r); R_r8 = (uint64_t)(r); }
    X_4 = rdx((uint64_t)(R_rcx + R_rdx*8u));
    X_2 = rdx((uint64_t)(R_rcx + R_rdx*8u + 0x8ull));
    R_rax = (uint32_t)(rd32((uint64_t)(R_r10 + 0xc74ull)));
    { XMM s_ = X_2, d_ = X_2; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 1, 2, 7, 7); X_2 = d_; }
    X_3 = X_2;
    wr32((uint64_t)(R_rbp + 0xfffffffffffffff8ull), (uint32_t)((uint32_t)R_rax));
    X_1 = rdx((uint64_t)(R_rbp + 0xfffffffffffffff0ull));
    X_1.d[0] = X_0.d[0];
    X_0 = X_4;
    { XMM s_ = X_1, d_ = X_0; __typeof__(d_.vf) a = d_.vf, b = s_.vf; d_.vf = VSEL(a < b, a, b); X_0 = d_; }
    { XMM s_ = X_1, d_ = X_3; __typeof__(d_.vf) a = d_.vf, b = s_.vf; d_.vf = VSEL(a > b, a, b); X_3 = d_; }
    { XMM b = X_0, a = X_4; a.vf = a.vf - b.vf; X_4 = a; }
    wrx((uint64_t)(R_rbp + 0xfffffffffffffff0ull), X_1);
    { XMM b = X_2, a = X_3; a.vf = a.vf - b.vf; X_3 = a; }
    X_2 = (XMM){0};
    { XMM b = X_3, a = X_4; a.vf = a.vf + b.vf; X_4 = a; }
    { XMM s_ = X_4, d_ = X_4, r_ = {0}; float t = 0; for (int k = 0; k < 4; k++) if (127 >> (4 + k) & 1) t += d_.f[k] * s_.f[k]; for (int k = 0; k < 4; k++) if (127 >> k & 1) r_.f[k] = t; X_4 = r_; }
    X_2.f[0] = X_4.f[0];
    { __typeof__(X_2.f[0]) b = X_8.f[0]; X_2.f[0] = X_2.f[0] > b ? X_2.f[0] : b; }
    X_0.f[0] = 1.0f / sqrtf(X_2.f[0]);
    X_1 = X_2;
    X_1.f[0] = X_1.f[0] * X_0.f[0];
    X_1.f[0] = X_1.f[0] * X_0.f[0];
    X_1.f[0] = X_1.f[0] - X_7.f[0];
    X_1.f[0] = X_1.f[0] * X_0.f[0];
    { XMM x = {0}; x.f[0] = rdf((uint64_t)(R_r8 + R_r9 + 0x18ull)); X_0 = x; }
    X_0.f[0] = X_0.f[0] * rdf((uint64_t)(R_r14 + 0x94ull));
    X_1.f[0] = X_1.f[0] * X_6.f[0];
    X_2.f[0] = X_2.f[0] * X_1.f[0];
    X_2.f[0] = X_2.f[0] * X_1.f[0];
    X_2.f[0] = X_2.f[0] - X_7.f[0];
    X_2.f[0] = X_2.f[0] * X_1.f[0];
    X_2.f[0] = X_2.f[0] * X_6.f[0];
    X_2.f[0] = X_2.f[0] * X_4.f[0];
    { double a = X_2.f[0], b = X_0.f[0]; if (a != a || b != b) { zf = cf = 1; pr = 0; } else { zf = a == b; cf = a < b; pr = 1; } of = 0; sf = 0; }
    R_rax = (R_rax & ~0xFFull) | (uint8_t)((!cf) ? 1 : 0);
    { uint8_t r = (uint8_t)((uint8_t)R_rax & (uint8_t)R_rax); cf = 0; of = 0; zf = ((r) & 0xFFu) == 0; sf = ((r) >> 7) & 1; pr = (uint8_t)(r);  }
    if (!zf) goto L_140c0965f;
    R_r8 = (uint64_t)(rds64((uint64_t)(R_rsp + 0x58ull)));
L_140c08ac3:;
    { XMM x = {0}; x.f[0] = rdf((uint64_t)(R_rbp + 0xffffffffffffffa8ull)); X_5 = x; }
    X_0 = (XMM){0};
    { double a = X_5.f[0], b = X_0.f[0]; if (a != a || b != b) { zf = cf = 1; pr = 0; } else { zf = a == b; cf = a < b; pr = 1; } of = 0; sf = 0; }
    wrx((uint64_t)(R_rbp + 0xffffffffffffffe0ull), X_0);
    if ((cf||zf)) goto L_140c08b7d;
    R_rcx = (uint64_t)(rd64((uint64_t)(R_r15 + 0x48ull)));
    R_rdx = (uint64_t)((uint64_t)(R_rsi + R_rsi*2u));
    R_rax = (uint32_t)(rd32((uint64_t)(R_r10 + 0xc74ull)));
    { XMM x = {0}; x.d[0] = rdd((uint64_t)(R_r10 + 0xc6cull)); X_0 = x; }
    X_5.f[0] = X_5.f[0] * rdf((uint64_t)(R_r14 + 0x94ull));
    wr32((uint64_t)(R_rbp + 0xfffffffffffffff8ull), (uint32_t)((uint32_t)R_rax));
    X_4 = rdx((uint64_t)(R_rcx + R_rdx*8u));
    X_1 = rdx((uint64_t)(R_rbp + 0xfffffffffffffff0ull));
    X_2 = rdx((uint64_t)(R_rcx + R_rdx*8u + 0x8ull));
    X_1.d[0] = X_0.d[0];
    X_0 = X_4;
    { XMM s_ = X_2, d_ = X_2; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 1, 2, 7, 7); X_2 = d_; }
    X_3 = X_2;
    wrx((uint64_t)(R_rbp + 0xfffffffffffffff0ull), X_1);
    { XMM s_ = X_1, d_ = X_0; __typeof__(d_.vf) a = d_.vf, b = s_.vf; d_.vf = VSEL(a < b, a, b); X_0 = d_; }
    { XMM s_ = X_1, d_ = X_3; __typeof__(d_.vf) a = d_.vf, b = s_.vf; d_.vf = VSEL(a > b, a, b); X_3 = d_; }
    { XMM b = X_0, a = X_4; a.vf = a.vf - b.vf; X_4 = a; }
    { XMM b = X_2, a = X_3; a.vf = a.vf - b.vf; X_3 = a; }
    X_2 = (XMM){0};
    { XMM b = X_3, a = X_4; a.vf = a.vf + b.vf; X_4 = a; }
    { XMM s_ = X_4, d_ = X_4, r_ = {0}; float t = 0; for (int k = 0; k < 4; k++) if (127 >> (4 + k) & 1) t += d_.f[k] * s_.f[k]; for (int k = 0; k < 4; k++) if (127 >> k & 1) r_.f[k] = t; X_4 = r_; }
    X_2.f[0] = X_4.f[0];
    { __typeof__(X_2.f[0]) b = X_8.f[0]; X_2.f[0] = X_2.f[0] > b ? X_2.f[0] : b; }
    X_0.f[0] = 1.0f / sqrtf(X_2.f[0]);
    X_1 = X_2;
    X_1.f[0] = X_1.f[0] * X_0.f[0];
    X_1.f[0] = X_1.f[0] * X_0.f[0];
    X_1.f[0] = X_1.f[0] - X_7.f[0];
    X_1.f[0] = X_1.f[0] * X_0.f[0];
    X_1.f[0] = X_1.f[0] * X_6.f[0];
    X_2.f[0] = X_2.f[0] * X_1.f[0];
    X_2.f[0] = X_2.f[0] * X_1.f[0];
    X_2.f[0] = X_2.f[0] - X_7.f[0];
    X_2.f[0] = X_2.f[0] * X_1.f[0];
    X_2.f[0] = X_2.f[0] * X_6.f[0];
    X_2.f[0] = X_2.f[0] * X_4.f[0];
    { double a = X_2.f[0], b = X_5.f[0]; if (a != a || b != b) { zf = cf = 1; pr = 0; } else { zf = a == b; cf = a < b; pr = 1; } of = 0; sf = 0; }
    R_rax = (R_rax & ~0xFFull) | (uint8_t)((!cf) ? 1 : 0);
    { uint8_t r = (uint8_t)((uint8_t)R_rax & (uint8_t)R_rax); cf = 0; of = 0; zf = ((r) & 0xFFu) == 0; sf = ((r) >> 7) & 1; pr = (uint8_t)(r);  }
    if (zf) goto L_140c0965f;
L_140c08b7d:;
    R_rax = (uint64_t)(rd64((uint64_t)(R_r14 + 0x78ull)));
    R_rcx = (uint64_t)(R_rsi);
    { uint64_t a = R_rcx, r; uint32_t k = 6; if (k) { r = (uint64_t)(a << k); cf = (a >> (64 - k)) & 1; of = ((r >> 63) & 1) ^ cf; zf = ((r) & 0xFFFFFFFFFFFFFFFFull) == 0; sf = ((r) >> 63) & 1; pr = (uint8_t)(r); R_rcx = (uint64_t)(r); } }
    R_r12 = (uint64_t)(rd64((uint64_t)(R_r15 + 0xf0ull)));
    { uint64_t a = R_r12, b = R_rcx, r; uint64_t cf_in = cf; (void)cf_in; r = (uint64_t)(a + b); cf = r < a; of = ((~(a ^ b) & (a ^ r)) >> 63) & 1; zf = ((r) & 0xFFFFFFFFFFFFFFFFull) == 0; sf = ((r) >> 63) & 1; pr = (uint8_t)(r); R_r12 = (uint64_t)(r); }
    wrs64((uint64_t)(R_rsp + 0x40ull), (uint64_t)(R_rax));
    wrs64((uint64_t)(R_rsp + 0x60ull), (uint64_t)(R_rcx));
    { uint32_t r = (uint32_t)((uint32_t)R_r11 & (uint32_t)R_r11); cf = 0; of = 0; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r);  }
    if (!zf) goto L_140c08be4;
    { uint8_t r = (uint8_t)(rd8((uint64_t)(R_r13 + 0x10008dull)) & (uint8_t)0x4ull); cf = 0; of = 0; zf = ((r) & 0xFFu) == 0; sf = ((r) >> 7) & 1; pr = (uint8_t)(r);  }
    if (!zf) goto L_140c08be4;
    R_rcx = (uint64_t)((uint64_t)(R_r8 + 0x240ull));
    R_rdx = (uint64_t)(R_r12);
    R_r8 = (uint64_t)((uint64_t)(R_rbp + 0x40ull));
    mt8_c088_call_fe50(R_rcx, R_rdx, R_r8, R_rsp, &R_rax, &R_r11);
    R_rdx = (uint64_t)(rds64((uint64_t)(R_rsp + 0x40ull)));
    R_r8 = (uint64_t)((uint64_t)(R_rsp + 0x31ull));
    R_r9 = (R_r9 & ~0xFFull) | (uint8_t)((uint8_t)0x1ull);
    R_rcx = (uint64_t)((uint64_t)(R_rbp + 0x40ull));
    mt8_c088_call_eb10(c, R_rcx, R_rdx, R_r8, R_r9, R_rsp, &R_rax, &R_rcx, &R_r10, &R_r11);
    { uint8_t r = (uint8_t)((uint8_t)R_rax & (uint8_t)R_rax); cf = 0; of = 0; zf = ((r) & 0xFFu) == 0; sf = ((r) >> 7) & 1; pr = (uint8_t)(r);  }
    if (!zf) goto L_140c09657;
L_140c08be4:;
    R_rcx = (uint64_t)(rds64((uint64_t)(R_rsp + 0x70ull)));
    R_r8 = (uint64_t)((uint64_t)(R_rbp));
    { uint64_t a = R_rcx, b = (uint64_t)0x28ull, r; uint64_t cf_in = cf; (void)cf_in; r = (uint64_t)(a + b); cf = r < a; of = ((~(a ^ b) & (a ^ r)) >> 63) & 1; zf = ((r) & 0xFFFFFFFFFFFFFFFFull) == 0; sf = ((r) >> 63) & 1; pr = (uint8_t)(r); R_rcx = (uint64_t)(r); }
    R_rdx = (uint64_t)(R_r12);
    mt8_c088_call_fe50(R_rcx, R_rdx, R_r8, R_rsp, &R_rax, &R_r11);
    { uint8_t r = (uint8_t)(rd8((uint64_t)(R_r13 + 0x10008dull)) & (uint8_t)0x4ull); cf = 0; of = 0; zf = ((r) & 0xFFu) == 0; sf = ((r) >> 7) & 1; pr = (uint8_t)(r);  }
    if (!zf) goto L_140c08c21;
    R_rdx = (uint64_t)(rds64((uint64_t)(R_rsp + 0x40ull)));
    R_r8 = (uint64_t)((uint64_t)(R_rsp + 0x31ull));
    R_r9 = (uint32_t)(0); cf = 0; of = 0; zf = 1; sf = 0; pr = 0;
    R_rcx = (uint64_t)((uint64_t)(R_rbp));
    mt8_c088_call_eb10(c, R_rcx, R_rdx, R_r8, R_r9, R_rsp, &R_rax, &R_rcx, &R_r10, &R_r11);
    { uint8_t r = (uint8_t)((uint8_t)R_rax & (uint8_t)R_rax); cf = 0; of = 0; zf = ((r) & 0xFFu) == 0; sf = ((r) >> 7) & 1; pr = (uint8_t)(r);  }
    if (!zf) goto L_140c09657;
L_140c08c21:;
    { uint8_t a = rd8((uint64_t)(R_r14 + 0x90ull)), b = (uint8_t)0x0ull, r; uint64_t cf_in = cf; (void)cf_in; r = (uint8_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 7) & 1; zf = ((r) & 0xFFu) == 0; sf = ((r) >> 7) & 1; pr = (uint8_t)(r);  }
    if (!zf) goto L_140c08c38;
    { uint8_t a = rd8((uint64_t)(R_rdi + 0x24ull)), b = (uint8_t)0x0ull, r; uint64_t cf_in = cf; (void)cf_in; r = (uint8_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 7) & 1; zf = ((r) & 0xFFu) == 0; sf = ((r) >> 7) & 1; pr = (uint8_t)(r);  }
    if (zf) goto L_140c08c38;
    wrs8((uint64_t)(R_rsp + 0x33ull), (uint8_t)((uint8_t)0x0ull));
    goto L_140c08c6f;
L_140c08c38:;
    R_rcx = (uint64_t)(rd64((uint64_t)(R_r13 + 0x8ull)));
    R_r8 = (uint64_t)((uint64_t)(R_rsp + 0x31ull));
    R_rdx = (uint64_t)(rd64((uint64_t)(R_r14 + 0x80ull)));
    { uint64_t a = R_rcx, b = (uint64_t)0x1858ull, r; uint64_t cf_in = cf; (void)cf_in; r = (uint64_t)(a + b); cf = r < a; of = ((~(a ^ b) & (a ^ r)) >> 63) & 1; zf = ((r) & 0xFFFFFFFFFFFFFFFFull) == 0; sf = ((r) >> 63) & 1; pr = (uint8_t)(r); R_rcx = (uint64_t)(r); }
    R_r9 = (uint32_t)(0); cf = 0; of = 0; zf = 1; sf = 0; pr = 0;
    wrs8((uint64_t)(R_rsp + 0x33ull), (uint8_t)((uint8_t)0x1ull));
    mt8_c088_call_eb10(c, R_rcx, R_rdx, R_r8, R_r9, R_rsp, &R_rax, &R_rcx, &R_r10, &R_r11);
    R_rax = (uint32_t)((uint32_t)rds8((uint64_t)(R_rsp + 0x31ull)));
    { uint8_t r = (uint8_t)((uint8_t)R_rax ^ rd8((uint64_t)(R_r14 + 0x60ull))); cf = 0; of = 0; zf = ((r) & 0xFFu) == 0; sf = ((r) >> 7) & 1; pr = (uint8_t)(r); R_rax = (R_rax & ~0xFFull) | (uint8_t)(r); }
    { uint8_t r = (uint8_t)(rds8((uint64_t)(R_rsp + 0x31ull)) & (uint8_t)R_rax); cf = 0; of = 0; zf = ((r) & 0xFFu) == 0; sf = ((r) >> 7) & 1; pr = (uint8_t)(r);  }
    if (!zf) goto L_140c09657;
L_140c08c6f:;
    R_r12 = (uint32_t)((uint32_t)rd16((uint64_t)(R_rbp + 0xffffffffffffff92ull)));
    R_rax = (uint32_t)((uint32_t)0xffull);
    { uint16_t a = (uint16_t)R_r12, r; uint32_t k = 5; if (k) { r = (uint16_t)(a >> k); cf = (a >> (k - 1)) & 1; of = (a >> 15) & 1; zf = ((r) & 0xFFFFu) == 0; sf = ((r) >> 15) & 1; pr = (uint8_t)(r); R_r12 = (R_r12 & ~0xFFFFull) | (uint16_t)(r); } }
    { uint16_t r = (uint16_t)((uint16_t)R_r12 & (uint16_t)R_rax); cf = 0; of = 0; zf = ((r) & 0xFFFFu) == 0; sf = ((r) >> 15) & 1; pr = (uint8_t)(r); R_r12 = (R_r12 & ~0xFFFFull) | (uint16_t)(r); }
    if (zf) goto L_140c09657;
    R_rax = (uint64_t)(rd64(0x149a09810ull));
    R_rdi = (uint64_t)(rd64((uint64_t)(R_r13 + 0x8ull)));
    { uint32_t a = rd32((uint64_t)(R_rax + 0x8ull)), b = (uint32_t)0xffffffffull, r; uint64_t cf_in = cf; (void)cf_in; r = (uint32_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 31) & 1; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r);  }
    if (zf) goto L_140c08cbd;
    R_rcx = (uint64_t)((uint64_t)(R_rdi + 0xb20ull));
    wrs64(R_rsp - 8ull, 0x140c08ca5ull);
    C.rax = R_rax; C.rcx = R_rcx; C.rdx = R_rdx; C.rbx = R_rbx; C.rbp = R_rbp; C.rsi = R_rsi; C.rdi = R_rdi;
    C.r8 = R_r8; C.r9 = R_r9; C.r10 = R_r10; C.r11 = R_r11; C.r12 = R_r12; C.r13 = R_r13; C.r14 = R_r14; C.r15 = R_r15;
    C.rsp = R_rsp - 8ull;
    C.xmm[0] = X_0; C.xmm[1] = X_1; C.xmm[2] = X_2; C.xmm[3] = X_3; C.xmm[4] = X_4; C.xmm[5] = X_5;
    F_140c5a8a0(c);
    R_rax = C.rax; R_rcx = C.rcx; R_rdx = C.rdx; R_rsp = C.rsp; R_r8 = C.r8; R_r9 = C.r9; R_r10 = C.r10; R_r11 = C.r11;
    X_0 = C.xmm[0]; X_1 = C.xmm[1]; X_2 = C.xmm[2]; X_3 = C.xmm[3]; X_4 = C.xmm[4]; X_5 = C.xmm[5];
    { uint8_t r = (uint8_t)((uint8_t)R_rax & (uint8_t)R_rax); cf = 0; of = 0; zf = ((r) & 0xFFu) == 0; sf = ((r) >> 7) & 1; pr = (uint8_t)(r);  }
    if (!zf) goto L_140c08cbd;
    { uint8_t a = rd8((uint64_t)(R_rdi + 0xbb6ull)), b = (uint8_t)R_rax, r; uint64_t cf_in = cf; (void)cf_in; r = (uint8_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 7) & 1; zf = ((r) & 0xFFu) == 0; sf = ((r) >> 7) & 1; pr = (uint8_t)(r);  }
    if (!zf) goto L_140c08cbd;
    { uint8_t a = rd8((uint64_t)(R_rdi + 0xbb7ull)), b = (uint8_t)R_rax, r; uint64_t cf_in = cf; (void)cf_in; r = (uint8_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 7) & 1; zf = ((r) & 0xFFu) == 0; sf = ((r) >> 7) & 1; pr = (uint8_t)(r);  }
    if (!zf) goto L_140c08cbd;
    R_rax = (R_rax & ~0xFFull) | (uint8_t)((uint8_t)0x1ull);
    goto L_140c08cbf;
L_140c08cbd:;
    R_rax = (R_rax & ~0xFFull) | (uint8_t)(0); cf = 0; of = 0; zf = 1; sf = 0; pr = 0;
L_140c08cbf:;
    R_rdx = (uint32_t)(rds32((uint64_t)(R_rsp + 0x34ull)));
    R_r10 = (uint32_t)(0); cf = 0; of = 0; zf = 1; sf = 0; pr = 0;
    { XMM x = {0}; x.f[0] = rdcf(0x143432b64ull); X_7 = x; }
    { uint32_t a = (uint32_t)R_rdx, b = (uint32_t)0x2ull, r; uint64_t cf_in = cf; (void)cf_in; r = (uint32_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 31) & 1; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r);  }
    if (zf) goto L_140c0922b;
    { uint8_t a = rds8((uint64_t)(R_rsp + 0x33ull)), b = (uint8_t)0x1ull, r; uint64_t cf_in = cf; (void)cf_in; r = (uint8_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 7) & 1; zf = ((r) & 0xFFu) == 0; sf = ((r) >> 7) & 1; pr = (uint8_t)(r);  }
    if (!zf) goto L_140c0922b;
    { uint8_t r = (uint8_t)((uint8_t)R_rax & (uint8_t)R_rax); cf = 0; of = 0; zf = ((r) & 0xFFu) == 0; sf = ((r) >> 7) & 1; pr = (uint8_t)(r);  }
    if (zf) goto L_140c0922b;
    R_r8 = (uint64_t)(rd64((uint64_t)(R_r15 + 0x48ull)));
    R_rdi = (uint64_t)((uint64_t)(R_rsi + R_rsi*2u));
    R_rax = (uint64_t)(rd64((uint64_t)(R_r13 + 0x8ull)));
    X_8 = (XMM){0};
    X_11 = rdcx(0x14aa67de0ull);
    X_15 = rdcx(0x143988610ull);
    { XMM x = {0}; x.f[0] = rdf((uint64_t)(R_r8 + R_rdi*8u + 0x10ull)); X_1 = x; }
    X_1.f[0] = X_1.f[0] + rdf((uint64_t)(R_r8 + R_rdi*8u + 0x4ull));
    { XMM x = {0}; x.d[0] = rdd((uint64_t)(R_rax + 0xc6cull)); X_4 = x; }
    { XMM x = {0}; x.f[0] = rdf((uint64_t)(R_rax + 0xc74ull)); X_3 = x; }
    X_5 = X_4;
    { XMM x = {0}; x.f[0] = rdf((uint64_t)(R_r8 + R_rdi*8u + 0xcull)); X_0 = x; }
    X_0.f[0] = X_0.f[0] + rdf((uint64_t)(R_r8 + R_rdi*8u));
    { XMM x = {0}; x.f[0] = rdf((uint64_t)(R_r8 + R_rdi*8u + 0x14ull)); X_2 = x; }
    X_2.f[0] = X_2.f[0] + rdf((uint64_t)(R_r8 + R_rdi*8u + 0x8ull));
    X_10 = rdcx(0x143988620ull);
    R_rcx = (uint32_t)(rd32(0x14b2fbe50ull));
    R_rax = (uint64_t)(rd64((uint64_t)(C.gsbase + 0x58ull)));
    X_1.f[0] = X_1.f[0] * X_7.f[0];
    R_rdx = (uint32_t)((uint32_t)0xa00ull);
    { XMM s_ = X_5, d_ = X_5; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 1, 1, 5, 5); X_5 = d_; }
    R_rax = (uint64_t)(rd64((uint64_t)(R_rax + R_rcx*8u)));
    X_5.f[0] = X_5.f[0] - X_1.f[0];
    X_0.f[0] = X_0.f[0] * X_7.f[0];
    wrs64((uint64_t)(R_rsp + 0x40ull), (uint64_t)(R_r8));
    wrd((uint64_t)(R_rbp + 0xfffffffffffffff0ull), X_4.d[0]);
    R_rcx = (uint32_t)(rd32((uint64_t)(R_rdx + R_rax)));
    { uint32_t a = rd32(0x149a0a260ull), b = (uint32_t)R_rcx, r; uint64_t cf_in = cf; (void)cf_in; r = (uint32_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 31) & 1; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r);  }
    X_4.f[0] = X_4.f[0] - X_0.f[0];
    X_5.f[0] = X_5.f[0] * X_5.f[0];
    X_2.f[0] = X_2.f[0] * X_7.f[0];
    X_4.f[0] = X_4.f[0] * X_4.f[0];
    X_3.f[0] = X_3.f[0] - X_2.f[0];
    X_5.f[0] = X_5.f[0] + X_4.f[0];
    X_3.f[0] = X_3.f[0] * X_3.f[0];
    X_5.f[0] = X_5.f[0] + X_3.f[0];
    X_8.f[0] = X_5.f[0];
    { __typeof__(X_8.f[0]) b = X_11.f[0]; X_8.f[0] = X_8.f[0] > b ? X_8.f[0] : b; }
    X_0 = X_8;
    X_1 = X_8;
    X_0.f[0] = 1.0f / sqrtf(X_0.f[0]);
    X_1.f[0] = X_1.f[0] * X_0.f[0];
    X_1.f[0] = X_1.f[0] * X_0.f[0];
    X_1.f[0] = X_1.f[0] - X_15.f[0];
    X_1.f[0] = X_1.f[0] * X_0.f[0];
    X_1.f[0] = X_1.f[0] * X_10.f[0];
    X_8.f[0] = X_8.f[0] * X_1.f[0];
    X_8.f[0] = X_8.f[0] * X_1.f[0];
    X_8.f[0] = X_8.f[0] - X_15.f[0];
    X_8.f[0] = X_8.f[0] * X_1.f[0];
    X_8.f[0] = X_8.f[0] * X_10.f[0];
    X_8.f[0] = X_8.f[0] * X_5.f[0];
    if ((!zf&&sf==of)) goto L_140c09699;
    goto L_140c08e3f;
L_140c08e1f:;
    R_r8 = (uint64_t)(rds64((uint64_t)(R_rsp + 0x40ull)));
    R_r10 = (uint32_t)(0); cf = 0; of = 0; zf = 1; sf = 0; pr = 0;
    X_11 = rdcx(0x14aa67de0ull);
    X_10 = rdcx(0x143988620ull);
    X_15 = rdcx(0x143988610ull);
L_140c08e3f:;
    R_rax = (uint64_t)(rd64(0x149a09810ull));
    R_r9 = (uint64_t)(0x149a0a248ull);
    R_rcx = (uint32_t)(rd32((uint64_t)(R_rax + 0x8ull)));
    { uint32_t r = (uint32_t)((uint32_t)R_rcx & (uint32_t)R_rcx); cf = 0; of = 0; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r);  }
    R_rax = (uint32_t)((uint32_t)0x2ull);
    R_rcx = (uint32_t)((sf) ? (uint32_t)R_r10 : (uint32_t)R_rcx);
    { uint32_t a = (uint32_t)R_rcx, b = (uint32_t)R_rax, r; uint64_t cf_in = cf; (void)cf_in; r = (uint32_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 31) & 1; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r);  }
    R_rcx = (uint32_t)(((!zf&&sf==of)) ? (uint32_t)R_rax : (uint32_t)R_rcx);
    R_rax = (uint64_t)((uint64_t)(int64_t)(int32_t)(uint32_t)R_rcx);
    R_r9 = (uint64_t)(rd64((uint64_t)(R_r9 + R_rax*8u)));
    R_rax = (uint32_t)((uint32_t)rd16((uint64_t)(R_rbp + 0xffffffffffffff92ull)));
    { uint32_t a = (uint32_t)R_rax, r; uint32_t k = 5; if (k) { r = (uint32_t)(a >> k); cf = (a >> (k - 1)) & 1; of = (a >> 31) & 1; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r); R_rax = (uint32_t)(r); } else { R_rax = (uint32_t)(a); } }
    R_rdx = (uint32_t)((uint32_t)(uint8_t)R_rax);
    { uint16_t a = (uint16_t)R_r12, b = (uint16_t)0x7ull, r; uint64_t cf_in = cf; (void)cf_in; r = (uint16_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 15) & 1; zf = ((r) & 0xFFFFu) == 0; sf = ((r) >> 15) & 1; pr = (uint8_t)(r);  }
    if (!zf) goto L_140c09003;
    { XMM x = {0}; x.f[0] = rdf((uint64_t)(R_r8 + R_rdi*8u + 0xcull)); X_7 = x; }
    R_rdx = (uint32_t)((uint32_t)R_r10);
    X_7.f[0] = X_7.f[0] - rdf((uint64_t)(R_r8 + R_rdi*8u));
    { XMM x = {0}; x.f[0] = rdf((uint64_t)(R_r8 + R_rdi*8u + 0x10ull)); X_4 = x; }
    R_rcx = (uint64_t)(R_r10);
    X_4.f[0] = X_4.f[0] - rdf((uint64_t)(R_r8 + R_rdi*8u + 0x4ull));
    R_rax = (uint64_t)(rds64((uint64_t)(R_rsp + 0x58ull)));
    { XMM x = {0}; x.f[0] = rdf((uint64_t)(R_r8 + R_rdi*8u + 0x14ull)); X_5 = x; }
    X_5.f[0] = X_5.f[0] - rdf((uint64_t)(R_r8 + R_rdi*8u + 0x8ull));
    X_6 = rdx((uint64_t)(R_r8 + R_rdi*8u));
    X_3 = rdx((uint64_t)(R_r8 + R_rdi*8u + 0x8ull));
    X_1 = X_4;
    X_4.f[0] = X_4.f[0] * X_4.f[0];
    { XMM s_ = X_3, d_ = X_3; d_.vu = __builtin_shufflevector(d_.vu, s_.vu, 1, 2, 7, 7); X_3 = d_; }
    X_0 = X_5;
    X_2 = X_0;
    X_5.f[0] = X_5.f[0] * X_5.f[0];
    X_0 = X_1;
    X_1 = X_7;
    { __typeof__(X_0.f[0]) b = X_2.f[0]; X_0.f[0] = X_0.f[0] > b ? X_0.f[0] : b; }
    X_7.f[0] = X_7.f[0] * X_7.f[0];
    X_9 = X_1;
    { XMM x = {0}; x.d[0] = rdd((uint64_t)(R_rax + 0x198ull)); X_1 = x; }
    R_rax = (uint32_t)(rd32((uint64_t)(R_rax + 0x1a0ull)));
    X_7.f[0] = X_7.f[0] + X_4.f[0];
    wr32((uint64_t)(R_rbp + 0xfffffffffffffff8ull), (uint32_t)((uint32_t)R_rax));
    X_2 = rdx((uint64_t)(R_rbp + 0xfffffffffffffff0ull));
    { __typeof__(X_9.f[0]) b = X_0.f[0]; X_9.f[0] = X_9.f[0] > b ? X_9.f[0] : b; }
    R_rax = (uint64_t)(rds64((uint64_t)(R_rsp + 0x70ull)));
    X_2.d[0] = X_1.d[0];
    X_0 = X_6;
    wrx((uint64_t)(R_rbp + 0xfffffffffffffff0ull), X_2);
    { XMM s_ = X_2, d_ = X_0; __typeof__(d_.vf) a = d_.vf, b = s_.vf; d_.vf = VSEL(a < b, a, b); X_0 = d_; }
    X_7.f[0] = X_7.f[0] + X_5.f[0];
    { XMM b = X_0, a = X_6; a.vf = a.vf - b.vf; X_6 = a; }
    X_0 = X_3;
    { XMM s_ = X_2, d_ = X_0; __typeof__(d_.vf) a = d_.vf, b = s_.vf; d_.vf = VSEL(a > b, a, b); X_0 = d_; }
    { XMM b = X_3, a = X_0; a.vf = a.vf - b.vf; X_0 = a; }
    X_3 = (XMM){0};
    { XMM b = X_0, a = X_6; a.vf = a.vf + b.vf; X_6 = a; }
    { XMM s_ = X_6, d_ = X_6, r_ = {0}; float t = 0; for (int k = 0; k < 4; k++) if (127 >> (4 + k) & 1) t += d_.f[k] * s_.f[k]; for (int k = 0; k < 4; k++) if (127 >> k & 1) r_.f[k] = t; X_6 = r_; }
    X_3.f[0] = X_6.f[0];
    { __typeof__(X_3.f[0]) b = X_11.f[0]; X_3.f[0] = X_3.f[0] > b ? X_3.f[0] : b; }
    X_0 = X_3;
    X_2 = X_3;
    X_0.f[0] = 1.0f / sqrtf(X_3.f[0]);
    X_2.f[0] = X_2.f[0] * X_0.f[0];
    X_2.f[0] = X_2.f[0] * X_0.f[0];
    X_2.f[0] = X_2.f[0] - X_15.f[0];
    X_2.f[0] = X_2.f[0] * X_0.f[0];
    X_0 = X_7;
    X_4 = X_0;
    { __typeof__(X_4.f[0]) b = X_11.f[0]; X_4.f[0] = X_4.f[0] > b ? X_4.f[0] : b; }
    X_2.f[0] = X_2.f[0] * X_10.f[0];
    X_0.f[0] = 1.0f / sqrtf(X_4.f[0]);
    X_1 = X_4;
    X_3.f[0] = X_3.f[0] * X_2.f[0];
    X_1.f[0] = X_1.f[0] * X_0.f[0];
    X_3.f[0] = X_3.f[0] * X_2.f[0];
    X_1.f[0] = X_1.f[0] * X_0.f[0];
    X_3.f[0] = X_3.f[0] - X_15.f[0];
    X_1.f[0] = X_1.f[0] - X_15.f[0];
    X_3.f[0] = X_3.f[0] * X_2.f[0];
    X_1.f[0] = X_1.f[0] * X_0.f[0];
    X_3.f[0] = X_3.f[0] * X_10.f[0];
    X_1.f[0] = X_1.f[0] * X_10.f[0];
    X_3.f[0] = X_3.f[0] * X_6.f[0];
    X_4.f[0] = X_4.f[0] * X_1.f[0];
    X_3.f[0] = X_3.f[0] + rdcf(0x14344dbe8ull);
    X_4.f[0] = X_4.f[0] * X_1.f[0];
    X_4.f[0] = X_4.f[0] - X_15.f[0];
    X_4.f[0] = X_4.f[0] * X_1.f[0];
    X_4.f[0] = X_4.f[0] * X_10.f[0];
    X_4.f[0] = X_4.f[0] * X_7.f[0];
    { XMM x = {0}; x.f[0] = rdcf(0x143432b64ull); X_7 = x; }
    X_4.f[0] = X_4.f[0] * X_7.f[0];
    X_4.f[0] = X_4.f[0] * rdf((uint64_t)(R_rax + 0x24ull));
    R_rax = (uint64_t)((uint64_t)(R_r9 + 0x84ull));
    X_4.f[0] = X_4.f[0] / X_3.f[0];
L_140c08fe0:;
    { XMM x = {0}; x.f[0] = rdf((uint64_t)(R_rax + 0xfffffffffffffffcull)); X_0 = x; }
    { double a = X_0.f[0], b = X_9.f[0]; if (a != a || b != b) { zf = cf = 1; pr = 0; } else { zf = a == b; cf = a < b; pr = 1; } of = 0; sf = 0; }
    if ((cf||zf)) goto L_140c08ff4;
    { XMM x = {0}; x.f[0] = rdf((uint64_t)(R_rax)); X_0 = x; }
    { double a = X_0.f[0], b = X_4.f[0]; if (a != a || b != b) { zf = cf = 1; pr = 0; } else { zf = a == b; cf = a < b; pr = 1; } of = 0; sf = 0; }
    if ((!cf&&!zf)) goto L_140c09003;
L_140c08ff4:;
    { uint32_t a = (uint32_t)R_rdx, r = (uint32_t)(a + 1); of = r == (uint32_t)1 << 31; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r); R_rdx = (uint32_t)(r); }
    { uint64_t a = R_rcx, r = (uint64_t)(a + 1); of = r == (uint64_t)1 << 63; zf = ((r) & 0xFFFFFFFFFFFFFFFFull) == 0; sf = ((r) >> 63) & 1; pr = (uint8_t)(r); R_rcx = (uint64_t)(r); }
    { uint64_t a = R_rax, b = (uint64_t)0xcull, r; uint64_t cf_in = cf; (void)cf_in; r = (uint64_t)(a + b); cf = r < a; of = ((~(a ^ b) & (a ^ r)) >> 63) & 1; zf = ((r) & 0xFFFFFFFFFFFFFFFFull) == 0; sf = ((r) >> 63) & 1; pr = (uint8_t)(r); R_rax = (uint64_t)(r); }
    { uint64_t a = R_rcx, b = (uint64_t)0x7ull, r; uint64_t cf_in = cf; (void)cf_in; r = (uint64_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 63) & 1; zf = ((r) & 0xFFFFFFFFFFFFFFFFull) == 0; sf = ((r) >> 63) & 1; pr = (uint8_t)(r);  }
    if ((sf!=of)) goto L_140c08fe0;
L_140c09003:;
    { uint32_t a = (uint32_t)R_rdx, b = (uint32_t)0x7ull, r; uint64_t cf_in = cf; (void)cf_in; r = (uint32_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 31) & 1; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r);  }
    if (sf==of) goto L_140c0901e;
    R_rax = (uint64_t)((uint64_t)(int64_t)(int32_t)(uint32_t)R_rdx);
    R_rcx = (uint64_t)((uint64_t)(R_rax + R_rax*2u));
    { double a = X_8.f[0], b = rdf((uint64_t)(R_r9 + R_rcx*4u + 0x88ull)); if (a != a || b != b) { zf = cf = 1; pr = 0; } else { zf = a == b; cf = a < b; pr = 1; } of = 0; sf = 0; }
    if ((!cf&&!zf)) goto L_140c09633;
L_140c0901e:;
    R_rdx = (uint32_t)(rds32((uint64_t)(R_rsp + 0x34ull)));
L_140c09022:;
    { uint8_t a = rd8((uint64_t)(R_r13 + 0x10008cull)), b = (uint8_t)0x0ull, r; uint64_t cf_in = cf; (void)cf_in; r = (uint8_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 7) & 1; zf = ((r) & 0xFFu) == 0; sf = ((r) >> 7) & 1; pr = (uint8_t)(r);  }
    if (!zf) goto L_140c09238;
    R_rcx = (uint64_t)(rd64((uint64_t)(R_r15 + 0x108ull)));
    R_rax = (uint64_t)(rds64((uint64_t)(R_rsp + 0x58ull)));
    { XMM x = {0}; x.f[0] = rdf((uint64_t)(R_rax + 0x19cull)); X_4 = x; }
    { XMM x = {0}; x.f[0] = rdf((uint64_t)(R_rax + 0x198ull)); X_6 = x; }
    X_0 = X_4;
    { XMM x = {0}; x.f[0] = rdf((uint64_t)(R_rax + 0x1a0ull)); X_5 = x; }
    X_2 = X_6;
    R_rax = (uint64_t)(rd64((uint64_t)(R_r14 + 0x78ull)));
    X_3 = X_4;
    X_1 = X_5;
    { XMM x = {0}; x.f[0] = rdf((uint64_t)(R_rax + 0xcull)); X_8 = x; }
    { XMM x = {0}; x.f[0] = rdf((uint64_t)(R_rax + 0x10ull)); X_10 = x; }
    X_14 = X_8;
    X_14.f[0] = X_14.f[0] + rdf((uint64_t)(R_rax));
    { XMM x = {0}; x.f[0] = rdf((uint64_t)(R_rax + 0x14ull)); X_11 = x; }
    X_13 = X_10;
    X_13.f[0] = X_13.f[0] + rdf((uint64_t)(R_rax + 0x4ull));
    X_12 = X_11;
    X_12.f[0] = X_12.f[0] + rdf((uint64_t)(R_rax + 0x8ull));
    R_rax = (uint64_t)(rds64((uint64_t)(R_rsp + 0x60ull)));
    X_14.f[0] = X_14.f[0] * X_7.f[0];
    X_13.f[0] = X_13.f[0] * X_7.f[0];
    X_1.f[0] = X_1.f[0] * rdf((uint64_t)(R_rax + R_rcx + 0x18ull));
    X_8.f[0] = X_8.f[0] - X_14.f[0];
    X_3.f[0] = X_3.f[0] * rdf((uint64_t)(R_rax + R_rcx + 0x4ull));
    X_9 = X_13;
    X_2.f[0] = X_2.f[0] * rdf((uint64_t)(R_rax + R_rcx + 0x10ull));
    X_0.f[0] = X_0.f[0] * rdf((uint64_t)(R_rax + R_rcx + 0x14ull));
    X_4.f[0] = X_4.f[0] * rdf((uint64_t)(R_rax + R_rcx + 0x24ull));
    X_2.f[0] = X_2.f[0] + X_0.f[0];
    X_12.f[0] = X_12.f[0] * X_7.f[0];
    X_0 = X_6;
    X_7 = X_14;
    X_0.f[0] = X_0.f[0] * rdf((uint64_t)(R_rax + R_rcx));
    X_6.f[0] = X_6.f[0] * rdf((uint64_t)(R_rax + R_rcx + 0x20ull));
    X_2.f[0] = X_2.f[0] + X_1.f[0];
    X_3.f[0] = X_3.f[0] + X_0.f[0];
    X_1 = X_5;
    X_5.f[0] = X_5.f[0] * rdf((uint64_t)(R_rax + R_rcx + 0x28ull));
    X_1.f[0] = X_1.f[0] * rdf((uint64_t)(R_rax + R_rcx + 0x8ull));
    X_6.f[0] = X_6.f[0] + X_4.f[0];
    X_2.f[0] = X_2.f[0] + rdf((uint64_t)(R_rax + R_rcx + 0x1cull));
    X_4 = X_12;
    X_3.f[0] = X_3.f[0] + X_1.f[0];
    X_6.f[0] = X_6.f[0] + X_5.f[0];
    X_9.f[0] = X_9.f[0] - X_2.f[0];
    X_3.f[0] = X_3.f[0] + rdf((uint64_t)(R_rax + R_rcx + 0xcull));
    X_6.f[0] = X_6.f[0] + rdf((uint64_t)(R_rax + R_rcx + 0x2cull));
    X_0 = X_9;
    X_0.f[0] = X_0.f[0] * X_9.f[0];
    X_7.f[0] = X_7.f[0] - X_3.f[0];
    X_4.f[0] = X_4.f[0] - X_6.f[0];
    X_2 = X_7;
    X_2.f[0] = X_2.f[0] * X_7.f[0];
    X_1 = X_4;
    X_1.f[0] = X_1.f[0] * X_4.f[0];
    X_2.f[0] = X_2.f[0] + X_0.f[0];
    X_2.f[0] = X_2.f[0] + X_1.f[0];
    X_3 = X_2;
    X_2 = rdcx(0x143988620ull);
    { __typeof__(X_3.f[0]) b = rdcf(0x14aa67de0ull); X_3.f[0] = X_3.f[0] > b ? X_3.f[0] : b; }
    X_0.f[0] = 1.0f / sqrtf(X_3.f[0]);
    X_1 = X_3;
    X_1.f[0] = X_1.f[0] * X_0.f[0];
    X_1.f[0] = X_1.f[0] * X_0.f[0];
    X_1.f[0] = X_1.f[0] - X_15.f[0];
    X_1.f[0] = X_1.f[0] * X_0.f[0];
    X_1.f[0] = X_1.f[0] * X_2.f[0];
    X_3.f[0] = X_3.f[0] * X_1.f[0];
    X_3.f[0] = X_3.f[0] * X_1.f[0];
    X_3.f[0] = X_3.f[0] - X_15.f[0];
    X_3.f[0] = X_3.f[0] * X_1.f[0];
    X_1 = rdcx(0x1434326f0ull);
    X_3.f[0] = X_3.f[0] * X_2.f[0];
    X_7.f[0] = X_7.f[0] * X_3.f[0];
    X_9.f[0] = X_9.f[0] * X_3.f[0];
    X_8.f[0] = X_8.f[0] * X_7.f[0];
    X_4.f[0] = X_4.f[0] * X_3.f[0];
    X_10.f[0] = X_10.f[0] - X_13.f[0];
    X_7.f[0] = X_7.f[0] * X_14.f[0];
    X_11.f[0] = X_11.f[0] - X_12.f[0];
    X_6 = X_8;
    { XMM b = X_1, a = X_6; a.vq = a.vq & b.vq; X_6 = a; }
    X_10.f[0] = X_10.f[0] * X_9.f[0];
    X_9.f[0] = X_9.f[0] * X_13.f[0];
    X_0 = X_10;
    { XMM b = X_1, a = X_0; a.vq = a.vq & b.vq; X_0 = a; }
    X_11.f[0] = X_11.f[0] * X_4.f[0];
    X_6.f[0] = X_6.f[0] + X_0.f[0];
    X_4.f[0] = X_4.f[0] * X_12.f[0];
    X_7.f[0] = X_7.f[0] + X_9.f[0];
    X_0 = X_11;
    { XMM b = X_1, a = X_0; a.vq = a.vq & b.vq; X_0 = a; }
    X_6.f[0] = X_6.f[0] + X_0.f[0];
    X_7.f[0] = X_7.f[0] + X_4.f[0];
    X_6.f[0] = X_6.f[0] + X_7.f[0];
    goto L_140c0923c;
L_140c0922b:;
    X_15 = rdcx(0x143988610ull);
    goto L_140c09022;
L_140c09238:;
    X_6 = rdx((uint64_t)(R_rbp + 0xffffffffffffffe0ull));
L_140c0923c:;
    R_rax = (uint64_t)(rd64(0x149a09c50ull));
    { uint32_t a = rd32((uint64_t)(R_rax + 0x8ull)), b = (uint32_t)0x0ull, r; uint64_t cf_in = cf; (void)cf_in; r = (uint32_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 31) & 1; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r);  }
    if (zf) goto L_140c09262;
    { uint32_t r = (uint32_t)((uint32_t)R_rbx & (uint32_t)0x780000ull); cf = 0; of = 0; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r); R_rbx = (uint32_t)(r); }
    { uint64_t a = R_rbx, b = (uint64_t)0x580000ull, r; uint64_t cf_in = cf; (void)cf_in; r = (uint64_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 63) & 1; zf = ((r) & 0xFFFFFFFFFFFFFFFFull) == 0; sf = ((r) >> 63) & 1; pr = (uint8_t)(r);  }
    if (!zf) goto L_140c09262;
    wrs8((uint64_t)(R_rsp + 0x31ull), (uint8_t)((uint8_t)0x1ull));
    { uint32_t a = (uint32_t)R_rdx, b = (uint32_t)0x2ull, r; uint64_t cf_in = cf; (void)cf_in; r = (uint32_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 31) & 1; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r);  }
    if (!zf) goto L_140c09267;
L_140c09262:;
    wrs8((uint64_t)(R_rsp + 0x31ull), (uint8_t)((uint8_t)0x0ull));
L_140c09267:;
    R_rcx = (uint64_t)(rds64((uint64_t)(R_rsp + 0x48ull)));
    R_rax = (uint64_t)(rd64((uint64_t)(R_r15 + 0x78ull)));
    R_rax = (uint32_t)((uint32_t)rd8((uint64_t)(R_rax + R_rsi)));
    wrs32((uint64_t)(R_rsp + 0x60ull), (uint32_t)((uint32_t)R_rax));
    R_rdi = (uint32_t)((uint32_t)R_rax);
    R_rax = (uint64_t)(rd64((uint64_t)(R_r13 + 0x100020ull)));
    R_r12 = (uint32_t)(rd32((uint64_t)(R_rax + R_rcx*4u + 0x1800cull)));
    R_rax = (uint32_t)(rd32((uint64_t)(R_rax + 0x9a010ull)));
    wrs32((uint64_t)(R_rsp + 0x3cull), (uint32_t)((uint32_t)R_rax));
    R_rax = (uint64_t)(rd64((uint64_t)(R_r15 + 0x150ull)));
    wrs32((uint64_t)(R_rsp + 0x48ull), (uint32_t)((uint32_t)R_r12));
    R_rcx = (uint32_t)((uint32_t)rd16((uint64_t)(R_rax + R_rsi*2u)));
    R_rax = (uint64_t)(rds64((uint64_t)(R_rsp + 0x78ull)));
    R_rbx = (uint32_t)((uint32_t)rd8((uint64_t)(R_rcx + R_rax)));
    R_rax = (uint32_t)((uint32_t)0x4ull);
    wrs32((uint64_t)(R_rsp + 0x34ull), (uint32_t)((uint32_t)R_rax));
    R_r11 = (uint32_t)((uint32_t)R_rax);
    R_rax = (uint32_t)((uint32_t)rds8((uint64_t)(R_rsp + 0x30ull)));
    { uint32_t a = (uint32_t)R_rdx, b = (uint32_t)0x2ull, r; uint64_t cf_in = cf; (void)cf_in; r = (uint32_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 31) & 1; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r);  }
    if (zf) goto L_140c092f8;
    { uint8_t a = (uint8_t)R_rax, b = (uint8_t)0x1ull, r; uint64_t cf_in = cf; (void)cf_in; r = (uint8_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 7) & 1; zf = ((r) & 0xFFu) == 0; sf = ((r) >> 7) & 1; pr = (uint8_t)(r);  }
    if (!zf) goto L_140c092f8;
    R_rax = (uint64_t)(rds64((uint64_t)(R_rsp + 0x50ull)));
    { uint8_t a = rd8((uint64_t)(R_rax + 0x24ull)), b = (uint8_t)0x1ull, r; uint64_t cf_in = cf; (void)cf_in; r = (uint8_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 7) & 1; zf = ((r) & 0xFFu) == 0; sf = ((r) >> 7) & 1; pr = (uint8_t)(r);  }
    if (!zf) goto L_140c092f3;
    R_rax = (uint64_t)(rd64(0x149a09dd0ull));
    R_rdx = (uint32_t)((uint32_t)(uint8_t)R_rbx);
    R_rcx = (uint32_t)(rd32((uint64_t)(R_rax + 0x8ull)));
    { uint32_t r = (uint32_t)((uint32_t)R_rcx & (uint32_t)R_rcx); cf = 0; of = 0; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r);  }
    R_rcx = (uint32_t)((sf) ? (uint32_t)R_r10 : (uint32_t)R_rcx);
    wrs64(R_rsp - 8ull, 0x140c092e9ull);
    C.rax = R_rax; C.rcx = R_rcx; C.rdx = R_rdx; C.rbx = R_rbx; C.rbp = R_rbp; C.rsi = R_rsi; C.rdi = R_rdi;
    C.r8 = R_r8; C.r9 = R_r9; C.r10 = R_r10; C.r11 = R_r11; C.r12 = R_r12; C.r13 = R_r13; C.r14 = R_r14; C.r15 = R_r15;
    C.rsp = R_rsp - 8ull;
    C.xmm[0] = X_0; C.xmm[1] = X_1; C.xmm[2] = X_2; C.xmm[3] = X_3; C.xmm[4] = X_4; C.xmm[5] = X_5;
    F_140be3600(c);
    R_rax = C.rax; R_rcx = C.rcx; R_rdx = C.rdx; R_rsp = C.rsp; R_r8 = C.r8; R_r9 = C.r9; R_r10 = C.r10; R_r11 = C.r11;
    X_0 = C.xmm[0]; X_1 = C.xmm[1]; X_2 = C.xmm[2]; X_3 = C.xmm[3]; X_4 = C.xmm[4]; X_5 = C.xmm[5];
    R_r11 = (uint32_t)(rds32((uint64_t)(R_rsp + 0x34ull)));
    R_rdi = (uint32_t)((uint32_t)R_rax);
    R_r10 = (uint32_t)(0); cf = 0; of = 0; zf = 1; sf = 0; pr = 0;
L_140c092f3:;
    R_rax = (uint32_t)((uint32_t)rds8((uint64_t)(R_rsp + 0x30ull)));
L_140c092f8:;
    { uint32_t a = (uint32_t)R_r12, b = rds32((uint64_t)(R_rsp + 0x3cull)), r; uint64_t cf_in = cf; (void)cf_in; r = (uint32_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 31) & 1; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r);  }
    if ((!zf&&sf==of)) goto L_140c093f1;
    { uint8_t r = (uint8_t)((uint8_t)R_rax & (uint8_t)R_rax); cf = 0; of = 0; zf = ((r) & 0xFFu) == 0; sf = ((r) >> 7) & 1; pr = (uint8_t)(r);  }
    if (!zf) goto L_140c093f1;
    R_r8 = (uint32_t)(rd32((uint64_t)(R_r14 + 0x8cull)));
    R_rdx = (uint32_t)((uint32_t)R_r10);
    { uint32_t r = (uint32_t)((uint32_t)R_r8 & (uint32_t)R_r8); cf = 0; of = 0; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r);  }
    if ((zf||sf!=of)) goto L_140c09342;
    R_r9 = (uint32_t)(rd32((uint64_t)(R_r14 + 0x88ull)));
    R_r10 = (uint64_t)(rd64((uint64_t)(R_r15 + 0x42650ull)));
L_140c09328:;
    R_rcx = (uint32_t)((uint64_t)(R_r9 + R_rdx));
    { __int128 p = (__int128)(int64_t)R_rcx * (int64_t)(uint64_t)0x4cull; uint64_t r = (uint64_t)p; cf = of = p != (__int128)(int64_t)r; zf = ((r) & 0xFFFFFFFFFFFFFFFFull) == 0; sf = ((r) >> 63) & 1; pr = (uint8_t)(r); R_rax = (uint64_t)(r); }
    { uint32_t r = (uint32_t)(rd32((uint64_t)(R_rax + R_r10 + 0x8ull)) & (uint32_t)0x40000000ull); cf = 0; of = 0; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r);  }
    if (!zf) goto L_140c09351;
    { uint32_t a = (uint32_t)R_rdx, r = (uint32_t)(a + 1); of = r == (uint32_t)1 << 31; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r); R_rdx = (uint32_t)(r); }
    { uint32_t a = (uint32_t)R_rdx, b = (uint32_t)R_r8, r; uint64_t cf_in = cf; (void)cf_in; r = (uint32_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 31) & 1; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r);  }
    if ((sf!=of)) goto L_140c09328;
L_140c09342:;
    R_rax = (uint32_t)((uint32_t)0x4000ull);
    { uint16_t r = (uint16_t)(rd16((uint64_t)(R_rbp + 0xffffffffffffff92ull)) & (uint16_t)R_rax); cf = 0; of = 0; zf = ((r) & 0xFFFFu) == 0; sf = ((r) >> 15) & 1; pr = (uint8_t)(r);  }
    if (zf) goto L_140c093f1;
L_140c09351:;
    R_rax = (uint64_t)(rd64((uint64_t)(R_r15 + 0x48ull)));
    R_rcx = (uint64_t)((uint64_t)(R_rsi + R_rsi*2u));
    R_r8 = (uint64_t)(rd64((uint64_t)(R_r13 + 0x8ull)));
    X_0 = (XMM){0};
    R_r10 = (uint64_t)(rd64((uint64_t)(R_r15 + 0x168ull)));
    wrx((uint64_t)(R_rbp + 0xfffffffffffffff0ull), X_0);
    R_r9 = (uint64_t)((uint64_t)(R_rax + R_rcx*8u));
    R_rcx = (uint64_t)(rd64((uint64_t)(R_rbp + 0xffffffffffffff80ull)));
    R_rax = (uint32_t)(rd32((uint64_t)(R_r8 + 0x6acull)));
    { uint64_t a = R_rcx, b = (uint64_t)0x18ull, r; uint64_t cf_in = cf; (void)cf_in; r = (uint64_t)(a + b); cf = r < a; of = ((~(a ^ b) & (a ^ r)) >> 63) & 1; zf = ((r) & 0xFFFFFFFFFFFFFFFFull) == 0; sf = ((r) >> 63) & 1; pr = (uint8_t)(r); R_rcx = (uint64_t)(r); }
    { uint64_t a = R_r10, b = R_rcx, r; uint64_t cf_in = cf; (void)cf_in; r = (uint64_t)(a + b); cf = r < a; of = ((~(a ^ b) & (a ^ r)) >> 63) & 1; zf = ((r) & 0xFFFFFFFFFFFFFFFFull) == 0; sf = ((r) >> 63) & 1; pr = (uint8_t)(r); R_r10 = (uint64_t)(r); }
    { uint32_t a = (uint32_t)R_rax, b = (uint32_t)0xffffffffull, r; uint64_t cf_in = cf; (void)cf_in; r = (uint32_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 31) & 1; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r);  }
    if ((zf||sf!=of)) goto L_140c0938f;
    { XMM x = {0}; x.q[0] = (uint32_t)(uint32_t)R_rax; X_0 = x; }
    { XMM s_ = X_0, r_; r_.vf = __builtin_convertvector(s_.vi, v4f); X_0 = r_; }
    goto L_140c0939b;
L_140c0938f:;
    R_rax = (uint64_t)(rd64((uint64_t)(R_r13)));
    { XMM x = {0}; x.f[0] = rdf((uint64_t)(R_rax + 0x148ull)); X_0 = x; }
L_140c0939b:;
    R_rax = (uint32_t)((uint64_t)(uint32_t)cvt_i32((double)(X_0.f[0])));
    R_rdx = (uint64_t)((uint64_t)(R_r8 + 0x1858ull));
    wrs64((uint64_t)(R_rsp + 0x28ull), (uint64_t)(R_r9));
    R_r9 = (uint32_t)((uint32_t)(uint8_t)R_rbx);
    wrs64((uint64_t)(R_rsp + 0x20ull), (uint64_t)(R_r10));
    { XMM x = {0}; x.f[0] = rdf((uint64_t)(R_r14 + 0x94ull)); X_0 = x; }
    wr32((uint64_t)(R_rbp + 0xfffffffffffffff0ull), (uint32_t)((uint32_t)R_rax));
    R_rax = (uint64_t)(rd64((uint64_t)(R_r13)));
    R_rcx = (uint32_t)((uint32_t)rd8((uint64_t)(R_rax + 0x15cull)));
    wr8((uint64_t)(R_rbp + 0xfffffffffffffff4ull), (uint8_t)((uint8_t)R_rcx));
    R_rcx = (uint64_t)((uint64_t)(R_r8 + 0xc6cull));
    R_r8 = (uint64_t)((uint64_t)(R_rbp + 0xfffffffffffffff0ull));
    wrf((uint64_t)(R_rbp + 0xfffffffffffffffcull), X_0.f[0]);
    wr32((uint64_t)(R_rbp + 0xfffffffffffffff8ull), (uint32_t)((uint32_t)0x0ull));
    wrs64(R_rsp - 8ull, 0x140c093eaull);
    C.rax = R_rax; C.rcx = R_rcx; C.rdx = R_rdx; C.rbx = R_rbx; C.rbp = R_rbp; C.rsi = R_rsi; C.rdi = R_rdi;
    C.r8 = R_r8; C.r9 = R_r9; C.r10 = R_r10; C.r11 = R_r11; C.r12 = R_r12; C.r13 = R_r13; C.r14 = R_r14; C.r15 = R_r15;
    C.rsp = R_rsp - 8ull;
    C.xmm[0] = X_0; C.xmm[1] = X_1; C.xmm[2] = X_2; C.xmm[3] = X_3; C.xmm[4] = X_4; C.xmm[5] = X_5;
    F_140be2130(c);
    R_rax = C.rax; R_rcx = C.rcx; R_rdx = C.rdx; R_rsp = C.rsp; R_r8 = C.r8; R_r9 = C.r9; R_r10 = C.r10; R_r11 = C.r11;
    X_0 = C.xmm[0]; X_1 = C.xmm[1]; X_2 = C.xmm[2]; X_3 = C.xmm[3]; X_4 = C.xmm[4]; X_5 = C.xmm[5];
    R_r11 = (uint32_t)((uint32_t)R_rax);
    wrs32((uint64_t)(R_rsp + 0x34ull), (uint32_t)((uint32_t)R_rax));
L_140c093f1:;
    R_rax = (uint64_t)(rds64((uint64_t)(R_rsp + 0x50ull)));
    R_r9 = (uint32_t)(0); cf = 0; of = 0; zf = 1; sf = 0; pr = 0;
    R_r12 = (uint32_t)((uint32_t)R_r9);
    R_rcx = (uint64_t)(rd64((uint64_t)(R_rax + 0x18ull)));
    R_rdx = (uint32_t)((uint32_t)rd8((uint64_t)(R_rcx + 0x7eull)));
    R_rcx = (uint32_t)(rd32((uint64_t)(R_r14 + 0x8cull)));
    wrs8((uint64_t)(R_rsp + 0x32ull), (uint8_t)((uint8_t)R_rdx));
    { uint32_t r = (uint32_t)((uint32_t)R_rcx & (uint32_t)R_rcx); cf = 0; of = 0; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r);  }
    if ((zf||sf!=of)) goto L_140c09633;
L_140c09420:;
    R_rsi = (uint32_t)(rd32((uint64_t)(R_r14 + 0x88ull)));
    { uint32_t a = (uint32_t)R_rsi, b = (uint32_t)R_r12, r; uint64_t cf_in = cf; (void)cf_in; r = (uint32_t)(a + b); cf = r < a; of = ((~(a ^ b) & (a ^ r)) >> 31) & 1; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r); R_rsi = (uint32_t)(r); }
    { __int128 p = (__int128)(int64_t)R_rsi * (int64_t)(uint64_t)0x4cull; uint64_t r = (uint64_t)p; cf = of = p != (__int128)(int64_t)r; zf = ((r) & 0xFFFFFFFFFFFFFFFFull) == 0; sf = ((r) >> 63) & 1; pr = (uint8_t)(r); R_rax = (uint64_t)(r); }
    { uint64_t a = R_rax, b = rd64((uint64_t)(R_r15 + 0x42650ull)), r; uint64_t cf_in = cf; (void)cf_in; r = (uint64_t)(a + b); cf = r < a; of = ((~(a ^ b) & (a ^ r)) >> 63) & 1; zf = ((r) & 0xFFFFFFFFFFFFFFFFull) == 0; sf = ((r) >> 63) & 1; pr = (uint8_t)(r); R_rax = (uint64_t)(r); }
    { uint8_t r = (uint8_t)(rd8((uint64_t)(R_rax + 0x8ull)) & (uint8_t)0x10ull); cf = 0; of = 0; zf = ((r) & 0xFFu) == 0; sf = ((r) >> 7) & 1; pr = (uint8_t)(r);  }
    if (zf) goto L_140c09620;
    { uint8_t a = rds8((uint64_t)(R_rsp + 0x31ull)), b = (uint8_t)0x0ull, r; uint64_t cf_in = cf; (void)cf_in; r = (uint8_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 7) & 1; zf = ((r) & 0xFFu) == 0; sf = ((r) >> 7) & 1; pr = (uint8_t)(r);  }
    if (zf) goto L_140c09450;
    { uint32_t a = rd32((uint64_t)(R_rax + 0xcull)), b = (uint32_t)0x0ull, r; uint64_t cf_in = cf; (void)cf_in; r = (uint32_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 31) & 1; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r);  }
    if (sf==of) goto L_140c09620;
L_140c09450:;
    { uint8_t r = (uint8_t)((uint8_t)R_rdx & (uint8_t)0x2ull); cf = 0; of = 0; zf = ((r) & 0xFFu) == 0; sf = ((r) >> 7) & 1; pr = (uint8_t)(r);  }
    if (!zf) goto L_140c09462;
    { uint32_t r = (uint32_t)(rd32((uint64_t)(R_rax + 0x18ull)) & (uint32_t)0x40000ull); cf = 0; of = 0; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r);  }
    if (!zf) goto L_140c09620;
L_140c09462:;
    { uint8_t a = rd8((uint64_t)(R_r13 + 0x10008eull)), b = (uint8_t)0x0ull, r; uint64_t cf_in = cf; (void)cf_in; r = (uint8_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 7) & 1; zf = ((r) & 0xFFu) == 0; sf = ((r) >> 7) & 1; pr = (uint8_t)(r);  }
    if (!zf) goto L_140c094b1;
    { uint32_t a = (uint32_t)R_rcx, b = (uint32_t)0x1ull, r; uint64_t cf_in = cf; (void)cf_in; r = (uint32_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 31) & 1; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r);  }
    if ((zf||sf!=of)) goto L_140c094b1;
    { uint32_t r = (uint32_t)(rd32((uint64_t)(R_rax + 0x4ull)) & (uint32_t)0x80000ull); cf = 0; of = 0; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r);  }
    if (!zf) goto L_140c094b1;
    R_rax = (uint64_t)(rd64((uint64_t)(R_r15 + 0x426c8ull)));
    R_rdx = (uint64_t)((uint64_t)(R_rsi + R_rsi*4u));
    R_r9 = (uint32_t)(0); cf = 0; of = 0; zf = 1; sf = 0; pr = 0;
    R_r8 = (uint64_t)((uint64_t)(R_rsp + 0x38ull));
    R_rcx = (uint64_t)((uint64_t)(R_rbp));
    R_rdx = (uint64_t)(rd64((uint64_t)(R_rax + R_rdx*8u)));
    { uint64_t a = R_rdx, b = (uint64_t)0xecull, r; uint64_t cf_in = cf; (void)cf_in; r = (uint64_t)(a + b); cf = r < a; of = ((~(a ^ b) & (a ^ r)) >> 63) & 1; zf = ((r) & 0xFFFFFFFFFFFFFFFFull) == 0; sf = ((r) >> 63) & 1; pr = (uint8_t)(r); R_rdx = (uint64_t)(r); }
    mt8_c088_call_eb10(c, R_rcx, R_rdx, R_r8, R_r9, R_rsp, &R_rax, &R_rcx, &R_r10, &R_r11);
    R_r11 = (uint32_t)(rds32((uint64_t)(R_rsp + 0x34ull)));
    R_r9 = (uint32_t)(0); cf = 0; of = 0; zf = 1; sf = 0; pr = 0;
    { uint8_t r = (uint8_t)((uint8_t)R_rax & (uint8_t)R_rax); cf = 0; of = 0; zf = ((r) & 0xFFu) == 0; sf = ((r) >> 7) & 1; pr = (uint8_t)(r);  }
    if (!zf) goto L_140c0961b;
L_140c094b1:;
    { uint8_t a = rds8((uint64_t)(R_rsp + 0x30ull)), b = (uint8_t)0x0ull, r; uint64_t cf_in = cf; (void)cf_in; r = (uint8_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 7) & 1; zf = ((r) & 0xFFu) == 0; sf = ((r) >> 7) & 1; pr = (uint8_t)(r);  }
    if (!zf) goto L_140c09515;
    R_rax = (uint64_t)(rd64(0x149a09e50ull));
    R_r8 = (uint32_t)(rd32((uint64_t)(R_rax + 0x8ull)));
    { uint32_t a = (uint32_t)R_r8, b = (uint32_t)0xffffffffull, r; uint64_t cf_in = cf; (void)cf_in; r = (uint32_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 31) & 1; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r);  }
    if (!zf) goto L_140c094fc;
    R_rax = (uint32_t)(rds32((uint64_t)(R_rsp + 0x3cull)));
    { uint32_t a = rds32((uint64_t)(R_rsp + 0x48ull)), b = (uint32_t)R_rax, r; uint64_t cf_in = cf; (void)cf_in; r = (uint32_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 31) & 1; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r);  }
    if ((zf||sf!=of)) goto L_140c094f9;
    R_rax = (uint64_t)(rds64((uint64_t)(R_rsp + 0x58ull)));
    R_r8 = (uint32_t)((uint32_t)0x4ull);
    R_rcx = (uint32_t)((uint32_t)rd8((uint64_t)(R_rax + 0x7full)));
    R_rax = (uint64_t)(rd64(0x149a098f0ull));
    { uint32_t a = (uint32_t)R_rcx, b = rd32((uint64_t)(R_rax + 0x8ull)), r; uint64_t cf_in = cf; (void)cf_in; r = (uint32_t)(a + b); cf = r < a; of = ((~(a ^ b) & (a ^ r)) >> 31) & 1; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r); R_rcx = (uint32_t)(r); }
    { uint32_t a = (uint32_t)R_rcx, b = rds32((uint64_t)(R_rsp + 0x60ull)), r; uint64_t cf_in = cf; (void)cf_in; r = (uint32_t)(a + b); cf = r < a; of = ((~(a ^ b) & (a ^ r)) >> 31) & 1; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r); R_rcx = (uint32_t)(r); }
    { uint32_t a = (uint32_t)R_rcx, b = (uint32_t)R_r8, r; uint64_t cf_in = cf; (void)cf_in; r = (uint32_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 31) & 1; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r);  }
    R_r8 = (uint32_t)(((sf!=of)) ? (uint32_t)R_rcx : (uint32_t)R_r8);
    goto L_140c094fc;
L_140c094f9:;
    R_r8 = (uint32_t)((uint32_t)R_r11);
L_140c094fc:;
    { uint32_t a = (uint32_t)R_r8, b = (uint32_t)0x4ull, r; uint64_t cf_in = cf; (void)cf_in; r = (uint32_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 31) & 1; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r);  }
    R_rcx = (uint32_t)((uint32_t)0x4ull);
    R_r8 = (uint32_t)(((!zf&&sf==of)) ? (uint32_t)R_rcx : (uint32_t)R_r8);
    { uint32_t r = (uint32_t)((uint32_t)R_r8 & (uint32_t)R_r8); cf = 0; of = 0; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r);  }
    R_r8 = (uint32_t)((sf) ? (uint32_t)R_r9 : (uint32_t)R_r8);
    R_rcx = (uint32_t)((uint32_t)R_r8);
    goto L_140c09532;
L_140c09515:;
    R_rax = (uint32_t)(rds32((uint64_t)(R_rsp + 0x3cull)));
    { uint32_t a = rds32((uint64_t)(R_rsp + 0x48ull)), b = (uint32_t)R_rax, r; uint64_t cf_in = cf; (void)cf_in; r = (uint32_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 31) & 1; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r);  }
    if ((!zf&&sf==of)) goto L_140c0953c;
    { uint32_t a = (uint32_t)R_rdi, b = (uint32_t)0x4ull, r; uint64_t cf_in = cf; (void)cf_in; r = (uint32_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 31) & 1; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r);  }
    R_rax = (uint32_t)((uint32_t)0x4ull);
    R_rdi = (uint32_t)(((!zf&&sf==of)) ? (uint32_t)R_rax : (uint32_t)R_rdi);
    { uint32_t r = (uint32_t)((uint32_t)R_rdi & (uint32_t)R_rdi); cf = 0; of = 0; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r);  }
    R_rdi = (uint32_t)((sf) ? (uint32_t)R_r9 : (uint32_t)R_rdi);
    R_rcx = (uint32_t)((uint32_t)R_rdi);
L_140c09532:;
    R_rdx = (uint32_t)((uint32_t)(uint8_t)R_rbx);
    wrs64(R_rsp - 8ull, 0x140c0953aull);
    C.rax = R_rax; C.rcx = R_rcx; C.rdx = R_rdx; C.rbx = R_rbx; C.rbp = R_rbp; C.rsi = R_rsi; C.rdi = R_rdi;
    C.r8 = R_r8; C.r9 = R_r9; C.r10 = R_r10; C.r11 = R_r11; C.r12 = R_r12; C.r13 = R_r13; C.r14 = R_r14; C.r15 = R_r15;
    C.rsp = R_rsp - 8ull;
    C.xmm[0] = X_0; C.xmm[1] = X_1; C.xmm[2] = X_2; C.xmm[3] = X_3; C.xmm[4] = X_4; C.xmm[5] = X_5;
    F_140be3600(c);
    R_rax = C.rax; R_rcx = C.rcx; R_rdx = C.rdx; R_rsp = C.rsp; R_r8 = C.r8; R_r9 = C.r9; R_r10 = C.r10; R_r11 = C.r11;
    X_0 = C.xmm[0]; X_1 = C.xmm[1]; X_2 = C.xmm[2]; X_3 = C.xmm[3]; X_4 = C.xmm[4]; X_5 = C.xmm[5];
    R_rdi = (uint32_t)((uint32_t)R_rax);
L_140c0953c:;
    { uint32_t a = (uint32_t)R_rdi, b = (uint32_t)0x5ull, r; uint64_t cf_in = cf; (void)cf_in; r = (uint32_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 31) & 1; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r);  }
    if (zf) goto L_140c09613;
    R_rax = (uint64_t)(rd64((uint64_t)(R_r15 + 0x228ull)));
    R_rcx = (uint64_t)((uint64_t)(R_rsi + R_rsi*4u));
    R_rdx = (uint32_t)(rds32((uint64_t)(R_rsp + 0x68ull)));
    R_r10 = (uint64_t)(rd64((uint64_t)(R_r14 + 0x68ull)));
    wrsf((uint64_t)(R_rsp + 0x40ull), X_6.f[0]);
    R_r11 = (uint32_t)(rd32((uint64_t)(R_rax + R_rdx*8u)));
    R_rax = (uint32_t)(rd32((uint64_t)(R_r14 + 0x70ull)));
    wrs32((uint64_t)(R_rsp + 0x50ull), (uint32_t)((uint32_t)R_rax));
    R_rax = (uint64_t)(rd64((uint64_t)(R_r15 + 0x42758ull)));
    R_r9 = (uint64_t)(rd64((uint64_t)(R_rax + R_rcx*8u + 0x8ull)));
    { uint64_t r = (uint64_t)(R_r9 & R_r9); cf = 0; of = 0; zf = ((r) & 0xFFFFFFFFFFFFFFFFull) == 0; sf = ((r) >> 63) & 1; pr = (uint8_t)(r);  }
    if (zf) goto L_140c09613;
    R_rax = (uint64_t)(rds64((uint64_t)(R_rsp + 0x70ull)));
    R_r8 = (uint32_t)((uint32_t)rds8((uint64_t)(R_rsp + 0x33ull)));
    { uint8_t r = (uint8_t)((uint8_t)R_r8 & (uint8_t)R_r8); cf = 0; of = 0; zf = ((r) & 0xFFu) == 0; sf = ((r) >> 7) & 1; pr = (uint8_t)(r);  }
    R_rcx = (uint64_t)((uint64_t)(R_rax + 0x4ull));
    if (zf) R_rcx = (uint64_t)(R_rax);
    R_rdx = (uint32_t)(rd32((uint64_t)(R_rcx)));
    R_rax = (uint32_t)((uint64_t)(R_rdx + 0x1ull));
    wr32((uint64_t)(R_rcx), (uint32_t)((uint32_t)R_rax));
    R_rax = (uint32_t)((uint32_t)0x3fffull);
    R_rcx = (uint32_t)(rds32((uint64_t)(R_rsp + 0x50ull)));
    { uint32_t a = (uint32_t)R_rax, b = (uint32_t)R_rdx, r; uint64_t cf_in = cf; (void)cf_in; r = (uint32_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 31) & 1; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r); R_rax = (uint32_t)(r); }
    { uint8_t r = (uint8_t)((uint8_t)R_r8 & (uint8_t)R_r8); cf = 0; of = 0; zf = ((r) & 0xFFu) == 0; sf = ((r) >> 7) & 1; pr = (uint8_t)(r);  }
    R_rdx = (uint32_t)((zf) ? (uint32_t)R_rax : (uint32_t)R_rdx);
    { uint32_t r = (uint32_t)((uint32_t)R_rcx & (uint32_t)0x3ffffull); cf = 0; of = 0; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r); R_rcx = (uint32_t)(r); }
    R_r8 = (uint64_t)((uint64_t)(int64_t)(int32_t)(uint32_t)R_rdx);
    R_rax = (uint32_t)((uint32_t)R_r11);
    { uint64_t a = R_rcx, r; uint32_t k = 20; if (k) { r = (uint64_t)(a << k); cf = (a >> (64 - k)) & 1; of = ((r >> 63) & 1) ^ cf; zf = ((r) & 0xFFFFFFFFFFFFFFFFull) == 0; sf = ((r) >> 63) & 1; pr = (uint8_t)(r); R_rcx = (uint64_t)(r); } }
    { uint32_t r = (uint32_t)((uint32_t)R_rax & (uint32_t)0xfffffull); cf = 0; of = 0; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r); R_rax = (uint32_t)(r); }
    { uint64_t r = (uint64_t)(R_rcx | R_rax); cf = 0; of = 0; zf = ((r) & 0xFFFFFFFFFFFFFFFFull) == 0; sf = ((r) >> 63) & 1; pr = (uint8_t)(r); R_rcx = (uint64_t)(r); }
    { uint64_t a = R_r9, r; uint32_t k = 4; if (k) { r = (uint64_t)((int64_t)a >> k); cf = ((int64_t)a >> (k - 1)) & 1; of = 0; zf = ((r) & 0xFFFFFFFFFFFFFFFFull) == 0; sf = ((r) >> 63) & 1; pr = (uint8_t)(r); R_r9 = (uint64_t)(r); } }
    { uint64_t a = R_r8, b = R_r8, r; uint64_t cf_in = cf; (void)cf_in; r = (uint64_t)(a + b); cf = r < a; of = ((~(a ^ b) & (a ^ r)) >> 63) & 1; zf = ((r) & 0xFFFFFFFFFFFFFFFFull) == 0; sf = ((r) >> 63) & 1; pr = (uint8_t)(r); R_r8 = (uint64_t)(r); }
    { uint64_t a = R_rcx, r; uint32_t k = 20; if (k) { r = (uint64_t)(a << k); cf = (a >> (64 - k)) & 1; of = ((r >> 63) & 1) ^ cf; zf = ((r) & 0xFFFFFFFFFFFFFFFFull) == 0; sf = ((r) >> 63) & 1; pr = (uint8_t)(r); R_rcx = (uint64_t)(r); } }
    R_rdx = (uint64_t)((uint64_t)0xfc00000000000000ull);
    { uint32_t r = (uint32_t)((uint32_t)R_rsi & (uint32_t)0xfffffull); cf = 0; of = 0; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r); R_rsi = (uint32_t)(r); }
    { uint32_t v = (uint32_t)R_r9, b = (uint32_t)1 << (31 & 31); cf = (v & b) != 0; R_r9 = (uint32_t)(v & ~b); }
    { uint64_t a = R_r9, r; uint32_t k = 32; if (k) { r = (uint64_t)(a << k); cf = (a >> (64 - k)) & 1; of = ((r >> 63) & 1) ^ cf; zf = ((r) & 0xFFFFFFFFFFFFFFFFull) == 0; sf = ((r) >> 63) & 1; pr = (uint8_t)(r); R_r9 = (uint64_t)(r); } }
    R_rax = (uint64_t)(rd64((uint64_t)(R_r10 + R_r8*8u)));
    { uint64_t r = (uint64_t)(R_rax & R_rdx); cf = 0; of = 0; zf = ((r) & 0xFFFFFFFFFFFFFFFFull) == 0; sf = ((r) >> 63) & 1; pr = (uint8_t)(r); R_rax = (uint64_t)(r); }
    { uint64_t r = (uint64_t)(R_rcx | R_rax); cf = 0; of = 0; zf = ((r) & 0xFFFFFFFFFFFFFFFFull) == 0; sf = ((r) >> 63) & 1; pr = (uint8_t)(r); R_rcx = (uint64_t)(r); }
    R_rax = (uint32_t)((uint32_t)R_rdi);
    { uint64_t r = (uint64_t)(R_rcx | R_rsi); cf = 0; of = 0; zf = ((r) & 0xFFFFFFFFFFFFFFFFull) == 0; sf = ((r) >> 63) & 1; pr = (uint8_t)(r); R_rcx = (uint64_t)(r); }
    wr64((uint64_t)(R_r10 + R_r8*8u), (uint64_t)(R_rcx));
    R_rcx = (uint32_t)(rds32((uint64_t)(R_rsp + 0x40ull)));
    R_rdx = (uint32_t)((uint32_t)R_rcx);
    { uint64_t r = (uint64_t)(R_rdx ^ R_rax); cf = 0; of = 0; zf = ((r) & 0xFFFFFFFFFFFFFFFFull) == 0; sf = ((r) >> 63) & 1; pr = (uint8_t)(r); R_rdx = (uint64_t)(r); }
    { uint32_t r = (uint32_t)((uint32_t)R_rdx & (uint32_t)0x7ull); cf = 0; of = 0; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r); R_rdx = (uint32_t)(r); }
    { uint64_t r = (uint64_t)(R_rdx ^ R_rcx); cf = 0; of = 0; zf = ((r) & 0xFFFFFFFFFFFFFFFFull) == 0; sf = ((r) >> 63) & 1; pr = (uint8_t)(r); R_rdx = (uint64_t)(r); }
    { uint64_t r = (uint64_t)(R_rdx | R_r9); cf = 0; of = 0; zf = ((r) & 0xFFFFFFFFFFFFFFFFull) == 0; sf = ((r) >> 63) & 1; pr = (uint8_t)(r); R_rdx = (uint64_t)(r); }
    wr64((uint64_t)(R_r10 + R_r8*8u + 0x8ull), (uint64_t)(R_rdx));
L_140c09613:;
    R_r11 = (uint32_t)(rds32((uint64_t)(R_rsp + 0x34ull)));
    R_r9 = (uint32_t)(0); cf = 0; of = 0; zf = 1; sf = 0; pr = 0;
L_140c0961b:;
    R_rdx = (uint32_t)((uint32_t)rds8((uint64_t)(R_rsp + 0x32ull)));
L_140c09620:;
    R_rcx = (uint32_t)(rd32((uint64_t)(R_r14 + 0x8cull)));
    { uint32_t a = (uint32_t)R_r12, r = (uint32_t)(a + 1); of = r == (uint32_t)1 << 31; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r); R_r12 = (uint32_t)(r); }
    { uint32_t a = (uint32_t)R_r12, b = (uint32_t)R_rcx, r; uint64_t cf_in = cf; (void)cf_in; r = (uint32_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 31) & 1; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r);  }
    if ((sf!=of)) goto L_140c09420;
L_140c09633:;
L_140c09657:;
L_140c0965f:;
L_140c09678:;
    R_rcx = (uint64_t)(rd64((uint64_t)(R_rbp + 0x80ull)));
    { uint64_t r = (uint64_t)(R_rcx ^ R_rsp); cf = 0; of = 0; zf = ((r) & 0xFFFFFFFFFFFFFFFFull) == 0; sf = ((r) >> 63) & 1; pr = (uint8_t)(r); R_rcx = (uint64_t)(r); }
    {
        const uint64_t cur_cookie = rd64(0x1476291f8ull);
        const uint64_t rotated = (R_rcx << 16) | (R_rcx >> 48);
        if (__builtin_expect(R_rcx == cur_cookie && (uint16_t)rotated == 0, 1)) {
            /* Inline valid path of F_1432861b0 (only observable effects are
             * C.rcx=rol64(rcx,16), C.rsp+=8, C.fn=0x1432861b0); avoids the
             * 16-GPR/6-XMM sync + helper call on every evaluated call. */
            R_rcx = rotated;
            C.fn = 0x1432861b0ull;
        } else {
            wrs64(R_rsp - 8ull, 0x140c09687ull);
            C.rax = R_rax; C.rcx = R_rcx; C.rdx = R_rdx; C.rbx = R_rbx; C.rbp = R_rbp; C.rsi = R_rsi; C.rdi = R_rdi;
            C.r8 = R_r8; C.r9 = R_r9; C.r10 = R_r10; C.r11 = R_r11; C.r12 = R_r12; C.r13 = R_r13; C.r14 = R_r14; C.r15 = R_r15;
            C.rsp = R_rsp - 8ull;
            C.xmm[0] = X_0; C.xmm[1] = X_1; C.xmm[2] = X_2; C.xmm[3] = X_3; C.xmm[4] = X_4; C.xmm[5] = X_5;
            F_1432861b0(c);
            R_rax = C.rax; R_rcx = C.rcx; R_rdx = C.rdx; R_rsp = C.rsp; R_r8 = C.r8; R_r9 = C.r9; R_r10 = C.r10; R_r11 = C.r11;
            X_0 = C.xmm[0]; X_1 = C.xmm[1]; X_2 = C.xmm[2]; X_3 = C.xmm[3]; X_4 = C.xmm[4]; X_5 = C.xmm[5];
        }
    }
    goto L_mt8_epilogue;
L_140c09699:;
    R_rcx = (uint64_t)(0x149a0a260ull);
    wrs64(R_rsp - 8ull, 0x140c096a5ull);
    C.rax = R_rax; C.rcx = R_rcx; C.rdx = R_rdx; C.rbx = R_rbx; C.rbp = R_rbp; C.rsi = R_rsi; C.rdi = R_rdi;
    C.r8 = R_r8; C.r9 = R_r9; C.r10 = R_r10; C.r11 = R_r11; C.r12 = R_r12; C.r13 = R_r13; C.r14 = R_r14; C.r15 = R_r15;
    C.rsp = R_rsp - 8ull;
    C.xmm[0] = X_0; C.xmm[1] = X_1; C.xmm[2] = X_2; C.xmm[3] = X_3; C.xmm[4] = X_4; C.xmm[5] = X_5;
    F_143286750(c);
    R_rax = C.rax; R_rcx = C.rcx; R_rdx = C.rdx; R_rsp = C.rsp; R_r8 = C.r8; R_r9 = C.r9; R_r10 = C.r10; R_r11 = C.r11;
    X_0 = C.xmm[0]; X_1 = C.xmm[1]; X_2 = C.xmm[2]; X_3 = C.xmm[3]; X_4 = C.xmm[4]; X_5 = C.xmm[5];
    { uint32_t a = rd32(0x149a0a260ull), b = (uint32_t)0xffffffffull, r; uint64_t cf_in = cf; (void)cf_in; r = (uint32_t)(a - b); cf = a < b; of = (((a ^ b) & (a ^ r)) >> 31) & 1; zf = ((r) & 0xFFFFFFFFu) == 0; sf = ((r) >> 31) & 1; pr = (uint8_t)(r);  }
    if (!zf) goto L_140c08e1f;
    R_rax = (uint64_t)(rd64(0x144a9b0d0ull));
    R_rcx = (uint64_t)(0x149a0a260ull);
    wr64(0x149a0a248ull, (uint64_t)(R_rax));
    R_rax = (uint64_t)(rd64(0x144a9b0f0ull));
    wr64(0x149a0a250ull, (uint64_t)(R_rax));
    R_rax = (uint64_t)(rd64(0x144a9b110ull));
    wr64(0x149a0a258ull, (uint64_t)(R_rax));
    wrs64(R_rsp - 8ull, 0x140c096e8ull);
    C.rax = R_rax; C.rcx = R_rcx; C.rdx = R_rdx; C.rbx = R_rbx; C.rbp = R_rbp; C.rsi = R_rsi; C.rdi = R_rdi;
    C.r8 = R_r8; C.r9 = R_r9; C.r10 = R_r10; C.r11 = R_r11; C.r12 = R_r12; C.r13 = R_r13; C.r14 = R_r14; C.r15 = R_r15;
    C.rsp = R_rsp - 8ull;
    C.xmm[0] = X_0; C.xmm[1] = X_1; C.xmm[2] = X_2; C.xmm[3] = X_3; C.xmm[4] = X_4; C.xmm[5] = X_5;
    F_1432866f0(c);
    R_rax = C.rax; R_rcx = C.rcx; R_rdx = C.rdx; R_rsp = C.rsp; R_r8 = C.r8; R_r9 = C.r9; R_r10 = C.r10; R_r11 = C.r11;
    X_0 = C.xmm[0]; X_1 = C.xmm[1]; X_2 = C.xmm[2]; X_3 = C.xmm[3]; X_4 = C.xmm[4]; X_5 = C.xmm[5];
    goto L_140c08e1f;
L_mt8_epilogue:;
    /* Epilogue: restore callee-saved caller state and pop return address. */
    C.rax = R_rax; C.rcx = R_rcx; C.rdx = R_rdx;
    C.rsp = entry_rsp + 8ull;
    C.rbx = save_caller_rbx; C.rbp = save_caller_rbp; C.rsi = save_caller_rsi; C.rdi = save_caller_rdi;
    C.r8 = R_r8; C.r9 = R_r9; C.r10 = R_r10; C.r11 = R_r11;
    C.r12 = save_caller_r12; C.r13 = save_caller_r13; C.r14 = save_caller_r14; C.r15 = save_caller_r15;
    C.xmm[0] = X_0; C.xmm[1] = X_1; C.xmm[2] = X_2; C.xmm[3] = X_3; C.xmm[4] = X_4; C.xmm[5] = X_5;
}
