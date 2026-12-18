#pragma once

#include "mt8_avx.h"
#include <stdint.h>
#include <string.h>
#include <math.h>

// Unaligned host-buffer operations.
// Guest memory integration is a separate step.

static inline MT8YMM mt8_load256(const void *p) {
    MT8YMM r;
    memcpy(&r.lo, p, 16);
    memcpy(&r.hi, (const uint8_t *)p + 16, 16);
    return r;
}

static inline void mt8_store256(
    void *p, MT8YMM v
) {
    memcpy(p, &v.lo, 16);
    memcpy((uint8_t *)p + 16, &v.hi, 16);
}

static inline XMM mt8_load128(const void *p) {
    XMM r;
    memcpy(&r, p, 16);
    return r;
}

static inline void mt8_store128(void *p, XMM v) {
    memcpy(p, &v, 16);
}

// Scalar register forms preserve the upper
// elements of source 1 within the low XMM half.
// The emitter must use mt8_write_vex128.

static inline XMM mt8_movss(XMM a, XMM b) {
    a.u[0] = b.u[0];
    return a;
}

static inline XMM mt8_movsd(XMM a, XMM b) {
    a.q[0] = b.q[0];
    return a;
}

// Scalar memory loads zero remaining XMM bits.

static inline XMM mt8_loadss(const void *p) {
    XMM r = {0};
    memcpy(&r.u[0], p, 4);
    return r;
}

static inline XMM mt8_loadsd(const void *p) {
    XMM r = {0};
    memcpy(&r.q[0], p, 8);
    return r;
}

static inline void mt8_storess(void *p, XMM v) {
    memcpy(p, &v.u[0], 4);
}

static inline void mt8_storesd(void *p, XMM v) {
    memcpy(p, &v.q[0], 8);
}

#define MT8_SCALAR_PS(name, op) \
static inline XMM mt8_##name(XMM a, XMM b) { \
    a.f[0] = a.f[0] op b.f[0]; \
    return a; \
}

MT8_SCALAR_PS(addss, +)
MT8_SCALAR_PS(subss, -)
MT8_SCALAR_PS(mulss, *)
MT8_SCALAR_PS(divss, /)

#undef MT8_SCALAR_PS

// Avoid depending on additional XMM union names.

#define MT8_SCALAR_PD(name, op) \
static inline XMM mt8_##name(XMM a, XMM b) { \
    double x, y; \
    memcpy(&x, &a.q[0], 8); \
    memcpy(&y, &b.q[0], 8); \
    x = x op y; \
    memcpy(&a.q[0], &x, 8); \
    return a; \
}

MT8_SCALAR_PD(addsd, +)
MT8_SCALAR_PD(subsd, -)
MT8_SCALAR_PD(mulsd, *)
MT8_SCALAR_PD(divsd, /)

#undef MT8_SCALAR_PD

static inline MT8YMM mt8_and(
    MT8YMM a, MT8YMM b
) {
    MT8YMM r;
    r.lo.vq = a.lo.vq & b.lo.vq;
    r.hi.vq = a.hi.vq & b.hi.vq;
    return r;
}

static inline MT8YMM mt8_or(
    MT8YMM a, MT8YMM b
) {
    MT8YMM r;
    r.lo.vq = a.lo.vq | b.lo.vq;
    r.hi.vq = a.hi.vq | b.hi.vq;
    return r;
}

static inline MT8YMM mt8_broadcastss(uint32_t bits) {
    MT8YMM r;
    for (unsigned i = 0; i < 4; ++i) {
        r.lo.u[i] = bits;
        r.hi.u[i] = bits;
    }
    return r;
}

static inline MT8YMM mt8_broadcastsd(uint64_t bits) {
    MT8YMM r;
    for (unsigned i = 0; i < 2; ++i) {
        r.lo.q[i] = bits;
        r.hi.q[i] = bits;
    }
    return r;
}

static inline MT8YMM mt8_insertf128(
    MT8YMM a, XMM b, unsigned imm
) {
    if (imm & 1)
        a.hi = b;
    else
        a.lo = b;

    return a;
}

static inline XMM mt8_extractf128(
    MT8YMM a, unsigned imm
) {
    return (imm & 1) ? a.hi : a.lo;
}

// BMI2 shifts mask counts and do not modify flags.

static inline uint64_t mt8_shrx64(
    uint64_t value, uint64_t count
) {
    return value >> (count & 63);
}

static inline uint32_t mt8_shrx32(
    uint32_t value, uint32_t count
) {
    return value >> (count & 31);
}

static inline uint64_t mt8_shlx64(
    uint64_t value, uint64_t count
) {
    return value << (count & 63);
}

static inline uint32_t mt8_shlx32(
    uint32_t value, uint32_t count
) {
    return value << (count & 31);
}
