#pragma once

#include "cpu.h"
#include <arm_neon.h>
#include <assert.h>

typedef struct {
    XMM lo;
    XMM hi;
} MT8YMM;

static inline MT8YMM mt8_read_ymm(
    const CPU *c, unsigned r
) {
    assert(r < 16);
    return (MT8YMM){
        c->xmm[r], c->ymm_hi[r]
    };
}

static inline void mt8_write_ymm(
    CPU *c, unsigned r, MT8YMM v
) {
    assert(r < 16);
    c->xmm[r] = v.lo;
    c->ymm_hi[r] = v.hi;
    memset(c->mt8_evex.upper[r],0,sizeof(c->mt8_evex.upper[r]));
}

static inline void mt8_write_vex128(
    CPU *c, unsigned r, XMM v
) {
    assert(r < 16);
    c->xmm[r] = v;
    c->ymm_hi[r] = (XMM){0};
    memset(c->mt8_evex.upper[r],0,sizeof(c->mt8_evex.upper[r]));
}

static inline void mt8_write_legacy128(
    CPU *c, unsigned r, XMM v
) {
    assert(r < 16);
    c->xmm[r] = v;
}

static inline void mt8_vzeroupper(CPU *c) {
    memset(c->ymm_hi, 0, sizeof(c->ymm_hi));
}

static inline void mt8_vzeroall(CPU *c) {
    memset(c->xmm, 0, sizeof(c->xmm));
    mt8_vzeroupper(c);
}

static inline MT8YMM mt8_addps(
    MT8YMM a, MT8YMM b
) {
    MT8YMM r;
    r.lo.vf = a.lo.vf + b.lo.vf;
    r.hi.vf = a.hi.vf + b.hi.vf;
    return r;
}

static inline MT8YMM mt8_subps(
    MT8YMM a, MT8YMM b
) {
    MT8YMM r;
    r.lo.vf = a.lo.vf - b.lo.vf;
    r.hi.vf = a.hi.vf - b.hi.vf;
    return r;
}

static inline MT8YMM mt8_mulps(
    MT8YMM a, MT8YMM b
) {
    MT8YMM r;
    r.lo.vf = a.lo.vf * b.lo.vf;
    r.hi.vf = a.hi.vf * b.hi.vf;
    return r;
}

static inline MT8YMM mt8_xor(
    MT8YMM a, MT8YMM b
) {
    MT8YMM r;
    r.lo.vq = a.lo.vq ^ b.lo.vq;
    r.hi.vq = a.hi.vq ^ b.hi.vq;
    return r;
}

// VFMADD231PS: destination + source1 * source2.
// Full x86 MXCSR/exception parity remains pending.
static inline MT8YMM mt8_fmadd231ps(
    MT8YMM d, MT8YMM a, MT8YMM b
) {
    MT8YMM r;

    r.lo.vf = vfmaq_f32(
        d.lo.vf, a.lo.vf, b.lo.vf
    );

    r.hi.vf = vfmaq_f32(
        d.hi.vf, a.hi.vf, b.hi.vf
    );

    return r;
}

static inline XMM mt8_shuffle128(
    XMM a, XMM b, unsigned imm
) {
    XMM r;

    r.u[0] = a.u[(imm >> 0) & 3];
    r.u[1] = a.u[(imm >> 2) & 3];
    r.u[2] = b.u[(imm >> 4) & 3];
    r.u[3] = b.u[(imm >> 6) & 3];

    return r;
}

static inline MT8YMM mt8_vshufps(
    MT8YMM a, MT8YMM b, unsigned imm
) {
    return (MT8YMM){
        mt8_shuffle128(a.lo, b.lo, imm),
        mt8_shuffle128(a.hi, b.hi, imm)
    };
}
