#ifndef MT8_AVX512_H
#define MT8_AVX512_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <assert.h>
#include <arm_neon.h>
#include "cpu.h"
#include "simde/x86/avx512.h"

typedef union {
    XMM lane[4];
    uint8_t u8[64];
    uint16_t u16[32];
    uint32_t u32[16];
    uint64_t u64[8];
    float f32[16];
    double f64[8];
} MT8ZMM;


typedef __typeof__(
    ((CPU *)0)->mt8_evex
) MT8AVX512State;


_Static_assert(sizeof(MT8ZMM)==64,
               "Invalid ZMM size");

_Static_assert(sizeof(XMM)==16,
               "Invalid XMM size");

static inline MT8ZMM
mt8_zmm_read(
    const CPU *c,
    const MT8AVX512State *s,
    unsigned reg
) {
    assert(reg<32);

    MT8ZMM r;

    if(reg<16) {
        r.lane[0]=c->xmm[reg];
        r.lane[1]=c->ymm_hi[reg];
        r.lane[2]=s->upper[reg][0];
        r.lane[3]=s->upper[reg][1];
    } else {
        memcpy(r.lane,
               s->extended[reg-16],
               sizeof(r));
    }

    return r;
}

static inline void
mt8_zmm_write(
    CPU *c,
    MT8AVX512State *s,
    unsigned reg,
    MT8ZMM value
) {
    assert(reg<32);

    if(reg<16) {
        c->xmm[reg]=value.lane[0];
        c->ymm_hi[reg]=value.lane[1];
        s->upper[reg][0]=value.lane[2];
        s->upper[reg][1]=value.lane[3];
    } else {
        memcpy(s->extended[reg-16],
               value.lane,
               sizeof(value));
    }
}

static inline void
mt8_evex_write(
    CPU *c,
    MT8AVX512State *s,
    unsigned reg,
    MT8ZMM value,
    unsigned bits
) {
    assert(bits==128 ||
           bits==256 ||
           bits==512);

    memset(value.u8+bits/8,
           0,64-bits/8);

    mt8_zmm_write(c,s,reg,value);
}

static inline void
mt8_legacy_xmm_write(
    CPU *c,
    MT8AVX512State *s,
    unsigned reg,
    XMM value
) {
    assert(reg<16);
    (void)s;

    c->xmm[reg]=value;
}

static inline void
mt8_vex_write(
    CPU *c,
    MT8AVX512State *s,
    unsigned reg,
    MT8ZMM value,
    unsigned bits
) {
    assert(reg<16);
    assert(bits==128 || bits==256);

    mt8_evex_write(c,s,reg,value,bits);
}

static inline void
mt8_zmm_vzeroupper(
    CPU *c,
    MT8AVX512State *s
) {
    for(unsigned i=0;i<16;++i) {
        memset(&c->ymm_hi[i],0,16);
        memset(s->upper[i],0,32);
    }
}

static inline void
mt8_zmm_vzeroall(
    CPU *c,
    MT8AVX512State *s
) {
    MT8ZMM zero={0};

    for(unsigned i=0;i<16;++i)
        mt8_zmm_write(c,s,i,zero);
}

static inline uint64_t
mt8_low_mask(unsigned bits) {
    assert(bits<=64);

    return bits==64
        ? UINT64_MAX
        : ((UINT64_C(1)<<bits)-1);
}

static inline void
mt8_k_write(
    MT8AVX512State *s,
    unsigned reg,
    uint64_t value,
    unsigned bits
) {
    assert(reg<8);

    s->k[reg]=value & mt8_low_mask(bits);
}

static inline uint64_t
mt8_writemask(
    const MT8AVX512State *s,
    unsigned reg,
    unsigned elements
) {
    assert(reg<8);

    uint64_t mask=mt8_low_mask(elements);

    return reg==0
        ? mask
        : s->k[reg]&mask;
}

static inline MT8ZMM
mt8_zmm_mask(
    MT8ZMM old,
    MT8ZMM value,
    uint64_t mask,
    unsigned element_bytes,
    unsigned vector_bytes,
    int zero
) {
    assert(element_bytes==1 ||
           element_bytes==2 ||
           element_bytes==4 ||
           element_bytes==8);

    assert(vector_bytes==16 ||
           vector_bytes==32 ||
           vector_bytes==64);

    MT8ZMM result={0};

    unsigned count=vector_bytes/element_bytes;

    for(unsigned i=0;i<count;++i) {
        unsigned offset=i*element_bytes;

        if((mask>>i)&1) {
            memcpy(result.u8+offset,
                   value.u8+offset,
                   element_bytes);
        } else if(!zero) {
            memcpy(result.u8+offset,
                   old.u8+offset,
                   element_bytes);
        }
    }

    return result;
}

static inline MT8ZMM
mt8_zmm_addps(MT8ZMM a,MT8ZMM b) {
    MT8ZMM r;

    for(unsigned i=0;i<4;++i)
        r.lane[i].vf=vaddq_f32(
            a.lane[i].vf,b.lane[i].vf
        );

    return r;
}

static inline MT8ZMM
mt8_zmm_subps(MT8ZMM a,MT8ZMM b) {
    MT8ZMM r;

    for(unsigned i=0;i<4;++i)
        r.lane[i].vf=vsubq_f32(
            a.lane[i].vf,b.lane[i].vf
        );

    return r;
}

static inline MT8ZMM
mt8_zmm_mulps(MT8ZMM a,MT8ZMM b) {
    MT8ZMM r;

    for(unsigned i=0;i<4;++i)
        r.lane[i].vf=vmulq_f32(
            a.lane[i].vf,b.lane[i].vf
        );

    return r;
}

static inline MT8ZMM
mt8_zmm_fmaddps(
    MT8ZMM a,
    MT8ZMM b,
    MT8ZMM addend
) {
    MT8ZMM r;

    for(unsigned i=0;i<4;++i)
        r.lane[i].vf=vfmaq_f32(
            addend.lane[i].vf,
            a.lane[i].vf,
            b.lane[i].vf
        );

    return r;
}

static inline MT8ZMM
mt8_zmm_addd(MT8ZMM a,MT8ZMM b) {
    MT8ZMM r;

    for(unsigned i=0;i<16;i+=4)
        vst1q_u32(
            r.u32+i,
            vaddq_u32(
                vld1q_u32(a.u32+i),
                vld1q_u32(b.u32+i)
            )
        );

    return r;
}

static inline MT8ZMM
mt8_zmm_xor(MT8ZMM a,MT8ZMM b) {
    MT8ZMM r;

    for(unsigned i=0;i<4;++i)
        r.lane[i].vq=veorq_u64(
            a.lane[i].vq,b.lane[i].vq
        );

    return r;
}

static inline MT8ZMM
mt8_zmm_broadcastd(uint32_t value) {
    MT8ZMM r;

    for(unsigned i=0;i<16;i+=4)
        vst1q_u32(r.u32+i,
                  vdupq_n_u32(value));

    return r;
}

static inline simde__m512
mt8_zmm_to_simde(MT8ZMM value) {
    return simde_mm512_loadu_ps(value.f32);
}

static inline MT8ZMM
mt8_zmm_from_simde(simde__m512 value) {
    MT8ZMM r;

    simde_mm512_storeu_ps(r.f32,value);

    return r;
}

static inline MT8ZMM
mt8_zmm_simde_add(MT8ZMM a,MT8ZMM b) {
    return mt8_zmm_from_simde(
        simde_mm512_add_ps(
            mt8_zmm_to_simde(a),
            mt8_zmm_to_simde(b)
        )
    );
}

/*
 * Host-memory test helpers.
 * Guest-memory fault handling will be integrated
 * separately before enabling generated EVEX code.
 */

static inline MT8ZMM
mt8_masked_load(
    const void *address,
    MT8ZMM old,
    uint64_t mask,
    unsigned element_bytes,
    unsigned vector_bytes,
    int zero
) {
    assert(element_bytes==1 ||
           element_bytes==2 ||
           element_bytes==4 ||
           element_bytes==8);

    assert(vector_bytes==16 ||
           vector_bytes==32 ||
           vector_bytes==64);

    MT8ZMM r={0};

    unsigned count=vector_bytes/element_bytes;

    for(unsigned i=0;i<count;++i) {
        unsigned offset=i*element_bytes;

        if((mask>>i)&1) {
            const volatile uint8_t *p=
                (const volatile uint8_t *)
                ((uintptr_t)address+offset);

            for(unsigned j=0;j<element_bytes;++j)
                r.u8[offset+j]=p[j];

        } else if(!zero) {
            memcpy(r.u8+offset,
                   old.u8+offset,
                   element_bytes);
        }
    }

    return r;
}

static inline void
mt8_masked_store(
    void *address,
    MT8ZMM value,
    uint64_t mask,
    unsigned element_bytes,
    unsigned vector_bytes
) {
    assert(element_bytes==1 ||
           element_bytes==2 ||
           element_bytes==4 ||
           element_bytes==8);

    assert(vector_bytes==16 ||
           vector_bytes==32 ||
           vector_bytes==64);

    unsigned count=vector_bytes/element_bytes;

    for(unsigned i=0;i<count;++i) {
        if(!((mask>>i)&1))
            continue;

        unsigned offset=i*element_bytes;

        volatile uint8_t *p=
            (volatile uint8_t *)
            ((uintptr_t)address+offset);

        for(unsigned j=0;j<element_bytes;++j)
            p[j]=value.u8[offset+j];
    }
}

#endif
