
#ifndef MT8_EVEX_GUEST_H
#define MT8_EVEX_GUEST_H

#include "mt8_avx_guest.h"
#include "mt8_avx512.h"
#include <stdlib.h>

static inline MT8ZMM
mt8_e_read(CPU *c,unsigned reg) {
    return mt8_zmm_read(
        c,&c->mt8_evex,reg
    );
}

static inline void
mt8_e_write(
    CPU *c,unsigned reg,
    MT8ZMM value,unsigned bits
) {
    mt8_evex_write(
        c,&c->mt8_evex,
        reg,value,bits
    );
}

static inline void
mt8_e_write_masked(
    CPU *c,unsigned reg,
    MT8ZMM value,unsigned bits,
    unsigned elem,unsigned k,int zero
) {
    uint64_t mask=mt8_writemask(
        &c->mt8_evex,k,bits/8/elem
    );

    MT8ZMM old=mt8_e_read(c,reg);

    MT8ZMM result=mt8_zmm_mask(
        old,value,mask,
        elem,bits/8,zero
    );

    mt8_e_write(c,reg,result,bits);
}

static inline MT8ZMM
mt8_e_load(
    uint64_t address,
    unsigned bits
) {
    MT8ZMM r={0};

    for(unsigned i=0;i<bits/128;++i)
        r.lane[i]=rdx(address+i*16);

    return r;
}

static inline void
mt8_e_store(
    uint64_t address,
    MT8ZMM value,unsigned bits
) {
    for(unsigned i=0;i<bits/128;++i)
        wrx(address+i*16,value.lane[i]);
}

/*
 * Provisional host-backed masked access.
 * Full guest exception delivery is not implemented.
 */

static inline MT8ZMM
mt8_e_masked_load(
    CPU *c,uint64_t address,
    unsigned reg,unsigned bits,
    unsigned elem,unsigned k,int zero
) {
    return mt8_masked_load(
        (const void *)(uintptr_t)address,
        mt8_e_read(c,reg),
        mt8_writemask(
            &c->mt8_evex,k,bits/8/elem
        ),
        elem,bits/8,zero
    );
}

static inline void
mt8_e_masked_store(
    CPU *c,uint64_t address,
    MT8ZMM value,unsigned bits,
    unsigned elem,unsigned k
) {
    mt8_masked_store(
        (void *)(uintptr_t)address,
        value,
        mt8_writemask(
            &c->mt8_evex,k,bits/8/elem
        ),
        elem,bits/8
    );
}

static inline MT8ZMM
mt8_e_and(MT8ZMM a,MT8ZMM b) {
    MT8ZMM r;

    for(unsigned i=0;i<4;++i)
        r.lane[i].vq=vandq_u64(
            a.lane[i].vq,b.lane[i].vq
        );

    return r;
}

static inline MT8ZMM
mt8_e_or(MT8ZMM a,MT8ZMM b) {
    MT8ZMM r;

    for(unsigned i=0;i<4;++i)
        r.lane[i].vq=vorrq_u64(
            a.lane[i].vq,b.lane[i].vq
        );

    return r;
}

static inline MT8ZMM
mt8_e_subd(MT8ZMM a,MT8ZMM b) {
    MT8ZMM r;

    for(unsigned i=0;i<16;++i)
        r.u32[i]=a.u32[i]-b.u32[i];

    return r;
}

static inline MT8ZMM
mt8_e_shift(
    MT8ZMM a,unsigned count,
    unsigned bits,unsigned right
) {
    MT8ZMM r={0};

    if(count>=bits)
        return r;

    if(bits==32) {
        for(unsigned i=0;i<16;++i)
            r.u32[i]=right
                ? a.u32[i]>>count
                : a.u32[i]<<count;
    } else {
        for(unsigned i=0;i<8;++i)
            r.u64[i]=right
                ? a.u64[i]>>count
                : a.u64[i]<<count;
    }

    return r;
}

static inline MT8ZMM
mt8_e_broadcastq(uint64_t value) {
    MT8ZMM r;

    for(unsigned i=0;i<8;++i)
        r.u64[i]=value;

    return r;
}

static inline MT8ZMM
mt8_e_cvtdq2ps(MT8ZMM a) {
    MT8ZMM r;

    for(unsigned i=0;i<16;i+=4) {
        int32x4_t x=vreinterpretq_s32_u32(
            vld1q_u32(a.u32+i)
        );

        vst1q_f32(
            r.f32+i,vcvtq_f32_s32(x)
        );
    }

    return r;
}

static inline MT8ZMM
mt8_e_fma(
    MT8ZMM d,MT8ZMM a,MT8ZMM b,
    unsigned order
) {
    if(order==132)
        return mt8_zmm_fmaddps(d,b,a);

    if(order==213)
        return mt8_zmm_fmaddps(a,d,b);

    return mt8_zmm_fmaddps(a,b,d);
}


/* MT8 V10C extended EVEX helpers */

static inline void
mt8_e_require_alignment(
    uint64_t address,
    unsigned bits,
    uint64_t active
) {
    if (active && (address & (bits/8-1)))
        abort();
}

static inline MT8ZMM
mt8_e_aligned_load(
    uint64_t address,
    unsigned bits
) {
    mt8_e_require_alignment(address,bits,1);
    return mt8_e_load(address,bits);
}

static inline void
mt8_e_aligned_store(
    uint64_t address,
    MT8ZMM value,
    unsigned bits
) {
    mt8_e_require_alignment(address,bits,1);
    mt8_e_store(address,value,bits);
}

static inline MT8ZMM
mt8_e_aligned_masked_load(
    CPU *c,uint64_t address,
    unsigned reg,unsigned bits,
    unsigned elem,unsigned k,int zero
) {
    uint64_t active=mt8_writemask(
        &c->mt8_evex,k,bits/8/elem
    );

    mt8_e_require_alignment(
        address,bits,active
    );

    return mt8_e_masked_load(
        c,address,reg,bits,elem,k,zero
    );
}

static inline void
mt8_e_aligned_masked_store(
    CPU *c,uint64_t address,
    MT8ZMM value,unsigned bits,
    unsigned elem,unsigned k
) {
    uint64_t active=mt8_writemask(
        &c->mt8_evex,k,bits/8/elem
    );

    mt8_e_require_alignment(
        address,bits,active
    );

    mt8_e_masked_store(
        c,address,value,bits,elem,k
    );
}

static inline MT8ZMM
mt8_e_minmaxps(
    MT8ZMM a,MT8ZMM b,
    unsigned maximum
) {
    MT8ZMM r;

    for(unsigned i=0;i<4;++i) {
        float32x4_t x=a.lane[i].vf;
        float32x4_t y=b.lane[i].vf;

        uint32x4_t select=maximum
            ? vcgtq_f32(x,y)
            : vcltq_f32(x,y);

        r.lane[i].vf=vbslq_f32(
            select,x,y
        );
    }

    return r;
}

static inline MT8ZMM
mt8_e_minps(MT8ZMM a,MT8ZMM b) {
    return mt8_e_minmaxps(a,b,0);
}

static inline MT8ZMM
mt8_e_maxps(MT8ZMM a,MT8ZMM b) {
    return mt8_e_minmaxps(a,b,1);
}

static inline MT8ZMM
mt8_e_minsd(MT8ZMM a,MT8ZMM b) {
    MT8ZMM r;

    for(unsigned i=0;i<16;i+=4) {
        int32x4_t x=vreinterpretq_s32_u32(
            vld1q_u32(a.u32+i)
        );

        int32x4_t y=vreinterpretq_s32_u32(
            vld1q_u32(b.u32+i)
        );

        vst1q_u32(
            r.u32+i,
            vreinterpretq_u32_s32(
                vminq_s32(x,y)
            )
        );
    }

    return r;
}

static inline MT8ZMM
mt8_e_maxsd(MT8ZMM a,MT8ZMM b) {
    MT8ZMM r;

    for(unsigned i=0;i<16;i+=4) {
        int32x4_t x=vreinterpretq_s32_u32(
            vld1q_u32(a.u32+i)
        );

        int32x4_t y=vreinterpretq_s32_u32(
            vld1q_u32(b.u32+i)
        );

        vst1q_u32(
            r.u32+i,
            vreinterpretq_u32_s32(
                vmaxq_s32(x,y)
            )
        );
    }

    return r;
}

static inline MT8ZMM
mt8_e_minud(MT8ZMM a,MT8ZMM b) {
    MT8ZMM r;

    for(unsigned i=0;i<16;i+=4)
        vst1q_u32(
            r.u32+i,
            vminq_u32(
                vld1q_u32(a.u32+i),
                vld1q_u32(b.u32+i)
            )
        );

    return r;
}

static inline MT8ZMM
mt8_e_maxud(MT8ZMM a,MT8ZMM b) {
    MT8ZMM r;

    for(unsigned i=0;i<16;i+=4)
        vst1q_u32(
            r.u32+i,
            vmaxq_u32(
                vld1q_u32(a.u32+i),
                vld1q_u32(b.u32+i)
            )
        );

    return r;
}

static inline MT8ZMM
mt8_e_andnot(MT8ZMM a,MT8ZMM b) {
    MT8ZMM r;

    for(unsigned i=0;i<8;++i)
        r.u64[i]=(~a.u64[i])&b.u64[i];

    return r;
}

static inline MT8ZMM
mt8_e_mulld(MT8ZMM a,MT8ZMM b) {
    MT8ZMM r;

    for(unsigned i=0;i<16;i+=4)
        vst1q_u32(
            r.u32+i,
            vmulq_u32(
                vld1q_u32(a.u32+i),
                vld1q_u32(b.u32+i)
            )
        );

    return r;
}

static inline MT8ZMM
mt8_e_addq(MT8ZMM a,MT8ZMM b) {
    MT8ZMM r;

    for(unsigned i=0;i<8;++i)
        r.u64[i]=a.u64[i]+b.u64[i];

    return r;
}

static inline MT8ZMM
mt8_e_subq(MT8ZMM a,MT8ZMM b) {
    MT8ZMM r;

    for(unsigned i=0;i<8;++i)
        r.u64[i]=a.u64[i]-b.u64[i];

    return r;
}

static inline MT8ZMM
mt8_e_pshufb(MT8ZMM a,MT8ZMM b) {
    MT8ZMM r;

    for(unsigned i=0;i<64;++i) {
        unsigned control=b.u8[i];

        r.u8[i]=(control&128)
            ? 0
            : a.u8[(i&~15u)+(control&15)];
    }

    return r;
}

static inline uint64_t
mt8_e_element(
    MT8ZMM value,
    unsigned index,
    unsigned elem
) {
    uint64_t r=0;

    memcpy(
        &r,value.u8+index*elem,elem
    );

    return r;
}

static inline uint64_t
mt8_e_compare_integer(
    MT8ZMM a,MT8ZMM b,
    unsigned bits,unsigned elem,
    unsigned predicate,
    unsigned is_signed
) {
    uint64_t result=0;

    unsigned count=bits/8/elem;

    uint64_t sign=
        UINT64_C(1)<<(elem*8-1);

    for(unsigned i=0;i<count;++i) {
        uint64_t x=mt8_e_element(a,i,elem);
        uint64_t y=mt8_e_element(b,i,elem);

        if(is_signed) {
            x^=sign;
            y^=sign;
        }

        int match=0;

        switch(predicate&7) {
            case 0: match=x==y; break;
            case 1: match=x<y; break;
            case 2: match=x<=y; break;
            case 3: match=0; break;
            case 4: match=x!=y; break;
            case 5: match=x>=y; break;
            case 6: match=x>y; break;
            case 7: match=1; break;
        }

        if(match)
            result|=UINT64_C(1)<<i;
    }

    return result;
}

static inline void
mt8_e_compare_write(
    CPU *c,unsigned dest,unsigned mask,
    MT8ZMM a,MT8ZMM b,
    unsigned bits,unsigned elem,
    unsigned predicate,unsigned is_signed
) {
    unsigned count=bits/8/elem;

    uint64_t active=mt8_writemask(
        &c->mt8_evex,mask,count
    );

    uint64_t value=mt8_e_compare_integer(
        a,b,bits,elem,predicate,is_signed
    );

    mt8_k_write(
        &c->mt8_evex,dest,
        value&active,count
    );
}

/* Truncation conversion with invalid-result handling.
 * Full guest FP exception delivery remains deferred.
 */
static inline MT8ZMM
mt8_e_cvttps2dq(
    CPU *c,MT8ZMM a,unsigned bits
) {
    MT8ZMM r={0};

    for(unsigned i=0;i<bits/32;++i) {
        float x=a.f32[i];

        if(!(x>=-2147483648.0f &&
             x<2147483648.0f)) {
            r.u32[i]=UINT32_C(0x80000000);
            c->mxcsr|=1;
        } else {
            int32_t y=(int32_t)x;

            r.u32[i]=(uint32_t)y;

            if((float)y!=x)
                c->mxcsr|=32;
        }
    }

    return r;
}



/* MT8 V10D extended SIMD operations */

static inline uint32_t
mt8_d_asr32(uint32_t x,unsigned n) {
    if(n>=32)
        return (x>>31)
            ? UINT32_MAX : 0;

    if(!n)
        return x;

    uint32_t r=x>>n;

    if(x>>31)
        r|=UINT32_MAX<<(32-n);

    return r;
}

static inline uint64_t
mt8_d_asr64(uint64_t x,unsigned n) {
    if(n>=64)
        return (x>>63)
            ? UINT64_MAX : 0;

    if(!n)
        return x;

    uint64_t r=x>>n;

    if(x>>63)
        r|=UINT64_MAX<<(64-n);

    return r;
}

static inline MT8ZMM
mt8_d_shift_scalar(
    MT8ZMM a,uint64_t n,
    unsigned elem,unsigned mode
) {
    MT8ZMM r={0};

    if(elem==4) {
        for(unsigned i=0;i<16;++i) {
            uint32_t x=a.u32[i];

            if(mode==2)
                r.u32[i]=mt8_d_asr32(
                    x,n>=32?32:(unsigned)n
                );
            else if(n<32)
                r.u32[i]=mode
                    ? x>>n : x<<n;
        }
    } else {
        for(unsigned i=0;i<8;++i) {
            uint64_t x=a.u64[i];

            if(mode==2)
                r.u64[i]=mt8_d_asr64(
                    x,n>=64?64:(unsigned)n
                );
            else if(n<64)
                r.u64[i]=mode
                    ? x>>n : x<<n;
        }
    }

    return r;
}

static inline MT8ZMM
mt8_d_shift_variable(
    MT8ZMM a,MT8ZMM count,
    unsigned elem,unsigned mode
) {
    MT8ZMM r={0};

    if(elem==4) {
        for(unsigned i=0;i<16;++i) {
            uint32_t x=a.u32[i];
            uint32_t n=count.u32[i];

            if(mode==2)
                r.u32[i]=mt8_d_asr32(x,n);
            else if(n<32)
                r.u32[i]=mode
                    ? x>>n : x<<n;
        }
    } else {
        for(unsigned i=0;i<8;++i) {
            uint64_t x=a.u64[i];
            uint64_t n=count.u64[i];

            if(mode==2)
                r.u64[i]=mt8_d_asr64(
                    x,n>=64?64:(unsigned)n
                );
            else if(n<64)
                r.u64[i]=mode
                    ? x>>n : x<<n;
        }
    }

    return r;
}

static inline MT8ZMM
mt8_d_ternary(
    MT8ZMM a,MT8ZMM b,MT8ZMM c,
    unsigned imm
) {
    MT8ZMM r={0};

    for(unsigned lane=0;lane<4;++lane) {
        uint64x2_t x=a.lane[lane].vq;
        uint64x2_t y=b.lane[lane].vq;
        uint64x2_t z=c.lane[lane].vq;

        uint64x2_t nx=
            vreinterpretq_u64_u32(
                vmvnq_u32(
                    vreinterpretq_u32_u64(x)
                )
            );

        uint64x2_t ny=
            vreinterpretq_u64_u32(
                vmvnq_u32(
                    vreinterpretq_u32_u64(y)
                )
            );

        uint64x2_t nz=
            vreinterpretq_u64_u32(
                vmvnq_u32(
                    vreinterpretq_u32_u64(z)
                )
            );

        uint64x2_t out=vdupq_n_u64(0);

        for(unsigned t=0;t<8;++t) {
            if(!(imm&(1u<<t)))
                continue;

            uint64x2_t p=(t&4)?x:nx;
            uint64x2_t q=(t&2)?y:ny;
            uint64x2_t s=(t&1)?z:nz;

            out=vorrq_u64(
                out,
                vandq_u64(
                    vandq_u64(p,q),s
                )
            );
        }

        r.lane[lane].vq=out;
    }

    return r;
}

static inline MT8ZMM
mt8_d_blend(
    CPU *c,MT8ZMM a,MT8ZMM b,
    unsigned bits,unsigned elem,
    unsigned k,int zero
) {
    return mt8_zmm_mask(
        a,b,
        mt8_writemask(
            &c->mt8_evex,k,bits/8/elem
        ),
        elem,bits/8,zero
    );
}

static inline MT8ZMM
mt8_d_fma(
    MT8ZMM d,MT8ZMM a,MT8ZMM b,
    unsigned order,
    unsigned negate_product,
    unsigned negate_addend
) {
    MT8ZMM x,y,z;

    if(order==132) {
        x=d;
        y=b;
        z=a;
    } else if(order==213) {
        x=a;
        y=d;
        z=b;
    } else {
        x=a;
        y=b;
        z=d;
    }

    for(unsigned i=0;i<4;++i) {
        if(negate_product)
            x.lane[i].vf=vnegq_f32(
                x.lane[i].vf
            );

        if(negate_addend)
            z.lane[i].vf=vnegq_f32(
                z.lane[i].vf
            );
    }

    return mt8_zmm_fmaddps(x,y,z);
}

static inline MT8ZMM
mt8_d_permd(
    MT8ZMM index,MT8ZMM value,
    unsigned bits
) {
    MT8ZMM r={0};

    unsigned count=bits/32;

    for(unsigned i=0;i<count;++i)
        r.u32[i]=value.u32[
            index.u32[i]&(count-1)
        ];

    return r;
}

static inline MT8ZMM
mt8_d_permq(
    MT8ZMM index,MT8ZMM value,
    unsigned bits
) {
    MT8ZMM r={0};

    unsigned count=bits/64;

    for(unsigned i=0;i<count;++i)
        r.u64[i]=value.u64[
            index.u64[i]&(count-1)
        ];

    return r;
}

static inline MT8ZMM
mt8_d_broadcast(
    uint64_t value,unsigned elem
) {
    MT8ZMM r={0};

    for(unsigned i=0;i<64;i+=elem)
        memcpy(r.u8+i,&value,elem);

    return r;
}

static inline MT8ZMM
mt8_d_masked_integer_load(
    CPU *c,uint64_t address,
    unsigned bits,unsigned elem,
    unsigned k
) {
    MT8ZMM zero={0};

    return mt8_masked_load(
        (const void *)(uintptr_t)address,
        zero,
        mt8_writemask(
            &c->mt8_evex,k,bits/8/elem
        ),
        elem,bits/8,1
    );
}

static inline MT8ZMM
mt8_d_unpack(
    MT8ZMM a,MT8ZMM b,
    unsigned elem,unsigned high
) {
    MT8ZMM r={0};

    unsigned count=16/elem;
    unsigned start=high?count/2:0;

    for(unsigned lane=0;lane<4;++lane) {
        unsigned base=lane*16;

        for(unsigned i=0;i<count/2;++i) {
            memcpy(
                r.u8+base+(2*i)*elem,
                a.u8+base+(start+i)*elem,
                elem
            );

            memcpy(
                r.u8+base+(2*i+1)*elem,
                b.u8+base+(start+i)*elem,
                elem
            );
        }
    }

    return r;
}

static inline MT8ZMM
mt8_d_unpackldq(MT8ZMM a,MT8ZMM b) {
    return mt8_d_unpack(a,b,4,0);
}

static inline MT8ZMM
mt8_d_unpackhdq(MT8ZMM a,MT8ZMM b) {
    return mt8_d_unpack(a,b,4,1);
}

static inline MT8ZMM
mt8_d_unpacklqdq(MT8ZMM a,MT8ZMM b) {
    return mt8_d_unpack(a,b,8,0);
}

static inline MT8ZMM
mt8_d_unpackhqdq(MT8ZMM a,MT8ZMM b) {
    return mt8_d_unpack(a,b,8,1);
}


static inline uint64_t mt8_e_signmask32(MT8ZMM a,unsigned bits) {
    uint64_t k=0; for(unsigned j=0;j<bits/32;j++) k|=(uint64_t)(a.u32[j]>>31)<<j; return k;
}
static inline MT8ZMM mt8_e_vmaskload(uint64_t addr,MT8ZMM mask,unsigned bits) {
    MT8ZMM r={0}; return mt8_masked_load((const void *)(uintptr_t)addr,r,mt8_e_signmask32(mask,bits),4,bits/8,1);
}
static inline void mt8_e_vmaskstore(uint64_t addr,MT8ZMM mask,MT8ZMM value,unsigned bits) {
    mt8_masked_store((void *)(uintptr_t)addr,value,mt8_e_signmask32(mask,bits),4,bits/8);
}
static inline void mt8_e_clear_upper(CPU*c,unsigned reg,unsigned bits) {
    MT8ZMM v=mt8_e_read(c,reg); mt8_e_write(c,reg,v,bits);
}
#include <math.h>

static inline MT8ZMM mt8_f_widen(MT8ZMM a,unsigned src,unsigned dst,unsigned bits,int sign) {
 MT8ZMM r={0}; for(unsigned i=0;i<bits/8/dst;i++){uint64_t x=0; memcpy(&x,a.u8+i*src,src); if(sign && (x&(UINT64_C(1)<<(src*8-1)))) x|=UINT64_MAX<<(src*8); memcpy(r.u8+i*dst,&x,dst);} return r;
}
static inline MT8ZMM mt8_f_small_load(uint64_t a,unsigned n) { MT8ZMM r={0}; for(unsigned i=0;i<n;i++) r.u8[i]=*(const volatile uint8_t *)(uintptr_t)(a+i); return r; }
static inline MT8ZMM mt8_f_cmp(MT8ZMM a,MT8ZMM b,unsigned pred,unsigned bits) {
 MT8ZMM r={0}; for(unsigned i=0;i<bits/32;i++){float x=a.f32[i],y=b.f32[i]; int u=isnan(x)||isnan(y), eq=!u&&x==y,lt=!u&&x<y,le=!u&&x<=y; int v=0; switch(pred&15){case 0:v=eq;break;case 1:v=lt;break;case 2:v=le;break;case 3:v=u;break;case 4:v=!eq;break;case 5:v=!lt;break;case 6:v=!le;break;case 7:v=!u;break;case 8:v=u||eq;break;case 9:v=u||lt;break;case 10:v=u||le;break;case 11:v=0;break;case 12:v=!u&&!eq;break;case 13:v=!u&&!lt;break;case 14:v=!u&&!le;break;case 15:v=1;break;} r.u32[i]=v?UINT32_MAX:0;} return r;
}

static inline MT8ZMM mt8_c_unpackhwd(MT8ZMM a,MT8ZMM b){return mt8_d_unpack(a,b,2,1);}
static inline MT8ZMM mt8_c_unpacklwd(MT8ZMM a,MT8ZMM b){return mt8_d_unpack(a,b,2,0);}
#endif
