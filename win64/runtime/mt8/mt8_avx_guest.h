
#pragma once

#include "mt8_avx_v2.h"

// Preserve the framework's guest memory ordering.

static inline MT8YMM mt8_guest_load256(uint64_t a) {
    MT8YMM v;
    v.lo = rdx(a);
    v.hi = rdx(a + 16);
    return v;
}

static inline void mt8_guest_store256(
    uint64_t a, MT8YMM v
) {
    wrx(a, v.lo);
    wrx(a + 16, v.hi);
}


// MT8 INTEGRATION V4

static inline MT8YMM mt8_v4_insert128(
    MT8YMM a, XMM b, unsigned lane
) {
    if (lane & 1)
        a.hi = b;
    else
        a.lo = b;

    return a;
}

static inline XMM mt8_v4_extract128(
    MT8YMM a, unsigned lane
) {
    return (lane & 1) ? a.hi : a.lo;
}

static inline XMM mt8_v4_splat32(uint32_t value) {
    XMM r;
    for (unsigned i = 0; i < 4; ++i)
        r.u[i] = value;

    return r;
}

static inline MT8YMM mt8_v4_broadcast32(
    uint32_t value
) {
    MT8YMM r;
    r.lo = mt8_v4_splat32(value);
    r.hi = r.lo;
    return r;
}

static inline XMM mt8_v4_insertps(
    XMM a, uint32_t value, unsigned control
) {
    a.u[(control >> 4) & 3] = value;

    for (unsigned i = 0; i < 4; ++i) {
        if (control & (1u << i))
            a.u[i] = 0;
    }

    return a;
}


// MT8 INTEGRATION V5

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline void mt8_v5_check_alignment(
    uint64_t address, unsigned alignment
) {
    if (address & (alignment - 1u)) {
        fprintf(
            stderr,
            "MT8 guest alignment fault: "
            "address=0x%llx alignment=%u\n",
            (unsigned long long)address,
            alignment
        );
        abort();
    }
}

static inline XMM mt8_v5_aload128(uint64_t a) {
    mt8_v5_check_alignment(a, 16);
    return rdx(a);
}

static inline MT8YMM mt8_v5_aload256(uint64_t a) {
    mt8_v5_check_alignment(a, 32);
    return mt8_guest_load256(a);
}

static inline void mt8_v5_astore128(
    uint64_t a, XMM v
) {
    mt8_v5_check_alignment(a, 16);
    wrx(a, v);
}

static inline void mt8_v5_astore256(
    uint64_t a, MT8YMM v
) {
    mt8_v5_check_alignment(a, 32);
    mt8_guest_store256(a, v);
}

static inline XMM mt8_v5_insert(
    XMM a, uint64_t value,
    unsigned size, unsigned index
) {
    unsigned char bytes[16];

    memcpy(bytes, &a, 16);

    index &= (16 / size) - 1;

    memcpy(bytes + index * size, &value, size);
    memcpy(&a, bytes, 16);

    return a;
}

static inline XMM mt8_v5_integer128(
    XMM a, XMM b, unsigned kind
) {
    XMM r = {0};

    if (kind == 2 || kind == 3 ||
        kind == 7 || kind == 8) {

        for (unsigned i = 0; i < 2; ++i) {
            switch (kind) {
                case 2:
                    r.q[i] = a.q[i] + b.q[i];
                    break;
                case 3:
                    r.q[i] = a.q[i] - b.q[i];
                    break;
                case 7:
                    r.q[i] = a.q[i] == b.q[i]
                        ? UINT64_MAX : 0;
                    break;
                case 8:
                    r.q[i] = ~a.q[i] & b.q[i];
                    break;
            }
        }

        return r;
    }

    for (unsigned i = 0; i < 4; ++i) {
        switch (kind) {
            case 0:
                r.u[i] = a.u[i] + b.u[i];
                break;
            case 1:
                r.u[i] = a.u[i] - b.u[i];
                break;
            case 4:
                r.u[i] = a.u[i] * b.u[i];
                break;
            case 5:
                r.u[i] = a.u[i] == b.u[i]
                    ? UINT32_MAX : 0;
                break;
            case 6:
                r.u[i] =
                    (a.u[i] ^ 0x80000000u) >
                    (b.u[i] ^ 0x80000000u)
                    ? UINT32_MAX : 0;
                break;
        }
    }

    return r;
}

static inline MT8YMM mt8_v5_integer256(
    MT8YMM a, MT8YMM b, unsigned kind
) {
    MT8YMM r;
    r.lo = mt8_v5_integer128(a.lo, b.lo, kind);
    r.hi = mt8_v5_integer128(a.hi, b.hi, kind);
    return r;
}

// Avoid undefined shifts and signed-shift assumptions.
static inline uint32_t mt8_v5_asr32(
    uint32_t v, unsigned n
) {
    if (!n)
        return v;

    uint32_t fill = (v & 0x80000000u)
        ? UINT32_MAX : 0;

    if (n >= 32)
        return fill;

    return (v >> n) | (fill << (32 - n));
}

static inline XMM mt8_v5_shift128(
    XMM a, unsigned n, unsigned kind
) {
    XMM r = {0};

    if (kind == 3 || kind == 4) {
        for (unsigned i = 0; i < 2; ++i) {
            r.q[i] = n >= 64 ? 0 :
                kind == 3 ? a.q[i] << n :
                            a.q[i] >> n;
        }
        return r;
    }

    if (kind >= 5) {
        uint16_t src[8], dst[8];
        memcpy(src, &a, 16);

        for (unsigned i = 0; i < 8; ++i) {
            uint32_t v = src[i];

            if (kind == 5) {
                dst[i] = n >= 16 ? 0 :
                    (uint16_t)(v << n);
            } else if (kind == 6) {
                dst[i] = n >= 16 ? 0 :
                    (uint16_t)(v >> n);
            } else {
                if (v & 0x8000u)
                    v |= 0xffff0000u;

                dst[i] = (uint16_t)
                    mt8_v5_asr32(v, n);
            }
        }

        memcpy(&r, dst, 16);
        return r;
    }

    for (unsigned i = 0; i < 4; ++i) {
        uint32_t v = a.u[i];

        if (kind == 0)
            r.u[i] = n >= 32 ? 0 : v << n;
        else if (kind == 1)
            r.u[i] = n >= 32 ? 0 : v >> n;
        else
            r.u[i] = mt8_v5_asr32(v, n);
    }

    return r;
}

static inline MT8YMM mt8_v5_shift256(
    MT8YMM a, unsigned n, unsigned kind
) {
    MT8YMM r;
    r.lo = mt8_v5_shift128(a.lo, n, kind);
    r.hi = mt8_v5_shift128(a.hi, n, kind);
    return r;
}

static inline XMM mt8_v5_shuffle128(
    XMM a, unsigned control
) {
    XMM r;

    for (unsigned i = 0; i < 4; ++i)
        r.u[i] = a.u[(control >> (2*i)) & 3];

    return r;
}

static inline MT8YMM mt8_v5_shuffle256(
    MT8YMM a, unsigned control
) {
    MT8YMM r;
    r.lo = mt8_v5_shuffle128(a.lo, control);
    r.hi = mt8_v5_shuffle128(a.hi, control);
    return r;
}


// MT8 INTEGRATION V6

#include <math.h>
#include <stdint.h>
#include <string.h>

// Read and write FP64 without relying on additional
// union member names in the original framework.

static inline double mt8_v6_getd(XMM a, unsigned i) {
    double x;
    memcpy(&x, &a.q[i], 8);
    return x;
}

static inline void mt8_v6_setd(
    XMM *a, unsigned i, double x
) {
    memcpy(&a->q[i], &x, 8);
}

// Intel FMA operand ordering:
//
// 132: destination * source3 + source2
// 213: source2 * destination + source3
// 231: source2 * source3 + destination
//
// Negative and alternating variants adjust the
// signs before the fused operation.

#define MT8_V6_DEFINE_FMA(T, NAME, FUSED)                 \
static inline T NAME(                                   \
    T d, T a, T b, unsigned perm,                        \
    unsigned kind, unsigned lane                        \
) {                                                     \
    T x, y, z;                                          \
                                                        \
    if (perm == 132) {                                  \
        x = d; y = b; z = a;                            \
    } else if (perm == 213) {                           \
        x = a; y = d; z = b;                            \
    } else {                                            \
        x = a; y = b; z = d;                            \
    }                                                   \
                                                        \
    if (kind == 2 || kind == 3)                          \
        x = -x;                                         \
                                                        \
    if (kind == 1 || kind == 3 ||                        \
        (kind == 4 && !(lane & 1)) ||                    \
        (kind == 5 &&  (lane & 1)))                      \
        z = -z;                                         \
                                                        \
    return FUSED(x, y, z);                              \
}

MT8_V6_DEFINE_FMA(float, mt8_v6_fma32, fmaf)
MT8_V6_DEFINE_FMA(double, mt8_v6_fma64, fma)

#undef MT8_V6_DEFINE_FMA

static inline XMM mt8_v6_fma128(
    XMM d, XMM a, XMM b,
    unsigned perm, unsigned kind,
    unsigned is_double, unsigned scalar
) {
    // Scalar FMA preserves the destination's
    // other low-128-bit lanes.
    XMM r = d;

    if (is_double) {
        unsigned n = scalar ? 1 : 2;

        for (unsigned i = 0; i < n; ++i) {
            double value = mt8_v6_fma64(
                mt8_v6_getd(d, i),
                mt8_v6_getd(a, i),
                mt8_v6_getd(b, i),
                perm, kind, i
            );

            mt8_v6_setd(&r, i, value);
        }

    } else {
        unsigned n = scalar ? 1 : 4;

        for (unsigned i = 0; i < n; ++i) {
            r.f[i] = mt8_v6_fma32(
                d.f[i], a.f[i], b.f[i],
                perm, kind, i
            );
        }
    }

    return r;
}

static inline MT8YMM mt8_v6_fma256(
    MT8YMM d, MT8YMM a, MT8YMM b,
    unsigned perm, unsigned kind,
    unsigned is_double
) {
    MT8YMM r;

    r.lo = mt8_v6_fma128(
        d.lo, a.lo, b.lo,
        perm, kind, is_double, 0
    );

    r.hi = mt8_v6_fma128(
        d.hi, a.hi, b.hi,
        perm, kind, is_double, 0
    );

    return r;
}

static inline XMM mt8_v6_addsub128(
    XMM a, XMM b, unsigned is_double
) {
    XMM r;

    if (is_double) {
        mt8_v6_setd(
            &r, 0,
            mt8_v6_getd(a, 0) -
            mt8_v6_getd(b, 0)
        );

        mt8_v6_setd(
            &r, 1,
            mt8_v6_getd(a, 1) +
            mt8_v6_getd(b, 1)
        );

    } else {
        for (unsigned i = 0; i < 4; ++i)
            r.f[i] = (i & 1)
                ? a.f[i] + b.f[i]
                : a.f[i] - b.f[i];
    }

    return r;
}

static inline MT8YMM mt8_v6_addsub256(
    MT8YMM a, MT8YMM b, unsigned is_double
) {
    MT8YMM r;

    r.lo = mt8_v6_addsub128(a.lo, b.lo, is_double);
    r.hi = mt8_v6_addsub128(a.hi, b.hi, is_double);

    return r;
}

#define MT8_V6_DEFINE_FP(T, NAME)                       \
static inline T NAME(T a, T b, unsigned kind) {         \
    switch (kind) {                                     \
        case 0: return a + b;                           \
        case 1: return a - b;                           \
        case 2: return a * b;                           \
        default: return a / b;                          \
    }                                                   \
}

MT8_V6_DEFINE_FP(float, mt8_v6_fp32)
MT8_V6_DEFINE_FP(double, mt8_v6_fp64)

#undef MT8_V6_DEFINE_FP

static inline XMM mt8_v6_fp128(
    XMM a, XMM b, unsigned kind, unsigned is_double
) {
    XMM r;

    if (is_double) {
        for (unsigned i = 0; i < 2; ++i) {
            mt8_v6_setd(
                &r, i,
                mt8_v6_fp64(
                    mt8_v6_getd(a, i),
                    mt8_v6_getd(b, i),
                    kind
                )
            );
        }
    } else {
        for (unsigned i = 0; i < 4; ++i)
            r.f[i] = mt8_v6_fp32(a.f[i], b.f[i], kind);
    }

    return r;
}

static inline MT8YMM mt8_v6_fp256(
    MT8YMM a, MT8YMM b,
    unsigned kind, unsigned is_double
) {
    MT8YMM r;

    r.lo = mt8_v6_fp128(a.lo, b.lo, kind, is_double);
    r.hi = mt8_v6_fp128(a.hi, b.hi, kind, is_double);

    return r;
}

static inline XMM mt8_v6_sqrt128(
    XMM a, XMM b,
    unsigned is_double, unsigned scalar
) {
    XMM r = a;

    if (is_double) {
        unsigned n = scalar ? 1 : 2;

        for (unsigned i = 0; i < n; ++i)
            mt8_v6_setd(
                &r, i, sqrt(mt8_v6_getd(b, i))
            );

    } else {
        unsigned n = scalar ? 1 : 4;

        for (unsigned i = 0; i < n; ++i)
            r.f[i] = sqrtf(b.f[i]);
    }

    return r;
}

static inline MT8YMM mt8_v6_sqrt256(
    MT8YMM b, unsigned is_double
) {
    MT8YMM r;
    XMM zero = {0};

    r.lo = mt8_v6_sqrt128(zero, b.lo, is_double, 0);
    r.hi = mt8_v6_sqrt128(zero, b.hi, is_double, 0);

    return r;
}


// MT8 INTEGRATION V7

#include <math.h>
#include <fenv.h>
#include <limits.h>
#include <stdint.h>
#include <string.h>

// MXCSR exception status bits.
enum {
    MT8_V7_IE = 1,
    MT8_V7_DE = 2,
    MT8_V7_ZE = 4,
    MT8_V7_OE = 8,
    MT8_V7_UE = 16,
    MT8_V7_PE = 32
};

static inline void mt8_v7_status(
    CPU *c, unsigned bits
) {
    c->mxcsr |= bits;
}

static inline unsigned mt8_v7_rc(CPU *c) {
    return (c->mxcsr >> 13) & 3;
}

// Round an unsigned integer right shift.
// Modes: nearest-even, down, up, toward zero.
static inline uint32_t mt8_v7_round_shift(
    uint32_t value, unsigned shift,
    unsigned sign, unsigned mode
) {
    if (!shift)
        return value;

    uint32_t base = shift >= 32
        ? 0 : value >> shift;

    uint32_t rem = shift >= 32
        ? value
        : value & ((1u << shift) - 1u);

    if (!rem)
        return base;

    if (mode == 1)
        return base + sign;

    if (mode == 2)
        return base + !sign;

    if (mode == 3)
        return base;

    if (shift > 32)
        return base;

    uint32_t half = 1u << (shift - 1);

    return base +
        (rem > half ||
         (rem == half && (base & 1u)));
}

static inline uint16_t mt8_v7_half_overflow(
    unsigned sign, unsigned mode
) {
    unsigned inf =
        mode == 0 ||
        (mode == 1 && sign) ||
        (mode == 2 && !sign);

    return (uint16_t)(
        (sign << 15) |
        (inf ? 0x7c00u : 0x7bffu)
    );
}

static inline uint16_t mt8_v7_float_to_half(
    uint32_t bits, unsigned mode
) {
    unsigned sign = bits >> 31;
    unsigned exp = (bits >> 23) & 255;
    uint32_t frac = bits & 0x7fffffu;
    uint16_t sign16 = (uint16_t)(sign << 15);

    if (exp == 255) {
        if (!frac)
            return sign16 | 0x7c00u;

        return sign16 | 0x7c00u |
            (uint16_t)(frac >> 13) | 0x0200u;
    }

    if (!exp && !frac)
        return sign16;

    int e = exp ? (int)exp - 127 : -126;

    uint32_t mantissa = exp
        ? frac | 0x800000u
        : frac;

    if (e > 15)
        return mt8_v7_half_overflow(sign, mode);

    if (e >= -14) {
        uint32_t rounded = mt8_v7_round_shift(
            mantissa, 13, sign, mode
        );

        if (rounded == 0x800u) {
            rounded >>= 1;
            ++e;
        }

        if (e > 15)
            return mt8_v7_half_overflow(sign, mode);

        return sign16 |
            (uint16_t)((e + 15) << 10) |
            (uint16_t)(rounded & 0x3ffu);
    }

    unsigned shift = (unsigned)(-e - 1);

    uint32_t rounded = mt8_v7_round_shift(
        mantissa, shift, sign, mode
    );

    return sign16 | (uint16_t)rounded;
}

static inline uint32_t mt8_v7_half_to_float(
    uint16_t bits
) {
    uint32_t sign =
        ((uint32_t)bits & 0x8000u) << 16;

    unsigned exp = (bits >> 10) & 31;
    uint32_t frac = bits & 0x3ffu;

    if (exp == 31) {
        return sign | 0x7f800000u |
            (frac << 13) |
            (frac ? 0x400000u : 0);
    }

    if (!exp) {
        if (!frac)
            return sign;

        int e = -14;

        while (!(frac & 0x400u)) {
            frac <<= 1;
            --e;
        }

        frac &= 0x3ffu;

        return sign |
            ((uint32_t)(e + 127) << 23) |
            (frac << 13);
    }

    return sign |
        ((uint32_t)(exp + 112) << 23) |
        (frac << 13);
}

static inline unsigned mt8_v7_half_mode(
    CPU *c, unsigned control
) {
    return (control & 4)
        ? mt8_v7_rc(c)
        : control & 3;
}

static inline XMM mt8_v7_ps2ph128(
    CPU *c, XMM a, unsigned control
) {
    uint16_t out[8] = {0};

    for (unsigned i = 0; i < 4; ++i)
        out[i] = mt8_v7_float_to_half(
            a.u[i], mt8_v7_half_mode(c, control)
        );

    XMM r;
    memcpy(&r, out, 16);
    return r;
}

static inline XMM mt8_v7_ps2ph256(
    CPU *c, MT8YMM a, unsigned control
) {
    uint16_t out[8];

    for (unsigned i = 0; i < 4; ++i) {
        out[i] = mt8_v7_float_to_half(
            a.lo.u[i], mt8_v7_half_mode(c, control)
        );

        out[i+4] = mt8_v7_float_to_half(
            a.hi.u[i], mt8_v7_half_mode(c, control)
        );
    }

    XMM r;
    memcpy(&r, out, 16);
    return r;
}

static inline XMM mt8_v7_ph2ps128(XMM a) {
    uint16_t in[8];
    memcpy(in, &a, 16);

    XMM r;

    for (unsigned i = 0; i < 4; ++i)
        r.u[i] = mt8_v7_half_to_float(in[i]);

    return r;
}

static inline MT8YMM mt8_v7_ph2ps256(XMM a) {
    uint16_t in[8];
    memcpy(in, &a, 16);

    MT8YMM r;

    for (unsigned i = 0; i < 4; ++i) {
        r.lo.u[i] = mt8_v7_half_to_float(in[i]);
        r.hi.u[i] = mt8_v7_half_to_float(in[i+4]);
    }

    return r;
}

// Explicit rounding for FP-to-integer conversion.
static inline double mt8_v7_round(
    double x, unsigned mode
) {
    if (!isfinite(x))
        return x;

    switch (mode) {
        case 1: return floor(x);
        case 2: return ceil(x);
        case 3: return trunc(x);
        default: {
            double lo = floor(x);
            double frac = x - lo;

            if (frac < 0.5)
                return lo;

            if (frac > 0.5)
                return lo + 1.0;

            return fmod(lo, 2.0) == 0.0
                ? lo : lo + 1.0;
        }
    }
}

static inline uint64_t mt8_v7_convert_int(
    CPU *c, double x,
    unsigned bits, unsigned mode
) {
    double rounded = mt8_v7_round(x, mode);

    double limit = bits == 32
        ? 0x1p31 : 0x1p63;

    if (!isfinite(rounded) ||
        rounded < -limit ||
        rounded >= limit) {

        mt8_v7_status(c, MT8_V7_IE);

        return bits == 32
            ? UINT32_C(0x80000000)
            : UINT64_C(0x8000000000000000);
    }

    if (rounded != x)
        mt8_v7_status(c, MT8_V7_PE);

    if (bits == 32)
        return (uint32_t)(int32_t)rounded;

    return (uint64_t)(int64_t)rounded;
}

static inline uint64_t mt8_v7_fp2si(
    CPU *c, XMM a, unsigned is_double,
    unsigned bits, unsigned truncate
) {
    double value = is_double
        ? mt8_v6_getd(a, 0)
        : (double)a.f[0];

    return mt8_v7_convert_int(
        c, value, bits,
        truncate ? 3 : mt8_v7_rc(c)
    );
}

// Integer-to-FP32 with explicit rounding.
// Handles signed 64-bit values without overflowing
// on INT64_MIN.
static inline uint32_t mt8_v7_i64_f32(
    int64_t value, unsigned mode
) {
    if (!value)
        return 0;

    unsigned sign = value < 0;

    uint64_t mag = sign
        ? 0u - (uint64_t)value
        : (uint64_t)value;

    unsigned e = 63u - __builtin_clzll(mag);

    uint64_t sig;

    if (e <= 23) {
        sig = mag << (23 - e);
    } else {
        unsigned shift = e - 23;
        sig = mag >> shift;

        uint64_t rem =
            mag & ((UINT64_C(1) << shift) - 1);

        uint64_t half =
            UINT64_C(1) << (shift - 1);

        unsigned increment = 0;

        if (rem) {
            if (mode == 0)
                increment = rem > half ||
                    (rem == half && (sig & 1));
            else if (mode == 1)
                increment = sign;
            else if (mode == 2)
                increment = !sign;
        }

        sig += increment;

        if (sig == UINT64_C(0x1000000)) {
            sig >>= 1;
            ++e;
        }
    }

    return (sign << 31) |
        ((e + 127) << 23) |
        ((uint32_t)sig & 0x7fffffu);
}

static inline uint64_t mt8_v7_i64_f64(
    int64_t value, unsigned mode
) {
    if (!value)
        return 0;

    unsigned sign = value < 0;

    uint64_t mag = sign
        ? 0u - (uint64_t)value
        : (uint64_t)value;

    unsigned e = 63u - __builtin_clzll(mag);
    uint64_t sig;

    if (e <= 52) {
        sig = mag << (52 - e);
    } else {
        unsigned shift = e - 52;

        sig = mag >> shift;

        uint64_t rem =
            mag & ((UINT64_C(1) << shift) - 1);

        uint64_t half =
            UINT64_C(1) << (shift - 1);

        unsigned increment = 0;

        if (rem) {
            if (mode == 0)
                increment = rem > half ||
                    (rem == half && (sig & 1));
            else if (mode == 1)
                increment = sign;
            else if (mode == 2)
                increment = !sign;
        }

        sig += increment;

        if (sig == (UINT64_C(1) << 53)) {
            sig >>= 1;
            ++e;
        }
    }

    return ((uint64_t)sign << 63) |
        ((uint64_t)(e + 1023) << 52) |
        (sig & UINT64_C(0x000fffffffffffff));
}

static inline XMM mt8_v7_si2fp(
    CPU *c, XMM a,
    int64_t value, unsigned is_double
) {
    if (is_double)
        a.q[0] = mt8_v7_i64_f64(
            value, mt8_v7_rc(c)
        );
    else
        a.u[0] = mt8_v7_i64_f32(
            value, mt8_v7_rc(c)
        );

    return a;
}

static inline XMM mt8_v7_scalar_precision(
    CPU *c, XMM a, XMM b,
    unsigned to_double
) {
    if (to_double) {
        mt8_v6_setd(&a, 0, (double)b.f[0]);
        return a;
    }

    // Explicit host rounding for narrowing.
    // Compile with floating-point environment access.
    static const int modes[4] = {
        FE_TONEAREST,
        FE_DOWNWARD,
        FE_UPWARD,
        FE_TOWARDZERO
    };

    int old = fegetround();
    fesetround(modes[mt8_v7_rc(c)]);

    volatile double source = mt8_v6_getd(b, 0);
    volatile float converted = (float)source;

    a.f[0] = converted;

    fesetround(old);

    return a;
}

static inline XMM mt8_v7_dq2ps128(
    CPU *c, XMM a
) {
    XMM r;

    for (unsigned i = 0; i < 4; ++i)
        r.u[i] = mt8_v7_i64_f32(
            (int32_t)a.u[i], mt8_v7_rc(c)
        );

    return r;
}

static inline MT8YMM mt8_v7_dq2ps256(
    CPU *c, MT8YMM a
) {
    MT8YMM r;

    r.lo = mt8_v7_dq2ps128(c, a.lo);
    r.hi = mt8_v7_dq2ps128(c, a.hi);

    return r;
}

static inline XMM mt8_v7_expand128(
    XMM a, unsigned integer, unsigned offset
) {
    XMM r;

    for (unsigned i = 0; i < 2; ++i) {
        double value = integer
            ? (double)(int32_t)a.u[i+offset]
            : (double)a.f[i+offset];

        mt8_v6_setd(&r, i, value);
    }

    return r;
}

static inline MT8YMM mt8_v7_expand256(
    XMM a, unsigned integer
) {
    MT8YMM r;

    r.lo = mt8_v7_expand128(a, integer, 0);
    r.hi = mt8_v7_expand128(a, integer, 2);

    return r;
}

static inline XMM mt8_v7_ps2dq128(
    CPU *c, XMM a, unsigned truncate
) {
    XMM r;

    for (unsigned i = 0; i < 4; ++i)
        r.u[i] = (uint32_t)mt8_v7_convert_int(
            c, a.f[i], 32,
            truncate ? 3 : mt8_v7_rc(c)
        );

    return r;
}

static inline MT8YMM mt8_v7_ps2dq256(
    CPU *c, MT8YMM a, unsigned truncate
) {
    MT8YMM r;

    r.lo = mt8_v7_ps2dq128(c, a.lo, truncate);
    r.hi = mt8_v7_ps2dq128(c, a.hi, truncate);

    return r;
}

static inline XMM mt8_v7_pd2dq128(
    CPU *c, XMM a, unsigned truncate
) {
    XMM r = {0};

    for (unsigned i = 0; i < 2; ++i)
        r.u[i] = (uint32_t)mt8_v7_convert_int(
            c, mt8_v6_getd(a, i), 32,
            truncate ? 3 : mt8_v7_rc(c)
        );

    return r;
}

static inline XMM mt8_v7_pd2dq256(
    CPU *c, MT8YMM a, unsigned truncate
) {
    XMM r;

    XMM lo = mt8_v7_pd2dq128(c, a.lo, truncate);
    XMM hi = mt8_v7_pd2dq128(c, a.hi, truncate);

    r.q[0] = lo.q[0];
    r.q[1] = hi.q[0];

    return r;
}

// Compare results:
// 0 = equal, 1 = less, 2 = greater, 3 = unordered.
static inline unsigned mt8_v7_compare(
    CPU *c, XMM a, XMM b,
    unsigned is_double, unsigned quiet
) {
    unsigned nan_a, nan_b, snan_a, snan_b;

    if (is_double) {
        uint64_t x =
            a.q[0] & UINT64_C(0x7fffffffffffffff);

        uint64_t y =
            b.q[0] & UINT64_C(0x7fffffffffffffff);

        nan_a = x > UINT64_C(0x7ff0000000000000);
        nan_b = y > UINT64_C(0x7ff0000000000000);

        snan_a = nan_a &&
            !(x & UINT64_C(0x0008000000000000));

        snan_b = nan_b &&
            !(y & UINT64_C(0x0008000000000000));

    } else {
        uint32_t x = a.u[0] & 0x7fffffffu;
        uint32_t y = b.u[0] & 0x7fffffffu;

        nan_a = x > 0x7f800000u;
        nan_b = y > 0x7f800000u;

        snan_a = nan_a && !(x & 0x400000u);
        snan_b = nan_b && !(y & 0x400000u);
    }

    if (nan_a || nan_b) {
        if (!quiet || snan_a || snan_b)
            mt8_v7_status(c, MT8_V7_IE);

        return 3;
    }

    double x = is_double
        ? mt8_v6_getd(a, 0) : a.f[0];

    double y = is_double
        ? mt8_v6_getd(b, 0) : b.f[0];

    return x == y ? 0 : x < y ? 1 : 2;
}


// MT8 INTEGRATION V8

#include <stdint.h>
#include <string.h>
#include <math.h>
#include <arm_neon.h>

static inline unsigned mt8_v8_nan32(uint32_t x) {
    return (x & 0x7fffffffu) > 0x7f800000u;
}

static inline unsigned mt8_v8_nan64(uint64_t x) {
    return (x & UINT64_C(0x7fffffffffffffff)) >
        UINT64_C(0x7ff0000000000000);
}

// x86 MIN/MAX selects the second operand for
// unordered comparisons and equal values,
// including differently signed zeros.
static inline uint32_t mt8_v8_minmax32(
    uint32_t x, uint32_t y, unsigned maximum
) {
    if (mt8_v8_nan32(x) || mt8_v8_nan32(y))
        return y;

    float a, b;

    memcpy(&a, &x, 4);
    memcpy(&b, &y, 4);

    return (maximum ? a > b : a < b) ? x : y;
}

static inline uint64_t mt8_v8_minmax64(
    uint64_t x, uint64_t y, unsigned maximum
) {
    if (mt8_v8_nan64(x) || mt8_v8_nan64(y))
        return y;

    double a, b;

    memcpy(&a, &x, 8);
    memcpy(&b, &y, 8);

    return (maximum ? a > b : a < b) ? x : y;
}

static inline XMM mt8_v8_minmax_scalar(
    XMM a, XMM b,
    unsigned maximum, unsigned is_double
) {
    if (is_double)
        a.q[0] = mt8_v8_minmax64(
            a.q[0], b.q[0], maximum
        );
    else
        a.u[0] = mt8_v8_minmax32(
            a.u[0], b.u[0], maximum
        );

    return a;
}

static inline unsigned mt8_v8_predicate(
    unsigned predicate,
    unsigned unordered,
    unsigned equal,
    unsigned less
) {
    unsigned greater =
        !unordered && !equal && !less;

    switch (predicate & 15) {
        case 0: return equal;
        case 1: return less;
        case 2: return less || equal;
        case 3: return unordered;
        case 4: return !equal;
        case 5: return !less;
        case 6: return !(less || equal);
        case 7: return !unordered;
        case 8: return unordered || equal;
        case 9: return unordered || less;
        case 10: return unordered || less || equal;
        case 11: return 0;
        case 12: return !unordered && !equal;
        case 13: return greater || equal;
        case 14: return greater;
        default: return 1;
    }
}

static inline uint32_t mt8_v8_compare32(
    CPU *c, uint32_t x, uint32_t y,
    unsigned predicate
) {
    unsigned nx = mt8_v8_nan32(x);
    unsigned ny = mt8_v8_nan32(y);

    unsigned unordered = nx || ny;

    // Signaling comparison predicates.
    const uint32_t signaling =
        (1u<<1)  | (1u<<2)  |
        (1u<<5)  | (1u<<6)  |
        (1u<<9)  | (1u<<10) |
        (1u<<13) | (1u<<14) |
        (1u<<16) | (1u<<19) |
        (1u<<20) | (1u<<23) |
        (1u<<24) | (1u<<27) |
        (1u<<28) | (1u<<31);

    unsigned equal = 0;
    unsigned less = 0;

    if (unordered) {
        unsigned snan =
            (nx && !(x & 0x400000u)) ||
            (ny && !(y & 0x400000u));

        if (snan ||
            (signaling & (1u << (predicate & 31))))
            mt8_v7_status(c, MT8_V7_IE);

    } else {
        float a, b;

        memcpy(&a, &x, 4);
        memcpy(&b, &y, 4);

        equal = a == b;
        less = a < b;
    }

    return mt8_v8_predicate(
        predicate, unordered, equal, less
    ) ? UINT32_MAX : 0;
}

static inline int16_t mt8_v8_sat16(int32_t x) {
    if (x > INT16_MAX) return INT16_MAX;
    if (x < INT16_MIN) return INT16_MIN;
    return (int16_t)x;
}

static inline int8_t mt8_v8_sat8(int16_t x) {
    if (x > INT8_MAX) return INT8_MAX;
    if (x < INT8_MIN) return INT8_MIN;
    return (int8_t)x;
}

static inline XMM mt8_v8_binary128(
    CPU *c, XMM a, XMM b,
    unsigned kind, unsigned control
) {
    XMM r = {0};

    switch (kind) {
        case 0:
        case 1:
            for (unsigned i=0; i<4; ++i)
                r.u[i] = mt8_v8_minmax32(
                    a.u[i], b.u[i], kind
                );
            break;

        case 2:
        case 3:
            for (unsigned i=0; i<2; ++i)
                r.q[i] = mt8_v8_minmax64(
                    a.q[i], b.q[i], kind-2
                );
            break;

        case 4:
            for (unsigned i=0; i<4; ++i)
                r.u[i] = a.u[b.u[i] & 3];
            break;

        case 5:
            for (unsigned i=0; i<4; ++i)
                r.u[i] = mt8_v8_compare32(
                    c, a.u[i], b.u[i], control
                );
            break;

        case 6:
            r.u[0] = a.u[0];
            r.u[1] = b.u[0];
            r.u[2] = a.u[1];
            r.u[3] = b.u[1];
            break;

        case 7:
            r.q[0] = a.q[0];
            r.q[1] = b.q[0];
            break;

        case 8:
            r.q[0] = a.q[1];
            r.q[1] = b.q[1];
            break;

        case 9: {
            uint8_t x[16], y[16], out[16];

            memcpy(x, &a, 16);
            memcpy(y, &b, 16);

            for (unsigned i=0; i<16; ++i)
                out[i] = (y[i] & 128)
                    ? 0 : x[y[i] & 15];

            memcpy(&r, out, 16);
            break;
        }

        case 10: {
            int32_t x[4], y[4];
            int16_t out[8];

            memcpy(x, &a, 16);
            memcpy(y, &b, 16);

            for (unsigned i=0; i<4; ++i) {
                out[i] = mt8_v8_sat16(x[i]);
                out[i+4] = mt8_v8_sat16(y[i]);
            }

            memcpy(&r, out, 16);
            break;
        }

        case 11: {
            int16_t x[8], y[8];
            int8_t out[16];

            memcpy(x, &a, 16);
            memcpy(y, &b, 16);

            for (unsigned i=0; i<8; ++i) {
                out[i] = mt8_v8_sat8(x[i]);
                out[i+8] = mt8_v8_sat8(y[i]);
            }

            memcpy(&r, out, 16);
            break;
        }

        case 12: {
            uint16_t x[8], y[8], out[8];

            memcpy(x, &a, 16);
            memcpy(y, &b, 16);

            for (unsigned i=0; i<8; ++i)
                out[i] = (control & (1u<<i))
                    ? y[i] : x[i];

            memcpy(&r, out, 16);
            break;
        }

        default:
            abort();
    }

    return r;
}

static inline MT8YMM mt8_v8_binary256(
    CPU *c, MT8YMM a, MT8YMM b,
    unsigned kind, unsigned control
) {
    MT8YMM r;

    r.lo = mt8_v8_binary128(
        c, a.lo, b.lo, kind, control
    );

    r.hi = mt8_v8_binary128(
        c, a.hi, b.hi, kind, control
    );

    return r;
}

static inline XMM mt8_v8_round128(
    CPU *c, XMM a, XMM b,
    unsigned control, unsigned is_double,
    unsigned scalar
) {
    XMM r = a;

    unsigned mode = (control & 4)
        ? mt8_v7_rc(c) : control & 3;

    unsigned n = scalar ? 1 :
        (is_double ? 2 : 4);

    for (unsigned i=0; i<n; ++i) {
        double x = is_double
            ? mt8_v6_getd(b,i) : b.f[i];

        double y = mt8_v7_round(x,mode);

        if (y == 0.0)
            y = copysign(0.0,x);

        if (!(control & 8) &&
            isfinite(x) && x != y)
            mt8_v7_status(c, MT8_V7_PE);

        if (is_double)
            mt8_v6_setd(&r,i,y);
        else
            r.f[i] = (float)y;
    }

    return r;
}

static inline MT8YMM mt8_v8_round256(
    CPU *c, MT8YMM a,
    unsigned control, unsigned is_double
) {
    XMM zero = {0};
    MT8YMM r;

    r.lo = mt8_v8_round128(
        c,zero,a.lo,control,is_double,0
    );

    r.hi = mt8_v8_round128(
        c,zero,a.hi,control,is_double,0
    );

    return r;
}

static inline XMM mt8_v8_blend128(
    XMM a, XMM b, XMM mask,
    unsigned is_double
) {
    XMM r;

    if (is_double) {
        for (unsigned i=0; i<2; ++i)
            r.q[i] = mask.q[i] >> 63
                ? b.q[i] : a.q[i];
    } else {
        for (unsigned i=0; i<4; ++i)
            r.u[i] = mask.u[i] >> 31
                ? b.u[i] : a.u[i];
    }

    return r;
}

static inline MT8YMM mt8_v8_blend256(
    MT8YMM a, MT8YMM b, MT8YMM mask,
    unsigned is_double
) {
    MT8YMM r;

    r.lo = mt8_v8_blend128(
        a.lo,b.lo,mask.lo,is_double
    );

    r.hi = mt8_v8_blend128(
        a.hi,b.hi,mask.hi,is_double
    );

    return r;
}

static inline XMM mt8_v8_permil_imm128(
    XMM a, unsigned control
) {
    XMM r;

    for (unsigned i=0; i<4; ++i)
        r.u[i] = a.u[(control>>(2*i)) & 3];

    return r;
}

static inline MT8YMM mt8_v8_permil_imm256(
    MT8YMM a, unsigned control
) {
    MT8YMM r;

    r.lo = mt8_v8_permil_imm128(a.lo,control);
    r.hi = mt8_v8_permil_imm128(a.hi,control);

    return r;
}

static inline MT8YMM mt8_v8_permpd(
    MT8YMM a, unsigned control
) {
    uint64_t x[4], out[4];

    memcpy(x,&a,32);

    for (unsigned i=0; i<4; ++i)
        out[i] = x[(control>>(2*i)) & 3];

    MT8YMM r;
    memcpy(&r,out,32);

    return r;
}

static inline MT8YMM mt8_v8_permd(
    MT8YMM indices, MT8YMM a
) {
    uint32_t x[8], index[8], out[8];

    memcpy(x,&a,32);
    memcpy(index,&indices,32);

    for (unsigned i=0; i<8; ++i)
        out[i] = x[index[i] & 7];

    MT8YMM r;
    memcpy(&r,out,32);

    return r;
}

static inline uint64_t mt8_v8_lowmask(
    unsigned count
) {
    if (count >= 64)
        return UINT64_MAX;

    if (!count)
        return 0;

    return (UINT64_C(1)<<count)-1;
}

static inline uint64_t mt8_v8_bmi(
    uint64_t value, uint64_t control,
    unsigned bits, unsigned kind,
    unsigned *carry
) {
    uint64_t mask = mt8_v8_lowmask(bits);
    value &= mask;

    *carry = 0;

    if (kind == 0) {
        unsigned index = control & 255;

        *carry = index >= bits;

        return value &
            mt8_v8_lowmask(
                index >= bits ? bits : index
            );
    }

    if (kind == 1) {
        unsigned start = control & 255;
        unsigned length = (control>>8) & 255;

        if (start >= bits || !length)
            return 0;

        if (length > bits-start)
            length = bits-start;

        return (value>>start) &
            mt8_v8_lowmask(length);
    }

    *carry = value == 0;

    return (value & (value-1)) & mask;
}

static inline XMM mt8_v8_srldq128(
    XMM a, unsigned count
) {
    uint8_t x[16], out[16] = {0};

    memcpy(x,&a,16);

    if (count < 16)
        memcpy(out,x+count,16-count);

    XMM r;
    memcpy(&r,out,16);

    return r;
}

static inline MT8YMM mt8_v8_srldq256(
    MT8YMM a, unsigned count
) {
    MT8YMM r;

    r.lo = mt8_v8_srldq128(a.lo,count);
    r.hi = mt8_v8_srldq128(a.hi,count);

    return r;
}

static inline XMM mt8_v8_sxdq128(
    XMM a, unsigned offset
) {
    XMM r;

    for (unsigned i=0; i<2; ++i)
        r.q[i] = (uint64_t)(int64_t)
            (int32_t)a.u[i+offset];

    return r;
}

static inline XMM mt8_v8_zxbd128(XMM a) {
    uint8_t x[16];
    memcpy(x,&a,16);

    XMM r;

    for (unsigned i=0; i<4; ++i)
        r.u[i] = x[i];

    return r;
}

static inline MT8YMM mt8_v8_sxwd256(XMM a) {
    int16_t x[8];
    uint32_t out[8];

    memcpy(x,&a,16);

    for (unsigned i=0; i<8; ++i)
        out[i] = (uint32_t)(int32_t)x[i];

    MT8YMM r;
    memcpy(&r,out,32);

    return r;
}

static inline XMM mt8_v8_splat128(uint32_t x) {
    XMM r;

    for (unsigned i=0; i<4; ++i)
        r.u[i] = x;

    return r;
}

static inline MT8YMM mt8_v8_splat256(uint32_t x) {
    MT8YMM r;

    r.lo = mt8_v8_splat128(x);
    r.hi = r.lo;

    return r;
}

static inline uint32_t mt8_v8_mask128(
    XMM a, unsigned bytes_mode
) {
    uint32_t result = 0;

    if (bytes_mode) {
        uint8_t x[16];
        memcpy(x,&a,16);

        for (unsigned i=0; i<16; ++i)
            result |= (uint32_t)(x[i]>>7)<<i;

    } else {
        for (unsigned i=0; i<4; ++i)
            result |= (a.u[i]>>31)<<i;
    }

    return result;
}

static inline uint32_t mt8_v8_mask256(
    MT8YMM a, unsigned bytes_mode
) {
    return mt8_v8_mask128(a.lo,bytes_mode) |
        (mt8_v8_mask128(a.hi,bytes_mode) <<
         (bytes_mode ? 16 : 4));
}

static inline XMM mt8_v8_rcp128(XMM a) {
    XMM r;

    float32x4_t estimate = vrecpeq_f32(a.vf);

    // One Newton-Raphson refinement.
    r.vf = vmulq_f32(
        estimate,
        vrecpsq_f32(a.vf,estimate)
    );

    // x86 RCPPS treats denormal inputs as zero.
    // Handle special values explicitly.
    for (unsigned i=0; i<4; ++i) {
        uint32_t bits = a.u[i];
        uint32_t sign = bits & 0x80000000u;
        uint32_t magnitude = bits & 0x7fffffffu;

        if (magnitude < 0x00800000u) {
            r.u[i] = sign | 0x7f800000u;

        } else if (magnitude == 0x7f800000u) {
            r.u[i] = sign;

        } else if (magnitude > 0x7f800000u) {
            r.u[i] = bits | 0x00400000u;

        } else if (
            (r.u[i] & 0x7fffffffu) < 0x00800000u
        ) {
            r.u[i] = sign;
        }
    }

    return r;
}

static inline MT8YMM mt8_v8_rcp256(MT8YMM a) {
    MT8YMM r;

    r.lo = mt8_v8_rcp128(a.lo);
    r.hi = mt8_v8_rcp128(a.hi);

    return r;
}
