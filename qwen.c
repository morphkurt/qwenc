// qwen.c -- Qwen2 inference in pure C, no external dependencies
// All matmul done on CPU. Only uses stdio/stdlib/string/math/stdint.
//
// Build:  make
// Export: python3 export.py qwen2.5-0.5b.bin
// Run:    ./qwen qwen2.5-0.5b.bin "Once upon a time" 0.0 200

#ifdef __linux__
#define _POSIX_C_SOURCE 200809L
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <stdint.h>

// ---------------------------------------------------------------------------
// Structures
// ---------------------------------------------------------------------------

typedef struct {
    int dim, hidden_dim;
    int n_layers, n_heads, n_kv_heads;
    int vocab_size, seq_len, head_size;
} Config;

typedef struct {
    int8_t  *data;      // per-row symmetric int8
    float   *scales;    // per-row scale (maxabs / 127)
    int32_t *row_sums;  // per-row sum of int8 values (for vpdpbusd correction)
} Q8Mat;

#define Q4_GROUP 32
typedef struct {
    uint8_t  *data;    // nibble-packed: 2 int4 per byte
    float    *scales;  // per-group float scale (maxabs / 7)
    int32_t  *gsums;   // per-group sum of int8 weights (for vpdpbusd correction)
} Q4Mat;

typedef struct {
    uint16_t *embed;     // (vocab_size, dim)
    uint16_t *rms_att;   // (n_layers, dim)
    uint16_t *wq, *bq;   // (n_layers, QD, dim),   (n_layers, QD)
    uint16_t *wk, *bk;   // (n_layers, KVD, dim),  (n_layers, KVD)
    uint16_t *wv, *bv;   // (n_layers, KVD, dim),  (n_layers, KVD)
    uint16_t *wo;        // (n_layers, dim, QD)
    uint16_t *rms_ffn;   // (n_layers, dim)
    uint16_t *w_gate;    // (n_layers, hidden_dim, dim)
    uint16_t *w_up;      // (n_layers, hidden_dim, dim)
    uint16_t *w_down;    // (n_layers, dim, hidden_dim)
    uint16_t *rms_final; // (dim,)
    uint16_t *lm_head;   // (vocab_size, dim)
    // int8 quantized (populated if --q8; per-row symmetric)
    Q8Mat q8_wq, q8_wk, q8_wv, q8_wo;
    Q8Mat q8_w_gate, q8_w_up, q8_w_down;
    Q8Mat q8_lm_head;
    // int4 quantized (populated if --q4; per-group, group=Q4_GROUP, nibble-packed)
    Q4Mat q4_wq, q4_wk, q4_wv, q4_wo;
    Q4Mat q4_w_gate, q4_w_up, q4_w_down;
    Q4Mat q4_lm_head;
} Weights;

typedef struct {
    float *x, *xb, *xb2;    // (dim,) each
    float *q, *k, *v;        // (QD,), (KVD,), (KVD,)
    float *att;              // (n_heads, seq_len)
    float *hb, *hb2;         // (hidden_dim,) each
    float *logits;           // (vocab_size,)
    float *k_cache;          // (n_layers, seq_len, KVD)
    float *v_cache;          // (n_layers, seq_len, KVD)
} RunState;

// ---------------------------------------------------------------------------
// Tokenizer — greedy longest-match with FNV-1a hash table
// ---------------------------------------------------------------------------

#define TOK_HT 262144u   // must be power of 2

typedef struct TokEntry { char *key; int klen, id; struct TokEntry *next; } TokEntry;

typedef struct {
    char   **vocab;
    int     *vlens;
    int      vocab_size;
    TokEntry **ht;
    int      bos_id, eos_id;
} Tokenizer;

static uint32_t fnv1a(const char *s, int n) {
    uint32_t h = 2166136261u;
    for (int i = 0; i < n; i++) h = (h ^ (uint8_t)s[i]) * 16777619u;
    return h;
}

static void tok_insert(Tokenizer *t, const char *s, int len, int id) {
    uint32_t slot = fnv1a(s, len) & (TOK_HT - 1);
    TokEntry *e = malloc(sizeof(TokEntry));
    e->key = malloc(len); memcpy(e->key, s, len);
    e->klen = len; e->id = id;
    e->next = t->ht[slot]; t->ht[slot] = e;
}

static int tok_lookup(Tokenizer *t, const char *s, int len) {
    uint32_t slot = fnv1a(s, len) & (TOK_HT - 1);
    for (TokEntry *e = t->ht[slot]; e; e = e->next)
        if (e->klen == len && memcmp(e->key, s, len) == 0) return e->id;
    return -1;
}

static int encode(Tokenizer *tok, const char *text, int *out, int max_out) {
    int n = 0, tlen = (int)strlen(text), i = 0;
    while (i < tlen && n < max_out) {
        int best_id = -1, best_len = 0;
        int lim = (tlen - i) < 64 ? (tlen - i) : 64;
        for (int l = lim; l >= 1; l--) {
            int id = tok_lookup(tok, text + i, l);
            if (id >= 0) { best_id = id; best_len = l; break; }
        }
        if (best_id < 0) {
            // fall back to explicit byte token <0xNN>
            char hex[7];
            snprintf(hex, 7, "<0x%02X>", (uint8_t)text[i]);
            best_id = tok_lookup(tok, hex, 6);
            best_len = 1;
        }
        if (best_id >= 0) out[n++] = best_id;
        i += (best_len > 0) ? best_len : 1;
    }
    return n;
}

static void decode_token(Tokenizer *tok, int id, char *buf, int bsz) {
    if (id < 0 || id >= tok->vocab_size) { buf[0] = '\0'; return; }
    int cp = tok->vlens[id] < bsz - 1 ? tok->vlens[id] : bsz - 1;
    memcpy(buf, tok->vocab[id], cp); buf[cp] = '\0';
}

// ---------------------------------------------------------------------------
// float16 → float32 (pure bit manipulation, no libs)
// ---------------------------------------------------------------------------

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            // subnormal: normalise
            exp = 1;
            while (!(mant & 0x400)) { mant <<= 1; exp--; }
            mant &= 0x3ff;
            f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | (0xffu << 23) | (mant << 13); // inf / nan
    } else {
        f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float r; memcpy(&r, &f, 4); return r;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// CPU feature detection + runtime dispatch (FFmpeg-style function pointers)
// ---------------------------------------------------------------------------

#if defined(__aarch64__)
#  include <arm_neon.h>
#  if defined(__APPLE__)
#    include <sys/sysctl.h>
     static int cpu_has_neon(void) { return 1; } // all Apple Silicon
#  else
#    include <sys/auxv.h>
#    ifndef HWCAP_ASIMD
#      define HWCAP_ASIMD (1 << 1)
#    endif
     static int cpu_has_neon(void) {
         return (getauxval(AT_HWCAP) & HWCAP_ASIMD) != 0;
     }
#  endif
#elif defined(__x86_64__) || defined(_M_X64)
#  include <immintrin.h>
   static int cpu_has_avx512(void) { return __builtin_cpu_supports("avx512f"); }
   static int cpu_has_avx2(void)   { return __builtin_cpu_supports("avx2"); }
#endif

typedef void (*matmul_fn_t)(float*, const float*, const uint16_t*, int, int);
static matmul_fn_t matmul_dispatch = NULL;  // set by cpu_init()

// --- scalar fallback: dequant f16→f32 on the fly ---
static void matmul_scalar(float *out, const float *x, const uint16_t *W, int n, int d) {
    for (int i = 0; i < d; i++) {
        float v = 0.0f;
        const uint16_t *row = W + (size_t)i * n;
        for (int j = 0; j < n; j++) v += x[j] * f16_to_f32(row[j]);
        out[i] = v;
    }
}

#if defined(__aarch64__)
// --- NEON: load 4×f16 → widen to f32 → vfma, unrolled ×4 = 16 elements/iter ---
static void matmul_neon(float *out, const float *x, const uint16_t *W, int n, int d) {
    for (int i = 0; i < d; i++) {
        const uint16_t *row = W + (size_t)i * n;
        float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0),
                    s2 = vdupq_n_f32(0), s3 = vdupq_n_f32(0);
        int j = 0;
        for (; j <= n - 16; j += 16) {
            s0 = vfmaq_f32(s0, vld1q_f32(x+j   ), vcvt_f32_f16(vld1_f16((const float16_t*)(row+j   ))));
            s1 = vfmaq_f32(s1, vld1q_f32(x+j+4 ), vcvt_f32_f16(vld1_f16((const float16_t*)(row+j+4 ))));
            s2 = vfmaq_f32(s2, vld1q_f32(x+j+8 ), vcvt_f32_f16(vld1_f16((const float16_t*)(row+j+8 ))));
            s3 = vfmaq_f32(s3, vld1q_f32(x+j+12), vcvt_f32_f16(vld1_f16((const float16_t*)(row+j+12))));
        }
        s0 = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
        float acc = vaddvq_f32(s0);
        for (; j < n; j++) acc += x[j] * f16_to_f32(row[j]);
        out[i] = acc;
    }
}
#endif

#if defined(__x86_64__) || defined(_M_X64)
// --- AVX-512F: load 16×f16 → _mm512_cvtph_ps → fma, unrolled ×4 = 64 elements/iter ---
__attribute__((target("avx512f")))
static void matmul_avx512(float *out, const float *x, const uint16_t *W, int n, int d) {
    for (int i = 0; i < d; i++) {
        const uint16_t *row = W + (size_t)i * n;
        __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps(),
               s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
        int j = 0;
        for (; j <= n - 64; j += 64) {
            s0 = _mm512_fmadd_ps(_mm512_loadu_ps(x+j   ),
                     _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(row+j   ))), s0);
            s1 = _mm512_fmadd_ps(_mm512_loadu_ps(x+j+16),
                     _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(row+j+16))), s1);
            s2 = _mm512_fmadd_ps(_mm512_loadu_ps(x+j+32),
                     _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(row+j+32))), s2);
            s3 = _mm512_fmadd_ps(_mm512_loadu_ps(x+j+48),
                     _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(row+j+48))), s3);
        }
        s0 = _mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3));
        float acc = _mm512_reduce_add_ps(s0);
        for (; j < n; j++) acc += x[j] * f16_to_f32(row[j]);
        out[i] = acc;
    }
}

// --- AVX2+F16C: load 8×f16 → _mm256_cvtph_ps → fma, unrolled ×4 = 32 elements/iter ---
static void matmul_avx2(float *out, const float *x, const uint16_t *W, int n, int d) {
    for (int i = 0; i < d; i++) {
        const uint16_t *row = W + (size_t)i * n;
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps(),
               s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
        int j = 0;
        for (; j <= n - 32; j += 32) {
            __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(row+j   )));
            __m256 w1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(row+j+8 )));
            __m256 w2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(row+j+16)));
            __m256 w3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(row+j+24)));
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(x+j   ), w0, s0);
            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(x+j+8 ), w1, s1);
            s2 = _mm256_fmadd_ps(_mm256_loadu_ps(x+j+16), w2, s2);
            s3 = _mm256_fmadd_ps(_mm256_loadu_ps(x+j+24), w3, s3);
        }
        s0 = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
        __m128 h = _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1));
        h = _mm_add_ps(h, _mm_movehl_ps(h, h));
        h = _mm_add_ss(h, _mm_movehdup_ps(h));
        float acc = _mm_cvtss_f32(h);
        for (; j < n; j++) acc += x[j] * f16_to_f32(row[j]);
        out[i] = acc;
    }
}
#endif

// --- int8 Q8 matmul kernels (per-row symmetric dequant) ---

typedef void (*matmulq8_fn_t)(float*, const float*, const int8_t*, const float*, const int32_t*, int, int);
static matmulq8_fn_t matmulq8_dispatch = NULL;

// g_quant: 0=fp16  1=Q8  2=Q4
static int g_quant = 0;

static void matmul_q8_scalar(float *out, const float *x,
                              const int8_t *W, const float *scales,
                              const int32_t *row_sums, int n, int d) {
    (void)row_sums;
    for (int i = 0; i < d; i++) {
        const int8_t *row = W + (size_t)i * n;
        float acc = 0.0f;
        for (int j = 0; j < n; j++) acc += x[j] * (float)row[j];
        out[i] = acc * scales[i];
    }
}

#if defined(__x86_64__) || defined(_M_X64)
// Reusable buffer for dynamically quantized uint8 activations (VNNI W8A8 path)
static uint8_t g_xq_buf[16384];

__attribute__((target("avx512f")))
static void matmul_q8_avx512(float *out, const float *x,
                              const int8_t *W, const float *scales,
                              const int32_t *row_sums, int n, int d) {
    (void)row_sums;
    for (int i = 0; i < d; i++) {
        const int8_t *row = W + (size_t)i * n;
        __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps(),
               s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
        int j = 0;
        for (; j <= n - 64; j += 64) {
            __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(row+j   ))));
            __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(row+j+16))));
            __m512 w2 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(row+j+32))));
            __m512 w3 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(row+j+48))));
            s0 = _mm512_fmadd_ps(_mm512_loadu_ps(x+j   ), w0, s0);
            s1 = _mm512_fmadd_ps(_mm512_loadu_ps(x+j+16), w1, s1);
            s2 = _mm512_fmadd_ps(_mm512_loadu_ps(x+j+32), w2, s2);
            s3 = _mm512_fmadd_ps(_mm512_loadu_ps(x+j+48), w3, s3);
        }
        s0 = _mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3));
        float acc = _mm512_reduce_add_ps(s0) * scales[i];
        for (; j < n; j++) acc += x[j] * (float)row[j] * scales[i];
        out[i] = acc;
    }
}

// W8A8 VNNI: quantize activations to uint8 once, accumulate full row in int32, one reduction per row.
// xu[j] = xq[j] + 128 makes activations unsigned; correction subtracts 128 * sum(weights).
__attribute__((target("avx512f,avx512vnni")))
static void matmul_q8_vnni(float *out, const float *x,
                            const int8_t *W, const float *scales,
                            const int32_t *row_sums, int n, int d) {
    // Quantize x → uint8 once (xq + 128)
    float xmax = 0.0f;
    for (int j = 0; j < n; j++) { float a = fabsf(x[j]); if (a > xmax) xmax = a; }
    float x_scale = xmax > 0.0f ? xmax / 127.0f : 1.0f;
    float x_inv   = 1.0f / x_scale;
    for (int j = 0; j < n; j++) {
        float v = x[j] * x_inv;
        int q = (int)(v + (v >= 0.0f ? 0.5f : -0.5f));
        if (q > 127) q = 127; else if (q < -128) q = -128;
        g_xq_buf[j] = (uint8_t)(q + 128);
    }
    // Per output row: vpdpbusd accumulates uint8×int8 into int32 — one pass, one reduction
    for (int i = 0; i < d; i++) {
        const int8_t *row = W + (size_t)i * n;
        __m512i acc = _mm512_setzero_si512();
        int j = 0;
        for (; j <= n - 64; j += 64) {
            __m512i xu = _mm512_loadu_si512((const __m512i*)(g_xq_buf + j));
            __m512i ws = _mm512_loadu_si512((const __m512i*)(row + j));
            acc = _mm512_dpbusd_epi32(acc, xu, ws);
        }
        int32_t dot = _mm512_reduce_add_epi32(acc);
        for (; j < n; j++) dot += (int32_t)g_xq_buf[j] * (int32_t)row[j];
        dot -= 128 * row_sums[i];  // correct for xu = xq + 128
        out[i] = (float)dot * scales[i] * x_scale;
    }
}
#endif

// --- int4 Q4 matmul kernels (per-group nibble-packed; group=Q4_GROUP) ---
// Packing: each byte = { low_nibble: weight[2i]+8, high_nibble: weight[2i+1]+8 }
// Scale: one float per Q4_GROUP weights (per group, not per row)

// gsums: per-group sum of int8 weights; used by VNNI kernel for activation-offset correction
typedef void (*matmulq4_fn_t)(float*, const float*, const uint8_t*, const float*, const int32_t*, int, int);
static matmulq4_fn_t matmulq4_dispatch = NULL;

static void matmul_q4_scalar(float *out, const float *x,
                              const uint8_t *W, const float *scales,
                              const int32_t *gsums, int n, int d) {
    (void)gsums;
    int gpg = n / Q4_GROUP;
    for (int i = 0; i < d; i++) {
        const uint8_t *row = W + (size_t)i * (n / 2);
        const float *row_sc = scales + (size_t)i * gpg;
        float acc = 0.0f;
        for (int g = 0; g < gpg; g++) {
            float sc = row_sc[g];
            const uint8_t *gd = row + g * (Q4_GROUP / 2);
            int base = g * Q4_GROUP;
            for (int k = 0; k < Q4_GROUP / 2; k++) {
                uint8_t b = gd[k];
                acc += x[base + 2*k    ] * ((int)(b & 0x0F) - 8) * sc;
                acc += x[base + 2*k + 1] * ((int)(b >> 4)   - 8) * sc;
            }
        }
        out[i] = acc;
    }
}

#if defined(__x86_64__) || defined(_M_X64)
// Float path: unpack nibbles → fp32 weights → fmadd
__attribute__((target("avx512f")))
static void matmul_q4_avx512(float *out, const float *x,
                              const uint8_t *W, const float *scales,
                              const int32_t *gsums, int n, int d) {
    (void)gsums;
    int gpg = n / Q4_GROUP;
    for (int i = 0; i < d; i++) {
        const uint8_t *row    = W      + (size_t)i * (n / 2);
        const float   *row_sc = scales + (size_t)i * gpg;
        __m512 acc = _mm512_setzero_ps();
        for (int g = 0; g < gpg; g++) {
            __m128i packed = _mm_loadu_si128((const __m128i*)(row + g * 16));
            __m512 sv = _mm512_set1_ps(row_sc[g]);
            __m128i lo = _mm_and_si128(packed, _mm_set1_epi8(0x0F));
            __m128i hi = _mm_and_si128(_mm_srli_epi16(packed, 4), _mm_set1_epi8(0x0F));
            __m128i b8 = _mm_set1_epi8(8);
            __m128i w0 = _mm_sub_epi8(_mm_unpacklo_epi8(lo, hi), b8);
            __m128i w1 = _mm_sub_epi8(_mm_unpackhi_epi8(lo, hi), b8);
            int base = g * Q4_GROUP;
            __m512 wf0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w0)), sv);
            __m512 wf1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w1)), sv);
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(x + base),      wf0, acc);
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(x + base + 16), wf1, acc);
        }
        out[i] = _mm512_reduce_add_ps(acc);
    }
}

// VNNI path: quantize x to uint8 once, then vpdpbusd per group.
// vpdpbusd(src, a_u8, b_i8) += a_u8[4k]*b_i8[4k] + ... for each int32 lane.
// Activation offset: xu = xq + 128 → correction = 128 * sum(w_i8 per group).
__attribute__((target("avx512f,avx512vl,avx512vnni")))
static void matmul_q4_vnni(float *out, const float *x,
                            const uint8_t *W, const float *scales,
                            const int32_t *gsums, int n, int d) {
    int gpg = n / Q4_GROUP;
    // Quantize x → int8, shift to uint8 (add 128 to handle negatives)
    float x_max = 0.0f;
    for (int j = 0; j < n; j++) { float v = fabsf(x[j]); if (v > x_max) x_max = v; }
    float x_scale = x_max > 0.0f ? x_max / 127.0f : 1.0f;
    float x_inv   = 1.0f / x_scale;
    for (int j = 0; j < n; j++) {
        float v = x[j] * x_inv;
        int q = (int)(v + (v >= 0.0f ? 0.5f : -0.5f));
        if (q > 127) q = 127; else if (q < -127) q = -127;
        g_xq_buf[j] = (uint8_t)(q + 128);
    }
    for (int i = 0; i < d; i++) {
        const uint8_t *row    = W      + (size_t)i * (n / 2);
        const float   *row_sc = scales + (size_t)i * gpg;
        const int32_t *row_gs = gsums  + (size_t)i * gpg;
        float acc_f = 0.0f;
        for (int g = 0; g < gpg; g++) {
            // Unpack Q4 nibbles → 32 int8 weights
            __m128i packed = _mm_loadu_si128((const __m128i*)(row + g * 16));
            __m128i b8 = _mm_set1_epi8(8);
            __m128i lo = _mm_and_si128(packed, _mm_set1_epi8(0x0F));
            __m128i hi = _mm_and_si128(_mm_srli_epi16(packed, 4), _mm_set1_epi8(0x0F));
            __m128i w0 = _mm_sub_epi8(_mm_unpacklo_epi8(lo, hi), b8);
            __m128i w1 = _mm_sub_epi8(_mm_unpackhi_epi8(lo, hi), b8);
            __m256i wg = _mm256_set_m128i(w1, w0);  // 32 int8 weights
            // Load 32 uint8 activations for this group
            __m256i ag = _mm256_loadu_si256((const __m256i*)(g_xq_buf + g * Q4_GROUP));
            // vpdpbusd: 32 × (uint8 × int8) → 8 int32
            __m256i vacc = _mm256_dpbusd_epi32(_mm256_setzero_si256(), ag, wg);
            // Horizontal sum of 8 int32 → 1 int32
            __m256i h = _mm256_hadd_epi32(vacc, vacc);
            h = _mm256_hadd_epi32(h, h);
            int32_t dot = _mm_cvtsi128_si32(_mm_add_epi32(
                _mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1)));
            // Correct for the +128 shift: dot(xu,w) = dot(xq,w) + 128*sum(w)
            dot -= 128 * row_gs[g];
            acc_f += (float)dot * row_sc[g] * x_scale;
        }
        out[i] = acc_f;
    }
}

static int cpu_has_avx512vnni(void) {
    return __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512vl");
}
#endif

static void cpu_init(void) {
    if (getenv("SCALAR")) {
        matmul_dispatch   = matmul_scalar;
        matmulq8_dispatch = matmul_q8_scalar;
        matmulq4_dispatch = matmul_q4_scalar;
        printf("matmul: scalar\n"); return;
    }
#if defined(__aarch64__)
    if (cpu_has_neon()) {
        matmul_dispatch   = matmul_neon;
        matmulq8_dispatch = matmul_q8_scalar;
        matmulq4_dispatch = matmul_q4_scalar;
        printf("matmul: NEON\n"); return;
    }
#elif defined(__x86_64__) || defined(_M_X64)
    if (cpu_has_avx512()) {
        int vnni = cpu_has_avx512vnni();
        matmul_dispatch   = matmul_avx512;
        matmulq8_dispatch = vnni ? matmul_q8_vnni : matmul_q8_avx512;
        matmulq4_dispatch = vnni ? matmul_q4_vnni : matmul_q4_avx512;
        printf("matmul: AVX-512%s\n", vnni ? "+VNNI" : ""); return;
    }
    if (cpu_has_avx2()) {
        matmul_dispatch   = matmul_avx2;
        matmulq8_dispatch = matmul_q8_scalar;
        matmulq4_dispatch = matmul_q4_scalar;
        printf("matmul: AVX2\n"); return;
    }
#endif
    matmul_dispatch   = matmul_scalar;
    matmulq8_dispatch = matmul_q8_scalar;
    matmulq4_dispatch = matmul_q4_scalar;
    printf("matmul: scalar\n");
}

// Unified dispatch: selects fp16 / Q8 / Q4 based on g_quant
static inline void mm(float *out, const float *x,
                      const uint16_t *W16,
                      const int8_t   *W8,  const float   *s8,  const int32_t *rs8,
                      const uint8_t  *W4,  const float   *s4,  const int32_t *gs4,
                      int n, int d) {
    if (g_quant == 2) { matmulq4_dispatch(out, x, W4, s4, gs4, n, d); return; }
    if (g_quant == 1) { matmulq8_dispatch(out, x, W8, s8, rs8, n, d); return; }
    matmul_dispatch(out, x, W16, n, d);
}

// ---------------------------------------------------------------------------
// Math primitives
// ---------------------------------------------------------------------------

static void rmsnorm(float *o, const float *x, const uint16_t *w, int n) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    ss = 1.0f / sqrtf(ss / (float)n + 1e-6f);
    for (int i = 0; i < n; i++) o[i] = f16_to_f32(w[i]) * ss * x[i];
}

static void softmax(float *x, int n) {
    float m = x[0];
    for (int i = 1; i < n; i++) if (x[i] > m) m = x[i];
    float s = 0.0f;
    for (int i = 0; i < n; i++) { x[i] = expf(x[i] - m); s += x[i]; }
    for (int i = 0; i < n; i++) x[i] /= s;
}

// In-place RoPE on a head-concatenated buffer (n_heads × head_size).
// Qwen2 uses split pairing: x[i] paired with x[i+half], not adjacent x[2i]/x[2i+1].
static void rope(float *v, int pos, int n_heads, int head_size, float theta) {
    int half = head_size / 2;
    for (int h = 0; h < n_heads; h++) {
        float *vh = v + h * head_size;
        for (int i = 0; i < half; i++) {
            float f   = 1.0f / powf(theta, 2.0f * i / head_size);
            float ang = pos * f;
            float c   = cosf(ang), s = sinf(ang);
            float v0  = vh[i], v1 = vh[i + half];
            vh[i]        = v0 * c - v1 * s;
            vh[i + half] = v0 * s + v1 * c;
        }
    }
}

// ---------------------------------------------------------------------------
// Weight quantization: fp16 → int8 per-row symmetric
// ---------------------------------------------------------------------------

static void fp16_to_q8(Q8Mat *m, const uint16_t *src, int rows, int cols) {
    m->data     = malloc((size_t)rows * cols);
    m->scales   = malloc((size_t)rows * sizeof(float));
    m->row_sums = malloc((size_t)rows * sizeof(int32_t));
    if (!m->data || !m->scales || !m->row_sums) { fprintf(stderr, "OOM in fp16_to_q8\n"); exit(1); }
    for (int r = 0; r < rows; r++) {
        const uint16_t *row = src + (size_t)r * cols;
        float maxabs = 0.0f;
        for (int c = 0; c < cols; c++) {
            float v = fabsf(f16_to_f32(row[c]));
            if (v > maxabs) maxabs = v;
        }
        float scale = maxabs > 0.0f ? maxabs / 127.0f : 1.0f;
        m->scales[r] = scale;
        float inv = 1.0f / scale;
        int32_t rsum = 0;
        for (int c = 0; c < cols; c++) {
            float v = f16_to_f32(row[c]) * inv;
            int q = (int)(v + (v >= 0.0f ? 0.5f : -0.5f));
            if (q > 127) q = 127; else if (q < -128) q = -128;
            m->data[(size_t)r * cols + c] = (int8_t)q;
            rsum += q;
        }
        m->row_sums[r] = rsum;
    }
}

static void fp16_to_q4(Q4Mat *m, const uint16_t *src, int rows, int cols) {
    int gpg = cols / Q4_GROUP;
    m->data   = malloc((size_t)rows * cols / 2);
    m->scales = malloc((size_t)rows * gpg * sizeof(float));
    m->gsums  = malloc((size_t)rows * gpg * sizeof(int32_t));
    if (!m->data || !m->scales || !m->gsums) { fprintf(stderr, "OOM in fp16_to_q4\n"); exit(1); }
    uint8_t  *dp = m->data;
    float    *sp = m->scales;
    int32_t  *gp = m->gsums;
    for (int r = 0; r < rows; r++) {
        const uint16_t *row = src + (size_t)r * cols;
        for (int g = 0; g < gpg; g++) {
            const uint16_t *gw = row + g * Q4_GROUP;
            float maxabs = 0.0f;
            for (int k = 0; k < Q4_GROUP; k++) {
                float v = fabsf(f16_to_f32(gw[k]));
                if (v > maxabs) maxabs = v;
            }
            float scale = maxabs > 0.0f ? maxabs / 7.0f : 1.0f;
            *sp++ = scale;
            float inv = 1.0f / scale;
            int32_t gsum = 0;
            for (int k = 0; k < Q4_GROUP; k += 2) {
                float v0 = f16_to_f32(gw[k])   * inv;
                float v1 = f16_to_f32(gw[k+1]) * inv;
                int q0 = (int)(v0 + (v0 >= 0.0f ? 0.5f : -0.5f));
                int q1 = (int)(v1 + (v1 >= 0.0f ? 0.5f : -0.5f));
                q0 = q0 < -8 ? -8 : q0 > 7 ? 7 : q0;
                q1 = q1 < -8 ? -8 : q1 > 7 ? 7 : q1;
                gsum += q0 + q1;
                *dp++ = (uint8_t)((q0 + 8) | ((q1 + 8) << 4));
            }
            *gp++ = gsum;
        }
    }
}

static void quantize_weights_q4(Weights *w, Config *cfg) {
    int D = cfg->dim, HD = cfg->hidden_dim, NL = cfg->n_layers;
    int NH = cfg->n_heads, NKV = cfg->n_kv_heads, HS = cfg->head_size;
    int QD = NH * HS, KVD = NKV * HS, VS = cfg->vocab_size;
    printf("quantizing to int4 (group=%d)...", Q4_GROUP); fflush(stdout);
    fp16_to_q4(&w->q4_wq,     w->wq,     NL*QD,  D);
    fp16_to_q4(&w->q4_wk,     w->wk,     NL*KVD, D);
    fp16_to_q4(&w->q4_wv,     w->wv,     NL*KVD, D);
    fp16_to_q4(&w->q4_wo,     w->wo,     NL*D,   QD);
    fp16_to_q4(&w->q4_w_gate, w->w_gate, NL*HD,  D);
    fp16_to_q4(&w->q4_w_up,   w->w_up,   NL*HD,  D);
    fp16_to_q4(&w->q4_w_down, w->w_down, NL*D,   HD);
    fp16_to_q4(&w->q4_lm_head,w->lm_head,VS,     D);
    printf(" done\n");
}

static void quantize_weights(Weights *w, Config *cfg) {
    int D = cfg->dim, HD = cfg->hidden_dim, NL = cfg->n_layers;
    int NH = cfg->n_heads, NKV = cfg->n_kv_heads, HS = cfg->head_size;
    int QD = NH * HS, KVD = NKV * HS, VS = cfg->vocab_size;
    printf("quantizing to int8...");  fflush(stdout);
    fp16_to_q8(&w->q8_wq,     w->wq,     NL*QD,  D);
    fp16_to_q8(&w->q8_wk,     w->wk,     NL*KVD, D);
    fp16_to_q8(&w->q8_wv,     w->wv,     NL*KVD, D);
    fp16_to_q8(&w->q8_wo,     w->wo,     NL*D,   QD);
    fp16_to_q8(&w->q8_w_gate, w->w_gate, NL*HD,  D);
    fp16_to_q8(&w->q8_w_up,   w->w_up,   NL*HD,  D);
    fp16_to_q8(&w->q8_w_down, w->w_down, NL*D,   HD);
    fp16_to_q8(&w->q8_lm_head,w->lm_head,VS,     D);
    printf(" done\n");
}

// ---------------------------------------------------------------------------
// Transformer forward pass
// ---------------------------------------------------------------------------

static float *forward(Config *cfg, Weights *w, RunState *s, int token, int pos) {
    const int D   = cfg->dim;
    const int HD  = cfg->hidden_dim;
    const int NL  = cfg->n_layers;
    const int NH  = cfg->n_heads;
    const int NKV = cfg->n_kv_heads;
    const int HS  = cfg->head_size;
    const int QD  = NH * HS;
    const int KVD = NKV * HS;
    const int KVM = NH / NKV;         // GQA ratio: query heads per kv head

    // 1. Token embedding lookup — convert f16 row to f32
    const uint16_t *emb = w->embed + (size_t)token * D;
    for (int i = 0; i < D; i++) s->x[i] = f16_to_f32(emb[i]);

    for (int l = 0; l < NL; l++) {

        // --- Attention sub-layer ---
        rmsnorm(s->xb, s->x, w->rms_att + (size_t)l * D, D);

        // QKV projections
        // Q4 scale stride per layer: rows_per_layer * (cols/Q4_GROUP)
        // helper: Q4 scale/gsum offset = rows_so_far * (cols/Q4_GROUP)
        mm(s->q, s->xb,
           w->wq+(size_t)l*QD*D,
           w->q8_wq.data+(size_t)l*QD*D,    w->q8_wq.scales+(size_t)l*QD,    w->q8_wq.row_sums+(size_t)l*QD,
           w->q4_wq.data+(size_t)l*QD*D/2,  w->q4_wq.scales+(size_t)l*QD*(D/Q4_GROUP),
                                             w->q4_wq.gsums +(size_t)l*QD*(D/Q4_GROUP),
           D, QD);
        mm(s->k, s->xb,
           w->wk+(size_t)l*KVD*D,
           w->q8_wk.data+(size_t)l*KVD*D,   w->q8_wk.scales+(size_t)l*KVD,   w->q8_wk.row_sums+(size_t)l*KVD,
           w->q4_wk.data+(size_t)l*KVD*D/2, w->q4_wk.scales+(size_t)l*KVD*(D/Q4_GROUP),
                                             w->q4_wk.gsums +(size_t)l*KVD*(D/Q4_GROUP),
           D, KVD);
        mm(s->v, s->xb,
           w->wv+(size_t)l*KVD*D,
           w->q8_wv.data+(size_t)l*KVD*D,   w->q8_wv.scales+(size_t)l*KVD,   w->q8_wv.row_sums+(size_t)l*KVD,
           w->q4_wv.data+(size_t)l*KVD*D/2, w->q4_wv.scales+(size_t)l*KVD*(D/Q4_GROUP),
                                             w->q4_wv.gsums +(size_t)l*KVD*(D/Q4_GROUP),
           D, KVD);

        // Add QKV biases (Qwen2 uses biases on Q, K, V)
        const uint16_t *bq = w->bq + (size_t)l * QD;
        const uint16_t *bk = w->bk + (size_t)l * KVD;
        const uint16_t *bv = w->bv + (size_t)l * KVD;
        for (int i = 0; i < QD;  i++) s->q[i] += f16_to_f32(bq[i]);
        for (int i = 0; i < KVD; i++) s->k[i] += f16_to_f32(bk[i]);
        for (int i = 0; i < KVD; i++) s->v[i] += f16_to_f32(bv[i]);

        // RoPE (theta = 1e6 for Qwen2)
        rope(s->q, pos, NH,  HS, 1000000.0f);
        rope(s->k, pos, NKV, HS, 1000000.0f);

        // Store into KV cache
        size_t kv_off = ((size_t)l * cfg->seq_len + pos) * KVD;
        memcpy(s->k_cache + kv_off, s->k, KVD * sizeof(float));
        memcpy(s->v_cache + kv_off, s->v, KVD * sizeof(float));

        // Multi-head attention with GQA
        memset(s->xb, 0, D * sizeof(float));
        float scale = 1.0f / sqrtf((float)HS);

        for (int h = 0; h < NH; h++) {
            float *qh   = s->q  + h * HS;
            float *atth = s->att + h * cfg->seq_len;
            int    kv_h = h / KVM;

            // Dot-product scores
            for (int t = 0; t <= pos; t++) {
                const float *kt = s->k_cache +
                    ((size_t)l * cfg->seq_len + t) * KVD + kv_h * HS;
                float sc = 0.0f;
                for (int i = 0; i < HS; i++) sc += qh[i] * kt[i];
                atth[t] = sc * scale;
            }
            softmax(atth, pos + 1);

            // Weighted sum of values
            float *out_h = s->xb + h * HS;
            for (int t = 0; t <= pos; t++) {
                const float *vt = s->v_cache +
                    ((size_t)l * cfg->seq_len + t) * KVD + kv_h * HS;
                float a = atth[t];
                for (int i = 0; i < HS; i++) out_h[i] += a * vt[i];
            }
        }

        // Output projection + residual
        mm(s->xb2, s->xb,
           w->wo+(size_t)l*D*QD,
           w->q8_wo.data+(size_t)l*D*QD,    w->q8_wo.scales+(size_t)l*D,    w->q8_wo.row_sums+(size_t)l*D,
           w->q4_wo.data+(size_t)l*D*QD/2,  w->q4_wo.scales+(size_t)l*D*(QD/Q4_GROUP),
                                            w->q4_wo.gsums +(size_t)l*D*(QD/Q4_GROUP),
           QD, D);
        for (int i = 0; i < D; i++) s->x[i] += s->xb2[i];

        // --- FFN sub-layer (SwiGLU) ---
        rmsnorm(s->xb, s->x, w->rms_ffn + (size_t)l * D, D);

        mm(s->hb, s->xb,
           w->w_gate+(size_t)l*HD*D,
           w->q8_w_gate.data+(size_t)l*HD*D,   w->q8_w_gate.scales+(size_t)l*HD,   w->q8_w_gate.row_sums+(size_t)l*HD,
           w->q4_w_gate.data+(size_t)l*HD*D/2, w->q4_w_gate.scales+(size_t)l*HD*(D/Q4_GROUP),
                                               w->q4_w_gate.gsums +(size_t)l*HD*(D/Q4_GROUP),
           D, HD);
        mm(s->hb2, s->xb,
           w->w_up+(size_t)l*HD*D,
           w->q8_w_up.data+(size_t)l*HD*D,   w->q8_w_up.scales+(size_t)l*HD,   w->q8_w_up.row_sums+(size_t)l*HD,
           w->q4_w_up.data+(size_t)l*HD*D/2, w->q4_w_up.scales+(size_t)l*HD*(D/Q4_GROUP),
                                             w->q4_w_up.gsums +(size_t)l*HD*(D/Q4_GROUP),
           D, HD);

        // SwiGLU: silu(gate) * up
        for (int i = 0; i < HD; i++) {
            float g  = s->hb[i];
            s->hb[i] = (g / (1.0f + expf(-g))) * s->hb2[i];
        }

        mm(s->xb, s->hb,
           w->w_down+(size_t)l*D*HD,
           w->q8_w_down.data+(size_t)l*D*HD,   w->q8_w_down.scales+(size_t)l*D,   w->q8_w_down.row_sums+(size_t)l*D,
           w->q4_w_down.data+(size_t)l*D*HD/2, w->q4_w_down.scales+(size_t)l*D*(HD/Q4_GROUP),
                                               w->q4_w_down.gsums +(size_t)l*D*(HD/Q4_GROUP),
           HD, D);
        for (int i = 0; i < D; i++) s->x[i] += s->xb[i];

    }

    // Final norm
    rmsnorm(s->x, s->x, w->rms_final, D);
    mm(s->logits, s->x,
       w->lm_head,
       w->q8_lm_head.data, w->q8_lm_head.scales, w->q8_lm_head.row_sums,
       w->q4_lm_head.data, w->q4_lm_head.scales, w->q4_lm_head.gsums,
       D, cfg->vocab_size);
    return s->logits;
}

// ---------------------------------------------------------------------------
// Sampling
// ---------------------------------------------------------------------------

static int argmax(const float *x, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) if (x[i] > x[best]) best = i;
    return best;
}

static int sample(float *logits, int n, float temp, uint32_t *rng) {
    for (int i = 0; i < n; i++) logits[i] /= temp;
    softmax(logits, n);
    *rng = *rng * 1664525u + 1013904223u;
    float r = (float)(*rng >> 9) / (float)(1 << 23);
    float cum = 0.0f;
    for (int i = 0; i < n; i++) { cum += logits[i]; if (r <= cum) return i; }
    return n - 1;
}

// ---------------------------------------------------------------------------
// Memory helpers
// ---------------------------------------------------------------------------

static void alloc_state(RunState *s, Config *cfg) {
    int D = cfg->dim, HD = cfg->hidden_dim;
    int NH = cfg->n_heads, NKV = cfg->n_kv_heads, HS = cfg->head_size;
    int KVD = NKV * HS, QD = NH * HS;
    s->x       = malloc((size_t)D   * sizeof(float));
    s->xb      = malloc((size_t)D   * sizeof(float));
    s->xb2     = malloc((size_t)D   * sizeof(float));
    s->q       = malloc((size_t)QD  * sizeof(float));
    s->k       = malloc((size_t)KVD * sizeof(float));
    s->v       = malloc((size_t)KVD * sizeof(float));
    s->att     = malloc((size_t)NH * cfg->seq_len * sizeof(float));
    s->hb      = malloc((size_t)HD  * sizeof(float));
    s->hb2     = malloc((size_t)HD  * sizeof(float));
    s->logits  = malloc((size_t)cfg->vocab_size * sizeof(float));
    s->k_cache = calloc((size_t)cfg->n_layers * cfg->seq_len * KVD, sizeof(float));
    s->v_cache = calloc((size_t)cfg->n_layers * cfg->seq_len * KVD, sizeof(float));
}

static void free_state(RunState *s) {
    free(s->x); free(s->xb); free(s->xb2);
    free(s->q); free(s->k); free(s->v);
    free(s->att); free(s->hb); free(s->hb2);
    free(s->logits); free(s->k_cache); free(s->v_cache);
}

// ---------------------------------------------------------------------------
// Model file loading
//
// Binary format (little-endian):
//   magic: uint32 = 0x716B656E
//   version: uint32 = 1
//   config: 8 × int32  (dim, hidden_dim, n_layers, n_heads, n_kv_heads,
//                        vocab_size, seq_len, head_size)
//   weights: float32 arrays in this order:
//     embed(VS,D), rms_att(NL,D),
//     wq(NL,QD,D), bq(NL,QD), wk(NL,KVD,D), bk(NL,KVD),
//     wv(NL,KVD,D), bv(NL,KVD), wo(NL,D,QD),
//     rms_ffn(NL,D), w_gate(NL,HD,D), w_up(NL,HD,D), w_down(NL,D,HD),
//     rms_final(D), lm_head(VS,D)
//   tokenizer:
//     n_vocab: int32
//     for each token: len: int32, bytes: char[len]
//     n_merges: int32
//     for each merge: left: int32, right: int32   (skipped by greedy encoder)
//     bos_id: int32, eos_id: int32
// ---------------------------------------------------------------------------

static int load_model(const char *path, Config *cfg, Weights *w,
                      Tokenizer *tok, uint16_t **data) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return -1; }

    uint32_t magic, version;
    if (fread(&magic, 4, 1, f) != 1 || magic != 0x716B656Eu) {
        fprintf(stderr, "bad magic (expected 0x716B656E)\n");
        fclose(f); return -1;
    }
    if (fread(&version, 4, 1, f) != 1) { fclose(f); return -1; }
    int is_f16 = (version == 2);

    int32_t hdr[8];
    fread(hdr, 4, 8, f);
    cfg->dim        = hdr[0];
    cfg->hidden_dim = hdr[1];
    cfg->n_layers   = hdr[2];
    cfg->n_heads    = hdr[3];
    cfg->n_kv_heads = hdr[4];
    cfg->vocab_size = hdr[5];
    cfg->seq_len    = hdr[6];
    cfg->head_size  = hdr[7];

    int D   = cfg->dim,       HD  = cfg->hidden_dim;
    int NL  = cfg->n_layers,  NH  = cfg->n_heads;
    int NKV = cfg->n_kv_heads, VS = cfg->vocab_size;
    int HS  = cfg->head_size,  QD = NH * HS, KVD = NKV * HS;

#define S(x) ((size_t)(x))
    size_t total =
        S(VS)*D + S(NL)*D +
        S(NL)*QD*D  + S(NL)*QD  +
        S(NL)*KVD*D + S(NL)*KVD +
        S(NL)*KVD*D + S(NL)*KVD +
        S(NL)*D*QD  + S(NL)*D   +
        S(NL)*HD*D  + S(NL)*HD*D + S(NL)*D*HD +
        S(D) + S(VS)*D;
#undef S

    if (!is_f16) {
        fprintf(stderr, "only float16 binaries (version=2) supported\n");
        fclose(f); return -1;
    }

    *data = malloc(total * sizeof(uint16_t));
    if (!*data) {
        fprintf(stderr, "OOM: need ~%zu MB\n", total * 2 / 1024 / 1024);
        fclose(f); return -1;
    }

    size_t got = fread(*data, sizeof(uint16_t), total, f);
    if (got != total) {
        fprintf(stderr, "short read: got %zu / %zu halfs\n", got, total);
        free(*data); fclose(f); return -1;
    }

    uint16_t *p = *data;
    w->embed     = p; p += (size_t)VS*D;
    w->rms_att   = p; p += (size_t)NL*D;
    w->wq        = p; p += (size_t)NL*QD*D;
    w->bq        = p; p += (size_t)NL*QD;
    w->wk        = p; p += (size_t)NL*KVD*D;
    w->bk        = p; p += (size_t)NL*KVD;
    w->wv        = p; p += (size_t)NL*KVD*D;
    w->bv        = p; p += (size_t)NL*KVD;
    w->wo        = p; p += (size_t)NL*D*QD;
    w->rms_ffn   = p; p += (size_t)NL*D;
    w->w_gate    = p; p += (size_t)NL*HD*D;
    w->w_up      = p; p += (size_t)NL*HD*D;
    w->w_down    = p; p += (size_t)NL*D*HD;
    w->rms_final = p; p += (size_t)D;
    w->lm_head   = p;

    // Tokenizer vocab
    int32_t n_vocab;
    fread(&n_vocab, 4, 1, f);
    tok->vocab_size = n_vocab;
    tok->vocab  = malloc((size_t)n_vocab * sizeof(char*));
    tok->vlens  = malloc((size_t)n_vocab * sizeof(int));
    tok->ht     = calloc(TOK_HT, sizeof(TokEntry*));

    for (int i = 0; i < n_vocab; i++) {
        int32_t slen;
        fread(&slen, 4, 1, f);
        tok->vocab[i] = malloc((size_t)slen + 1);
        fread(tok->vocab[i], 1, (size_t)slen, f);
        tok->vocab[i][slen] = '\0';
        tok->vlens[i] = slen;
        tok_insert(tok, tok->vocab[i], slen, i);
    }

    // Skip merge rules (not needed for greedy tokenizer)
    int32_t n_merges;
    fread(&n_merges, 4, 1, f);
    fseek(f, (long)n_merges * 8, SEEK_CUR);

    int32_t bos, eos;
    fread(&bos, 4, 1, f);
    fread(&eos, 4, 1, f);
    tok->bos_id = bos;
    tok->eos_id = eos;

    fclose(f);
    return 0;
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s model.bin [prompt] [temperature] [steps]\n"
                        "       %s model.bin                    # interactive chat\n"
                        "       %s model.bin --spellcheck       # spell+grammar REPL\n"
                        "       %s model.bin --q8               # int8 quantized chat\n"
                        "       %s model.bin --q4               # int4 quantized chat\n",
                        argv[0], argv[0], argv[0], argv[0], argv[0]);
        return 1;
    }
    const char *model_path  = argv[1];
    int         spellcheck  = 0, do_q8 = 0, do_q4 = 0;
    // scan for flags (can appear anywhere after model path)
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--spellcheck") == 0) spellcheck = 1;
        if (strcmp(argv[i], "--q8")         == 0) do_q8      = 1;
        if (strcmp(argv[i], "--q4")         == 0) do_q4      = 1;
    }
    // non-flag args: prompt, temperature, steps
    const char *prompt = NULL; float temperature = 0.7f; int max_steps = 512;
    int pos_arg = 0;
    for (int i = 2; i < argc; i++) {
        if (argv[i][0] == '-' && argv[i][1] == '-') continue;
        if (pos_arg == 0) { if (!spellcheck) prompt = argv[i]; }
        else if (pos_arg == 1) temperature = (float)atof(argv[i]);
        else if (pos_arg == 2) max_steps   = atoi(argv[i]);
        pos_arg++;
    }
    if (spellcheck) temperature = 0.0f;
    int interactive = (prompt == NULL) || spellcheck;
    const char *sys_prompt  = spellcheck
        ? "You are a spell and grammar checker. When given text, respond with ONLY "
          "the corrected version. No explanation, no 'Here is', no preamble, no "
          "commentary. Output the corrected text and absolutely nothing else."
        : "You are a helpful assistant.";

    Config    cfg;
    Weights   w;
    Tokenizer tok;
    RunState  s;
    uint16_t *data = NULL;

    cpu_init();
    printf("loading %s ...\n", model_path);
    if (load_model(model_path, &cfg, &w, &tok, &data) != 0) return 1;
    if (do_q8) { quantize_weights(&w, &cfg);    g_quant = 1; }
    if (do_q4) { quantize_weights_q4(&w, &cfg); g_quant = 2; }
    printf("dim=%d  hidden=%d  layers=%d  heads=%d  kv_heads=%d  vocab=%d  seq=%d\n\n",
           cfg.dim, cfg.hidden_dim, cfg.n_layers, cfg.n_heads,
           cfg.n_kv_heads, cfg.vocab_size, cfg.seq_len);

    alloc_state(&s, &cfg);

    uint32_t rng = (uint32_t)time(NULL);

    // ----------------------------------------------------------------
    // generate(): encode turn_text starting at *pos, write tokens to
    // stdout until EOS or max_steps. Returns 1 if EOS was hit.
    // ----------------------------------------------------------------
    #define GENERATE(turn_text, _max_steps, _temp) do {                      \
        int _tokens[4096];                                                    \
        int _np = encode(&tok, (turn_text), _tokens, 4095);                  \
        int _next = 0, _done = 0;                                             \
        struct timespec _t0, _t1; long _gen_toks = 0;                        \
        for (; pos < cfg.seq_len; pos++) {                                    \
            int _cur    = (pos < pos_base + _np) ? _tokens[pos - pos_base]   \
                                                  : _next;                   \
            int _is_gen = (pos >= pos_base + _np - 1);                       \
            if (_is_gen && _gen_toks == 0) clock_gettime(CLOCK_MONOTONIC, &_t0); \
            float *_log = forward(&cfg, &w, &s, _cur, pos);               \
            if (pos < pos_base + _np - 1) continue;                          \
            _next = (_temp == 0.0f) ? argmax(_log, cfg.vocab_size)           \
                                    : sample(_log, cfg.vocab_size,            \
                                             _temp, &rng);                   \
            if (_next == tok.eos_id) { _done = 1; pos++; break; }            \
            char _buf[64]; decode_token(&tok, _next, _buf, sizeof(_buf));    \
            printf("%s", _buf); fflush(stdout);                               \
            _gen_toks++;                                                       \
            if (++_done >= (_max_steps)) { _done = 0; pos++; break; }        \
        }                                                                     \
        if (_gen_toks > 0) {                                                  \
            clock_gettime(CLOCK_MONOTONIC, &_t1);                             \
            double _secs = (_t1.tv_sec - _t0.tv_sec) +                       \
                           (_t1.tv_nsec - _t0.tv_nsec) * 1e-9;               \
            fprintf(stderr, "\n%.1f tok/s  (%ld tokens, %.2fs)\n",           \
                    _gen_toks / _secs, _gen_toks, _secs);                    \
        }                                                                     \
        pos_base = pos;                                                       \
    } while(0)

    if (interactive) {
        // ---- Interactive multi-turn chat ----
        // Prime with system prompt; KV cache keeps full history.
        int pos = 0, pos_base = 0;
        char sys_turn[512];
        snprintf(sys_turn, sizeof(sys_turn),
                 "<|im_start|>system\n%s<|im_end|>\n", sys_prompt);
        {
            int _tokens[4096];
            int _np = encode(&tok, sys_turn, _tokens, 4095);
            for (int i = 0; i < _np && pos < cfg.seq_len; i++, pos++)
                forward(&cfg, &w, &s, _tokens[i], pos);
            pos_base = pos;
        }

        printf(spellcheck ? "Spell+grammar check mode. Paste text, blank line to quit.\n\n"
                          : "Chat ready. Type your message (blank line to quit).\n\n");
        char user_input[2048];
        char turn_buf[4096];

        while (1) {
            printf(spellcheck ? "> " : "You: ");
            fflush(stdout);
            if (!fgets(user_input, sizeof(user_input), stdin)) break;
            user_input[strcspn(user_input, "\n")] = '\0';
            if (user_input[0] == '\0') break;

            if (pos >= cfg.seq_len - 64) {
                printf("\n[context full — resetting]\n\n");
                memset(s.k_cache, 0,
                       (size_t)cfg.n_layers * cfg.seq_len *
                       cfg.n_kv_heads * cfg.head_size * sizeof(float));
                memset(s.v_cache, 0,
                       (size_t)cfg.n_layers * cfg.seq_len *
                       cfg.n_kv_heads * cfg.head_size * sizeof(float));
                pos = 0; pos_base = 0;
            }

            snprintf(turn_buf, sizeof(turn_buf),
                     "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n",
                     user_input);

            if (!spellcheck) { printf("Assistant: "); fflush(stdout); }
            GENERATE(turn_buf, max_steps, temperature);

            // Encode and fast-forward the EOS/im_end that closes assistant turn
            char end_turn[] = "<|im_end|>\n";
            int _etok[16];
            int _en = encode(&tok, end_turn, _etok, 15);
            for (int i = 0; i < _en && pos < cfg.seq_len; i++, pos++)
                forward(&cfg, &w, &s, _etok[i], pos);
            pos_base = pos;

            printf("\n\n");
        }
    } else {
        // ---- Single-shot mode (original behaviour) ----
        int pos = 0, pos_base = 0;
        printf("%s", prompt);
        fflush(stdout);
        GENERATE(prompt, max_steps, temperature);
        printf("\n");
    }

    #undef GENERATE

    free_state(&s);
    free(data);
    for (int i = 0; i < tok.vocab_size; i++) free(tok.vocab[i]);
    free(tok.vocab); free(tok.vlens);
    for (uint32_t i = 0; i < TOK_HT; i++) {
        for (TokEntry *e = tok.ht[i]; e; ) {
            TokEntry *nx = e->next; free(e->key); free(e); e = nx;
        }
    }
    free(tok.ht);
    return 0;
}
