#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>
#include <omp.h>

#define D_DIM 64
#define CHUNK_SZ 16
#define PAGE_CHUNKS 16
#define PAGE_SZ 256

static inline double now_ms(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec*1000.0+ts.tv_nsec*1e-6; }
static inline uint64_t splitmix64(uint64_t *x){ uint64_t z=(*x+=0x9e3779b97f4a7c15ULL); z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL; z=(z^(z>>27))*0x94d049bb133111ebULL; return z^(z>>31); }
static inline float rand_uniform(uint64_t *s){ return (float)((splitmix64(s)>>40)*(1.0/16777216.0)); }
static inline float rand_normal(uint64_t *s){ float u1=rand_uniform(s); if(u1<1e-7f)u1=1e-7f; return sqrtf(-2.0f*logf(u1))*cosf(6.283185307f*rand_uniform(s)); }
static void *aligned_alloc64(size_t b){ void *p=NULL; if(posix_memalign(&p,64,b)!=0)return NULL; memset(p,0,b); return p; }
static inline int8_t clamp_i8(int v){ return v<-127?-127:(v>127?127:(int8_t)v); }

static inline float avx2_hsum_ps(__m256 v){
    __m128 lo=_mm256_castps256_ps128(v), hi=_mm256_extractf128_ps(v,1);
    lo=_mm_add_ps(lo,hi); __m128 shuf=_mm_movehdup_ps(lo), sums=_mm_add_ps(lo,shuf);
    shuf=_mm_movehl_ps(shuf,sums); return _mm_cvtss_f32(_mm_add_ss(sums,shuf));
}
static inline int32_t avx2_hsum_epi32(__m256i v){
    __m128i lo=_mm256_castsi256_si128(v), hi=_mm256_extracti128_si256(v,1);
    lo=_mm_add_epi32(lo,hi); lo=_mm_add_epi32(lo,_mm_shuffle_epi32(lo,_MM_SHUFFLE(1,0,3,2)));
    lo=_mm_add_epi32(lo,_mm_shuffle_epi32(lo,_MM_SHUFFLE(2,3,0,1))); return _mm_cvtsi128_si32(lo);
}
static inline float dot64_fp32(const float *a, const float *b){
    __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
    for(int d=0;d<64;d+=16){
        a0=_mm256_fmadd_ps(_mm256_loadu_ps(a+d),_mm256_loadu_ps(b+d),a0);
        a1=_mm256_fmadd_ps(_mm256_loadu_ps(a+d+8),_mm256_loadu_ps(b+d+8),a1);
    }
    return avx2_hsum_ps(_mm256_add_ps(a0,a1));
}
static inline int32_t avx2_box_ub_dot(const __m256i q0,const __m256i q1,const __m256i q2,const __m256i q3,const __m256i n0,const __m256i n1,const int8_t *L,const int8_t *U){
    __m256i l0=_mm256_load_si256((const __m256i*)L), u0=_mm256_load_si256((const __m256i*)U), b0=_mm256_blendv_epi8(u0,l0,n0);
    __m256i l1=_mm256_load_si256((const __m256i*)(L+32)), u1=_mm256_load_si256((const __m256i*)(U+32)), b1=_mm256_blendv_epi8(u1,l1,n1);
    __m256i acc=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(b0)));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(b0,1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(b1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(b1,1))));
    return avx2_hsum_epi32(acc);
}
static inline int32_t avx2_i8_dot(const __m256i q0,const __m256i q1,const __m256i q2,const __m256i q3,const int8_t *k){
    __m256i k0=_mm256_loadu_si256((const __m256i*)k), k1=_mm256_loadu_si256((const __m256i*)(k+32));
    __m256i acc=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1))));
    return avx2_hsum_epi32(acc);
}
static inline __m128i avx2_i8_dot4(const __m256i q0,const __m256i q1,const __m256i q2,const __m256i q3,const int8_t *k){
    __m256i a0,a1,a2,a3;
    { __m256i k0=_mm256_load_si256((const __m256i*)(k)), k1=_mm256_load_si256((const __m256i*)(k+32));
      a0=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a0=_mm256_add_epi32(a0,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a0=_mm256_add_epi32(a0,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a0=_mm256_add_epi32(a0,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    { __m256i k0=_mm256_load_si256((const __m256i*)(k+64)), k1=_mm256_load_si256((const __m256i*)(k+96));
      a1=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a1=_mm256_add_epi32(a1,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a1=_mm256_add_epi32(a1,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a1=_mm256_add_epi32(a1,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    { __m256i k0=_mm256_load_si256((const __m256i*)(k+128)), k1=_mm256_load_si256((const __m256i*)(k+160));
      a2=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a2=_mm256_add_epi32(a2,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a2=_mm256_add_epi32(a2,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a2=_mm256_add_epi32(a2,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    { __m256i k0=_mm256_load_si256((const __m256i*)(k+192)), k1=_mm256_load_si256((const __m256i*)(k+224));
      a3=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a3=_mm256_add_epi32(a3,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a3=_mm256_add_epi32(a3,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a3=_mm256_add_epi32(a3,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    __m256i h01=_mm256_hadd_epi32(a0,a1), h23=_mm256_hadd_epi32(a2,a3), h=_mm256_hadd_epi32(h01,h23);
    return _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h,1));
}
static inline __m256 fast_exp256_ps(__m256 x){
    x=_mm256_max_ps(x,_mm256_set1_ps(-87.0f));
    const __m256 log2e=_mm256_set1_ps(1.44269504088896341f), c1=_mm256_set1_ps(0.693359375f), c2=_mm256_set1_ps(-2.12194440e-4f);
    __m256 fx=_mm256_round_ps(_mm256_mul_ps(x,log2e),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
    x=_mm256_fnmadd_ps(fx,c2,_mm256_fnmadd_ps(fx,c1,x));
    __m256 y=_mm256_set1_ps(1.9875691500E-4f);
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(1.3981999507E-3f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(8.3334519073E-3f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(4.1665795894E-2f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(1.6666665459E-1f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(5.0000001201E-1f));
    y=_mm256_fmadd_ps(y,_mm256_mul_ps(x,x),x);
    y=_mm256_add_ps(y,_mm256_set1_ps(1.0f));
    __m256i emm0=_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx),_mm256_set1_epi32(127)),23);
    return _mm256_mul_ps(y,_mm256_castsi256_ps(emm0));
}
static inline void avx2_accum_i8(float *acc,const int8_t *v,float sw_f){
    __m256 sw=_mm256_set1_ps(sw_f);
    for(int d=0;d<64;d+=16){
        __m128i vi=_mm_loadu_si128((const __m128i*)(v+d));
        _mm256_storeu_ps(acc+d,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vi)),sw,_mm256_loadu_ps(acc+d)));
        _mm256_storeu_ps(acc+d+8,_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vi,8))),sw,_mm256_loadu_ps(acc+d+8)));
    }
}
static inline void avx2_scale_accum_i8(float *acc,float al_f,const int8_t *v,float sw_f){
    __m256 al=_mm256_set1_ps(al_f), sw=_mm256_set1_ps(sw_f);
    for(int d=0;d<64;d+=16){
        __m128i vi=_mm_loadu_si128((const __m128i*)(v+d));
        _mm256_storeu_ps(acc+d,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vi)),sw,_mm256_mul_ps(_mm256_loadu_ps(acc+d),al)));
        _mm256_storeu_ps(acc+d+8,_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vi,8))),sw,_mm256_mul_ps(_mm256_loadu_ps(acc+d+8),al)));
    }
}

typedef struct { int16_t q_i16[D_DIM]; float qs, q_l2, q_l1_err; __m256i q0,q1,q2,q3,neg_lo,neg_hi; } PreparedQ;
static void prepare_q(const float *Q, PreparedQ *pq){
    float amax=1e-12f, n2=0; for(int d=0;d<D_DIM;d++){float a=fabsf(Q[d]); if(a>amax)amax=a; n2+=Q[d]*Q[d];}
    pq->q_l2=sqrtf(n2); float qs=amax/32767.0f, inv=32767.0f/amax, l1=0; int8_t nb[64];
    for(int d=0;d<D_DIM;d++){int v=(int)lrintf(Q[d]*inv); if(v>32767)v=32767; if(v<-32767)v=-32767; pq->q_i16[d]=(int16_t)v; nb[d]=(v<0)?-1:0; l1+=fabsf(Q[d]-v*qs);}
    pq->qs=qs; pq->q_l1_err=l1;
    pq->q0=_mm256_loadu_si256((const __m256i*)pq->q_i16); pq->q1=_mm256_loadu_si256((const __m256i*)(pq->q_i16+16));
    pq->q2=_mm256_loadu_si256((const __m256i*)(pq->q_i16+32)); pq->q3=_mm256_loadu_si256((const __m256i*)(pq->q_i16+48));
    pq->neg_lo=_mm256_loadu_si256((const __m256i*)nb); pq->neg_hi=_mm256_loadu_si256((const __m256i*)(nb+32));
}

#include <float.h>
#ifndef N_TOK
#define N_TOK (1u << 20)
#endif
#define N_PAGES (N_TOK / PAGE_SZ)
#define N_CHUNKS (N_TOK / CHUNK_SZ)
static inline float fp32_dot_64(const float *a, const float *b){ return dot64_fp32(a,b); }
static inline int32_t dot_i16_i8_64(const int16_t *q, const int8_t *k){
    return avx2_i8_dot(_mm256_loadu_si256((const __m256i*)q), _mm256_loadu_si256((const __m256i*)(q+16)),
                       _mm256_loadu_si256((const __m256i*)(q+32)), _mm256_loadu_si256((const __m256i*)(q+48)), k); }
static inline int32_t ub_box_dot_64(const int16_t *q, const int8_t *neg, const int8_t *L, const int8_t *U){
    __m256i q0=_mm256_loadu_si256((const __m256i*)q), q1=_mm256_loadu_si256((const __m256i*)(q+16));
    __m256i q2=_mm256_loadu_si256((const __m256i*)(q+32)), q3=_mm256_loadu_si256((const __m256i*)(q+48));
    __m256i n0=_mm256_loadu_si256((const __m256i*)neg), n1=_mm256_loadu_si256((const __m256i*)(neg+32));
    return avx2_box_ub_dot(q0,q1,q2,q3,n0,n1,L,U); }

typedef struct __attribute__((aligned(64))) {
    int8_t L_q[D_DIM];
    int8_t U_q[D_DIM];
    int8_t mu_q[D_DIM];
    float  scale;
    float  s_mu;
    float  radius;
    float  pad[13];
} OmpPage;

typedef struct {
    int8_t L_q[D_DIM];
    int8_t U_q[D_DIM];
    int8_t mu_q[D_DIM];
    float  scale;
    float  s_mu;
    float  radius;
} __attribute__((aligned(64))) OmpChunk;

typedef struct {
    float q_f32[D_DIM];
    int16_t q_i16[D_DIM];
    int8_t neg_mask[D_DIM];
    float q_s;
    float eps_Q1;
    float q_norm2;
} OmpQuery;

static void prepare_omp_query(OmpQuery *qq, const float *q) {
    float q_max = 0.0f, norm2_sq = 0.0f;
    for (int d = 0; d < D_DIM; d++) {
        qq->q_f32[d] = q[d];
        if (fabsf(q[d]) > q_max) q_max = fabsf(q[d]);
        norm2_sq += q[d] * q[d];
    }
    qq->q_s = (q_max > 0.0f) ? (q_max / 32767.0f) * (1.0f + 1e-6f) : 1.0f;
    qq->q_norm2 = sqrtf(norm2_sq) * (1.0f + 1e-6f);
    float eps = 0.0f;
    for (int d = 0; d < D_DIM; d++) {
        long v = lrintf(q[d] / qq->q_s);
        if (v > 32767) v = 32767;
        if (v < -32767) v = -32767;
        qq->q_i16[d] = (int16_t)v;
        qq->neg_mask[d] = (v < 0) ? (int8_t)-1 : (int8_t)0;
        eps += fabsf(q[d] - (float)v * qq->q_s);
    }
    qq->eps_Q1 = eps * (1.0f + 1e-6f);
}

/* Exact upper bound on |<Q, K_t>| = max(<+Q,K_t>, <-Q,K_t>) over a block */
static inline float eval_abs_ub(const OmpQuery *qp, const OmpQuery *qm,
                                const int8_t *L_q, const int8_t *U_q, float sc,
                                const int8_t *mu_q, float s_mu, float radius) {
    float ub_p_box = (float)ub_box_dot_64(qp->q_i16, qp->neg_mask, L_q, U_q) * qp->q_s * sc + 127.0f * qp->eps_Q1 * sc;
    float ub_m_box = (float)ub_box_dot_64(qm->q_i16, qm->neg_mask, L_q, U_q) * qm->q_s * sc + 127.0f * qm->eps_Q1 * sc;
    float ub_box = (ub_p_box > ub_m_box) ? ub_p_box : ub_m_box;

    float d_mu = (float)dot_i16_i8_64(qp->q_i16, mu_q) * qp->q_s * s_mu;
    float ub_ball = fabsf(d_mu) + 127.0f * qp->eps_Q1 * s_mu + qp->q_norm2 * radius;
    return (ub_box < ub_ball) ? ub_box : ub_ball;
}

static void build_omp_index(const float *Phi, OmpPage *pages, OmpChunk *chunks) {
    #pragma omp parallel for schedule(static)
    for (uint32_t g = 0; g < N_CHUNKS; g++) {
        OmpChunk *ck = &chunks[g];
        float kmin[D_DIM], kmax[D_DIM], mean[D_DIM] = {0};
        for (int d = 0; d < D_DIM; d++) { kmin[d] = FLT_MAX; kmax[d] = -FLT_MAX; }
        float amax = 0.0f;
        for (uint32_t i = 0; i < CHUNK_SZ; i++) {
            const float *k = Phi + ((size_t)g * CHUNK_SZ + i) * D_DIM;
            for (int d = 0; d < D_DIM; d++) {
                if (k[d] < kmin[d]) kmin[d] = k[d];
                if (k[d] > kmax[d]) kmax[d] = k[d];
                if (fabsf(k[d]) > amax) amax = fabsf(k[d]);
                mean[d] += k[d];
            }
        }
        ck->scale = (amax > 0.0f) ? (amax / 127.0f) * (1.0f + 1e-6f) : 1.0f;
        float mmax = 0.0f;
        for (int d = 0; d < D_DIM; d++) {
            long lq = (long)floorf(kmin[d] / ck->scale), uq = (long)ceilf(kmax[d] / ck->scale);
            ck->L_q[d] = (int8_t)(lq < -127 ? -127 : (lq > 127 ? 127 : lq));
            ck->U_q[d] = (int8_t)(uq > 127 ? 127 : (uq < -127 ? -127 : uq));
            mean[d] *= (1.0f / CHUNK_SZ);
            if (fabsf(mean[d]) > mmax) mmax = fabsf(mean[d]);
        }
        ck->s_mu = (mmax > 0.0f) ? (mmax / 127.0f) * (1.0f + 1e-6f) : 1.0f;
        for (int d = 0; d < D_DIM; d++) {
            long v = lrintf(mean[d] / ck->s_mu);
            ck->mu_q[d] = (int8_t)(v > 127 ? 127 : (v < -127 ? -127 : v));
        }
        float r2 = 0.0f;
        for (uint32_t i = 0; i < CHUNK_SZ; i++) {
            const float *k = Phi + ((size_t)g * CHUNK_SZ + i) * D_DIM;
            float d2 = 0.0f;
            for (int d = 0; d < D_DIM; d++) { float df = k[d] - (float)ck->mu_q[d] * ck->s_mu; d2 += df * df; }
            if (d2 > r2) r2 = d2;
        }
        ck->radius = sqrtf(r2) * (1.0f + 1e-6f);
    }
    #pragma omp parallel for schedule(static)
    for (uint32_t p = 0; p < N_PAGES; p++) {
        OmpPage *pg = &pages[p];
        float kmin[D_DIM], kmax[D_DIM], mean[D_DIM] = {0};
        for (int d = 0; d < D_DIM; d++) { kmin[d] = FLT_MAX; kmax[d] = -FLT_MAX; }
        float amax = 0.0f;
        for (uint32_t i = 0; i < PAGE_SZ; i++) {
            const float *k = Phi + ((size_t)p * PAGE_SZ + i) * D_DIM;
            for (int d = 0; d < D_DIM; d++) {
                if (k[d] < kmin[d]) kmin[d] = k[d];
                if (k[d] > kmax[d]) kmax[d] = k[d];
                if (fabsf(k[d]) > amax) amax = fabsf(k[d]);
                mean[d] += k[d];
            }
        }
        pg->scale = (amax > 0.0f) ? (amax / 127.0f) * (1.0f + 1e-6f) : 1.0f;
        float mmax = 0.0f;
        for (int d = 0; d < D_DIM; d++) {
            long lq = (long)floorf(kmin[d] / pg->scale), uq = (long)ceilf(kmax[d] / pg->scale);
            pg->L_q[d] = (int8_t)(lq < -127 ? -127 : (lq > 127 ? 127 : lq));
            pg->U_q[d] = (int8_t)(uq > 127 ? 127 : (uq < -127 ? -127 : uq));
            mean[d] *= (1.0f / PAGE_SZ);
            if (fabsf(mean[d]) > mmax) mmax = fabsf(mean[d]);
        }
        pg->s_mu = (mmax > 0.0f) ? (mmax / 127.0f) * (1.0f + 1e-6f) : 1.0f;
        for (int d = 0; d < D_DIM; d++) {
            long v = lrintf(mean[d] / pg->s_mu);
            pg->mu_q[d] = (int8_t)(v > 127 ? 127 : (v < -127 ? -127 : v));
        }
        float r2 = 0.0f;
        for (uint32_t i = 0; i < PAGE_SZ; i++) {
            const float *k = Phi + ((size_t)p * PAGE_SZ + i) * D_DIM;
            float d2 = 0.0f;
            for (int d = 0; d < D_DIM; d++) { float df = k[d] - (float)pg->mu_q[d] * pg->s_mu; d2 += df * df; }
            if (d2 > r2) r2 = d2;
        }
        pg->radius = sqrtf(r2) * (1.0f + 1e-6f);
    }
}

typedef struct { float score; uint32_t page; } PageCand;

static uint32_t xeno_omp_argmax_abs(
    const float *r, const float *Phi, const OmpPage *pages, const OmpChunk *chunks,
    uint64_t *out_ck)
{
    float r_neg[D_DIM];
    for (int d = 0; d < D_DIM; d++) r_neg[d] = -r[d];
    OmpQuery qp, qm;
    prepare_omp_query(&qp, r);
    prepare_omp_query(&qm, r_neg);

    int nth = omp_get_max_threads();
    PageCand (*top8)[8] = calloc((size_t)nth, sizeof(*top8));
    for (int t = 0; t < nth; t++)
        for (int k = 0; k < 8; k++) { top8[t][k].score = -FLT_MAX; top8[t][k].page = 0; }

    float best_abs = -FLT_MAX;
    uint32_t best_id = 0;
    uint64_t ck_opened = 0;

    #pragma omp parallel reduction(+:ck_opened)
    {
        int tid = omp_get_thread_num();
        #pragma omp for schedule(static)
        for (uint32_t p = 0; p < N_PAGES; p++) {
            const OmpPage *pg = &pages[p];
            float ub = eval_abs_ub(&qp, &qm, pg->L_q, pg->U_q, pg->scale, pg->mu_q, pg->s_mu, pg->radius);
            if (ub > top8[tid][7].score) {
                int pos = 7;
                while (pos > 0 && ub > top8[tid][pos - 1].score) {
                    top8[tid][pos] = top8[tid][pos - 1]; pos--;
                }
                top8[tid][pos].score = ub; top8[tid][pos].page = p;
            }
        }

        #pragma omp single
        {
            PageCand gtop[8];
            for (int k = 0; k < 8; k++) { gtop[k].score = -FLT_MAX; gtop[k].page = 0; }
            for (int t = 0; t < nth; t++) {
                for (int k = 0; k < 8; k++) {
                    if (top8[t][k].score > gtop[7].score) {
                        int pos = 7;
                        while (pos > 0 && top8[t][k].score > gtop[pos - 1].score) {
                            gtop[pos] = gtop[pos - 1]; pos--;
                        }
                        gtop[pos] = top8[t][k];
                    }
                }
            }
            for (int k = 0; k < 8; k++) {
                if (gtop[k].score == -FLT_MAX) continue;
                uint32_t base = gtop[k].page * PAGE_SZ;
                for (uint32_t i = 0; i < PAGE_SZ; i++) {
                    float v = fabsf(dot64_fp32(r, Phi + (size_t)(base + i) * D_DIM));
                    if (v > best_abs) { best_abs = v; best_id = base + i; }
                }
            }
        }

        float t_best = best_abs;
        uint32_t t_id = best_id;
        #pragma omp for schedule(dynamic, 16)
        for (uint32_t p = 0; p < N_PAGES; p++) {
            const OmpPage *pg = &pages[p];
            float ub = eval_abs_ub(&qp, &qm, pg->L_q, pg->U_q, pg->scale, pg->mu_q, pg->s_mu, pg->radius);
            if (ub <= t_best) continue;
            for (uint32_t cr = 0; cr < 16; cr++) {
                uint32_t g = p * 16 + cr;
                const OmpChunk *ck = &chunks[g];
                float ub_c = eval_abs_ub(&qp, &qm, ck->L_q, ck->U_q, ck->scale, ck->mu_q, ck->s_mu, ck->radius);
                if (ub_c <= t_best) continue;
                ck_opened++;
                uint32_t base = g * CHUNK_SZ;
                for (uint32_t i = 0; i < CHUNK_SZ; i++) {
                    float v = fabsf(dot64_fp32(r, Phi + (size_t)(base + i) * D_DIM));
                    if (v > t_best) { t_best = v; t_id = base + i; }
                }
            }
        }
        #pragma omp critical
        {
            if (t_best > best_abs) { best_abs = t_best; best_id = t_id; }
        }
    }
    free(top8);
    *out_ck += ck_opened;
    return best_id;
}

static uint32_t rng_s = 0x77771234u;
static float randf_sym(void) {
    rng_s = rng_s * 1664525u + 1013904223u;
    return ((float)(rng_s >> 8) / 16777216.0f) * 2.0f - 1.0f;
}

int main(void) {
    float *Phi = aligned_alloc64((size_t)N_TOK * D_DIM * sizeof(float));
    OmpPage *pages = aligned_alloc64((size_t)N_PAGES * sizeof(OmpPage));
    OmpChunk *chunks = aligned_alloc64((size_t)N_CHUNKS * sizeof(OmpChunk));

    /* Gabor time-frequency overcomplete dictionary (16,384x) */
    for (uint32_t t = 0; t < N_TOK; t++) {
        float *a = Phi + (size_t)t * D_DIM;
        float center = (float)(t >> 10) * (64.0f / 1024.0f);
        float freq   = 0.05f + (float)((t >> 4) & 63u) * 0.045f;
        float width  = 2.2f + (float)(t & 15u) * 0.4f;
        float phase  = (float)(t & 7u) * 0.3927f;
        float n2 = 0.0f;
        for (int d = 0; d < D_DIM; d++) {
            float u = ((float)d - center) / width;
            float val = expf(-0.5f * u * u) * cosf(freq * ((float)d - center) + phase);
            a[d] = val;
            n2 += val * val;
        }
        float inv = 1.0f / sqrtf(n2);
        for (int d = 0; d < D_DIM; d++) a[d] *= inv;
    }

    /* y = exact 8-sparse combination */
    const int K_SPARSE = 8;
    uint32_t true_idx[8] = { 12345u, 118902u, 274511u, 412008u, 559123u, 701999u, 864210u, 991044u };
    float true_coef[8]   = { 3.5f, -2.8f, 4.1f, -1.9f, 2.6f, -3.3f, 2.2f, -2.4f };
    float y[D_DIM] = {0};
    for (int k = 0; k < K_SPARSE; k++)
        for (int d = 0; d < D_DIM; d++)
            y[d] += true_coef[k] * Phi[(size_t)true_idx[k] * D_DIM + d];

    double tb = now_ms();
    build_omp_index(Phi, pages, chunks);
    printf("XENO-OMP Build (64 x %u Gabor Dictionary): %.2f ms\n", N_TOK, now_ms() - tb);

    float r[D_DIM], Q_ortho[8][D_DIM];
    memcpy(r, y, sizeof(y));
    uint32_t rec_idx[8];
    uint64_t total_ck = 0;

    double t_xp = now_ms();
    for (int step = 0; step < K_SPARSE; step++) {
        uint32_t id = xeno_omp_argmax_abs(r, Phi, pages, chunks, &total_ck);
        rec_idx[step] = id;
        float qv[D_DIM];
        memcpy(qv, Phi + (size_t)id * D_DIM, sizeof(qv));
        for (int j = 0; j < step; j++) {
            float proj = fp32_dot_64(qv, Q_ortho[j]);
            for (int d = 0; d < D_DIM; d++) qv[d] -= proj * Q_ortho[j][d];
        }
        float nrm = sqrtf(fp32_dot_64(qv, qv));
        for (int d = 0; d < D_DIM; d++) Q_ortho[step][d] = qv[d] / nrm;
        float pr = fp32_dot_64(r, Q_ortho[step]);
        for (int d = 0; d < D_DIM; d++) r[d] -= pr * Q_ortho[step][d];
    }
    double dt_xp = now_ms() - t_xp;
    float res_norm = sqrtf(fp32_dot_64(r, r));

    float r_bf[D_DIM], Q_bf[8][D_DIM];
    memcpy(r_bf, y, sizeof(y));
    uint32_t bf_idx[8];
    double t_bf = now_ms();
    for (int step = 0; step < K_SPARSE; step++) {
        float best_v = -FLT_MAX; uint32_t bid = 0;
        #pragma omp parallel
        {
            float lv = -FLT_MAX; uint32_t li = 0;
            #pragma omp for schedule(static)
            for (uint32_t t = 0; t < N_TOK; t++) {
                float v = fabsf(fp32_dot_64(r_bf, Phi + (size_t)t * D_DIM));
                if (v > lv) { lv = v; li = t; }
            }
            #pragma omp critical
            { if (lv > best_v) { best_v = lv; bid = li; } }
        }
        bf_idx[step] = bid;
        float qv[D_DIM];
        memcpy(qv, Phi + (size_t)bid * D_DIM, sizeof(qv));
        for (int j = 0; j < step; j++) {
            float proj = fp32_dot_64(qv, Q_bf[j]);
            for (int d = 0; d < D_DIM; d++) qv[d] -= proj * Q_bf[j][d];
        }
        float nrm = sqrtf(fp32_dot_64(qv, qv));
        for (int d = 0; d < D_DIM; d++) Q_bf[step][d] = qv[d] / nrm;
        float pr = fp32_dot_64(r_bf, Q_bf[step]);
        for (int d = 0; d < D_DIM; d++) r_bf[d] -= pr * Q_bf[step][d];
    }
    double dt_bf = now_ms() - t_bf;

    int match_true = 0, match_bf = 0;
    for (int i = 0; i < K_SPARSE; i++) {
        for (int j = 0; j < K_SPARSE; j++) {
            if (rec_idx[i] == true_idx[j]) match_true++;
            if (rec_idx[i] == bf_idx[j]) match_bf++;
        }
    }
    printf("XPv4 idx:");
    for (int i = 0; i < K_SPARSE; i++) printf(" %u", rec_idx[i]);
    printf("\nBF   idx:");
    for (int i = 0; i < K_SPARSE; i++) printf(" %u", bf_idx[i]);
    printf("\n");
    printf("[XENO-OMP 8-Sparse / 1M Atoms] XPv4: %.3f ms (ck=%llu/%llu=%.4f%%) vs BF: %.2f ms -> %.1fx | Support=%d/8 Exact, BF-Match=%d/8, ||r||_2=%.2e\n",
           dt_xp, (unsigned long long)total_ck, (8ULL * N_CHUNKS),
           100.0 * (double)total_ck / (double)(8ULL * N_CHUNKS),
           dt_bf, dt_bf / dt_xp, match_true, match_bf, res_norm);

    free(Phi); free(pages); free(chunks);
    return (match_bf == K_SPARSE) ? 0 : 1;
}
