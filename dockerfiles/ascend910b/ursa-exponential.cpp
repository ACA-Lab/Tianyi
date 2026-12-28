#include <cstdint>
#include <immintrin.h>
#include <initializer_list>

using Vec = __m512i;

static inline Vec broadcast(uint32_t bits) {
    return _mm512_set1_epi32(bits);
}

static inline __m512 as_float(uint32_t bits) {
    return _mm512_castsi512_ps(broadcast(bits));
}

// AVX-512 multiplies the even lanes into 64-bit products.
static inline Vec multiply_high(Vec words, Vec factor) {
    Vec even = _mm512_srli_epi64(_mm512_mul_epu32(words, factor), 32);
    Vec odd = _mm512_mul_epu32(_mm512_srli_epi64(words, 32), factor);
    return _mm512_mask_blend_epi32(0xAAAA, even, odd);
}

// Reduce u to (1 + y) * 2^n, then approximate -log(u) with FP32 FMAs.
static inline __m512 exponential(Vec words) {
    __m512 u = _mm512_fmadd_ps(_mm512_cvtepu32_ps(words), _mm512_set1_ps(0x1p-32f),
                               _mm512_set1_ps(0x1p-33f));
    Vec bits = _mm512_castps_si512(u);
    Vec exponent = _mm512_and_si512(_mm512_sub_epi32(bits, broadcast(0x3f2aaaab)),
                                    broadcast(0xff800000));
    __m512 n = _mm512_cvtepi32_ps(_mm512_srai_epi32(exponent, 23));
    __m512 base = _mm512_castsi512_ps(_mm512_sub_epi32(bits, exponent));
    __m512 y = _mm512_sub_ps(base, _mm512_set1_ps(1.f));
    __m512 p = as_float(0xbe055027);
    for (uint32_t coefficient : {0x3e1039f6u, 0xbdf8cdccu, 0x3e0f2955u, 0xbe2ad8b9u,
                                 0x3e4ced0bu, 0xbe7fff22u, 0x3eaaaa78u, 0xbf000000u}) {
        p = _mm512_fmadd_ps(p, y, as_float(coefficient));
    }
    __m512 log_u = _mm512_fmadd_ps(n, as_float(0x3f317218),
                                   _mm512_fmadd_ps(_mm512_mul_ps(p, y), y, y));
    return _mm512_max_ps(_mm512_set1_ps(0x1p-24f), _mm512_sub_ps(_mm512_setzero_ps(), log_u));
}

// One Philox4x32-10 subsequence per CUDA thread. Each row has 64,000 categories.
extern "C" void draw(uint16_t *output, uint64_t seed, uint64_t offset,
                     uint32_t count, uint32_t stride) {
    const Vec left = broadcast(0xd2511f53), right = broadcast(0xcd9e8d57);
    const Vec lanes = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const uint32_t calls = (count + 4 * stride - 1) / (4 * stride);
#pragma omp parallel for schedule(static) num_threads(4)
    for (uint32_t i = 0; i < stride * calls; i += 16) {
        uint32_t block = i / stride, thread = i % stride;
        uint64_t counter = offset / 4 + block;
        Vec x = broadcast(counter), y = broadcast(counter >> 32);
        Vec z = _mm512_add_epi32(broadcast(thread), lanes), w = broadcast(0);
        uint32_t low = seed, high = seed >> 32;
        for (int round = 0; round < 10; ++round) {
            Vec next_x = _mm512_ternarylogic_epi32(multiply_high(z, right), y, broadcast(low), 0x96);
            Vec next_z = _mm512_ternarylogic_epi32(multiply_high(x, left), w, broadcast(high), 0x96);
            y = _mm512_mullo_epi32(z, right);
            w = _mm512_mullo_epi32(x, left);
            x = next_x;
            z = next_z;
            low += 0x9e3779b9;
            high += 0xbb67ae85;
        }
        uint32_t pos = block * 4 * stride + thread;
        for (Vec words : {x, y, z, w}) {
            if (pos >= count) break;
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(output + pos),
                                _mm512_cvtps_ph(exponential(words), 0));
            pos += stride;
        }
    }
}
