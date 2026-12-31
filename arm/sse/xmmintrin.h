// Stands in for the compiler's SSE headers when PhysX is built on aarch64. sse2neon maps each intrinsic to NEON; the
// reciprocal estimates are replaced so that they return the same bits as an Intel CPU.
#pragma once

#define SSE2NEON_PRECISE_MINMAX 1
#define SSE2NEON_PRECISE_DIV 1
#define SSE2NEON_PRECISE_SQRT 1
#define SSE2NEON_PRECISE_DP 1
#include <sse2neon.h>

#include "x86_estimates.h"

static inline __m128 x86_rcp_ps(__m128 a)
{
	uint32_t v[4];
	vst1q_u32(v, vreinterpretq_u32_m128(a));
	for(int i = 0; i < 4; ++i)
		v[i] = x86_rcp_bits(v[i]);
	return vreinterpretq_m128_u32(vld1q_u32(v));
}

static inline __m128 x86_rsqrt_ps(__m128 a)
{
	uint32_t v[4];
	vst1q_u32(v, vreinterpretq_u32_m128(a));
	for(int i = 0; i < 4; ++i)
		v[i] = x86_rsqrt_bits(v[i]);
	return vreinterpretq_m128_u32(vld1q_u32(v));
}

static inline __m128 x86_rcp_ss(__m128 a)
{
	const uint32x4_t u = vreinterpretq_u32_m128(a);
	return vreinterpretq_m128_u32(vsetq_lane_u32(x86_rcp_bits(vgetq_lane_u32(u, 0)), u, 0));
}

static inline __m128 x86_rsqrt_ss(__m128 a)
{
	const uint32x4_t u = vreinterpretq_u32_m128(a);
	return vreinterpretq_m128_u32(vsetq_lane_u32(x86_rsqrt_bits(vgetq_lane_u32(u, 0)), u, 0));
}

#define _mm_rcp_ps x86_rcp_ps
#define _mm_rcp_ss x86_rcp_ss
#define _mm_rsqrt_ps x86_rsqrt_ps
#define _mm_rsqrt_ss x86_rsqrt_ss
