// Bit-exact emulation of the x86 RCPPS and RSQRTPS estimates, as implemented by Intel CPUs.
//
// The architecture only bounds the error of these instructions (1.5 * 2^-12); each vendor picks its own table, so AMD
// CPUs give slightly different values. The tables in x86_estimate_tables.h were read from an Intel i7-11700K, and
// check_estimates.c compares this file with the real instructions for all 2^32 inputs.
#pragma once
#include <stdint.h>

#include "x86_estimate_tables.h"

static inline uint32_t x86_rcp_bits(uint32_t u)
{
	const uint32_t sign = u & 0x80000000u, exponent = (u >> 23) & 255u, mantissa = u & 0x7fffffu;
	if(exponent == 0) // zero, or a denormal, which the instruction reads as zero
		return sign | 0x7f800000u;
	if(exponent == 255)
		return mantissa ? u | 0x400000u : sign;
	const int32_t result = (int32_t)(((uint32_t)x86RcpTable[mantissa >> 12]) << 11) - (((int32_t)exponent - 127) * (1 << 23));
	return result < 0x800000 ? sign : sign | (uint32_t)result; // too small results become zero
}

static inline uint32_t x86_rsqrt_bits(uint32_t u)
{
	const uint32_t sign = u & 0x80000000u, exponent = (u >> 23) & 255u, mantissa = u & 0x7fffffu;
	if(exponent == 0)
		return sign | 0x7f800000u;
	if(exponent == 255 && mantissa)
		return u | 0x400000u;
	if(sign)
		return 0xffc00000u;
	if(exponent == 255)
		return 0;
	const uint32_t odd = (exponent & 1u) ? 0u : 1u; // the value is m * 2^(2k + odd) with 1 <= m < 2
	const int32_t k = ((int32_t)exponent - 127 - (int32_t)odd) / 2;
	return (uint32_t)((int32_t)(((uint32_t)x86RsqrtTable[odd][mantissa >> 13]) << 11) - k * (1 << 23));
}
