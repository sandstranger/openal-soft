
#include "config.h"
#include "config_simd.h"

#include "opthelper_macros.hpp"

#ifdef HAVE_INTRIN_H
#include <intrin.h>
#endif
#if HAVE_SSE_INTRINSICS
#include <emmintrin.h>
#elif HAVE_SSE
#include <xmmintrin.h>
#endif

#include <cstdint>

/* ARM: the FZ bit (24) of FPCR (AArch64) or FPSCR (AArch32 VFP) flushes denormals to zero, as the SSE flags do. The
 * mixer's recursive filters (the reverb's T60 and band filters, the all-passes) ring down into denormals in every
 * tail, and ARMv7's NEON flushes them anyway while its VFP does not: with FZ the scalar and vector paths agree.
 */
#if defined(__GNUC__) && (defined(__aarch64__) || (defined(__arm__) && defined(__ARM_FP)))
#define ALSOFT_ARM_FTZ 1
#else
#define ALSOFT_ARM_FTZ 0
#endif

#if HAVE_SSE && !defined(_MM_DENORMALS_ZERO_MASK)
/* Some headers seem to be missing these? */
#define _MM_DENORMALS_ZERO_MASK 0x0040u  /* NOLINT(*-reserved-identifier) */
#define _MM_DENORMALS_ZERO_ON 0x0040u  /* NOLINT(*-reserved-identifier) */
#endif

#if HAVE_CXXMODULES
import core.fpu_ctrl;
#else
#include "core/fpu_ctrl.hpp"
#endif

#if !HAVE_SSE_INTRINSICS && HAVE_SSE
#if HAVE_CXXMODULES
import core.cpu_caps;
#else
#include "core/cpu_caps.hpp"
#endif
#endif

namespace {

#if defined(__GNUC__) && (defined(__i386__) || defined(__x86_64__))
[[gnu::target("sse")]]
#endif
[[maybe_unused, nodiscard]]
auto disable_denormals() -> unsigned
{
#if HAVE_SSE_INTRINSICS && !defined(__powerpc64__)
    const auto state = _mm_getcsr();
    auto sseState = state;
    sseState &= ~(_MM_FLUSH_ZERO_MASK | _MM_DENORMALS_ZERO_MASK);
    sseState |= _MM_FLUSH_ZERO_ON | _MM_DENORMALS_ZERO_ON;
    _mm_setcsr(sseState);
    return state;

#elif HAVE_SSE && !defined(__powerpc64__)

    const auto state = _mm_getcsr();
    auto sseState = state;
    sseState &= ~_MM_FLUSH_ZERO_MASK;
    sseState |= _MM_FLUSH_ZERO_ON;
    if(CPUCapFlags.test(CPUCap::SSE2))
    {
        sseState &= ~_MM_DENORMALS_ZERO_MASK;
        sseState |= _MM_DENORMALS_ZERO_ON;
    }
    _mm_setcsr(sseState);
    return state;

#elif ALSOFT_ARM_FTZ && defined(__aarch64__)

    auto fpcr = std::uint64_t{};
    __asm__ __volatile__("mrs %0, fpcr" : "=r"(fpcr));
    __asm__ __volatile__("msr fpcr, %0" : : "r"(fpcr | (std::uint64_t{1} << 24)));
    /* (FPCR's defined bits are all in its low 32) */
    return static_cast<unsigned>(fpcr);

#elif ALSOFT_ARM_FTZ

    auto fpscr = 0u;
    __asm__ __volatile__("vmrs %0, fpscr" : "=r"(fpscr));
    __asm__ __volatile__("vmsr fpscr, %0" : : "r"(fpscr | (1u << 24)));
    return fpscr;

#else

    return 0u;
#endif
}

#if defined(__GNUC__) && (defined(__i386__) || defined(__x86_64__))
[[gnu::target("sse")]]
#endif
[[maybe_unused]]
auto reset_fpu(unsigned const state [[maybe_unused]]) -> void
{
#if (HAVE_SSE_INTRINSICS || HAVE_SSE) && !defined(__powerpc64__)
    _mm_setcsr(state);
#elif ALSOFT_ARM_FTZ && defined(__aarch64__)
    __asm__ __volatile__("msr fpcr, %0" : : "r"(std::uint64_t{state}));
#elif ALSOFT_ARM_FTZ
    __asm__ __volatile__("vmsr fpscr, %0" : : "r"(state));
#endif
}

} // namespace


auto FPUCtl::Set() noexcept NONBLOCKING -> unsigned
{
#if HAVE_SSE_INTRINSICS || ALSOFT_ARM_FTZ
    return disable_denormals();

#else

#if HAVE_SSE
    if(CPUCapFlags.test(CPUCap::SSE))
        return disable_denormals();
#endif
    return 0u;
#endif
}

auto FPUCtl::Reset(unsigned const state [[maybe_unused]]) noexcept NONBLOCKING -> void
{
#if HAVE_SSE_INTRINSICS || ALSOFT_ARM_FTZ
    reset_fpu(state);
#elif HAVE_SSE
    if(CPUCapFlags.test(CPUCap::SSE))
        reset_fpu(state);
#endif
}
