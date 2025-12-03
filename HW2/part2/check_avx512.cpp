#include <cpuid.h>
#include <cstdio>

void check_avx512_support() {
    unsigned int eax, ebx, ecx, edx;

    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) {
        printf("CPUID(7,0) not supported.\n");
        return;
    }

    bool avx512f  = ebx & (1 << 16);
    bool avx512dq = ebx & (1 << 17);
    bool avx512ifma = ebx & (1 << 21);
    bool avx512pf = ebx & (1 << 26);
    bool avx512er = ebx & (1 << 27);
    bool avx512cd = ebx & (1 << 28);
    bool avx512bw = ebx & (1 << 30);
    bool avx512vl = ebx & (1 << 31);

    printf("🔍 AVX512 feature detection:\n");
    printf("  AVX512F   : %s\n",  avx512f  ? "✅ supported" : "❌ not supported");
    printf("  AVX512DQ  : %s\n",  avx512dq ? "✅ supported" : "❌ not supported");
    printf("  AVX512IFMA: %s\n",  avx512ifma ? "✅ supported" : "❌ not supported");
    printf("  AVX512PF  : %s\n",  avx512pf ? "✅ supported" : "❌ not supported");
    printf("  AVX512ER  : %s\n",  avx512er ? "✅ supported" : "❌ not supported");
    printf("  AVX512CD  : %s\n",  avx512cd ? "✅ supported" : "❌ not supported");
    printf("  AVX512BW  : %s\n",  avx512bw ? "✅ supported" : "❌ not supported");
    printf("  AVX512VL  : %s\n",  avx512vl ? "✅ supported" : "❌ not supported");

    if (avx512f)
        printf("\n✅ Basic AVX512F instructions available.\n");
    else
        printf("\n⚠️  AVX512F not supported — AVX512 instructions will crash.\n");
}

int main() {
    check_avx512_support();
    return 0;
}
