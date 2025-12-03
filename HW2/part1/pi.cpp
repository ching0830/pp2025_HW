#include <pthread.h>
#include <immintrin.h>
#include <cstdlib>
#include <cstdio>
#include <cstdint>

long thread_count;
long long n;
double global_sum = 0.0;
pthread_mutex_t mutex;

inline __m256i xorshift32x8(__m256i s) {
    __m256i t;
    t = _mm256_slli_epi32(s, 13);
    s = _mm256_xor_si256(s, t);
    t = _mm256_srli_epi32(s, 17);
    s = _mm256_xor_si256(s, t);
    t = _mm256_slli_epi32(s, 5);
    s = _mm256_xor_si256(s, t);
    return s;
}

void* Thread_sum(void* arg) {
    long tid = (long)arg;
    long long base_n = n / thread_count;
    long long my_n = (tid == thread_count - 1) ? n - base_n * (thread_count - 1) : base_n;
    double number_in_circle = 0.0;

    __m256i state1 = _mm256_set_epi32(123456789+tid*97, 362437+tid*193, 521288629+tid*389, 88675123+tid*587,
                                      5783321+tid*997, 6615241+tid*1597, 362436069+tid*2609, 1234567+tid*4001);
    __m256i state2 = _mm256_set_epi32(987654321+tid*5003, 192837465+tid*6007, 314159265+tid*7001, 271828182+tid*8009,
                                      141421356+tid*9001, 173205080+tid*10007, 223606797+tid*12011, 244948974+tid*13001);

    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d scale = _mm256_set1_pd(2.0 / (double)UINT32_MAX);
    const __m256d offset = _mm256_set1_pd(1.0);

    long long iters = my_n / 8;
    for (long long i = 0; i < iters; ++i) {
        state1 = xorshift32x8(state1);
        state2 = xorshift32x8(state2);

        __m128i lo_x = _mm256_castsi256_si128(state1);
        __m128i lo_y = _mm256_castsi256_si128(state2);
        __m256d x_lo = _mm256_fmsub_pd(_mm256_cvtepi32_pd(lo_x), scale, offset);
        __m256d y_lo = _mm256_fmsub_pd(_mm256_cvtepi32_pd(lo_y), scale, offset);
        __m256d r2_lo = _mm256_fmadd_pd(x_lo, x_lo, _mm256_mul_pd(y_lo, y_lo));
        number_in_circle += __builtin_popcount(_mm256_movemask_pd(_mm256_cmp_pd(r2_lo, one, _CMP_LE_OQ)));

        __m128i hi_x = _mm256_extracti128_si256(state1, 1);
        __m128i hi_y = _mm256_extracti128_si256(state2, 1);
        __m256d x_hi = _mm256_fmsub_pd(_mm256_cvtepi32_pd(hi_x), scale, offset);
        __m256d y_hi = _mm256_fmsub_pd(_mm256_cvtepi32_pd(hi_y), scale, offset);
        __m256d r2_hi = _mm256_fmadd_pd(x_hi, x_hi, _mm256_mul_pd(y_hi, y_hi));
        number_in_circle += __builtin_popcount(_mm256_movemask_pd(_mm256_cmp_pd(r2_hi, one, _CMP_LE_OQ)));
    }

    uint32_t s = 2463534242u + tid * 741103597u;
    for (long long r = iters * 8; r < my_n; ++r) {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        double x = (2.0 * (double)s / (double)UINT32_MAX) - 1.0;
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        double y = (2.0 * (double)s / (double)UINT32_MAX) - 1.0;
        if (x * x + y * y <= 1.0) number_in_circle++;
    }

    pthread_mutex_lock(&mutex);
    global_sum += number_in_circle;
    pthread_mutex_unlock(&mutex);
    return NULL;
}

int main(int argc, char* argv[]) {
    thread_count = strtol(argv[1], NULL, 10);
    n = strtoll(argv[2], NULL, 10);

    pthread_t* threads = (pthread_t*)malloc(thread_count * sizeof(pthread_t));
    pthread_mutex_init(&mutex, NULL);

    for (long t = 0; t < thread_count; ++t)
        pthread_create(&threads[t], NULL, Thread_sum, (void*)t);
    for (long t = 0; t < thread_count; ++t)
        pthread_join(threads[t], NULL);

    double pi_estimate = 16.0 * global_sum / (double)n;
    printf("%.15lf\n", pi_estimate);

    pthread_mutex_destroy(&mutex);
    free(threads);
    return 0;
}
