// t_print -- nn_print / nn_printf through the emulator's console address
// (docs/design/console.md). Prints fixed edge cases, then PRINT_COUNT rows of
// random values read from data.bin. run_nn_tests.py formats the same values
// with Python's % operator and compares the text the program printed.
// Writes no memory: the driver only checks that its guard stays intact.
#include <stdint.h>
#include "nn.h"
#include "data.h"

extern uint8_t nn_data[];

int main(void) {
    nn_print("hello, console\n");
    nn_print("");
    nn_printf("no conversions\n");
    nn_printf("%d %d %d %d %d %i\n", 0, 1, -1, INT32_MAX, INT32_MIN, -7);
    nn_printf("%u %u %x %x %X\n", 0u, UINT32_MAX, 0u, 0xdeadbeefu, 0xdeadbeefu);
    nn_printf("[%5d] [%-5d] [%05d] [%5d] [%05d] [%-05d]\n", 42, 42, 42, -42, -42, -42);
    nn_printf("[%3d] [%08x] [%2x] [%1d]\n", 123456, 0xbeefu, 0xabcdefu, 0);
    nn_printf("[%s] [%8s] [%-8s] [%s]\n", "abc", "abc", "abc", "");
    nn_printf("[%c%c%c] 100%%\n", 'x', 'y', 'z');
    nn_printf("%lld %lld %lld %llu %llu\n", (long long)0, (long long)-1, (long long)INT64_MIN,
              (unsigned long long)UINT64_MAX, 4294967296ull);
    nn_printf("[%20llu] [%-20lld] [%020lld] [%llx]\n", 1234567890123ull, -1234567890123ll,
              -1234567890123ll, 0xfedcba9876543210ull);
    nn_printf("%ld %lu %lx\n", -5l, 5ul, 255ul);

    const int32_t*  s32 = (const int32_t*)(nn_data + S32_OFF);
    const uint32_t* u32 = (const uint32_t*)(nn_data + U32_OFF);
    const int64_t*  s64 = (const int64_t*)(nn_data + S64_OFF);
    const uint64_t* u64 = (const uint64_t*)(nn_data + U64_OFF);
    for (uint32_t i = 0; i < PRINT_COUNT; i++)
        nn_printf("%u: %d %u %x %lld %llu [%12d] [%-12lld]\n", i, s32[i], u32[i], u32[i],
                  (long long)s64[i], (unsigned long long)u64[i], s32[i], (long long)s64[i]);
    return 0;
}
