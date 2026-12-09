// Unit test for the Workforce: how a Work launch's N items are split into
// blocks (docs/CUDA/work_launch_plan.md section 5).
// Build/run:  make -C 32I run-workforce-test
#include <cstdio>
#include <cstdint>
#include "../../include/Workforce.h"

static int failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { failures++; std::printf("FAIL: "); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

// One row of the spec's table: (N, nsm, tpsm) -> (B, nb, last block).
struct Case { uint32_t n, nsm, tpsm, b, nb, last_first, last_count; };

static void check_case(const Case& c) {
    Workforce wf(c.n, c.nsm, c.tpsm);
    CHECK(wf.block_size() == c.b, "N=%u nsm=%u tpsm=%u: B %u, want %u", c.n, c.nsm, c.tpsm, wf.block_size(), c.b);
    CHECK(wf.num_blocks() == c.nb, "N=%u nsm=%u tpsm=%u: nb %u, want %u", c.n, c.nsm, c.tpsm, wf.num_blocks(), c.nb);
    if (c.nb > 0 && wf.num_blocks() == c.nb) {
        WorkBlock last = wf.block(c.nb - 1);
        CHECK(last.first == c.last_first && last.count == c.last_count,
              "N=%u nsm=%u tpsm=%u: last block {%u,%u}, want {%u,%u}",
              c.n, c.nsm, c.tpsm, last.first, last.count, c.last_first, c.last_count);
    }
}

// Every N in 1..max_n: the blocks cover 0..N-1 exactly once, in order, all of
// size B except the last, and B is whole warps (or one SM's capacity).
static void check_sweep(uint32_t nsm, uint32_t tpsm, uint32_t max_n) {
    for (uint32_t n = 1; n <= max_n; n++) {
        Workforce wf(n, nsm, tpsm);
        uint32_t b = wf.block_size();
        uint32_t nb = wf.num_blocks();
        if (b == 0 || b > tpsm || (b % 32 != 0 && b != tpsm)) {
            CHECK(false, "N=%u nsm=%u tpsm=%u: bad B %u", n, nsm, tpsm, b);
            continue;
        }
        uint32_t next = 0;
        bool ok = nb > 0;
        for (uint32_t k = 0; k < nb && ok; k++) {
            WorkBlock blk = wf.block(k);
            if (blk.first != next || blk.count == 0 || blk.count > b) ok = false;
            if (k + 1 < nb && blk.count != b) ok = false;
            next = blk.first + blk.count;
        }
        CHECK(ok && next == n, "N=%u nsm=%u tpsm=%u: blocks don't tile 0..N-1 (B %u, nb %u)", n, nsm, tpsm, b, nb);
    }
}

int main() {
    const Case table[] = {
        {1,    4, 128, 32,  1,  0,   1},
        {33,   4, 128, 32,  2,  32,  1},
        {256,  4, 128, 64,  4,  192, 64},
        {1000, 4, 128, 128, 8,  896, 104},
        {1000, 2, 64,  64,  16, 960, 40},
        {100,  4, 128, 32,  4,  96,  4},
        {10,   4, 128, 32,  1,  0,   10},
        {5,    1, 256, 32,  1,  0,   5},
        {0,    4, 128, 0,   0,  0,   0},
        // N near 2^32: no wrap in ceil(N/nsm), nb or the last block.
        {0xFFFFFFFFu, 4, 128, 128, 33554432u, 0xFFFFFF80u, 127},
    };
    for (const Case& c : table) check_case(c);

    const uint32_t sms[] = {1, 2, 3, 4, 8};
    const uint32_t tps[] = {64, 128, 256};
    for (uint32_t s : sms)
        for (uint32_t t : tps)
            check_sweep(s, t, 2000);

    if (failures == 0) std::printf("ALL WORKFORCE TESTS PASSED\n");
    else std::printf("%d WORKFORCE CHECKS FAILED\n", failures);
    return failures == 0 ? 0 : 1;
}
