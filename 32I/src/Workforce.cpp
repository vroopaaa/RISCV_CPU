#include "../include/Workforce.h"

// Warp width the block size is rounded to (SIMTCore::THREADS_PER_WARP). Kept
// local so Workforce depends on nothing but its three numbers.
static constexpr uint64_t WARP = 32;

// ceil(a / b) for b > 0, in 64 bits so N near 2^32 can't wrap.
static uint64_t ceil_div(uint64_t a, uint64_t b) {
    return (a + b - 1) / b;
}

Workforce::Workforce(uint32_t num_items, uint32_t num_sms, uint32_t threads_per_sm)
    : total_items(num_items), items_per_block(0), block_count(0) {
    if (num_items == 0 || num_sms == 0 || threads_per_sm == 0) return;
    uint64_t per_sm         = ceil_div(num_items, num_sms);    // items each SM would get
    uint64_t per_sm_rounded = ceil_div(per_sm, WARP) * WARP;   // threads: a multiple of 32
    uint64_t size = (per_sm_rounded < threads_per_sm) ? per_sm_rounded : threads_per_sm; // fit one SM
    items_per_block = (uint32_t)size;
    block_count     = (uint32_t)ceil_div(num_items, size);
}

WorkBlock Workforce::block(uint32_t k) const {
    uint64_t first = (uint64_t)k * items_per_block;
    uint64_t left  = (uint64_t)total_items - first;       // items from this block on
    WorkBlock blk;
    blk.first = (uint32_t)first;
    blk.count = (uint32_t)((left < items_per_block) ? left : items_per_block);
    return blk;
}
