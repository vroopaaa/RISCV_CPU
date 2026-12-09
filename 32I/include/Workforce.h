#ifndef WORKFORCE_H
#define WORKFORCE_H

#include <cstdint>

// Workforce -- splits one Work launch ("do item i for i = 0..N-1") into blocks
// from the hardware config. It only plans; GridLauncher runs the blocks.
// See docs/CUDA/work_launch_plan.md section 5.
//
//   B  = min(threads_per_sm, roundup32(ceil(N / num_sms)))   threads per block
//   nb = ceil(N / B)                                         number of blocks
//   block k = { first = k*B, count = B }, the last one gets what is left.
//
// Big N gives full blocks (one SM's capacity); small N gives blocks just big
// enough that every SM gets one, in whole warps. Blocks are computed from k
// on the fly, like a hardware block counter -- no list is stored.

struct WorkBlock {
    uint32_t first;   // first item of the block
    uint32_t count;   // items in the block, 1..B
};

class Workforce {
    public:
        // threads_per_sm: the threads one SM holds (SIMTCore::MAX_THREADS_PER_BLOCK),
        // a multiple of 32. num_items == 0 gives no blocks.
        Workforce(uint32_t num_items, uint32_t num_sms, uint32_t threads_per_sm);

        uint32_t  block_size() const { return items_per_block; } // B; 0 when there are no items
        uint32_t  num_blocks() const { return block_count; }     // nb; 0 when there are no items
        WorkBlock block(uint32_t k) const;            // k < num_blocks()

    private:
        uint32_t total_items;      // N
        uint32_t items_per_block;  // B (threads per block); the last block may hold fewer
        uint32_t block_count;      // nb
};

#endif // WORKFORCE_H
