#ifndef GRIDLAUNCHER_H
#define GRIDLAUNCHER_H

#include <cstdint>
#include <vector>
#include "memory.h"
#include "SIMT.h"
#include "CPU.h"
#include "Workforce.h"

// Grid launcher -- see docs/CUDA/grid_launch_plan.md, section 5.2.
// Number of SMs, settable at build time with -DGPU_NUM_SMS=<n> (the macro has
// its own name: -DNUM_SMS would rewrite this declaration itself).
#ifndef GPU_NUM_SMS
#define GPU_NUM_SMS 4
#endif
static constexpr uint32_t NUM_SMS    = GPU_NUM_SMS; // Number of Streaming Multiprocessors (SMs) in the GPU
static_assert(NUM_SMS >= 1, "GPU_NUM_SMS must be at least 1");
static constexpr uint32_t MAX_BLOCKS = 65535; // Maximum number of blocks that can be launched (16-bit LAUNCH field)
// Threads per block are capped by SIMTCore::MAX_THREADS_PER_BLOCK (a block must fit one SM's warp slots).

class GridLauncher {
    public:
        // host_stack_reserve is owned by the host CPU (CPU::HOST_STACK_RESERVE):
        // the top host_stack_reserve bytes of RAM are left to the host's stack,
        // and the device stacks are carved top-down from just below them. RAM too
        // small for the reserve plus every SM's stacks is reported here and every
        // launch_grid() is then refused.
        GridLauncher(Memory* mem, uint32_t host_stack_reserve);

        // Runs every block of the grid to completion. Each block goes to the
        // SM that is free first (pick_sm); blocks on one SM run back to back.
        // Returns the device cycles: the busiest SM's total, since SMs run in parallel.
        // An invalid launch prints an error and returns 0 without running anything.
        uint64_t launch_grid(reg_t entry, uint32_t threads_per_block, uint32_t nBlocks, reg_t args);

        // Work launch (LAUNCH.R, docs/CUDA/work_launch_plan.md): run the kernel
        // once per item 0..num_items-1. A Workforce splits the items into
        // blocks from this GPU's config (the last block may be short) and each
        // block goes to the SM that is free first. num_items == 0 runs nothing
        // and returns 0. Returns the device cycles, like launch_grid.
        uint64_t launch_workforce(reg_t entry, uint32_t num_items, reg_t args);

        void set_verbose(bool v) { verbose = v; }   // print status_grid() after every launch
        // Per-block issue cap handed to SIMTCore::run_block. The first block to
        // hit it abandons the rest of the grid (timed_out() then reports true).
        void set_max_issues_per_block(uint64_t n) { max_issues_per_block = n; }
        void status_grid() const;                   // block->SM map + per-SM cycles of the last launch
        void status_sm(int sm_id) const;            // one SM's blocks + cycles of the last launch

        // Tracing: issue_fn gets every warp instruction (see SIMTCore::TraceEvent),
        // block_fn one call per finished block. Either may be null.
        typedef void (*BlockTraceFn)(void* ctx, int sm, uint32_t block, uint32_t warps, uint64_t issued);
        void set_trace(SIMTCore::IssueTraceFn issue_fn, BlockTraceFn block_fn, void* ctx);

        // What the last launch_grid() was asked to run (for traces).
        reg_t    last_entry() const { return entry_pc; }
        reg_t    last_args() const { return kernel_args; }
        uint32_t last_threads_per_block() const { return threads_per_block; }
        uint32_t last_num_blocks() const { return nBlocks; }          // nb for a Work launch
        bool     last_was_work() const { return work_launch; }        // LAUNCH.R (launch_workforce)
        uint32_t last_item_count() const { return items_last; }       // N of a Work launch
        uint32_t last_block_size() const { return threads_per_block; } // B of a Work launch

        reg_t    stack_top() const { return device_stack_top; }
        uint64_t sm_cycles(int sm_id) const { return cycles_per_sm[sm_id]; } // last launch
        // Blocks of the last launch that were handed to an SM (fewer than
        // last_num_blocks() when a fault or timeout abandoned the rest),
        // and the SM block k went to.
        uint32_t blocks_dispatched() const { return (uint32_t)block_sm_of.size(); }
        uint32_t block_sm(uint32_t k) const { return block_sm_of[k]; }
        bool     timed_out() const { return grid_timed_out; }                 // last launch
        // Last launch hit an instruction an SM can't run; the grid was abandoned
        // at that block. The host CPU checks this (and timed_out) after LAUNCH.
        bool     faulted() const { return grid_faulted; }

    private:
        uint64_t max_sm_cycles() const;      // largest entry of cycles_per_sm
        uint32_t pick_sm() const;            // SM with the fewest cycles so far, tie -> lowest
        bool begin_launch();                 // reset last-launch state; false = stacks don't fit
        bool run_on_next_sm(const SIMTCore::BlockLaunch& b); // false = abandon the rest
        Memory* memory;
        reg_t device_stack_top = 0;
        bool stacks_fit = false;             // RAM holds the host reserve + all device stacks
        uint32_t threads_per_block = 0;
        uint32_t nBlocks = 0;
        bool verbose = false;
        bool grid_timed_out = false;
        reg_t entry_pc = 0;
        reg_t kernel_args = 0;
        BlockTraceFn block_trace_fn = nullptr;
        void* trace_ctx = nullptr;
        bool grid_faulted = false;
        bool work_launch = false;            // last launch was launch_workforce
        uint32_t items_last = 0;             // its N
        uint64_t max_issues_per_block = 1000000; // run_block's default cap
        std::vector<SIMTCore> sm_cores;      // the SMs, all sharing one Memory*
        std::vector<uint64_t> cycles_per_sm; // per-SM issued instructions, last launch
        std::vector<uint32_t> block_sm_of;   // SM each dispatched block went to, last launch
};

#endif // GRIDLAUNCHER_H
