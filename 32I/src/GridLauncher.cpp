#include "../include/GridLauncher.h"
#include "../include/Workforce.h"
#include <iostream>

//Constructor
GridLauncher::GridLauncher(Memory* mem, uint32_t host_stack_reserve)
    : memory(mem), cycles_per_sm(NUM_SMS, 0) {
    // Reserve space for the host stack; every SM's device stacks go right below it.
    const uint64_t device_stacks = (uint64_t)NUM_SMS * SIMTCore::MAX_THREADS_PER_BLOCK * SIMTCore::STACK_BYTES_PER_THREAD;
    if ((uint64_t)mem->size() < (uint64_t)host_stack_reserve + device_stacks) {
        std::cerr << "[GridLauncher Error] RAM " << mem->size() << " bytes can't hold the host stack reserve ("
                  << host_stack_reserve << ") plus the device stacks (" << device_stacks
                  << ") -- every launch will be refused\n";
    } else {
        device_stack_top = (reg_t)(mem->size() - host_stack_reserve);
        stacks_fit = true;
    }
    //Initialise the grid: one SIMTCore per SM, each with its own sm_id so
    //hw_tid / per-lane stacks never collide across SMs.
    sm_cores.reserve(NUM_SMS);
    for (uint32_t i = 0; i < NUM_SMS; i++) {
        sm_cores.emplace_back(memory, (int)i);
    }
}

// Fresh per-launch state, shared by both launches. Returns false (launch
// refused, nothing runs) when RAM has no room for the device stacks.
bool GridLauncher::begin_launch() {
    for (uint32_t sm = 0; sm < NUM_SMS; sm++) cycles_per_sm[sm] = 0; // fresh counts for this launch
    block_sm_of.clear();
    this->threads_per_block = 0;
    this->nBlocks = 0;
    work_launch = false;
    items_last = 0;
    grid_timed_out = false;
    grid_faulted = false;

    if (!stacks_fit) {
        std::cerr << "[GridLauncher Error] launch refused: no room for the device stacks\n";
        return false;
    }
    return true;
}

// The block scheduler, shared by both launches: runs block b on the SM that is
// free first and does the bookkeeping. Sequential in the emulator; "parallel"
// only in the cycle accounting. Returns false when the rest of the launch must
// be abandoned (this block timed out or faulted).
bool GridLauncher::run_on_next_sm(const SIMTCore::BlockLaunch& b) {
    uint32_t sm = pick_sm();
    bool block_timed_out = false;
    sm_cores[sm].set_trace_cycle_base(cycles_per_sm[sm]);
    uint64_t issued = sm_cores[sm].run_block(b, &block_timed_out, max_issues_per_block);
    cycles_per_sm[sm] += issued;
    block_sm_of.push_back(sm);
    if (block_trace_fn != nullptr) {
        uint32_t warps = (b.block_dim + SIMTCore::THREADS_PER_WARP - 1) / SIMTCore::THREADS_PER_WARP;
        block_trace_fn(trace_ctx, (int)sm, b.block_id, warps, issued);
    }
    uint32_t remaining = b.grid_dim - 1 - b.block_id;
    if (block_timed_out) {
        // A runaway kernel would burn the cap again on every remaining block.
        std::cerr << "[GridLauncher Error] block " << b.block_id << " timed out -- abandoning the remaining "
                  << remaining << " blocks\n";
        grid_timed_out = true;
        return false;
    }
    if (sm_cores[sm].faulted()) {
        // The SM already printed which instruction it couldn't run.
        std::cerr << "[GridLauncher Error] block " << b.block_id << " faulted -- abandoning the remaining "
                  << remaining << " blocks\n";
        grid_faulted = true;
        return false;
    }
    return true;
}

// Old LAUNCH (funct3 0): the program chose threads per block and the block count.
uint64_t GridLauncher::launch_grid(reg_t entry, uint32_t threads_per_block, uint32_t nBlocks, reg_t args) {
    if (!begin_launch()) return 0;

    if (threads_per_block == 0 || threads_per_block > SIMTCore::MAX_THREADS_PER_BLOCK) {
        std::cerr << "[GridLauncher Error] threads_per_block " << threads_per_block
                  << " out of range 1.." << SIMTCore::MAX_THREADS_PER_BLOCK << "\n";
        return 0;
    }
    if (nBlocks == 0 || nBlocks > MAX_BLOCKS) {
        std::cerr << "[GridLauncher Error] nBlocks " << nBlocks
                  << " out of range 1.." << MAX_BLOCKS << "\n";
        return 0;
    }
    this->threads_per_block = threads_per_block;
    this->nBlocks = nBlocks;
    entry_pc = entry;
    kernel_args = args;

    for (uint32_t i = 0; i < nBlocks; i++) {
        SIMTCore::BlockLaunch b{
            entry,
            i,                           // block_id
            threads_per_block,           // block_dim
            nBlocks,                     // grid_dim
            args,
            device_stack_top,
            i * threads_per_block,       // item_base: items are global ids on a plain grid
            nBlocks * threads_per_block, // item_count
        };
        if (!run_on_next_sm(b)) break;
    }

    if (verbose) status_grid();
    return max_sm_cycles();
}

// Work launch (LAUNCH.R): the program gave only the item count; the
// Workforce picks the blocks from this GPU's config and the same scheduler
// as launch_grid runs them.
uint64_t GridLauncher::launch_workforce(reg_t entry, uint32_t num_items, reg_t args) {
    if (!begin_launch()) return 0;
    work_launch = true;
    items_last = num_items;
    entry_pc = entry;
    kernel_args = args;
    if (num_items == 0) return 0;   // empty Work: nothing to run, not an error

    Workforce wf(num_items, NUM_SMS, SIMTCore::MAX_THREADS_PER_BLOCK);
    this->threads_per_block = wf.block_size();
    this->nBlocks = wf.num_blocks();

    for (uint32_t k = 0; k < wf.num_blocks(); k++) {
        WorkBlock blk = wf.block(k);
        SIMTCore::BlockLaunch b{
            entry,
            k,                 // block_id
            blk.count,         // block_dim: B, or fewer for the last block
            wf.num_blocks(),   // grid_dim
            args,
            device_stack_top,
            blk.first,         // item_base: ITEM_IDX = item_base + thread
            num_items,         // item_count
        };
        if (!run_on_next_sm(b)) break;
    }

    if (verbose) status_grid();
    return max_sm_cycles();
}

void GridLauncher::set_trace(SIMTCore::IssueTraceFn issue_fn, BlockTraceFn block_fn, void* ctx) {
    for (uint32_t sm = 0; sm < NUM_SMS; sm++) sm_cores[sm].set_issue_trace(issue_fn, ctx);
    block_trace_fn = block_fn;
    trace_ctx = ctx;
}

// Next-free-SM dispatch. An SM runs its blocks back to back with no stalls,
// so the SM with the fewest cycles so far is the one that becomes free
// first. Ties go to the lowest SM, so equal-cost blocks fall round-robin.
uint32_t GridLauncher::pick_sm() const {
    uint32_t best = 0;
    for (uint32_t sm = 1; sm < NUM_SMS; sm++)
        if (cycles_per_sm[sm] < cycles_per_sm[best]) best = sm;
    return best;
}

// Device cycles of the last launch: the busiest SM's total (SMs run in parallel).
uint64_t GridLauncher::max_sm_cycles() const {
    uint64_t max_cycles = 0;
    for (uint32_t sm = 0; sm < NUM_SMS; sm++)
        if (cycles_per_sm[sm] > max_cycles) max_cycles = cycles_per_sm[sm];
    return max_cycles;
}

// Prints the status of the entire grid
void GridLauncher::status_grid() const {
    if (work_launch)
        std::cout << "[GridLauncher] Work: " << items_last << " items in " << nBlocks << " blocks of "
                  << threads_per_block << " on " << NUM_SMS << " SMs, device cycles " << max_sm_cycles() << "\n";
    else
        std::cout << "[GridLauncher] " << nBlocks << " blocks x " << threads_per_block
                  << " threads on " << NUM_SMS << " SMs, device cycles "
                  << max_sm_cycles() << "\n";
    for (uint32_t sm = 0; sm < NUM_SMS; sm++) status_sm((int)sm);
}

// Prints the status of a specific SM
void GridLauncher::status_sm(int sm_id) const {
    std::cout << "  SM " << sm_id << ": cycles " << cycles_per_sm[sm_id] << ", blocks";
    for (uint32_t b = 0; b < (uint32_t)block_sm_of.size(); b++)
        if (block_sm_of[b] == (uint32_t)sm_id) std::cout << " " << b;
    std::cout << "\n";
}
