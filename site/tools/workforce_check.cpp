// Prints how the real Workforce and GridLauncher split Work launches, for
// check_workforce.mjs to compare with assets/workforce.js.
//   workforce_check                        blocks for several N
//   workforce_check vadd.bin ENTRY ARGS    runs vadd's kernel for several N and
//                                          prints the SM each block went to
#include <cstdio>
#include <cstdlib>
#include <string>
#include "CPU.h"
#include "GridLauncher.h"
#include "Workforce.h"
#include "../../32I/tests/basic/loader.h"

int main(int argc, char* argv[]) {
    if (argc < 4) {
        const uint32_t sizes[] = {1, 32, 33, 128, 129, 256, 1000, 100000};
        for (uint32_t n : sizes) {
            Workforce wf(n, NUM_SMS, SIMTCore::MAX_THREADS_PER_BLOCK);
            std::printf("%u %u %u", n, wf.block_size(), wf.num_blocks());
            for (uint32_t k = 0; k < wf.num_blocks(); k++)
                std::printf(" %u:%u", wf.block(k).first, wf.block(k).count);
            std::printf("\n");
        }
        return 0;
    }
    Memory memory(64 * 1024 * 1024);
    if (!load_binary(memory, argv[1], 0)) return 1;
    GridLauncher gpu(&memory, CPU::HOST_STACK_RESERVE);
    const uint32_t sizes[] = {1, 33, 129, 200, 256, 420, 500, 900, 1000};    // vadd's arrays hold 1000
    for (uint32_t n : sizes) {
        gpu.launch_workforce(std::strtoul(argv[2], nullptr, 16), n, std::strtoul(argv[3], nullptr, 16));
        std::printf("SMS %u", n);
        for (uint32_t k = 0; k < gpu.blocks_dispatched(); k++) std::printf(" %u", gpu.block_sm(k));
        std::printf("\n");
    }
    return 0;
}
