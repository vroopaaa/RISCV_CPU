// The browser's way into the emulator: the same classes, the same loop as
// 32I/tests/basic/main.cpp, but driven from JavaScript a slice at a time.
// Nothing in 32I/ is changed for this. build_demo.py compiles it.
//
// Everything the emulator prints goes to std::cout / std::cerr; both are
// pointed at string buffers here, and the page collects the text.
#include <cstdint>
#include <iostream>
#include <sstream>
#include <string>
#include "CPU.h"
#include "GridLauncher.h"
#include "memory.h"

static const uint32_t RAM_BYTES = 64 * 1024 * 1024;     // as in tests/basic/main.cpp

static std::ostringstream out_text;
static std::ostringstream err_text;
static Memory*       memory = nullptr;
static CPU*          cpu = nullptr;
static GridLauncher* gpu = nullptr;
static bool          superscalar = false;

// Hands a buffer's text to JavaScript and empties the buffer. The returned
// pointer stays valid until the next call with the same `held`.
static const char* take(std::ostringstream& from, std::string& held) {
    held = from.str();
    from.str("");
    return held.c_str();
}

extern "C" {

// Starts a fresh machine with the program at address 0. Returns 0 if it doesn't fit.
int emu_load(const uint8_t* bin, uint32_t size) {
    std::cout.rdbuf(out_text.rdbuf());
    std::cerr.rdbuf(err_text.rdbuf());
    delete gpu;
    delete cpu;
    delete memory;
    memory = new Memory(RAM_BYTES);
    cpu = new CPU(memory);
    gpu = new GridLauncher(memory, CPU::HOST_STACK_RESERVE);
    cpu->attach_gpu(gpu);
    superscalar = false;
    if (size > RAM_BYTES) return 0;
    for (uint32_t i = 0; i < size; i++) memory->write_byte(i, bin[i]);
    return 1;
}

void emu_mode(int use_superscalar, int width) {
    superscalar = use_superscalar != 0;
    if (superscalar && width > 0) cpu->set_issue_width(width);
}

// Runs up to `steps` host cycles; returns 1 once the program has halted.
// (A LAUNCH is one step here, however long the GPU works.)
int emu_run(uint32_t steps) {
    for (uint32_t i = 0; i < steps; i++) {
        if (superscalar) {
            cpu->fetch_n();
            cpu->decode_all();
            cpu->hazard_scan();
            cpu->execute_m();
            cpu->read_m();
            cpu->writeback_m();
        } else {
            cpu->fetch();
            cpu->decode();
            cpu->execute();
            cpu->read();
            cpu->writeback();
        }
        if (cpu->is_halted()) return 1;
    }
    return 0;
}

// A double holds every count the page can reach exactly (up to 2^53).
double emu_cycles() { return (double)cpu->get_cycle_count(); }

const char* emu_take_output() { static std::string held; return take(out_text, held); }
const char* emu_take_errors() { static std::string held; return take(err_text, held); }

// The text CPU::print_state() prints. Call emu_take_output() first, or the
// program's own text is in front of it.
const char* emu_state() {
    static std::string held;
    cpu->print_state();
    return take(out_text, held);
}

}
