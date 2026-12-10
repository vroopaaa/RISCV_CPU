// The instructions stepped through in the figure on code/superscalar.html.
// check_window.mjs traces this on the emulator and compares the groups.
//   t0 = address of a small array, then 12 instructions with no branches.
int data[4] = { 3, 4, 5, 6 };

int main(void) {
    asm volatile(
        "la   t0, data\n"
        ".globl example\n"
        "example:\n"
        "lw   a1, 0(t0)\n"          // free
        "lw   a2, 4(t0)\n"          // free: loads don't share a port here
        "addi t1, zero, 10\n"       // free
        "add  a3, a1, a2\n"         // needs a1, a2
        "mul  a4, a3, t1\n"         // needs a3
        "sw   a3, 8(t0)\n"          // free next to mul
        "sw   a2, 12(t0)\n"         // the second store of the group
        "addi t0, t0, 4\n"          // free
        "addi a5, zero, 1\n"        // free
        "jal  t2, 1f\n"             // ends the group
        "1:\n"
        "add  a6, a4, a5\n"
        "xor  a7, a6, a3\n"         // needs a6
        ::: "t0", "t1", "t2", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "memory");
    return 0;
}
