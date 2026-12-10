// Multiplies two 16 x 16 matrices twice: once with three plain C loops on the
// CPU, once on the NPU. Prints how many cycles each took and checks that all
// 256 results are the same.
//
// Run it with:  scripts/emul 32I npu_matmul.c -O2
#include <stdint.h>

#define N 16

int8_t  A[N][N], B[N][N];       // the two inputs, 8-bit
int32_t on_cpu[N][N];           // the results, 32-bit
int32_t on_npu[N][N];

void multiply_on_cpu(void);
void multiply_on_npu(void);
uint32_t cycles_now(void);
void print_text(const char* s);
void print_number(uint32_t n);

int main(void) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            A[i][j] = (i * 7 + j * 3) % 19 - 9;
            B[i][j] = (i * 5 + j * 11) % 17 - 8;
        }

    uint32_t t0 = cycles_now();
    multiply_on_cpu();
    uint32_t t1 = cycles_now();
    multiply_on_npu();
    uint32_t t2 = cycles_now();

    print_text("16 x 16 multiply on the CPU: ");
    print_number(t1 - t0);
    print_text(" cycles\n16 x 16 multiply on the NPU: ");
    print_number(t2 - t1);
    print_text(" cycles\n");

    int same = 0;
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            same += (on_cpu[i][j] == on_npu[i][j]);
    print_number(same);
    print_text(" of 256 results match\n");
    return (same == N * N) ? 0x600D : 0xBAD;    // a0 = 0x600d means all good
}

__attribute__((noinline)) void multiply_on_cpu(void) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            int32_t sum = 0;
            for (int k = 0; k < N; k++)
                sum += A[i][k] * B[k][j];
            on_cpu[i][j] = sum;
        }
}

// The NPU has registers at fixed addresses, and its own instructions (opcode
// 0x0B) that move a whole 16 x 16 tile. The repository has ready-made wrappers
// for all of them in 32I/tests/npu/npu_isa.h.
#define NPU(offset) (*(volatile uint32_t*)(0x80000000u + (offset)))

__attribute__((noinline)) void multiply_on_npu(void) {
    NPU(0x00) = N;                                      // rows of A
    NPU(0x04) = N;                                      // columns of A = rows of B
    NPU(0x08) = N;                                      // columns of B
    asm volatile(".insn r 0x0B, 0, 0, zero, %0, zero" :: "r"(A) : "memory");    // load A
    asm volatile(".insn r 0x0B, 1, 0, zero, %0, zero" :: "r"(B) : "memory");    // load B
    NPU(0x0C) = 1;                                      // multiply
    asm volatile(".insn r 0x0B, 2, 0, zero, %0, %1" :: "r"(on_npu), "r"(N * 4) : "memory");  // store C
}

// The CPU's cycle counter. The "memory" keeps the compiler from moving work
// across the reading.
__attribute__((noinline)) uint32_t cycles_now(void) {
    uint32_t now;
    asm volatile("rdcycle %0" : "=r"(now) :: "memory");
    return now;
}

// A byte stored at 0x90000000 is printed.
void print_text(const char* s) {
    while (*s) *(volatile uint8_t*)0x90000000u = *s++;
}

void print_number(uint32_t n) {
    if (n >= 10) print_number(n / 10);
    *(volatile uint8_t*)0x90000000u = '0' + n % 10;
}
