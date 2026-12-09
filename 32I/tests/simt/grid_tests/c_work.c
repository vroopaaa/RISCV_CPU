// c_work -- Work launches from C. The host fills `a`, runs `scale` as Work
// over N1 items, 0 items and then N2 items with simt_run (no threads, blocks or SMs
// anywhere), checks the results itself and returns the number of correct
// words in a0: N1 + N2 results plus the PAD words after each that no item may
// touch, so a0 == N1 + N2 + 2*PAD under emul / run_test too.
#include <stdint.h>
#include "simt_isa.h"

#define N1     1000
#define N2     77
#define PAD    16
#define POISON 0xDEADBEEFu

struct work_args { const uint32_t* a; uint32_t* out; };

uint32_t work_a[N1];
uint32_t work_out1[N1 + PAD], work_out2[N2 + PAD];
struct work_args args;

// out[i] = a[i]*3 + N: item index and item count come from the hardware.
void scale(void* p) {
    struct work_args* w = (struct work_args*)p;
    uint32_t i = simt_item_idx();
    w->out[i] = w->a[i] * 3 + simt_item_count();
}

static uint32_t check(const uint32_t* out, uint32_t n) {
    uint32_t correct = 0;
    for (uint32_t i = 0; i < n + PAD; i++) {
        uint32_t want = (i < n) ? work_a[i] * 3 + n : POISON;
        if (out[i] == want) correct++;
    }
    return correct;
}

int main(void) {
    for (uint32_t i = 0; i < N1; i++) work_a[i] = i * 7 + 1;
    for (uint32_t i = 0; i < N1 + PAD; i++) work_out1[i] = POISON;
    for (uint32_t i = 0; i < N2 + PAD; i++) work_out2[i] = POISON;

    args.a = work_a; args.out = work_out1;
    simt_run(scale, N1, &args);
    simt_run(scale, 0, &args);     // empty Work: runs nothing, not an error
    args.out = work_out2;
    simt_run(scale, N2, &args);

    return check(work_out1, N1) + check(work_out2, N2);
}
