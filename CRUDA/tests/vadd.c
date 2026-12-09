#include <stdint.h>
#include "simt_isa.h"

#define N 1000
int32_t a[N], b[N], c[N];
struct args { int32_t *a, *b, *c; } args = { a, b, c };

void vadd(void* p) {
    struct args* g = (struct args*)p;
    uint32_t i = simt_item_idx();
    g->c[i] = g->a[i] + g->b[i];
}

int main(void) {
    for (int i = 0; i < N; i++) { a[i] = i; b[i] = 2 * i; }
    simt_run(vadd, N, &args);
    int ok = 0;
    for (int i = 0; i < N; i++) ok += (c[i] == 3 * i);
    //return ok;                         // expect x10 = 1000 = 0x3e8
    return (ok == N) ? 0x600D : 0xBAD;    // x10 = 0x600d means all good
}