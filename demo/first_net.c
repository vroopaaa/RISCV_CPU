// A tiny classifier built from CRUDA legos: 4 inputs, 4 features, 3 classes.
//   scores = X . W            on the NPU   (nn_gemm)
//   P      = softmax(scores)  on the GPU   (nn_softmax)
// The build commands are in the CRUDA guide, under "A first network".
#include "nn.h"

// One 16 x 16 tile each; only the top-left corner is used, the rest stays 0.
#define TILE __attribute__((aligned(NN_TILE_BYTES)))
int8_t X[NN_TILE_BYTES] TILE;       // 4 x 4 inputs
int8_t W[NN_TILE_BYTES] TILE;       // 4 x 3 weights
int8_t scores[NN_TILE_BYTES] TILE;  // 4 x 3
int8_t P[NN_TILE_BYTES] TILE;       // 4 x 3 probabilities, in steps of 1/128
uint16_t exp_table[256];            // exp_table[d] = 32768 * e^(-d/16)

static const int8_t inputs[4][4]  = {{4, 0, 0, 1}, {0, 5, 0, 0}, {0, 0, 4, 1}, {2, 2, 0, 0}};
static const int8_t weights[4][3] = {{9, 0, 1}, {0, 8, 0}, {1, 0, 10}, {2, 2, 2}};

int main(void) {
    // Element (r, c) of a tiled matrix lives at nn_off(r, c, ldt); these
    // matrices are one tile wide, so ldt = 1.
    for (uint32_t r = 0; r < 4; r++)
        for (uint32_t c = 0; c < 4; c++) X[nn_off(r, c, 1)] = inputs[r][c];
    for (uint32_t r = 0; r < 4; r++)
        for (uint32_t c = 0; c < 3; c++) W[nn_off(r, c, 1)] = weights[r][c];

    uint32_t e = 32768;
    for (uint32_t d = 0; d < 256; d++) {
        exp_table[d] = (uint16_t)e;
        e = (e * 61565u) >> 16;                     // times e^(-1/16)
    }

    uint32_t t0 = (uint32_t)nn_cycles();
    if (nn_gemm(X, 1, W, 1, 0, scores, 1, 4, 4, 3, 0)) return 1;
    uint32_t t1 = (uint32_t)nn_cycles();
    if (nn_softmax(scores, 1, P, 1, 4, 3, exp_table)) return 1;
    uint32_t t2 = (uint32_t)nn_cycles();

    for (uint32_t r = 0; r < 4; r++) {
        nn_printf("input %u:", r);
        for (uint32_t c = 0; c < 3; c++)
            nn_printf("  class %u %3d%%", c, P[nn_off(r, c, 1)] * 100 / 128);
        nn_printf("\n");
    }
    nn_printf("matrix multiply on the NPU: %u cycles\n", t1 - t0);
    nn_printf("softmax on the GPU:         %u cycles\n", t2 - t1);
    return 0;
}
