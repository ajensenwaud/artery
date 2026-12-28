#include "../build/control/control.h"
#include <assert.h>
#include <stdio.h>

static unsigned n, stop = 999, ops[256], layers[256];
uint8_t control_step(uint64_t ctx, uint32_t i, uint32_t op) {
    assert(ctx == 42 && n < 256);
    ops[n] = op;
    layers[n++] = i;
    return n != stop;
}

int main(void) {
    uint8_t layout[40] = {0};
    layout[1] = 2;
    for (int i = 3; i < 40; i += 4) layout[i] = 1;
    assert(control_blood_graph(42, layout, 40) == 1 && n == 243 && ops[0] == 1 && ops[242] == 12);
    for (unsigned i = 0, k = 1; i < 40; i++) {
        if (i == 1) assert(ops[k++] == 2);
        unsigned want[6] = {3, i % 4 == 3 ? 5 : 4, 6, 7, 8, i == 0 ? 9 : i == 39 ? 11 : 10};
        for (int j = 0; j < 6; j++, k++) assert(layers[k] == i && ops[k] == want[j]);
    }
    n = 0;
    layout[39] = 0;
    assert(control_blood_graph(42, layout, 40) == 0 && n == 0);
    assert(control_blood_graph(42, layout + 3, 1) == 1 && n == 8 && ops[2] == 5 && ops[6] == 9);
    n = 0;
    stop = 4;
    assert(control_blood_graph(42, layout + 3, 1) == 0 && n == 4);
    uint32_t ids[2] = {1, 2}, picks[2] = {2, 3}, path[2], out[2];
    assert(control_blood_verify(ids, 2, picks, 2, path, 2, out, 2) == 2 && out[1] == 3);
    picks[0] = 7;
    assert(control_blood_verify(ids, 2, picks, 2, path, 2, out, 2) == 1 && out[0] == 7);
    assert(control_blood_cut(0, 40, 16, ids, 2, picks, 0) == 1);
    assert(control_blood_cut(2, 40, 16, ids, 0, picks, 0) == 18);
    assert(control_blood_frame(16, 16, 1) == 2 && control_blood_frame(16, 8, 1) == 0);
    assert(control_blood_frame(2, 2, 0) == 3);
    puts("Blood graph, cancellation and state policies passed");
}
