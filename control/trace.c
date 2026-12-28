// One process, one model lane, one serial request at a time. No GPU fences.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

static uint32_t host;
static const char *hosts[] = {"stock", "zig", "blood"};
__attribute__((constructor)) static void setup(void) {
    const char *value = getenv("ARTERY_HOST");
    if (!value) return;
    for (host = 0; host < 3; host++) if (!strcmp(hosts[host], value)) return;
    abort();
}
uint32_t control_mode(void) { return host; }

static uint64_t mix(uint64_t x, uint64_t y) {
    return (x ^ y) * UINT64_C(1099511628211);
}

// Assign a stable name fingerprint at pipeline construction, never hash addresses.
static struct { uintptr_t key; uint64_t name; } pipes[8192];
static pthread_mutex_t setup_lock = PTHREAD_MUTEX_INITIALIZER;
static size_t slot(uintptr_t key) {
    size_t i = (key >> 5) % 8192;
    for (size_t j = 0; j < 8192; j++, i = (i + 1) % 8192)
        if (!pipes[i].key || pipes[i].key == key) return i;
    abort();
}
void control_register(uintptr_t key, const uint8_t *name, size_t size) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < size; ++i) h = mix(h, name[i]);
    pthread_mutex_lock(&setup_lock);
    size_t i = slot(key);
    pipes[i].key = key;
    pipes[i].name = h;
    pthread_mutex_unlock(&setup_lock);
}

static struct {
    uint64_t hash, targets, drafts, rows, dispatches, copies, barriers, commits, unknown;
} trace;
static _Thread_local uint64_t selected;
static _Thread_local uintptr_t encoder;

void control_begin(size_t layers, size_t rows) {
    if (layers == 40) trace.targets++; else if (layers == 1) trace.drafts++; else trace.unknown++;
    trace.rows += rows;
    trace.hash = mix(mix(mix(trace.hash, 0xa1), layers), rows);
}
void control_bind(uintptr_t enc, uintptr_t key) {
    if (!trace.targets) return;
    selected = pipes[slot(key)].name;
    encoder = enc;
}
void control_grid(uintptr_t enc, size_t kind, size_t x, size_t y, size_t z, size_t a, size_t b, size_t c) {
    if (!trace.targets) return;
    if (enc != encoder || !selected) trace.unknown++;
    uint64_t h = mix(mix(trace.hash, kind), selected);
    trace.hash = mix(mix(mix(mix(mix(mix(h, x), y), z), a), b), c);
    trace.dispatches++;
}
void control_event(size_t kind, size_t size) {
    if (!trace.targets) return;
    trace.hash = mix(mix(trace.hash, kind), size);
    switch (kind) {
        case 3: trace.barriers++; break;
        case 4: case 5: trace.copies++; break;
        case 6: trace.commits++; break;
        default: trace.unknown++; // indirect dispatch or command buffer: cannot validate
    }
}
void control_report(void) {
    fprintf(stderr, "control host=%s targets=%llu drafts=%llu rows=%llu grids=%llu copies=%llu barriers=%llu commits=%llu unknown=%llu trace=%016llx\n",
            hosts[host], trace.targets, trace.drafts, trace.rows, trace.dispatches, trace.copies,
            trace.barriers, trace.commits, trace.unknown, trace.hash);
    memset(&trace, 0, sizeof(trace));
}
