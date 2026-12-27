// Included only in the comparison bridge. Both hosts link the very same object.
#include <inttypes.h>
#include <stdio.h>

struct Phase {
    uint64_t wall, cpu, gpu, wait, commands, dispatches, pairs, trace;
};
static struct Phase prefill, decode, *current;
static uint64_t started, threadStarted, requestStart;
static bool dump;

uint64_t artery_phase(uint32_t id) {
    uint64_t now = artery_time();
    uint64_t cpu = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
    if (current) {
        current->wall = now - started;
        current->cpu = cpu - threadStarted;
    }
    current = id == 1 ? &prefill : id == 2 ? &decode : NULL;
    if (current) {
        *current = (struct Phase){ .trace = 14695981039346656037ULL };
        started = now;
        threadStarted = cpu;
    }
    return now;
}

// Order-sensitive diagnostic checksum, not a security mechanism.
static inline void mix(uint64_t value) {
    current->trace = (current->trace ^ value) * 1099511628211ULL;
}
static inline void view(const View *b) {
    mix(b->id); mix(b->offset); mix(b->size);
}
static void tracePair(unsigned event, const View *a, const View *b) {
    if (!current) return;
    mix(event); view(a); view(b); current->pairs++;
}
static void traceData(unsigned event, const View *v, const void *data, size_t len) {
    if (!current) return;
    mix(event); view(v); mix(len);
    for (size_t i = 0; i < len; i++) mix(((const uint8_t *)data)[i]);
}
static void traceDispatch(uint32_t slot, const View *bufs, size_t n, const uint32_t *args,
                          size_t m, uint64_t x, uint64_t y, uint64_t threads) {
    if (!current) return;
    mix(6); mix(slot); mix(x); mix(y); mix(threads); mix(n);
    for (size_t i = 0; i < n; i++) view(&bufs[i]);
    mix(m);
    for (size_t i = 0; i < m; i++) mix(args[i]);
    current->dispatches++;
    if (dump) fprintf(stderr, "%u %zu %016llx\n", slot, n, current->trace);
}
static void recordCommand(id<MTLCommandBuffer> cmd, uint64_t elapsed) {
    if (!current) return;
    double start = cmd.GPUStartTime, end = cmd.GPUEndTime;
    if (!(start > 0 && end > start)) abort();
    mix(7);
    current->commands++;
    current->gpu += (uint64_t)((end - start) * 1e9 + 0.5);
    current->wait += elapsed;
}

// Pre-tokenized requests: little-endian count, limit, then count u32 IDs.
// This single serial transport keeps tokenizer and HTTP work out of A and B.
uint32_t artery_request(uint32_t *ids, size_t capacity, uint32_t *limit) {
    uint32_t header[2];
    size_t n = fread(header, 1, sizeof header, stdin);
    if (!n && feof(stdin)) return 0;
    if (n != sizeof header || !header[0] || header[0] >= capacity || !header[1] ||
        header[1] > capacity - header[0] || fread(ids, sizeof(*ids), header[0], stdin) != header[0]) return UINT32_MAX;
    *limit = header[1];
    dump = getenv("ARTERY_TRACE") != NULL;
    requestStart = artery_time();
    return header[0];
}
static void printPhase(const struct Phase *p) {
    printf("{\"wall_ns\":%llu,\"cpu_ns\":%llu,\"gpu_ns\":%llu,\"submit_wait_ns\":%llu,"
           "\"commands\":%llu,\"dispatches\":%llu,\"copies\":%llu,\"trace\":\"%016llx\"}",
           p->wall, p->cpu, p->gpu, p->wait, p->commands, p->dispatches, p->pairs, p->trace);
}
void artery_report(const uint32_t *ids, size_t n, uint64_t cached, uint64_t drafted, uint64_t accepted) {
    uint64_t elapsed = artery_time() - requestStart;
    printf("{\"elapsed_ns\":%llu,\"cached\":%llu,\"drafted\":%llu,\"accepted\":%llu,\"prefill\":",
           elapsed, cached, drafted, accepted);
    printPhase(&prefill);
    printf(",\"decode\":"); printPhase(&decode);
    printf(",\"tokens\":[");
    for (size_t i = 0; i < n; i++) printf("%s%u", i ? "," : "", ids[i]);
    puts("]}"); fflush(stdout);
}
