#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

typedef id<MTLBuffer> Buffer;
typedef id<MTLComputePipelineState> Pipeline;
enum { D = 2048, Streams = 4, W = D * Streams };
static id<MTLDevice> device;

static void fail(NSString *what, NSError *error) {
    NSLog(@"%@: %@", what, error.localizedDescription ?: @"unavailable");
    exit(1);
}

static Pipeline pipeline(id<MTLLibrary> library, NSString *name) {
    NSError *error = nil;
    id<MTLFunction> fn = [library newFunctionWithName:name];
    if (!fn) fail(name, nil);
    Pipeline p = [device newComputePipelineStateWithFunction:fn error:&error];
    if (!p || p.threadExecutionWidth != 32) fail(name, error);
    return p;
}

static Buffer buffer(size_t bytes) {
    Buffer b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!b) fail(@"Metal buffer", nil);
    return b;
}

// One signed BF16 sample for both ABIs. Spread magnitudes over eight exponents.
static void fill(uint32_t *seed, uint16_t *bits, float *expanded, size_t n, int exponent, float bias) {
    for (size_t i = 0; i < n; ++i) {
        *seed = *seed * 1664525u + 1013904223u;
        uint16_t raw = *seed >> 16;
        bits[i] = (raw & 0x807f) | ((127 + exponent - ((raw >> 8) & 7)) << 7);
        uint32_t word = (uint32_t)bits[i] << 16;
        float x;
        memcpy(&x, &word, sizeof x);
        expanded[i] = x + bias;
    }
}

static void dispatch(id<MTLCommandBuffer> cmd, Pipeline p, NSArray<Buffer> *buffers, size_t rows) {
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!enc) fail(@"Compute encoder", nil);
    [enc setComputePipelineState:p];
    for (NSUInteger i = 0; i < buffers.count; ++i) [enc setBuffer:buffers[i] offset:0 atIndex:i];
    [enc dispatchThreadgroups:MTLSizeMake(Streams, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
}

static void compare(const char *name, size_t rows, Buffer stock, Buffer blood) {
    if (blood.length != 2 * stock.length) fail(@"Output geometry", nil);
    const uint16_t *expected = stock.contents;
    const uint32_t *actual = blood.contents;
    for (size_t i = 0; i < stock.length / 2; ++i) {
        if (actual[i] == (uint32_t)expected[i] << 16) continue;
        fprintf(stderr, "rows=%zu %s[%zu]: stock=0x%04x0000 bloodflow=0x%08x\n",
                rows, name, i, expected[i], actual[i]);
        exit(1);
    }
}

static void check(id<MTLCommandQueue> queue, Pipeline stock, Pipeline blood, size_t rows) {
    uint32_t seed = 12345;
    Buffer weights[3], scales[3];
    for (int i = 0; i < 3; ++i) {
        weights[i] = buffer(W * 2);
        scales[i] = buffer(W * 4);
        // TensorFold loads 1 + gamma in FP32. Bloodflow adds one in the kernel.
        fill(&seed, weights[i].contents, scales[i].contents, W, -2, 1.0f);
    }
    Buffer kv = buffer(rows * (W + D) * 2), h = buffer(rows * W * 2);
    Buffer key = buffer(rows * W * 4), hidden = buffer(rows * W * 4), value = buffer(rows * D * 4);
    for (size_t r = 0; r < rows; ++r) {
        uint16_t *packed = (uint16_t *)kv.contents + r * (W + D);
        // Include small rows where epsilon matters in each RMS normalization.
        fill(&seed, packed, (float *)key.contents + r * W, W, r % 4 == 1 ? -10 : 1, 0);
        fill(&seed, (uint16_t *)h.contents + r * W, (float *)hidden.contents + r * W, W, r % 4 == 2 ? -10 : 0, 0);
        fill(&seed, packed + W, (float *)value.contents + r * D, D, r % 4 == 3 ? -9 : 1, 0);
    }
    Buffer eps = buffer(sizeof(float));
    *(float *)eps.contents = 1e-6f;
    Buffer gated = buffer(rows * W * 2), normed = buffer(rows * W * 2), result = buffer(rows * W * 4);
    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    dispatch(cmd, stock, @[kv, h, scales[0], scales[1], scales[2], eps, gated, normed], rows);
    dispatch(cmd, blood, @[key, hidden, value, weights[0], weights[1], weights[2], result], rows);
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) fail(@"PLE gate", cmd.error);
    compare("gated", rows, gated, key); // Bloodflow overwrites key.
    compare("normed", rows, normed, result);
    printf("PLE rows=%zu: gated and normed match bitwise\n", rows);
}

// The stock wide and scalar wrappers use the same group-64 affine format.
static void projection(id<MTLCommandQueue> queue, Pipeline stock, Pipeline blood, uint32_t rows, uint32_t n) {
    uint32_t seed = 287, k = D, count = n * k;
    Buffer packed = buffer(rows * k * 2), x = buffer(rows * k * 4), codes = buffer(count);
    Buffer scales = buffer(count / 64 * 2), biases = buffer(scales.length);
    fill(&seed, packed.contents, x.contents, rows * k, 0, 0);
    for (uint32_t i = 0; i < count; i++) {
        seed = seed * 1664525u + 1013904223u;
        ((uint8_t *)codes.contents)[i] = seed >> 24;
        if (i % 64 == 0) {
            ((uint16_t *)scales.contents)[i / 64] = 0x3a00 + (seed & 255);
            ((uint16_t *)biases.contents)[i / 64] = 0xbd00 + ((seed >> 8) & 255);
        }
    }
    Buffer expected = buffer(rows * n * 2), actual = buffer(rows * n * 4);
    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:stock];
    NSArray *args = @[packed, codes, scales, biases, expected];
    for (NSUInteger i = 0; i < args.count; ++i) [enc setBuffer:args[i] offset:0 atIndex:i];
    uint32_t params[] = { rows, n, k, 2, 64, 0, 0, 0, 0 };
    [enc setBytes:params length:sizeof params atIndex:5];
    [enc setBytes:&seed length:sizeof seed atIndex:6];
    MTLSize groups = rows <= 4 ? MTLSizeMake(n / 4, rows, 1) : MTLSizeMake(n / 16, (rows + 3) / 4, 1);
    [enc dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:blood];
    args = @[x, actual, codes, scales, biases];
    for (NSUInteger i = 0; i < args.count; ++i) [enc setBuffer:args[i] offset:0 atIndex:i];
    uint32_t shape[] = { rows, k, n, 0 };
    [enc setBytes:shape length:sizeof shape atIndex:30];
    groups = MTLSizeMake(n > 256 ? n / 8 : n, (rows + 7) / 8, 1);
    [enc dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(n > 256 ? 128 : 256, 1, 1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) fail(@"Q8 projection", cmd.error);
    compare("Q8", rows, expected, actual);
    printf("Q8 rows=%u n=%u: outputs match bitwise\n", rows, n);
}

static id<MTLLibrary> load(NSString *path, NSString *file, MTLCompileOptions *options) {
    NSError *error = nil;
    NSString *source = [NSString stringWithContentsOfFile:[path stringByAppendingPathComponent:file]
                                                encoding:NSUTF8StringEncoding error:&error];
    if (!source) fail(file, error);
    id<MTLLibrary> library = [device newLibraryWithSource:source options:options error:&error];
    if (!library) fail(file, error);
    return library;
}

static void grid(id<MTLCommandBuffer> cmd, Pipeline p, NSArray<Buffer> *args, int idx, const void *bytes,
                 size_t size, uint32_t x, uint32_t y, uint32_t threads) {
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:p];
    for (NSUInteger i = 0; i < args.count; ++i) [enc setBuffer:args[i] offset:0 atIndex:i];
    [enc setBytes:bytes length:size atIndex:idx];
    [enc dispatchThreadgroups:MTLSizeMake(x, y, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    [enc endEncoding];
}

// Check a live recurrence, including the speculative pair's rollback frame.
static void recurrence(id<MTLCommandQueue> queue, id<MTLLibrary> stock, id<MTLLibrary> blood, uint32_t rows) {
    enum { C = 8192, V = 4096, Heads = 32, PW = C + V + 2 * Heads, S = V * 128 };
    uint32_t seed = 123456, frames = rows == 2 ? 2 : 1;
    Buffer p = buffer(rows * PW * 2), unpacked = buffer(rows * PW * 4);
    fill(&seed, p.contents, unpacked.contents, rows * PW, 1, 0);
    Buffer qkv = buffer(rows * C * 4), z = buffer(rows * V * 4);
    Buffer a = buffer(rows * Heads * 4), b = buffer(a.length);
    for (uint32_t r = 0; r < rows; ++r) {
        float *src = (float *)unpacked.contents + r * PW;
        memcpy((float *)qkv.contents + r * C, src, C * 4);
        memcpy((float *)z.contents + r * V, src + C, V * 4);
        memcpy((float *)b.contents + r * Heads, src + C + V, Heads * 4);
        memcpy((float *)a.contents + r * Heads, src + C + V + Heads, Heads * 4);
    }
    Buffer w[4], wide[4];
    const int sizes[] = { C * 4, Heads, Heads, 128 };
    for (int i = 0; i < 4; ++i) {
        w[i] = buffer(sizes[i] * 2);
        wide[i] = buffer(sizes[i] * 4);
        fill(&seed, w[i].contents, wide[i].contents, sizes[i], 0, 0);
    }
    Buffer conv = buffer(C * 3 * 2), state = buffer(S * 4), scratch = buffer(S * 4);
    fill(&seed, conv.contents, scratch.contents, C * 3, 0, 0);
    fill(&seed, scratch.contents, state.contents, S, -3, 0);
    Buffer tail = buffer(conv.length * frames), delta = buffer(state.length * frames);
    memcpy(tail.contents, conv.contents, conv.length);
    memcpy(delta.contents, state.contents, state.length);
    Buffer expected = buffer(rows * V * 2), actual = buffer(rows * V * 4);
    Buffer cs = buffer(tail.length), so = buffer(delta.length);
    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    if (rows <= 2) {
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pipeline(stock, @"qwen4_gdn_chain")];
        NSArray *args = @[p, conv, state, wide[0], wide[1], wide[2], wide[3]];
        for (NSUInteger i = 0; i < args.count; ++i) [enc setBuffer:args[i] offset:0 atIndex:i];
        float eps = 1e-6f;
        uint32_t zero = 0, one = 1;
        uint64_t stride = 0; // Tightly packed output planes.
        [enc setBytes:&eps length:4 atIndex:7];
        [enc setBytes:&rows length:4 atIndex:8];
        [enc setBuffer:expected offset:0 atIndex:9];
        [enc setBuffer:cs offset:0 atIndex:10];
        [enc setBuffer:so offset:0 atIndex:11];
        [enc setBytes:&zero length:4 atIndex:12];
        [enc setBytes:&stride length:8 atIndex:14];
        [enc setBytes:&one length:4 atIndex:15];
        [enc setBytes:&one length:4 atIndex:16];
        [enc dispatchThreadgroups:MTLSizeMake(Heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        [enc endEncoding];
    } else {
        struct { uint32_t nk, nv, rows, sigmoid, norm, conv; float eps; uint32_t last; uint64_t stride; }
            args = {16, Heads, rows, 1, 1, 1, 1e-6f, 1, 0};
        grid(cmd, pipeline(stock, @"qwen4_gdn_step_split"), @[p, conv, state, wide[0], wide[1], wide[2], expected, cs, so],
             9, &args, sizeof args, Heads, 4, 256);
        grid(cmd, pipeline(stock, @"qwen4_gdn_norm_gate_b4"), @[p, wide[3], expected],
             3, &args, sizeof args, Heads, (rows + 3) / 4, 128);
    }
    uint32_t args[] = {rows, frames - 1};
    grid(cmd, pipeline(blood, @"gdn_prepare"), @[qkv, tail, w[0], a, b, w[1], w[2]], 30, args, sizeof args, 64 + rows, 1, 32);
    grid(cmd, pipeline(blood, @"gdn_recur"), @[qkv, a, b, delta, actual], 30, args, sizeof args, 8, Heads, 128);
    grid(cmd, pipeline(blood, @"gdn_gate"), @[actual, z, w[3]], 30, args, sizeof args, Heads, rows, 32);
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) fail(@"GDN", cmd.error);
    compare("GDN", rows, expected, actual);
    for (uint32_t f = 0; f < frames; ++f) {
        // Stock chronological; Bloodflow live then backup.
        uint32_t alt = frames - 1 - f;
        if (memcmp((char *)cs.contents + f * conv.length, (char *)tail.contents + alt * conv.length, conv.length))
            fail(@"GDN convolution history mismatch", nil);
        uint32_t *x = (uint32_t *)so.contents + f * S, *y = (uint32_t *)delta.contents + alt * S;
        for (int i = 0; i < S; ++i) if (x[i] != y[i]) {
            fprintf(stderr, "GDN rows=%u frame=%u state[%d]: stock=0x%08x bloodflow=0x%08x\n", rows, f, i, x[i], y[i]);
            exit(1);
        }
    }
    printf("GDN rows=%u: output, convolution and recurrent state match bitwise\n", rows);
}

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!queue) fail(@"Metal queue", nil);
        NSError *error = nil;
        NSString *path = @(argv[1]);
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
        if (@available(macOS 27, *)) options.languageVersion = MTLLanguageVersion4_1;
        else if (@available(macOS 26, *)) options.languageVersion = MTLLanguageVersion4_0;
        else options.languageVersion = MTLLanguageVersion3_2;
        id<MTLLibrary> stock = load(path, @"ple.metal", options);
        id<MTLLibrary> blood = [device newLibraryWithURL:[NSURL fileURLWithPath:@(argv[2])] error:&error];
        if (!blood) fail(@(argv[2]), error);
        Pipeline reference = pipeline(stock, @"qwen4_ple_gate"), candidate = pipeline(blood, @"ple_gate");
        check(queue, reference, candidate, 1);
        check(queue, reference, candidate, 16);
        Pipeline q8 = pipeline(blood, @"dense_q8");
        for (int wide = 1; wide >= 0; --wide) {
            stock = load(path, wide ? @"weight_only_wide.metal" : @"weight_only.metal", options);
            Pipeline p = pipeline(stock, wide ? @"tf_weight_only_wide" : @"tf_weight_only_projection");
            for (uint32_t n = 256; n <= 512; n *= 2) {
                projection(queue, p, q8, wide ? 1 : 15, n);
                projection(queue, p, q8, wide ? 2 : 16, n);
            }
        }
        stock = load(path, @"chain.metal", options);
        recurrence(queue, stock, blood, 1);
        recurrence(queue, stock, blood, 2);
        recurrence(queue, load(path, @"split.metal", options), blood, 16);
    }
    return 0;
}
