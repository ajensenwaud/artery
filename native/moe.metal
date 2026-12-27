#include <metal_stdlib>
using namespace metal;

inline float moe_round(float x) { return float(bfloat(x)); }

// One SIMD group per token. Rank BF16 bits, breaking ties by lower expert id.
kernel void moe_route(device const float *logits [[buffer(0)]],
                      device const float *shared [[buffer(1)]],
                      device uint *picks [[buffer(2)]],
                      device float *weights [[buffer(3)]],
                      constant uint *args [[buffer(30)]],
                      uint row [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    logits += row * 256;
    uint keys[8];
    for (uint i = 0; i < 8; i++) {
        uint id = lane + 32 * i;
        // The projection stores BF16 values in FP32. Compare bits so subnormals
        // retain their rank, both zeros tie and every NaN sorts first.
        uint bits = as_type<uint>(logits[id]) >> 16;
        if (bits == 0x8000u) bits = 0;
        uint key = (bits & 0x8000u) ? 0xffffu - bits : bits | 0x8000u;
        if ((bits & 0x7fffu) > 0x7f80u) key = 0xffffu;
        keys[i] = (key << 16) | (255 - id);
    }
    uint expert = 0;
    for (uint rank = 0; rank < 8; rank++) {
        uint best = 0;
        for (uint i = 0; i < 8; i++) best = max(best, keys[i]);
        best = simd_max(best);
        if (lane == rank) expert = 255 - (best & 255);
        for (uint i = 0; i < 8; i++) if (keys[i] == best) keys[i] = 0;
    }
    float value = logits[expert];
    float e = precise::exp(value - simd_broadcast_first(value));
    float sum = 0;
    for (ushort i = 0; i < 8; i++) sum += simd_shuffle(e, i);
    // The target stores BF16 weights. The embedded draft retains FP32.
    bool draft = args[1] != 0;
    if (lane < 8) {
        picks[row * 8 + lane] = expert;
        weights[row * 8 + lane] = draft ? e / sum : moe_round(e / sum);
    }
    if (lane == 0) {
        picks[args[0] + row] = 256;
        float sigmoid = 1.0f / (1.0f + precise::exp(-shared[row]));
        weights[args[0] + row] = draft ? sigmoid : moe_round(sigmoid);
    }
}

kernel void moe_mix(device const float *out [[buffer(0)]],
                    device const float *weights [[buffer(1)]],
                    device float *y [[buffer(2)]],
                    constant uint *args [[buffer(30)]],
                    uint2 p [[thread_position_in_grid]]) {
    uint shared = args[0] + p.y;
    float extra = out[shared * 2048 + p.x] * weights[shared];
    if (args[1]) {
        // mtp_host.combine starts with the shared expert and rounds only once.
        for (uint slot = p.y * 8; slot < (p.y + 1) * 8; slot++)
            extra += out[slot * 2048 + p.x] * weights[slot];
        y[p.y * 2048 + p.x] = moe_round(extra);
        return;
    }
    float sum = 0;
    for (uint slot = p.y * 8; slot < (p.y + 1) * 8; slot++)
        sum += moe_round(out[slot * 2048 + p.x] * weights[slot]);
    y[p.y * 2048 + p.x] = moe_round(moe_round(sum) + moe_round(extra));
}

// The loader validates the file's section bounds, rates and descriptor order.
// Section offsets are bytes. Matrix offsets count halfs or packed 32-bit words.
struct MoeFile {
    uint magic, version, count, flags;
    ulong descriptors, scales, vectors, words, scaleCount, wordCount;
};
struct MoeMatrix {
    char name[56];
    uint rows, cols, originalRows, originalCols, rate, flags;
    uint scale, su, sv;
    float snr;
    ulong start, length, checksum, reserved;
};
static_assert(sizeof(MoeFile) == 64 && sizeof(MoeMatrix) == 128, "TFP6 v6 layout");

// Ultra has six rates (twice bits per weight). Each tile has a coarse
// MSB-first stream followed by two, three or four refinement bits per weight.
struct MoeRate { uint width, refine, coarseMul, fineMul, bias, unit; };
constant MoeRate moe_rates[] = {
    {6, 2, 1,  6, 89, 0x3dcccccd}, {8, 2, 2, 10, 53, 0x3d54fdf4},
    {6, 3, 3, 10,  3, 0x3cfdf3b6}, {8, 3, 3, 10,  3, 0x3cfdf3b6},
    {6, 4, 3,  4,  8, 0x3d1374bc}, {8, 4, 3,  4,  8, 0x3d16bb99}
};
constant uint moe_first[] = {0x6a09e667, 0xbb67ae85, 0x3c6ef373, 0xa54ff53b};
constant uint moe_second[] = {0x510e527f, 0x9b05688d, 0x1f83d9ab, 0x5be0cd19};

inline uint moe_fine(device const uint *data, uint t, uint bits) {
    if (bits == 2) return (data[t / 4] >> (2 * (t % 4))) & 0x03030303u;
    if (bits == 4) return (data[t / 2] >> (4 * (t % 2))) & 0x0f0f0f0fu;
    // At three bits, each bitplane occupies eight words.
    uint j = t / 8, s = t % 8;
    uint lo = (data[j] >> s) & 0x01010101u;
    uint mid = (data[j + 8] >> s) & 0x01010101u;
    uint hi = (data[j + 16] >> s) & 0x01010101u;
    return lo | (mid << 1) | (hi << 2);
}

// Each 18-bit state generates four signed bytes. The nibble sums and the
// refinements fit independently in each byte, without cross-byte carries.
inline float4 moe_lattice(uint state, uint t, uint fine, MoeRate r) {
    uint x = state & 0x3ffffu;
    uint a = moe_first[t % 4] * x;
    uint b = moe_second[t % 4] * ((x >> 7) | ((x & 127) << 11));
    uint mask = 0x0f0f0f0fu;
    uint coarse = (a & mask) + ((a >> 4) & mask) + (b & mask) + ((b >> 4) & mask);
    uint code = coarse * r.coarseMul + fine * r.fineMul + r.bias * 0x01010101u;
    return float4(as_type<char4>(code ^ 0x80808080u));
}

// One SIMD group holds [lane, lane+32, lane+64, lane+96] of a 128-point vector.
inline float4 moe_hadamard(float4 v, uint lane) {
    for (ushort step = 1; step < 32; step *= 2) {
        float4 other = simd_shuffle_xor(v, step);
        v = (lane & step) ? other - v : v + other;
    }
    float4 pair = v.xxzz + float4(v.y, -v.y, v.w, -v.w);
    return float4(pair.xy + pair.zw, pair.xy - pair.zw) * 0.08838834764831845f;
}

template<typename T>
inline float4 moe_read(device const T *v, uint lane) {
    return float4(v[lane], v[lane + 32], v[lane + 64], v[lane + 96]);
}

// Grid: [64 blocks, 2*slots for gate/up or slots for down]. A block is
// 128x128, stored in column-major order of row-major 16x16 tiles.
kernel void moe_block(device const uchar *file [[buffer(0)]],
                      device const uint *picks [[buffer(1)]],
                      device const float *x [[buffer(2)]],
                      device float *partial [[buffer(3)]],
                      constant uint *args [[buffer(30)]],
                      uint2 g [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint panel [[simdgroup_index_in_threadgroup]]) {
    bool down = args[1] != 0;
    uint slot = down ? g.y : g.y / 2;
    uint row = slot < args[0] ? slot / 8 : slot - args[0];
    uint index = picks[slot] * 3 + (down ? 2 : g.y % 2);
    device const MoeFile &h = *(device const MoeFile *)file;
    device const MoeMatrix &m = ((device const MoeMatrix *)(file + h.descriptors))[index];
    MoeRate r = moe_rates[m.rate - 7];
    partial += (g.y * 64 + g.x) * 129;

    threadgroup float4 quant[32];
    if (panel == 0) {
        uint col = (g.x % (m.cols / 128)) * 128;
        device const half *su = (device const half *)(file + h.vectors) + m.su + col;
        float4 v = moe_read(x + (down ? slot : row) * m.cols + col, lane) * moe_read(su, lane);
        v = moe_hadamard(v, lane);
        float4 av = abs(v);
        float peak = simd_max(max(max(av.x, av.y), max(av.z, av.w)));
        float scale = peak > 0 ? peak / 127.0f : 0.0f;
        float invScale = peak > 0 ? 1.0f / scale : 0.0f;
        float4 q = clamp(rint(v * invScale), -127.0f, 127.0f);
        for (uint i = 0; i < 4; i++) ((threadgroup float *)quant)[lane + i * 32] = q[i];
        if (lane == 0) {
            float w = ((device const half *)(file + h.scales))[m.scale + g.x];
            partial[128] = scale * (w * as_type<float>(r.unit));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Adjacent lanes split a 16-element tile row. The last 18+width bits
    // through this lane's second symbol contain both overlapping states.
    uint t = lane * 2;
    uint end = (t + 2) * r.width;
    uint word = (end - 1) / 32;
    uint shift = 31 - (end - 1) % 32;
    uint stride = m.rate * 4;
    device const uint *block = (device const uint *)(file + h.words) + m.start + g.x * 64 * stride;
    float dotSum = 0;
    for (uint tile = 0; tile < 8; tile++) {
        device const uint *data = block + (tile * 8 + panel) * stride;
        uint prev = word ? data[word - 1] : 0x9e375a5au;
        uint pair = uint(((ulong(prev) << 32) | data[word]) >> shift);
        device const uint *fine = data + r.width * 2;
        float4 a = moe_lattice(pair >> r.width, t, moe_fine(fine, t, r.refine), r);
        float4 b = moe_lattice(pair, t + 1, moe_fine(fine, t + 1, r.refine), r);
        uint j = tile * 4 + 2 * (lane % 2);
        dotSum += dot(a, quant[j]) + dot(b, quant[j + 1]);
    }
    dotSum += simd_shuffle_xor(dotSum, 1);
    if (lane % 2 == 0) partial[panel * 16 + lane / 2] = dotSum;
}

inline float4 moe_reduce(device const float *partial, uint blocks, uint lane) {
    float4 sum = 0;
    for (uint i = 0; i < blocks; i++, partial += 129)
        sum = fma(moe_read(partial, lane), partial[128], sum);
    return moe_hadamard(sum, lane);
}

kernel void moe_finish(device const uchar *file [[buffer(0)]],
                       device const uint *picks [[buffer(1)]],
                       device const float *partial [[buffer(2)]],
                       device float *out [[buffer(3)]],
                       constant uint *args [[buffer(30)]],
                       uint2 g [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    bool down = args[1] != 0;
    device const MoeFile &h = *(device const MoeFile *)file;
    device const MoeMatrix *m = (device const MoeMatrix *)(file + h.descriptors) + picks[g.y] * 3;
    device const half *vectors = (device const half *)(file + h.vectors) + g.x * 128;
    uint blocks = down ? 4 : 16;
    partial += ((down ? g.y : g.y * 2) * 64 + g.x * blocks) * 129;
    float4 value = moe_reduce(partial, blocks, lane) * moe_read(vectors + m[down ? 2 : 0].sv, lane);
    if (!down) {
        float4 up = moe_reduce(partial + 64 * 129, blocks, lane) * moe_read(vectors + m[1].sv, lane);
        // TFP6 uses fast FP32 exp, unlike the router and shared gate.
        value = (value / (1.0f + fast::exp(-value))) * up;
    }
    out += g.y * (down ? 2048 : 512) + g.x * 128;
    for (uint i = 0; i < 4; i++) out[lane + 32 * i] = moe_round(value[i]);
}

// MTP has stacked BF16 experts, with all 512 gate rows before the up rows.
inline float moe_draft_act(float gate, float up) {
    float e = fast::exp(-abs(gate));
    float silu = (gate < 0 ? gate * e : gate) / (1.0f + e);
    return moe_round(moe_round(silu) * up);
}

// Match the BF16 projection: two terms per lane, then one XOR tree per 64.
inline float moe_draft_dot(device const bfloat *w, device const float *x, uint width, uint lane) {
    float total = 0;
    for (uint i = lane; i < width; i += 64) {
        float partial = fma(x[i + 32], float(w[i + 32]), x[i] * float(w[i]));
        for (ushort offset = 16; offset; offset >>= 1)
            partial += simd_shuffle_xor(partial, offset);
        total += partial;
    }
    return moe_round(total);
}

kernel void moe_draft_gate(device const bfloat *gu [[buffer(0)]],
                           device const float *x [[buffer(1)]],
                           device const uint *picks [[buffer(2)]],
                           device float *act [[buffer(3)]],
                           uint2 g [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint simd [[simdgroup_index_in_threadgroup]]) {
    uint col = g.x * 4 + simd;
    gu += (picks[g.y] * 1024 + col) * 2048;
    x += (g.y / 8) * 2048;
    float gate = moe_draft_dot(gu, x, 2048, lane);
    float up = moe_draft_dot(gu + 512 * 2048, x, 2048, lane);
    if (lane == 0) act[g.y * 512 + col] = moe_draft_act(gate, up);
}

kernel void moe_draft_down(device const bfloat *down [[buffer(0)]],
                           device const float *act [[buffer(1)]],
                           device const uint *picks [[buffer(2)]],
                           device float *out [[buffer(3)]],
                           uint2 g [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint simd [[simdgroup_index_in_threadgroup]]) {
    uint col = g.x * 4 + simd;
    down += (picks[g.y] * 2048 + col) * 512;
    float sum = moe_draft_dot(down, act + g.y * 512, 512, lane);
    if (lane == 0) out[g.y * 2048 + col] = sum;
}

kernel void moe_draft_shared(device const float *gate [[buffer(0)]],
                             device const float *up [[buffer(1)]],
                             device float *act [[buffer(2)]],
                             uint2 p [[thread_position_in_grid]]) {
    uint i = p.y * 512 + p.x;
    act[i] = moe_draft_act(gate[i], up[i]);
}
