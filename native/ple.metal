#include <metal_stdlib>
using namespace metal;

static inline float ple_weight(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

static inline float ple_bf(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return as_type<float>((u & 0xffff0000u) | 0x400000u);
    return as_type<float>((u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u);
}

kernel void ple_expand(device const uchar *codes [[buffer(0)]],
                       device const ushort *scale [[buffer(1)]],
                       device float *out [[buffer(2)]],
                       uint i [[thread_position_in_grid]]) {
    // E4M3FN uses bias 7. Exponent 15 is finite except for mantissa 7.
    uint code = codes[i], mag = code & 127u;
    float x = mag < 8 ? float(mag) / 512.0f : as_type<float>((120u << 23) + (mag << 20));
    if (mag == 127) x = NAN;
    out[i] = ple_bf((code < 128 ? x : -x) * ple_weight(*scale));
}

// One group of 256 threads reduces one stream. Each reduction owns its eight partials.
template<typename T>
static inline T ple_sum(T x, threadgroup T *partial, uint t) {
    uint lane = t % 32;
    T sum = simd_sum(x);
    if (lane == 0) partial[t / 32] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Qwen4 accumulates the eight SIMD partials in order, not a second tree.
    T total = T(0);
    for (uint i = 0; i < 8; ++i) total += partial[i];
    return total;
}

kernel void ple_gate(device float *key [[buffer(0)]],
                     device const float *hidden [[buffer(1)]],
                     device const float *value [[buffer(2)]],
                     device const ushort *kn [[buffer(3)]],
                     device const ushort *qn [[buffer(4)]],
                     device const ushort *cn [[buffer(5)]],
                     device float *normed [[buffer(6)]],
                     uint2 group [[threadgroup_position_in_grid]],
                     uint t [[thread_index_in_threadgroup]]) {
    threadgroup float2 squares[8];
    threadgroup float products[8], energy[8];
    uint col = group.x * 2048 + t;
    uint at = group.y * 8192 + col;
    float2 pair[8], ss = 0.0f;
    for (uint j = 0; j < 8; ++j) {
        uint i = at + j * 256;
        pair[j] = float2(key[i], hidden[i]);
        ss = fma(pair[j], pair[j], ss);
    }
    float2 inv = rsqrt(ple_sum(ss, squares, t) / 2048.0f + 1e-6f);
    float dot = 0.0f;
    for (uint j = 0; j < 8; ++j) {
        uint i = col + j * 256;
        float2 x = pair[j] * inv;
        float k = ple_bf(x.x * (1.0f + ple_weight(kn[i])));
        float q = ple_bf(x.y * (1.0f + ple_weight(qn[i])));
        dot += ple_bf(k * q);
    }
    float score = ple_bf(ple_bf(ple_sum(dot, products, t)) / precise::sqrt(2048.0f));
    float root = ple_bf(precise::sqrt(max(abs(score), 1e-6f)));
    float signed_root = score > 0 ? root : (score < 0 ? -root : score);
    float gate = ple_bf(1.0f / (1.0f + exp(-signed_root)));

    // All four streams share one projected value but have separate gates and RMS scales.
    float gated[8], sq = 0.0f;
    for (uint j = 0; j < 8; ++j) {
        gated[j] = ple_bf(value[group.y * 2048 + t + j * 256] * gate);
        sq = fma(gated[j], gated[j], sq);
    }
    float rms = rsqrt(ple_sum(sq, energy, t) / 2048.0f + 1e-6f);
    for (uint j = 0; j < 8; ++j) {
        key[at + j * 256] = gated[j];
        normed[at + j * 256] = ple_bf(gated[j] * rms * (1.0f + ple_weight(cn[col + j * 256])));
    }
}

kernel void ple_conv(device float *hidden [[buffer(0)]],
                     device const float *gated [[buffer(1)]],
                     device const float *normed [[buffer(2)]],
                     device const ushort *weights [[buffer(3)]],
                     device ushort *tail [[buffer(4)]],
                     constant uint *args [[buffer(30)]],
                     uint2 gid [[thread_position_in_grid]]) {
    // Each thread owns a channel and a phase. The three phases have disjoint ring slots.
    uint col = gid.x, pos = args[0] + gid.y;
    float a = pos < 9 ? 0 : ple_weight(tail[(pos % 9) * 8192 + col]);
    float b = pos < 6 ? 0 : ple_weight(tail[((pos + 3) % 9) * 8192 + col]);
    float c = pos < 3 ? 0 : ple_weight(tail[((pos + 6) % 9) * 8192 + col]);
    float4 w = float4(ple_weight(weights[col * 4]), ple_weight(weights[col * 4 + 1]),
                      ple_weight(weights[col * 4 + 2]), ple_weight(weights[col * 4 + 3]));
    for (uint r = gid.y; r < args[1]; r += 3) {
        uint i = r * 8192 + col;
        float d = normed[i];
        float x = ple_bf(fma(d, w.w, fma(c, w.z, fma(b, w.y, a * w.x))));
        // Avoid overflow in exp(-x) and premature flushing of exp(x) to zero.
        float act;
        if (x < -80.0f) {
            float half_exp = precise::exp(0.5f * x);
            act = ple_bf((x * half_exp) * half_exp);
        } else {
            float e = precise::exp(-abs(x));
            act = ple_bf((x < 0 ? x * e : x) / (1.0f + e));
        }
        hidden[i] = ple_bf(hidden[i] + ple_bf(gated[i] + act));
        // normed already holds BF16-rounded activations.
        tail[((args[0] + r) % 9) * 8192 + col] = ushort(as_type<uint>(d) >> 16);
        a = b;
        b = c;
        c = d;
    }
}
