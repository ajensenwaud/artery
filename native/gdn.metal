#include <metal_stdlib>
using namespace metal;

template <typename T>
inline T gdn_sigmoid(T x) {
    T e = exp(-abs(x));
    return select(T(1), e, x < 0) / (1 + e);
}

inline float gdn_softplus(float x) {
    // Compensate for the low bits lost in 1 + e when x is very negative.
    float e = exp(-abs(x));
    float u = 1.0f + e;
    return max(x, 0.0f) + (log(u) + (e - (u - 1.0f)) / u);
}

inline void gdn_save_conv(device float4 *frame, float4 a, float4 b, float4 c) {
    frame[0] = a;
    frame[2048] = b;
    frame[4096] = c;
}

// One SIMD group owns a 128-channel head for the entire batch. Each lane
// keeps its last three raw inputs while replacing QKV in place.
kernel void gdn_prepare(device float4 *qkv [[buffer(0)]],
                        device float4 *conv [[buffer(1)]],
                        device const bfloat4 *taps [[buffer(2)]],
                        device float *decay [[buffer(3)]],
                        device float *beta [[buffer(4)]],
                        device const bfloat *log_a [[buffer(5)]],
                        device const bfloat *dt [[buffer(6)]],
                        constant uint *args [[buffer(30)]],
                        uint head [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    // Extra groups compute the two recurrent gates, one token per group.
    if (head >= 64) {
        uint i = (head - 64) * 32 + lane;
        float x = decay[i] + float(dt[lane]);
        decay[i] = exp(-exp(float(log_a[lane])) * gdn_softplus(x));
        beta[i] = float(bfloat(gdn_sigmoid(beta[i])));
        return;
    }

    uint i = head * 32 + lane;
    taps += 4 * i;
    float4x4 w = transpose(float4x4(float4(taps[0]), float4(taps[1]),
                                    float4(taps[2]), float4(taps[3])));
    float4 a = conv[i], b = conv[2048 + i], c = conv[4096 + i];
    for (uint t = 0; t < args[0]; ++t) {
        uint at = t * 2048 + i;
        float4 d = qkv[at];
        float4 x = float4(bfloat4(a * w[0] + b * w[1] + c * w[2] + d * w[3]));
        float4 y = float4(bfloat4(x * gdn_sigmoid(x)));
        if (head < 32) {
            float inv = rsqrt(simd_sum(dot(y, y)) + 1e-6f);
            y *= head < 16 ? inv * rsqrt(128.0f) : inv;
        }
        qkv[at] = y;
        a = b; b = c; c = d;
        if (args[1] && t == 0) gdn_save_conv(conv + 3 * 2048 + i, a, b, c);
    }
    gdn_save_conv(conv + i, a, b, c);
}

inline void gdn_save_state(device float4 *tile, float4x4 s) {
    tile[0] = s[0];
    tile[32] = s[1];
    tile[64] = s[2];
    tile[96] = s[3];
}

// Each SIMD group updates four value channels. Across the 32 lanes the
// four columns of s each span one complete 128-element state row.
kernel void gdn_recur(device const float4 *qkv [[buffer(0)]],
                      device const float *decay [[buffer(1)]],
                      device const float *beta [[buffer(2)]],
                      device float4 *state [[buffer(3)]],
                      device float4 *readout [[buffer(4)]],
                      constant uint *args [[buffer(30)]],
                      uint2 group [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    uint head = group.y;
    uint v = head * 32 + group.x * 4 + sg;
    uint k = (head / 2) * 32 + lane;
    device float4 *tile = state + v * 128 + lane;
    float4x4 s(tile[0], tile[32], tile[64], tile[96]);
    for (uint t = 0; t < args[0]; ++t) {
        device const float4 *row = qkv + t * 2048;
        float4 key = row[512 + k];
        float4 query = row[k];
        float4 value = row[1024 + v];
        s *= decay[t * 32 + head];
        float4 prediction = simd_sum(key * s);
        float4 delta = (value - prediction) * beta[t * 32 + head];
        for (uint j = 0; j < 4; ++j) s[j] = fma(key, delta[j], s[j]);
        float4 out = simd_sum(query * s);
        if (lane == 0) readout[t * 1024 + v] = float4(bfloat4(out));
        if (args[1] && t == 0) gdn_save_state(tile + 32 * 128 * 32, s);
    }
    gdn_save_state(tile, s);
}

// Unlike the residual norms this weight is a direct multiplier, not 1+w.
kernel void gdn_gate(device float4 *readout [[buffer(0)]],
                     device const float4 *z [[buffer(1)]],
                     device const bfloat4 *norm [[buffer(2)]],
                     uint2 group [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    uint i = (group.y * 32 + group.x) * 32 + lane;
    float4 x = readout[i];
    float inv = rsqrt(simd_sum(dot(x, x)) / 128.0f + 1e-6f);
    float4 unit = float4(bfloat4(x * inv));
    float4 weighted = float4(bfloat4(unit * float4(norm[lane])));
    readout[i] = float4(bfloat4(weighted * gdn_sigmoid(z[i])));
}
