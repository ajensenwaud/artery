#include <metal_stdlib>
using namespace metal;

// 1 / float(10,000,000 ^ (i / 32)), with the reciprocal also rounded to FP32.
constant float indexed_freq[32] = {
    1.000000000e+00f, 6.042963862e-01f, 3.651741445e-01f, 2.206733972e-01f,
    1.333521456e-01f, 8.058421314e-02f, 4.869675264e-02f, 2.942727320e-02f,
    1.778279431e-02f, 1.074607857e-02f, 6.493816618e-03f, 3.924189601e-03f,
    2.371373819e-03f, 1.433012658e-03f, 8.659643354e-04f, 5.232990952e-04f,
    3.162277862e-04f, 1.910952997e-04f, 1.154781930e-04f, 6.978305464e-05f,
    4.216965317e-05f, 2.548296652e-05f, 1.539926416e-05f, 9.305720596e-06f,
    5.623413472e-06f, 3.398208264e-06f, 2.053524895e-06f, 1.240937763e-06f,
    7.498942409e-07f, 4.531583784e-07f, 2.738419767e-07f, 1.654817083e-07f,
};

// One SIMD group per head. Each lane owns both members of a rotary pair.
template <uint width, bool pool = false, typename Input, typename Output>
inline void indexed_norm(device const Input *x, device const bfloat *gamma,
                         device Output *out, uint position, uint lane) {
    float v[width / 32];
    float ss = 0;
    for (uint i = 0; i < width / 32; ++i) {
        uint d = lane + 32 * i;
        float z = float(x[d]);
        if (pool) {
            for (uint j = 1; j < 4; ++j) z += float(x[d + j * width]);
            z = float(bfloat(z * 0.25f));
        }
        v[i] = z;
        // Sum each contiguous group of 32 before adding the groups in order.
        ss += simd_sum(z * z);
    }
    float inv = fast::rsqrt(ss / float(width) + 1e-6f);
    for (uint i = 0; i < width / 32; ++i) {
        float scale = 1.0f + float(gamma[lane + 32 * i]);
        v[i] = float(bfloat(v[i] * inv * scale));
    }
    float angle = float(position) * indexed_freq[lane];
    float c = precise::cos(angle), s = precise::sin(angle);
    out[lane] = Output(bfloat(v[0] * c - v[1] * s));
    out[lane + 32] = Output(bfloat(v[0] * s + v[1] * c));
    for (uint i = 2; i < width / 32; ++i) out[lane + 32 * i] = Output(v[i]);
}

kernel void indexed_qk(device float *qg [[buffer(0)]], device bfloat *cache [[buffer(1)]],
                       device const bfloat *qn [[buffer(2)]], device const bfloat *kn [[buffer(3)]],
                       constant uint *args [[buffer(30)]], uint2 g [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    // q_proj interleaves one query and one gate per head.
    uint pos = args[0] + g.y;
    if (g.x < 16) {
        device float *head = qg + (g.y * 16 + g.x) * 512;
        indexed_norm<256>(head, qn, head, pos, lane);
        return;
    }

    // Projection scratch and cache both store all K rows followed by all V rows.
    uint rows = args[1], capacity = args[2];
    uint plane = (g.x - 16) / 2, offset = (g.x % 2) * 256;
    device const float *src = qg + rows * 8192 + (plane * rows + g.y) * 512 + offset;
    device bfloat *dst = cache + (plane * capacity + pos) * 512 + offset;
    if (plane == 0) indexed_norm<256>(src, kn, dst, pos, lane);
    else for (uint i = lane; i < 256; i += 32) dst[i] = bfloat(src[i]);
}

kernel void indexed_index(device float *qk [[buffer(0)]], device bfloat *raw [[buffer(1)]],
                          device const bfloat *qn [[buffer(2)]], constant uint *args [[buffer(30)]],
                          uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device float *head = qk + (5 * g.y + g.x) * 128;
    uint pos = args[0] + g.y;
    if (g.x < 4) indexed_norm<128>(head, qn, head, pos, lane);
    else for (uint i = lane; i < 128; i += 32) raw[pos * 128 + i] = bfloat(head[i]);
}

kernel void indexed_pool(device const bfloat *raw [[buffer(0)]], device bfloat *pooled [[buffer(1)]],
                         device const bfloat *kn [[buffer(2)]], constant uint *args [[buffer(30)]],
                         uint b [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint block = args[0] + b;
    indexed_norm<128, true>(raw + block * 512, kn, pooled + block * 128, block * 4, lane);
}

kernel void indexed_scores(device const float4 *qk [[buffer(0)]], device const bfloat4 *pooled [[buffer(1)]],
                           device float *scores [[buffer(2)]], constant uint *args [[buffer(30)]],
                           uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint blocks = (args[0] + g.y + 1) / 4;
    uint b = g.x * 4 + sg;
    if (blocks <= 512 || b >= blocks) return;
    float4 k = float4(pooled[b * 32 + lane]);
    float score = 0;
    for (uint h = 0; h < 4; ++h) {
        float4 q = qk[(g.y * 5 + h) * 32 + lane];
        float acc = 0;
        for (uint i = 0; i < 4; ++i) acc = fma(q[i], k[i], acc);
        score += max(0.0f, simd_sum(acc));
    }
    if (lane == 0) scores[g.y * args[1] + b] = score / precise::sqrt(128.0f);
}

// Nonnegative FP32 scores are ordered by their unsigned bits. Find the
// 512th largest, then take earlier ties and emit blocks in temporal order.
kernel void indexed_select(device const uint *scores [[buffer(0)]], device uint *chosen [[buffer(1)]],
                           constant uint *args [[buffer(30)]], uint2 g [[threadgroup_position_in_grid]],
                           uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint blocks = (args[0] + g.y + 1) / 4;
    if (blocks <= 512) return;
    scores += g.y * args[1];
    chosen += g.y * 512;
    threadgroup uint counts[8];
    uint cutoff = 0;
    uint above = 0;
    for (uint bit = 1u << 30; bit; bit >>= 1) {
        uint candidate = cutoff | bit;
        uint n = 0;
        for (uint i = t; i < blocks; i += 256) n += scores[i] >= candidate;
        uint votes = simd_sum(n);
        if (lane == 0) counts[sg] = votes;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint total = simd_sum(lane < 8 ? counts[lane] : 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (total >= 512) cutoff = candidate;
        else above = total;
    }
    if (sg != 0) return;
    uint emitted = 0, ties = 0;
    for (uint first = 0; first < blocks; first += 32) {
        uint b = first + lane;
        uint score = b < blocks ? scores[b] : 0;
        uint tied = b < blocks && score == cutoff;
        uint rank = ties + simd_prefix_exclusive_sum(tied);
        uint take = score > cutoff || (tied && rank < 512 - above);
        uint dst = emitted + simd_prefix_exclusive_sum(take);
        if (take) chosen[dst] = b;
        ties += simd_sum(tied);
        emitted += simd_sum(take);
    }
}

inline uint indexed_keys(uint end) {
    return end < 2052 ? end : 2048 + end % 4;
}

// Eight SIMD groups split each part by key. Each lane owns eight adjacent
// dimensions so that its FP32 dot product has the stock accumulation order.
kernel void indexed_part(device const float4 *qg [[buffer(0)]], device const bfloat4 *keys [[buffer(1)]],
                         device const bfloat4 *values [[buffer(2)]], device const uint *chosen [[buffer(3)]],
                         device float *partial [[buffer(4)]], constant uint *args [[buffer(30)]],
                         uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint head = g.x / args[1], part = g.x % args[1];
    uint end = args[0] + g.y + 1;
    uint count = indexed_keys(end);
    uint start = part * count / args[1], stop = (part + 1) * count / args[1];
    partial += (g.y * 16 * args[1] + g.x) * 258;
    if (start == stop) {
        partial[t] = 0;
        if (!t) {
            partial[256] = -INFINITY;
            partial[257] = 0;
        }
        return;
    }
    uint q = (g.y * 16 + head) * 128 + lane * 2;
    float4 q0 = qg[q] * 0.0625f, q1 = qg[q + 1] * 0.0625f;
    float4 v0 = 0, v1 = 0;
    float peak = -INFINITY, denom = 0;
    for (uint i = start + sg; i < stop; i += 8) {
        uint token = i;
        if (end >= 2052) {
            uint block = i < 2048 ? chosen[g.y * 512 + i / 4] : end / 4;
            token = block * 4 + i % 4;
        }
        uint kv = (token * 2 + head / 8) * 64 + lane * 2;
        float4 k0 = float4(keys[kv]), k1 = float4(keys[kv + 1]);
        float score = 0;
        for (uint d = 0; d < 4; ++d) score = fma(q0[d], k0[d], score);
        for (uint d = 0; d < 4; ++d) score = fma(q1[d], k1[d], score);
        score = simd_sum(score);
        float next = max(peak, score);
        float old = fast::exp(peak - next), weight = fast::exp(score - next);
        peak = next;
        denom = fma(denom, old, weight);
        v0 = fma(float4(weight), float4(values[kv]), v0 * old);
        v1 = fma(float4(weight), float4(values[kv + 1]), v1 * old);
    }
    threadgroup float peaks[8], sums[8];
    threadgroup float4 vectors[8][64];
    if (!lane) {
        peaks[sg] = peak;
        sums[sg] = denom;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float top = simd_max(lane < 8 ? peaks[lane] : -INFINITY);
    float rescale = peak == -INFINITY ? 0.0f : fast::exp(peak - top);
    vectors[sg][lane * 2] = v0 * rescale;
    vectors[sg][lane * 2 + 1] = v1 * rescale;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float value = 0;
    for (uint i = 0; i < 8; ++i) value += vectors[i][t / 4][t % 4];
    partial[t] = value;
    if (!t) {
        float total = 0;
        for (uint i = 0; i < 8; ++i) {
            // Round the scaled denominator before adding it. A guarded +=
            // contracts to an FMA and can flip the final BF16 attention value.
            total += peaks[i] == -INFINITY ? 0.0f : sums[i] * fast::exp(peaks[i] - top);
        }
        partial[256] = top;
        partial[257] = total;
    }
}

kernel void indexed_merge(device const float *qg [[buffer(0)]], device const float *partial [[buffer(1)]],
                          device float *out [[buffer(2)]], constant uint *args [[buffer(30)]],
                          uint2 g [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
    uint head = g.y * 16 + g.x;
    uint count = args[1];
    partial += head * count * 258;
    float peak = -INFINITY;
    for (uint i = 0; i < count; ++i) peak = max(peak, partial[i * 258 + 256]);
    float sum = 0, denom = 0;
    for (uint i = 0; i < count; ++i) {
        float m = partial[i * 258 + 256];
        float w = m == -INFINITY ? 0.0f : fast::exp(m - peak);
        sum = fma(partial[i * 258 + d], w, sum);
        denom = fma(partial[i * 258 + 257], w, denom);
    }
    float gate = qg[head * 512 + 256 + d];
    float e = precise::exp(-abs(gate));
    float sigma = (gate < 0 ? e : 1.0f) / (1.0f + e);
    out[head * 256 + d] = float(bfloat(float(bfloat(sum / denom)) * float(bfloat(sigma))));
}
