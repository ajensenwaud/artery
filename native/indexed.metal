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
template <uint width, bool pool = false>
inline void indexed_norm(device const float *x, device const bfloat *gamma,
                         device float *out, uint position, uint lane) {
    float v[width / 32];
    float ss = 0;
    for (uint i = 0; i < width / 32; ++i) {
        uint d = lane + 32 * i;
        float z = x[d];
        if (pool) z = float(bfloat((z + x[d + width] + x[d + 2 * width] + x[d + 3 * width]) * 0.25f));
        v[i] = z;
        ss += z * z;
    }
    float inv = rsqrt(simd_sum(ss) / float(width) + 1e-6f);
    for (uint i = 0; i < width / 32; ++i) {
        float scale = 1.0f + float(gamma[lane + 32 * i]);
        v[i] = float(bfloat(v[i] * inv * scale));
    }
    float angle = float(position) * indexed_freq[lane];
    float c = precise::cos(angle), s = precise::sin(angle);
    out[lane] = float(bfloat(c * v[0] - s * v[1]));
    out[lane + 32] = float(bfloat(s * v[0] + c * v[1]));
    for (uint i = 2; i < width / 32; ++i) out[lane + 32 * i] = v[i];
}

kernel void indexed_qk(device float *qg [[buffer(0)]], device float *k [[buffer(1)]],
                       device const bfloat *qn [[buffer(2)]], device const bfloat *kn [[buffer(3)]],
                       constant uint *args [[buffer(30)]], uint2 g [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    // q_proj interleaves one query and one gate per head.
    bool query = g.x < 16;
    device float *head = query ? qg + (g.y * 16 + g.x) * 512 : k + (g.y * 2 + g.x - 16) * 256;
    indexed_norm<256>(head, query ? qn : kn, head, args[0] + g.y, lane);
}

kernel void indexed_index(device float *qk [[buffer(0)]], device float *raw [[buffer(1)]],
                          device const bfloat *qn [[buffer(2)]], constant uint *args [[buffer(30)]],
                          uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device float *head = qk + (5 * g.y + g.x) * 128;
    uint pos = args[0] + g.y;
    if (g.x < 4) indexed_norm<128>(head, qn, head, pos, lane);
    else for (uint i = lane; i < 128; i += 32) raw[pos * 128 + i] = head[i];
}

kernel void indexed_pool(device const float *raw [[buffer(0)]], device float *pooled [[buffer(1)]],
                         device const bfloat *kn [[buffer(2)]], constant uint *args [[buffer(30)]],
                         uint b [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint block = args[0] + b;
    indexed_norm<128, true>(raw + block * 512, kn, pooled + block * 128, block * 4, lane);
}

kernel void indexed_scores(device const float4 *qk [[buffer(0)]], device const float4 *pooled [[buffer(1)]],
                           device float *scores [[buffer(2)]], constant uint *args [[buffer(30)]],
                           uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint blocks = (args[0] + g.y + 1) / 4;
    uint b = g.x * 4 + sg;
    if (blocks <= 512 || b >= blocks) return;
    float4 k = pooled[b * 32 + lane];
    float score = 0;
    for (uint h = 0; h < 4; ++h) {
        float4 q = qk[(g.y * 5 + h) * 32 + lane];
        score += max(0.0f, simd_sum(dot(q, k)));
    }
    if (lane == 0) scores[g.y * args[1] + b] = score * 0.08838834764831845f;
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

// Each SIMD group accumulates a strided subset of a 256-key tile with
// online softmax. The eight numerators are rescaled to the tile maximum.
kernel void indexed_part(device const float4 *qg [[buffer(0)]], device const float4 *keys [[buffer(1)]],
                         device const float4 *values [[buffer(2)]], device const uint *chosen [[buffer(3)]],
                         device float *partial [[buffer(4)]], constant uint *args [[buffer(30)]],
                         uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint head = g.x / args[1], part = g.x % args[1];
    uint end = args[0] + g.y + 1;
    uint start = part * 256, stop = min(start + 256, indexed_keys(end));
    if (start >= stop) return;
    uint q = (g.y * 16 + head) * 128 + lane;
    float4 q0 = qg[q], q1 = qg[q + 32];
    float4 v0 = 0, v1 = 0;
    float peak = -INFINITY, denom = 0;
    for (uint i = start + sg; i < stop; i += 8) {
        uint token = i;
        if (end >= 2052) {
            uint block = i < 2048 ? chosen[g.y * 512 + i / 4] : end / 4;
            token = block * 4 + i % 4;
        }
        uint kv = (token * 2 + head / 8) * 64 + lane;
        float score = simd_sum(dot(q0, keys[kv]) + dot(q1, keys[kv + 32])) * 0.0625f;
        float decay = exp(-abs(score - peak));
        float old = score > peak ? decay : 1.0f;
        float weight = score > peak ? 1.0f : decay;
        peak = max(score, peak);
        denom = denom * old + weight;
        v0 = v0 * old + values[kv] * weight;
        v1 = v1 * old + values[kv + 32] * weight;
    }
    threadgroup float peaks[8], sums[8];
    threadgroup float4 vectors[8][64];
    if (!lane) peaks[sg] = peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float top = simd_max(lane < 8 ? peaks[lane] : -INFINITY);
    float rescale = exp(peak - top);
    if (!lane) sums[sg] = denom * rescale;
    vectors[sg][lane] = v0 * rescale;
    vectors[sg][lane + 32] = v1 * rescale;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    partial += (g.y * 16 * args[1] + g.x) * 258;
    float value = 0;
    for (uint i = 0; i < 8; ++i) value += vectors[i][t / 4][t % 4];
    partial[t] = value;
    float total = simd_sum(lane < 8 ? sums[lane] : 0.0f);
    if (!t) {
        partial[256] = top;
        partial[257] = total;
    }
}

kernel void indexed_merge(device const float *qg [[buffer(0)]], device const float *partial [[buffer(1)]],
                          device float *out [[buffer(2)]], constant uint *args [[buffer(30)]],
                          uint2 g [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
    uint head = g.y * 16 + g.x;
    uint count = (indexed_keys(args[0] + g.y + 1) + 255) / 256;
    partial += head * args[1] * 258;
    float peak = -INFINITY;
    for (uint i = 0; i < count; ++i) peak = max(peak, partial[i * 258 + 256]);
    float sum = 0, denom = 0;
    for (uint i = 0; i < count; ++i) {
        float w = exp(partial[i * 258 + 256] - peak);
        sum += w * partial[i * 258 + d];
        denom += w * partial[i * 258 + 257];
    }
    float gate = qg[head * 512 + 256 + d];
    float e = exp(-abs(gate));
    float sigma = (gate < 0 ? e : 1.0f) / (1.0f + e);
    out[head * 256 + d] = float(bfloat(float(bfloat(sum / denom)) * float(bfloat(sigma))));
}
