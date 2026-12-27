const std = @import("std");
const device = @import("device.zig");
const weights = @import("weights.zig");
const Arena = device.Arena;
const Buf = device.Buf;
const dispatch = device.dispatch;
const Matrix = weights.Matrix;
const Weights = weights.Weights;

const vocab = 248320;
const window = 32;

// Names are only used at bind time. Plans retain numeric views, not the index.
const Bind = struct {
    w: *const Weights,
    stem: []const u8,

    fn child(b: Bind, buf: []u8, suffix: []const u8) !Bind {
        return .{ .w = b.w, .stem = try std.fmt.bufPrint(buf, "{s}.{s}", .{ b.stem, suffix }) };
    }

    fn matrix(b: Bind, suffix: []const u8, k: usize, n: usize) !Matrix {
        var buf: [128]u8 = undefined;
        return b.w.matrix((try b.child(&buf, suffix)).stem, k, n);
    }

    fn tensor(b: Bind, suffix: []const u8, bytes: usize) !Buf {
        var buf: [128]u8 = undefined;
        return b.w.tensor((try b.child(&buf, suffix)).stem, bytes);
    }
};

fn denseRows(rows: usize) !void {
    if (rows == 0 or rows > window) return error.InvalidRows;
}

const Mode = enum(u32) { linear, silu, sigmoid };

fn dense(m: *const Matrix, x: Buf, y: Buf, rows: usize, mode: Mode) !void {
    // MTP projects all four streams as separate rows.
    if (rows == 0 or rows > 4 * window) return error.InvalidRows;
    const k = m.k;
    const n = m.n;
    if (rows * k > std.math.maxInt(u32) or rows * n > std.math.maxInt(u32) or
        x.size < rows * k * 4 or y.size < rows * n * 4) return error.InvalidProjection;
    const tile: usize = if (rows == 1) 1 else if (rows <= 4) 4 else 8;
    const batches = (rows + tile - 1) / tile;
    const narrow = n <= 256 or n % 2 != 0;
    const groups = if (narrow) n else (n + 7) / 8;
    const threads: usize = if (narrow) 256 else 128;
    const args = [_]u32{ @intCast(rows), @intCast(k), @intCast(n), @backingInt(mode) };
    if (m.bits == 8) {
        try dispatch(.dense_q8, &.{ x, y, m.weight, m.scales, m.biases }, &args, groups, batches, threads);
    } else {
        try dispatch(.dense_bf16, &.{ x, y, m.weight }, &args, groups, batches, threads);
    }
}

pub fn project(m: *const Matrix, x: Buf, y: Buf, rows: usize) !void {
    try dense(m, x, y, rows, .linear);
}

pub fn embed(m: *const Matrix, ids: Buf, h: Buf, rows: usize) !void {
    try denseRows(rows);
    if (m.bits != 8 or m.k != 2048 or m.n != vocab or ids.size < rows * 4 or
        h.size < rows * 8192 * 4) return error.InvalidEmbedding;
    try dispatch(.dense_embed, &.{ ids, h, m.weight, m.scales, m.biases }, &.{}, 2, rows, 256);
}

fn norm(h: Buf, gamma: Buf, normed: Buf, streams: usize, rows: usize, threads: usize) !void {
    try denseRows(rows);
    if (streams != 1 and streams != 4) return error.InvalidStreams;
    const width = streams * 2048;
    if (gamma.size != width * 2 or h.size < rows * width * 4 or normed.size < rows * width * 4)
        return error.InvalidNorm;
    try dispatch(.dense_norm, &.{ h, gamma, normed }, &.{}, streams, rows, threads);
}

pub fn draftNorm(h: Buf, gamma: Buf, normed: Buf, streams: usize, rows: usize) !void {
    try norm(h, gamma, normed, streams, rows, 32);
}

pub const Hyper = struct {
    gamma: Buf,
    down: Matrix,
    inject: ?Matrix,
    up: Matrix,

    pub fn bind(w: *const Weights, stem: []const u8, readout: bool) !Hyper {
        const b = Bind{ .w = w, .stem = stem };
        return .{
            .gamma = try b.tensor("hc_norm.weight", 8192 * 2),
            .down = try b.matrix("input_mix_weight_down", 8192, 256),
            .inject = if (readout) null else try b.matrix("block_inject_weight", 8192, 4),
            .up = try b.matrix("input_mix_weight_up", 256, 8192),
        };
    }

    pub fn run(self: *const Hyper, a: *Arena, h: Buf, mixed: Buf, inject: Buf, rows: usize) !void {
        try denseRows(rows);
        if (mixed.size < rows * 2048 * 4) return error.InvalidHyper;
        const normed = try a.scratch(rows * 8192);
        const low = try a.scratch(rows * 256);
        const up = try a.scratch(rows * 8192);
        try norm(h, self.gamma, normed, 4, rows, 256);
        try dense(&self.down, normed, low, rows, .silu);
        if (self.inject) |*m| try dense(m, normed, inject, rows, .sigmoid);
        try project(&self.up, low, up, rows);
        try dispatch(.dense_mix, &.{ normed, up, mixed }, &.{}, 8, rows, 256);
    }
};

pub fn residual(h: Buf, branch: Buf, inject: Buf, rows: usize) !void {
    try denseRows(rows);
    if (h.size < rows * 8192 * 4 or branch.size < rows * 2048 * 4 or inject.size < rows * 4 * 4)
        return error.InvalidResidual;
    try dispatch(.dense_residual, &.{ h, branch, inject }, &.{}, 8, rows, 256);
}

pub fn argmax(m: *const Matrix, a: *Arena, mixed: Buf, picks: Buf, rows: usize) !void {
    try denseRows(rows);
    if (m.k != 2048 or m.n != vocab or picks.size < rows * 4) return error.InvalidReadout;
    const logits = try a.scratch(rows * vocab);
    try project(m, mixed, logits, rows);
    const leaders = try a.scratch(rows * 485 * 2);
    try dispatch(.dense_leaders, &.{ logits, leaders }, &.{}, 485, rows, 32);
    try dispatch(.dense_argmax, &.{ leaders, picks }, &.{}, rows, 1, 32);
}

const Gdn = struct {
    qkv: Matrix,
    z: Matrix,
    decay: Matrix,
    beta: Matrix,
    taps: Buf,
    log_a: Buf,
    dt: Buf,
    norm: Buf,
    out_proj: Matrix,

    fn bind(b: Bind) !Gdn {
        return .{
            .qkv = try b.matrix("in_proj_qkv", 2048, 8192),
            .z = try b.matrix("in_proj_z", 2048, 4096),
            .decay = try b.matrix("in_proj_a", 2048, 32),
            .beta = try b.matrix("in_proj_b", 2048, 32),
            .taps = try b.tensor("conv1d.weight", 8192 * 4 * 2),
            .log_a = try b.tensor("A_log", 32 * 2),
            .dt = try b.tensor("dt_bias", 32 * 2),
            .norm = try b.tensor("norm.weight", 128 * 2),
            .out_proj = try b.matrix("out_proj", 4096, 2048),
        };
    }
};

const Indexed = struct {
    q: Matrix,
    k: Matrix,
    v: Matrix,
    q_norm: Buf,
    k_norm: Buf,
    index_qk: Matrix,
    index_q_norm: Buf,
    index_k_norm: Buf,
    out_proj: Matrix,

    fn bind(b: Bind) !Indexed {
        return .{
            .q = try b.matrix("q_proj", 2048, 8192),
            .k = try b.matrix("k_proj", 2048, 512),
            .v = try b.matrix("v_proj", 2048, 512),
            .q_norm = try b.tensor("q_norm.weight", 256 * 2),
            .k_norm = try b.tensor("k_norm.weight", 256 * 2),
            .index_qk = try b.matrix("indexer.index_qk_proj", 2048, 640),
            .index_q_norm = try b.tensor("indexer.q_layernorm.weight", 128 * 2),
            .index_k_norm = try b.tensor("indexer.k_layernorm.weight", 128 * 2),
            .out_proj = try b.matrix("o_proj", 4096, 2048),
        };
    }

    fn blocks(p: *const Indexed, a: *Arena, x: Buf, cache: Buf, pos: usize, rows: usize, capacity: usize) !Buf {
        // Dense attention ignores the block list. Keep raw keys for future sparse rows.
        if (capacity < 2052) return a.scratch(1);
        const raw = try cache.sub(capacity * 2048, capacity * 256);
        const pooled = try cache.sub(capacity * 2304, (capacity / 4) * 256);
        const qk = try a.scratch(rows * 640);
        try project(&p.index_qk, x, qk, rows);
        try dispatch(.indexed_index, &.{ qk, raw, p.index_q_norm }, &.{@intCast(pos)}, 5, rows, 32);

        // A rollback can cut through a block. Pool it again only when complete.
        const count = (pos + rows) / 4;
        const first = pos / 4;
        if (count > first) {
            try dispatch(.indexed_pool, &.{ raw, pooled, p.index_k_norm }, &.{@intCast(first)}, count - first, 1, 32);
        }
        if (count <= 512) return a.scratch(1);
        const scores = try a.scratch(rows * count);
        const chosen = try a.scratch(rows * 512);
        const args = [_]u32{ @intCast(pos), @intCast(count) };
        try dispatch(.indexed_scores, &.{ qk, pooled, scores }, &args, (count + 3) / 4, rows, 128);
        try dispatch(.indexed_select, &.{ scores, chosen }, &args, 1, rows, 256);
        return chosen;
    }
};

const Moe = struct {
    gate: Matrix,
    shared_expert_gate: Matrix,
    experts: union(enum) {
        target: Buf,
        draft: struct { gu: Buf, down: Buf, shared_gate: Matrix, shared_up: Matrix, shared_down: Matrix },
    },

    fn bind(b: Bind, layer: usize, draft: bool) !Moe {
        return .{
            .gate = try b.matrix("gate", 2048, 256),
            .shared_expert_gate = try b.matrix("shared_expert_gate", 2048, 1),
            .experts = if (draft) .{ .draft = .{
                .gu = try b.tensor("experts.gate_up_proj", 256 * 1024 * 2048 * 2),
                .down = try b.tensor("experts.down_proj", 256 * 2048 * 512 * 2),
                .shared_gate = try b.matrix("shared_expert.gate_proj", 2048, 512),
                .shared_up = try b.matrix("shared_expert.up_proj", 2048, 512),
                .shared_down = try b.matrix("shared_expert.down_proj", 512, 2048),
            } } else .{ .target = try b.w.sidecar(layer) },
        };
    }
};

pub const Layer = struct {
    before_attention: Hyper,
    attention: union(enum) { delta: Gdn, indexed: Indexed },
    before_mlp: Hyper,
    mlp: Moe,

    pub fn bind(w: *const Weights, stem: []const u8, layer: usize, draft: bool) !Layer {
        const root = Bind{ .w = w, .stem = stem };
        var buf: [128]u8 = undefined;
        return .{
            .attention = if (draft or layer % 4 == 3)
                .{ .indexed = try Indexed.bind(try root.child(&buf, "self_attn")) }
            else
                .{ .delta = try Gdn.bind(try root.child(&buf, "linear_attn")) },
            .before_attention = try Hyper.bind(w, (try root.child(&buf, "attn_hyper_connection")).stem, false),
            .before_mlp = try Hyper.bind(w, (try root.child(&buf, "mlp_hyper_connection")).stem, false),
            .mlp = try Moe.bind(try root.child(&buf, "mlp"), layer, draft),
        };
    }

    pub fn gdn(self: *const Layer, a: *Arena, x: Buf, y: Buf, conv: Buf, state: Buf, rows: usize) !void {
        const p = &self.attention.delta;
        const qkv = try a.scratch(rows * 8192);
        const z = try a.scratch(rows * 4096);
        const decay = try a.scratch(rows * 32);
        const beta = try a.scratch(rows * 32);
        const readout = try a.scratch(rows * 4096);
        try project(&p.qkv, x, qkv, rows);
        try project(&p.z, x, z, rows);
        try project(&p.decay, x, decay, rows);
        try project(&p.beta, x, beta, rows);

        // Only a verification pair gets two frames. Save row zero for rollback.
        const paired = rows == 2 and conv.size == 2 * 3 * 8192 * 2 and state.size == 2 * 32 * 128 * 128 * 4;
        const args = [_]u32{ @intCast(rows), @intFromBool(paired) };
        try dispatch(.gdn_prepare, &.{ qkv, conv, p.taps, decay, beta, p.log_a, p.dt }, &args, 64 + rows, 1, 32);
        try dispatch(.gdn_recur, &.{ qkv, decay, beta, state, readout }, &args, 8, 32, 128);
        try dispatch(.gdn_gate, &.{ readout, z, p.norm }, &args, 32, rows, 32);
        try project(&p.out_proj, readout, y, rows);
    }

    pub fn indexed(self: *const Layer, a: *Arena, x: Buf, y: Buf, cache: Buf, pos: usize, rows: usize, capacity: usize) !void {
        if (rows == 0 or rows > window or capacity > 1048576 or pos > capacity or rows > capacity - pos)
            return error.InvalidAttentionSpan;
        const p = &self.attention.indexed;
        const projections = try a.scratch(rows * 9216);
        const qg = try projections.sub(0, rows * 8192 * 4);
        const k = try projections.sub(qg.size, rows * 512 * 4);
        const v = try projections.sub(qg.size + k.size, k.size);
        const keys = try cache.sub(0, capacity * 1024);
        const values = try cache.sub(keys.size, keys.size);
        try project(&p.q, x, qg, rows);
        try project(&p.k, x, k, rows);
        try project(&p.v, x, v, rows);
        try dispatch(.indexed_qk, &.{ projections, cache, p.q_norm, p.k_norm }, &.{ @intCast(pos), @intCast(rows), @intCast(capacity) }, 20, rows, 32);
        const chosen = try p.blocks(a, x, cache, pos, rows, capacity);

        const parts = 16;
        const partial = try a.scratch(rows * 16 * parts * 258);
        const gated = try a.scratch(rows * 4096);
        const args = [_]u32{ @intCast(pos), @intCast(parts) };
        try dispatch(.indexed_part, &.{ qg, keys, values, chosen, partial }, &args, parts * 16, rows, 256);
        try dispatch(.indexed_merge, &.{ qg, partial, gated }, &args, 16, rows, 256);
        try project(&p.out_proj, gated, y, rows);
    }

    pub fn moe(self: *const Layer, a: *Arena, x: Buf, y: Buf, rows: usize) !void {
        try denseRows(rows);
        if (x.size < rows * 2048 * 4 or y.size < rows * 2048 * 4) return error.InvalidMoe;
        const p = &self.mlp;
        const logits = try a.scratch(rows * 256);
        const shared = try a.scratch(rows);
        const picks = try a.scratch(rows * 9);
        const scores = try a.scratch(rows * 9);
        try project(&p.gate, x, logits, rows);
        try project(&p.shared_expert_gate, x, shared, rows);
        const routed: u32 = @intCast(rows * 8);
        const route = [_]u32{ routed, @intFromBool(p.experts == .draft) };
        try dispatch(.moe_route, &.{ logits, shared, picks, scores }, &route, rows, 1, 32);

        // Shared slots follow all routed slots, so both paths use the same reduction.
        const act = try a.scratch(rows * 9 * 512);
        const out = try a.scratch(rows * 9 * 2048);
        switch (p.experts) {
            .draft => |*d| {
                try dispatch(.moe_draft_gate, &.{ d.gu, x, picks, act }, &.{}, 128, rows * 8, 128);
                try dispatch(.moe_draft_down, &.{ d.down, act, picks, out }, &.{}, 512, rows * 8, 128);
                const gate = try a.scratch(rows * 512);
                const up = try a.scratch(rows * 512);
                const shared_act = try act.sub(rows * 8 * 512 * 4, rows * 512 * 4);
                const shared_out = try out.sub(rows * 8 * 2048 * 4, rows * 2048 * 4);
                try project(&d.shared_gate, x, gate, rows);
                try project(&d.shared_up, x, up, rows);
                try dispatch(.moe_draft_shared, &.{ gate, up, shared_act }, &.{}, 4, rows, 128);
                try project(&d.shared_down, shared_act, shared_out, rows);
            },
            .target => |file| {
                // Reuse the gate/up partials for the down projection.
                const partials = try a.scratch(rows * 9 * 2 * 64 * 129);
                try dispatch(.moe_block, &.{ file, picks, x, partials }, &.{ routed, 0 }, 64, rows * 18, 256);
                try dispatch(.moe_finish, &.{ file, picks, partials, act }, &.{ routed, 0 }, 4, rows * 9, 32);
                try dispatch(.moe_block, &.{ file, picks, act, partials }, &.{ routed, 1 }, 64, rows * 9, 256);
                try dispatch(.moe_finish, &.{ file, picks, partials, out }, &.{ routed, 1 }, 16, rows * 9, 32);
            },
        }
        try dispatch(.moe_mix, &.{ out, scores, y }, &route, 16, rows, 128);
    }
};

pub const Ple = struct {
    const root = "model.language_model.layers.1.ple";
    const table = root ++ ".ple_embedding.ngram_embedding";
    const eos = 248044;
    const shard_rows = 1250028;
    const shard_count = 128;
    const row_bytes = 16 * 128;

    mul: [3]u64,
    sizes: [16]u64,
    offsets: [16]u64,
    shards: [shard_count]Buf,
    staging: Buf,
    scale: Buf,
    key: Matrix,
    value: Matrix,
    norm_key: Buf,
    norm_query: Buf,
    norm_conv: Buf,
    conv: Buf,

    fn vector(w: *const Weights, comptime name: []const u8, comptime count: usize) ![count]u64 {
        const b = try w.tensor(root ++ ".ple_embedding." ++ name, count * 8);
        var values: [count]u64 = undefined;
        try device.download(b, std.mem.asBytes(&values));
        for (&values) |*v| v.* = std.mem.littleToNative(u64, v.*);
        return values;
    }

    pub fn bind(w: *const Weights) !Ple {
        const mul = try vector(w, "layer_multipliers", 3);
        const sizes = try vector(w, "ngram_heads_vocab_sizes", 16);
        const offsets = try vector(w, "ngram_heads_offsets", 16);
        for (mul) |m| {
            if (m == 0 or m > std.math.maxInt(i64) / vocab) return error.InvalidPleMultiplier;
        }
        const total = shard_count * shard_rows;
        for (sizes, offsets) |size, offset| {
            if (size == 0 or size > total or offset > total - size) return error.InvalidPleRange;
        }
        var shards: [shard_count]Buf = undefined;
        for (&shards, 0..) |*shard, i| {
            var buf: [128]u8 = undefined;
            const name = try std.fmt.bufPrint(&buf, table ++ ".shard_{d}.weight", .{i});
            shard.* = try w.tensor(name, shard_rows * 128);
        }
        return .{
            .mul = mul,
            .sizes = sizes,
            .offsets = offsets,
            .shards = shards,
            .staging = try device.alloc(window * row_bytes),
            .scale = try w.tensor(table ++ ".weight_scale", 2),
            .key = try w.matrix(root ++ ".key_proj", 2048, 8192),
            .value = try w.matrix(root ++ ".value_proj", 2048, 2048),
            .norm_key = try w.tensor(root ++ ".norm_key.weight", 8192 * 2),
            .norm_query = try w.tensor(root ++ ".norm_query.weight", 8192 * 2),
            .norm_conv = try w.tensor(root ++ ".norm_conv.weight", 8192 * 2),
            .conv = try w.tensor(root ++ ".conv1d.weight", 8192 * 4 * 2),
        };
    }

    fn lookup(p: *const Ple, previous: u32, older: u32, tokens: []const u32, data: Buf, out: Buf) !void {
        if (previous >= vocab or older >= vocab) return error.InvalidPleToken;
        var prev = previous;
        var past = older;
        for (tokens, 0..) |token, i| {
            if (token >= vocab) return error.InvalidPleToken;
            // EOS may end an n-gram, but the next one cannot cross it.
            if (prev == eos) past = eos;
            const pair = (p.mul[0] * token) ^ (p.mul[1] * prev);
            const triple = pair ^ (p.mul[2] * past);
            for (0..16) |h| {
                const hash = if (h < 8) pair else triple;
                const id = p.offsets[h] + hash % p.sizes[h];
                const shard = p.shards[id / shard_rows];
                const row = try shard.sub((id % shard_rows) * 128, 128);
                try device.hostCopy(row, try data.sub(i * row_bytes + h * 128, 128));
            }
            past = prev;
            prev = token;
        }
        try dispatch(.ple_expand, &.{ data, p.scale, out }, &.{}, tokens.len * 8, 1, 256);
    }

    pub fn run(self: *const Ple, a: *Arena, hidden: Buf, tail: Buf, pos: usize, previous: u32, older: u32, tokens: []const u32, slot: usize) !void {
        const rows = tokens.len;
        // Two speculative calls can share one submission but not their input slots.
        if (rows == 0 or rows > window or slot > window - rows) return error.InvalidPleSlot;
        const data = try self.staging.sub(slot * row_bytes, rows * row_bytes);
        if (hidden.size < rows * 8192 * 4 or tail.size < 9 * 8192 * 2) return error.InvalidPleShape;
        const x = try a.scratch(rows * 2048);
        const key = try a.scratch(rows * 8192);
        const value = try a.scratch(rows * 2048);
        const normed = try a.scratch(rows * 8192);
        try self.lookup(previous, older, tokens, data, x);
        try project(&self.key, x, key, rows);
        try project(&self.value, x, value, rows);
        try dispatch(.ple_gate, &.{ key, hidden, value, self.norm_key, self.norm_query, self.norm_conv, normed }, &.{}, 4, rows, 256);
        try dispatch(.ple_conv, &.{ hidden, key, normed, self.conv, tail }, &.{ @intCast(pos), @intCast(rows) }, 64, @min(3, rows), 128);
    }
};
