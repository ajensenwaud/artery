const std = @import("std");
const graph = @import("hybrid_graph");
const device = @import("device.zig");
const Buf = device.Buf;
const ops = @import("ops.zig");
const Weights = @import("weights.zig").Weights;
const Matrix = @import("weights.zig").Matrix;
const storage = @import("state.zig");
const State = storage.State;

const capacity = storage.capacity;
const window = storage.window;
const hidden = 2048;
const streams = 4;
const wide = hidden * streams;
const wide_bytes = storage.wide_bytes;
const vocab = 248320;
const eos = 248044;
const kv_bytes = (capacity * 1152 + (capacity / 4) * 128) * 2;
const layer_count = 40;
const mtp_layout = [_]graph.Layer{.{ .kind = .indexed_attention, .feed_forward = .routed }};

const Draft = struct {
    layer: ops.Layer,
    kv: Buf,
    norm_embedding: Buf,
    norm_hidden: Buf,
    embedding: Matrix,
    hidden_projection: Matrix,
    mixer: ops.Hyper,
    ids: Buf,
};

pub const Plan = struct {
    geometry: graph.Geometry,
    layers: [layer_count]ops.Layer,
    kv: [layer_count / 4]Buf,
    mtp: ?Draft,
    embedding: Matrix,
    ple: ops.Ple,
    mixer: ops.Hyper,
    head: Matrix,
    ids: Buf,

    pub fn bind(w: *const Weights, mtp: bool) !Plan {
        var plan: Plan = undefined;
        plan.geometry = w.geometry;
        for (&plan.layers, 0..) |*layer, i| {
            var buf: [64]u8 = undefined;
            const stem = try std.fmt.bufPrint(&buf, "model.language_model.layers.{d}", .{i});
            layer.* = try ops.Layer.bind(w, stem, i, false);
            if (plan.geometry.layers[i].kind == .indexed_attention) plan.kv[i / 4] = try device.alloc(kv_bytes);
        }
        // Both embeddings can be queued before a single submission.
        plan.mtp = if (mtp) .{
            .layer = try ops.Layer.bind(w, "mtp.layers.0", layer_count, true),
            .kv = try device.alloc(kv_bytes),
            .norm_embedding = try w.tensor("mtp.pre_fc_norm_embedding.weight", hidden * 2),
            .norm_hidden = try w.tensor("mtp.pre_fc_norm_hidden.weight", wide * 2),
            .embedding = try w.matrix("mtp.fc_embedding", hidden, hidden),
            .hidden_projection = try w.matrix("mtp.fc_hidden", hidden, hidden),
            .mixer = try ops.Hyper.bind(w, "mtp.hyper_connection_mixer", true),
            .ids = try device.alloc(window * 4),
        } else null;
        plan.embedding = try w.matrix("model.language_model.embed_tokens", hidden, vocab);
        plan.ple = try ops.Ple.bind(w);
        plan.mixer = try ops.Hyper.bind(w, "model.language_model.hyper_connection_mixer", true);
        plan.head = try w.matrix("lm_head", hidden, vocab);
        plan.ids = try device.alloc(window * 4);
        return plan;
    }

    pub fn forward(self: *const Plan, s: *const State, history: []const u32, ids: []const u32, outputs: usize, verify: bool) !void {
        const pos = history.len;
        var batch: Batch = .{
            .plan = self,
            .state = s,
            .arena = .{ .buffer = s.workspace },
            .pos = pos,
            .outputs = outputs,
            .verify = verify,
            .previous = if (pos > 0) history[pos - 1] else eos,
            .older = if (pos > 1) history[pos - 2] else eos,
        };
        try batch.run(self.geometry.layers, ids);
    }

    pub fn draft(self: *const Plan, s: *const State, features: Buf, ids: []const u32, pos: usize, finish: bool) !void {
        var batch: Batch = .{
            .plan = self,
            .state = s,
            .arena = .{ .buffer = s.workspace },
            .pos = pos,
            .outputs = @intFromBool(finish),
            .features = features,
        };
        try batch.run(&mtp_layout, ids);
    }
};

// TensorFold owns traversal. A batch borrows the device state; the generation
// loop owns committed history and any rollback after verification.
const Batch = struct {
    pub const Tensor = Buf;
    const Mix = struct { mixed: Buf, injection: ?Buf };
    const Phase = enum { ready, embedding, attention, attend, attended, mlp, route, routed, head, complete, advanced, poisoned };

    plan: *const Plan,
    state: *const State,
    arena: device.Arena,
    pos: usize,
    outputs: usize,
    features: ?Buf = null,
    verify: bool = false,
    previous: u32 = eos,
    older: u32 = eos,
    rows: usize = 0,
    cursor: usize = 0,
    phase: Phase = .ready,
    base: usize = 0,
    temp: usize = 0,
    mixed: Buf = undefined,
    branch: Buf = undefined,
    inject: Buf = undefined,

    fn run(self: *Batch, layout: []const graph.Layer, ids: []const u32) !void {
        var geometry = self.plan.geometry;
        geometry.layers = layout;
        _ = try @import("qwen4").graph.forward(self, geometry, self, ids);
    }

    pub fn layers(self: *const Batch) usize {
        return if (self.features != null) mtp_layout.len else self.plan.geometry.layers.len;
    }

    pub fn admit(self: *Batch, rows: usize) !void {
        if (self.phase != .ready or self.state.mtp != (self.plan.mtp != null)) return error.InvalidGraphState;
        if (rows == 0 or rows > window or self.outputs > rows or self.pos > capacity - rows) return error.InvalidBatch;
        if (self.verify and (!self.state.mtp or rows != 2)) return error.InvalidVerification;
        if (self.features) |features| {
            if (!self.state.mtp or features.size < rows * wide_bytes) return error.InvalidDraft;
        }
        if (self.previous >= vocab or self.older >= vocab) return error.TokenOutOfRange;
        self.rows = rows;
        self.phase = .embedding;
    }

    pub fn poison(self: *Batch) void {
        self.phase = .poisoned;
    }

    pub fn advanced(self: *Batch, ids: []const u32) !void {
        if (self.phase != .complete or self.cursor != self.layers() or ids.len != self.rows) return error.InvalidGraphState;
        self.pos += ids.len;
        self.phase = .advanced;
    }

    pub fn embed(self: *Batch, ids: []const u32, width: usize, count: usize) !Buf {
        if (self.phase != .embedding or width != hidden or count != streams or ids.len != self.rows) return error.InvalidGraphState;
        self.phase = .attention;
        const rows = self.rows;
        const features = self.features orelse {
            const h = try self.state.features.sub(wide_bytes, rows * wide_bytes);
            try device.upload(self.plan.ids, std.mem.sliceAsBytes(ids));
            try ops.embed(&self.plan.embedding, self.plan.ids, h, rows);
            return h;
        };
        const p = &self.plan.mtp.?;
        const a = &self.arena;
        const h = try a.scratch(rows * wide);
        self.base = a.used;
        const raw = try a.scratch(rows * hidden);
        const unit = try a.scratch(rows * hidden);
        const emb = try a.scratch(rows * hidden);
        const norm = try a.scratch(rows * wide);
        try device.upload(p.ids, std.mem.sliceAsBytes(ids));
        try ops.embed(&self.plan.embedding, p.ids, h, rows);
        try device.dispatch(.draft_compact, &.{ h, raw }, &.{}, 2, rows, 256);
        try ops.draftNorm(raw, p.norm_embedding, unit, 1, rows);
        try ops.project(&p.embedding, unit, emb, rows);
        try ops.draftNorm(features, p.norm_hidden, norm, streams, rows);
        try ops.project(&p.hidden_projection, norm, h, rows * streams);
        try device.dispatch(.draft_add, &.{ h, emb }, &.{}, 8, rows, 256);
        a.used = self.base;
        return h;
    }

    pub fn ple(self: *Batch, i: usize, _: *Batch, ids: []const u32, h: Buf) !Buf {
        if (self.features != null or i != 1 or i != self.cursor or self.phase != .attention) return error.InvalidPleLayer;
        const tail = try self.state.tail(false);
        const p = &self.plan.ple;
        const a = &self.arena;
        if (self.verify) {
            try p.run(a, try h.sub(0, wide_bytes), tail, self.pos, self.previous, self.older, ids[0..1], 0);
            try device.copy(tail, try self.state.tail(true));
            try p.run(a, try h.sub(wide_bytes, wide_bytes), tail, self.pos + 1, ids[0], self.previous, ids[1..], 1);
        } else {
            try p.run(a, h, tail, self.pos, self.previous, self.older, ids, 0);
        }
        a.used = 0;
        return h;
    }

    fn layer(self: *const Batch, i: usize, phase: Phase) !*const ops.Layer {
        if (i != self.cursor or i >= self.layers() or self.phase != phase) return error.InvalidGraphLayer;
        return if (self.features != null) &self.plan.mtp.?.layer else &self.plan.layers[i];
    }

    fn suffix(self: *const Batch, h: Buf, n: usize) !Buf {
        return h.sub((self.rows - n) * wide_bytes, n * wide_bytes);
    }

    fn mlpRows(self: *const Batch) usize {
        return if (self.features != null) self.outputs else self.rows;
    }

    pub fn hyper(self: *Batch, i: usize, boundary: graph.Boundary, h: Buf, inject: bool) !?Mix {
        if (inject != (boundary != .readout)) return error.InvalidGraphBoundary;
        const a = &self.arena;
        switch (boundary) {
            .attention => {
                const p = try self.layer(i, .attention);
                self.mixed = try a.scratch(self.rows * hidden);
                self.branch = try a.scratch(self.rows * hidden);
                self.inject = try a.scratch(self.rows * streams);
                self.temp = a.used;
                try p.before_attention.run(a, h, self.mixed, self.inject, self.rows);
                a.used = self.temp;
                self.phase = .attend;
            },
            .mlp => {
                const p = try self.layer(i, .mlp);
                const n = self.mlpRows();
                if (n != 0) {
                    a.used = self.temp;
                    try p.before_mlp.run(a, try self.suffix(h, n), self.mixed, self.inject, n);
                    a.used = self.temp;
                }
                self.phase = .route;
            },
            .readout => {
                if (i != 0 or self.cursor != self.layers() or self.phase != .attention) return error.InvalidGraphBoundary;
                self.phase = .head;
                const n = self.outputs;
                if (n == 0) return .{ .mixed = h, .injection = null };
                const mixed = try a.scratch(n * hidden);
                const mixer = if (self.features != null) &self.plan.mtp.?.mixer else &self.plan.mixer;
                try mixer.run(a, try self.suffix(h, n), mixed, mixed, n);
                return .{ .mixed = mixed, .injection = null };
            },
        }
        return .{ .mixed = self.mixed, .injection = self.inject };
    }

    pub fn delta(self: *Batch, i: usize, _: *Batch, x: Buf) !Buf {
        const p = try self.layer(i, .attend);
        if (self.features != null or self.plan.geometry.layers[i].kind != .linear_attention) return error.InvalidGraphLayer;
        const conv = try self.state.delta(i, true, self.verify);
        const state = try self.state.delta(i, false, self.verify);
        try p.gdn(&self.arena, x, self.branch, conv, state, self.rows);
        self.phase = .attended;
        return self.branch;
    }

    pub fn indexed(self: *Batch, i: usize, _: *Batch, x: Buf) !Buf {
        const p = try self.layer(i, .attend);
        if (self.features == null and self.plan.geometry.layers[i].kind != .indexed_attention) return error.InvalidGraphLayer;
        const kv = if (self.features != null) self.plan.mtp.?.kv else self.plan.kv[i / 4];
        try p.indexed(&self.arena, x, self.branch, kv, self.pos, self.rows, capacity);
        self.phase = .attended;
        return self.branch;
    }

    pub fn routed(self: *Batch, i: usize, x: Buf) !Buf {
        const p = try self.layer(i, .route);
        const n = self.mlpRows();
        if (n != 0) try p.moe(&self.arena, x, self.branch, n);
        self.phase = .routed;
        return self.branch;
    }

    pub fn writeback(self: *Batch, h: Buf, branch: Buf, inject: Buf) !Buf {
        // Teacher forcing stops at the draft KV write. A proposal needs only
        // the final row after the first residual.
        const n = self.mlpRows();
        switch (self.phase) {
            .attended => {
                if (n != 0) try ops.residual(h, branch, inject, self.rows) else self.arena.used = self.base;
                self.phase = .mlp;
            },
            .routed => {
                if (n != 0) try ops.residual(try self.suffix(h, n), branch, inject, n);
                self.arena.used = self.base;
                self.cursor += 1;
                self.phase = .attention;
            },
            else => return error.InvalidGraphBoundary,
        }
        return h;
    }

    pub fn head(self: *Batch, mixed: Buf) !Buf {
        if (self.phase != .head) return error.InvalidGraphBoundary;
        if (self.outputs != 0) try ops.argmax(&self.plan.head, &self.arena, mixed, self.state.picks, self.outputs);
        self.phase = .complete;
        return self.state.picks;
    }

    // TensorFold type-checks its fallback paths even for fused HC and routed layers.
    pub fn hcNorm(_: *Batch, _: usize, _: graph.Boundary, _: Buf, _: usize, _: f32) !Buf {
        return error.UnfusedHyper;
    }
    pub fn hcProject(_: *Batch, _: usize, _: graph.Boundary, _: graph.Projection, _: Buf) !Buf {
        return error.UnfusedHyper;
    }
    pub fn hcActivate(_: *Batch, _: Buf, _: usize) !Buf {
        return error.UnfusedHyper;
    }
    pub const hcInjection = hcActivate;
    pub fn hcMix(_: *Batch, _: Buf, _: Buf, _: usize) !Buf {
        return error.UnfusedHyper;
    }
    pub fn denseProject(_: *Batch, _: usize, _: graph.Projection, _: Buf) !Buf {
        return error.DenseLayer;
    }
    pub fn swiglu(_: *Batch, _: Buf, _: Buf) !Buf {
        return error.DenseLayer;
    }
};
