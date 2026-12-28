//! Qwen4-only experiment: two hosts, one operator implementation and one ABI.
const std = @import("std");
const graph = @import("hybrid_graph");
extern fn control_mode() u32;
extern fn control_begin(layers: usize, rows: usize) void;
extern fn control_blood_graph(ctx: usize, layout: [*]const u8, len: usize) u8;

const Op = enum(u32) {
    embed = 1, ple, mix_attn, delta, indexed, add_attn, mix_mlp, experts, add, add_next, add_head, readout,
};
const Context = struct {
    ptr: *anyopaque,
    step: *const fn (*anyopaque, usize, Op) anyerror!void,
    failure: ?anyerror = null,
};

// No Zig fast path. Both languages cross this exact boundary for each operator.
export fn control_step(handle: usize, layer: u32, code: u32) u8 {
    const ctx: *Context = @ptrFromInt(handle);
    if (ctx.failure != null or code < 1 or code > 12) return 0;
    ctx.step(ctx.ptr, layer, @fromBackingInt(@intCast(code))) catch |err| {
        ctx.failure = err;
        return 0;
    };
    return 1;
}

fn emit(ctx: usize, i: u32, op: Op) bool {
    return @call(.never_inline, control_step, .{ ctx, i, @backingInt(op) }) == 1;
}

noinline fn zigGraph(ctx: usize, ptr: [*]const u8, len: usize) callconv(.c) u8 {
    const draft = len == 1;
    if (!draft and len != 40) return 0;
    const layout = ptr[0..len];
    for (layout, 0..) |kind, i| {
        const expected: u8 = if (i == 1) 2 else if (draft or i % 4 == 3) 1 else 0;
        if (kind != expected) return 0;
    }
    if (!emit(ctx, 0, .embed)) return 0;
    for (layout, 0..) |kind, index| {
        const i: u32 = @intCast(index);
        if (kind == 2 and !emit(ctx, i, .ple)) return 0;
        const finish: Op = if (draft or i == 0) .add else if (i == 39) .add_head else .add_next;
        if (!emit(ctx, i, .mix_attn) or !emit(ctx, i, if (kind == 1) .indexed else .delta) or
            !emit(ctx, i, .add_attn) or !emit(ctx, i, .mix_mlp) or !emit(ctx, i, .experts) or
            !emit(ctx, i, finish)) return 0;
    }
    return @intFromBool(emit(ctx, 0, .readout));
}

pub fn forward(o: anytype, g: graph.Geometry, state: anytype, tokens: []const u32) !@TypeOf(o.*).Tensor {
    const mode = control_mode();
    control_begin(g.layers.len, tokens.len);
    if (mode == 0) return graph.forward(o, g, state, tokens);
    const Ops = @TypeOf(o.*);
    const T = Ops.Tensor;
    const target = @hasDecl(Ops, "writebackNext");
    const count = if (target) 40 else 1;
    if (tokens.len == 0 or g.hidden != 2048 or g.streams != 4 or g.lowrank != 256 or
        g.layers.len != count or state.layers() != count or g.vocab != 248320) return error.ControlGeometry;
    for (tokens) |id| if (id >= g.vocab) return error.TokenOutOfRange;
    var layout: [count]u8 = undefined;
    for (g.layers, 0..) |layer, i| {
        if (layer.feed_forward != .routed) return error.ControlGeometry;
        layout[i] = @as(u8, @intFromBool(layer.kind == .indexed_attention)) | (@as(u8, @intFromBool(layer.ple)) << 1);
    }
    const Frame = struct {
        ops: @TypeOf(o),
        geometry: graph.Geometry,
        transaction: @TypeOf(state),
        ids: []const u32,
        h: T = undefined,
        mixed: T = undefined,
        inject: T = undefined,
        branch: T = undefined,
        logits: ?T = null,

        fn step(raw: *anyopaque, i: usize, op: Op) anyerror!void {
            const f: *@This() = @ptrCast(@alignCast(raw));
            const operator = f.ops;
            const geom = f.geometry;
            if (i >= count) return error.ControlLayer;
            switch (op) {
                .embed => f.h = try operator.embed(f.ids, geom.hidden, geom.streams),
                .ple => f.h = try operator.ple(i, f.transaction, f.ids, f.h),
                .mix_attn, .mix_mlp => {
                    const x = try graph.hyper(operator, geom, i, if (op == .mix_attn) .attention else .mlp, f.h, true);
                    f.mixed = x.mixed;
                    f.inject = x.injection.?;
                },
                .delta => f.branch = try operator.delta(i, f.transaction, f.mixed),
                .indexed => f.branch = try operator.indexed(i, f.transaction, f.mixed),
                .add_attn => f.h = if (target) try operator.writebackNext(f.h, f.branch, f.inject, i, .mlp) else try operator.writeback(f.h, f.branch, f.inject),
                .experts => f.branch = try operator.routed(i, f.mixed),
                .add, .add_next, .add_head => {
                    f.h = if (!target or op == .add) try operator.writeback(f.h, f.branch, f.inject) else if (op == .add_next)
                        try operator.writebackNext(f.h, f.branch, f.inject, i + 1, .attention)
                    else
                        try operator.writebackNext(f.h, f.branch, f.inject, 0, .readout);
                    if (@hasDecl(Ops, "finishLayer")) try operator.finishLayer(f.h);
                },
                .readout => {
                    const x = try graph.hyper(operator, geom, 0, .readout, f.h, false);
                    f.logits = try operator.head(x.mixed);
                },
            }
        }
    };
    try state.admit(tokens.len);
    errdefer state.poison();
    var frame: Frame = .{ .ops = o, .geometry = g, .transaction = state, .ids = tokens };
    var ctx: Context = .{ .ptr = &frame, .step = Frame.step };
    const ok = if (mode == 1) zigGraph(@intFromPtr(&ctx), &layout, count) else control_blood_graph(@intFromPtr(&ctx), &layout, count);
    if (ctx.failure) |err| return err;
    if (ok != 1 or frame.logits == null) return error.ControlGraph;
    try state.advanced(tokens);
    return frame.logits.?;
}
