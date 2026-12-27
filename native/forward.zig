//! Blood owns the forward schedule. TensorFold lends its existing typed Metal
//! tensors, operators and state transaction, without a GPU fence per operation.
const std = @import("std");
const graph = @import("hybrid_graph");
extern fn bf_plan(layout: [*]const u8, layers: usize, ops: [*]u8, capacity: usize) u64;

const Op = enum(u8) {
    ple = 1,
    mix_attn,
    gdn,
    qsa,
    add_attn,
    mix_mlp,
    experts,
    add,
    add_next,
    add_readout,
    readout,
};

pub fn forward(o: anytype, g: graph.Geometry, state: anytype, tokens: []const u32) !@TypeOf(o.*).Tensor {
    const Ops = @TypeOf(o.*);
    const target = @hasDecl(Ops, "writebackNext");
    const count = if (target) 40 else 1;
    if (tokens.len == 0 or g.hidden != 2048 or g.streams != 4 or g.lowrank != 256 or
        g.layers.len != count or state.layers() != count or g.vocab != 248320) return error.BloodflowGeometry;
    for (tokens) |id| if (id >= g.vocab) return error.TokenOutOfRange;
    var layout: [count]u8 = undefined;
    for (g.layers, 0..) |layer, i| {
        if (layer.feed_forward != .routed) return error.BloodflowGeometry;
        layout[i] = @as(u8, @intFromBool(layer.kind == .indexed_attention)) | (@as(u8, @intFromBool(layer.ple)) << 1);
    }
    var tape: [if (target) 242 else 7]u8 = undefined;
    if (bf_plan(&layout, count, &tape, tape.len) != tape.len) return error.BloodflowPlan;
    try state.admit(tokens.len);
    errdefer state.poison();
    var h = try o.embed(tokens, g.hidden, g.streams);
    var i: usize = 0;
    var mixed: Ops.Tensor = undefined;
    var injection: Ops.Tensor = undefined;
    var branch: Ops.Tensor = undefined;
    for (tape) |code| {
        const op: Op = @fromBackingInt(@intCast(code));
        switch (op) {
            .ple => h = try o.ple(i, state, tokens, h),
            .mix_attn, .mix_mlp => {
                const x = try graph.hyper(o, g, i, if (op == .mix_attn) .attention else .mlp, h, true);
                mixed = x.mixed;
                injection = x.injection.?;
            },
            .gdn => branch = try o.delta(i, state, mixed),
            .qsa => branch = try o.indexed(i, state, mixed),
            .add_attn => h = if (target) try o.writebackNext(h, branch, injection, i, .mlp) else try o.writeback(h, branch, injection),
            .experts => branch = try o.routed(i, mixed),
            .add, .add_next, .add_readout => {
                h = if (!target or op == .add) try o.writeback(h, branch, injection) else if (op == .add_next)
                    try o.writebackNext(h, branch, injection, i + 1, .attention)
                else
                    try o.writebackNext(h, branch, injection, 0, .readout);
                if (@hasDecl(Ops, "finishLayer")) try o.finishLayer(h);
                i += 1;
            },
            .readout => {
                if (i != count) return error.BloodflowPlan;
                const result = try graph.hyper(o, g, 0, .readout, h, false);
                const logits = try o.head(result.mixed);
                try state.advanced(tokens);
                return logits;
            },
        }
    }
    return error.BloodflowPlan;
}
