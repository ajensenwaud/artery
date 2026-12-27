const std = @import("std");
const ple = @import("stock/src/families/qwen4/metal_ple.zig");
const gdn = @import("stock/src/families/qwen4/metal_gdn.zig");
const attention = @import("stock/src/families/qwen4/metal_attention_source.zig");
const mtp = @import("stock/src/families/qwen4/mtp_host.zig");
const Config = @import("stock/src/families/qwen4/config.zig").Config;

pub fn main(init: std.process.Init) !void {
    // Only the geometry enters PLE source generation.
    var c: Config = undefined;
    c.hidden = 2048;
    c.streams = 4;
    c.ple_conv = 4;
    c.ngram = 3;
    const a = init.arena.allocator();
    const dir = std.Io.Dir.cwd();
    try dir.writeFile(init.io, .{ .sub_path = "ple.metal", .data = try ple.source(a, &c) });
    try dir.writeFile(init.io, .{ .sub_path = "chain.metal", .data = try gdn.source(a, 16, 32, .sigmoid) });
    try dir.writeFile(init.io, .{ .sub_path = "split.metal", .data = gdn.fast_source });
    const parts = try attention.source(a, .{ .heads = 16, .kv = 2, .index_heads = 4, .index_dim = 128, .rotary = 64, .ratio = 4, .top = 512 });
    try dir.writeFile(init.io, .{ .sub_path = "attention.metal", .data = parts });
    try draftFixture(init.io, dir);
}

fn draftFixture(io: std.Io, dir: std.Io.Dir) !void {
    // The embedded BF16 head uses stock host arithmetic, not target routing.
    var inputs: [257 + 9 * 2048]u16 = undefined;
    var seed: u32 = 217;
    for (&inputs) |*v| {
        seed = seed *% 1664525 +% 1013904223;
        v.* = mtp.bf16(@as(f32, @floatFromInt(seed >> 16)) / 8192 - 4);
    }
    var picks: [8]usize = undefined;
    var weights: [8]f32 = undefined;
    mtp.route(inputs[0..256], &picks, &weights);
    var experts: [8][]const u16 = undefined;
    for (&experts, 0..) |*e, i| e.* = inputs[257 + i * 2048 ..][0..2048];
    var result: [2048]u16 = undefined;
    mtp.combine(&experts, &weights, inputs[257 + 8 * 2048 ..], inputs[256], &result);
    try dir.writeFile(io, .{ .sub_path = "draft.inputs", .data = std.mem.asBytes(&inputs) });
    try dir.writeFile(io, .{ .sub_path = "draft.output", .data = std.mem.asBytes(&result) });
    try dir.writeFile(io, .{ .sub_path = "draft.weights", .data = std.mem.asBytes(&weights) });
    var ids: [8]u32 = undefined;
    for (&ids, picks) |*id, pick| id.* = @intCast(pick);
    try dir.writeFile(io, .{ .sub_path = "draft.picks", .data = std.mem.asBytes(&ids) });
}
