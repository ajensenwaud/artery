const std = @import("std");
const ple = @import("stock/src/families/qwen4/metal_ple.zig");
const gdn = @import("stock/src/families/qwen4/metal_gdn.zig");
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
}
