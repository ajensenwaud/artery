//! A controlled host comparison, not a replacement for the TensorFold server.
const std = @import("std");
const device = @import("device.zig");
const Weights = @import("weights.zig").Weights;
const Plan = @import("graph.zig").Plan;
const State = @import("state.zig").State;

extern fn artery_request(ids: [*]u32, capacity: usize, limit: *u32) u32;
extern fn artery_report(ids: [*]const u32, n: usize, cached: u64, drafted: u64, accepted: u64) void;

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    if (args.len != 3) return error.Usage;
    const mtp = std.mem.eql(u8, args[2], "mtp");
    if (!mtp and !std.mem.eql(u8, args[2], "plain")) return error.Mode;
    try device.open();
    defer device.close();
    const weights = try Weights.load(a, init.io, args[1]);
    const plan = try Plan.bind(&weights, mtp);
    var state = try State.init(mtp);
    var ids: [8192]u32 = undefined;
    var out: [8192]u32 = undefined;
    while (true) {
        var limit: u32 = 0;
        const n = artery_request(&ids, ids.len, &limit);
        if (n == 0) return;
        if (n > ids.len or limit > ids.len - n) return error.BadRequest;
        const stats = try state.generate(&plan, ids[0..n], out[0..limit]);
        artery_report(&out, limit, stats.cached, stats.drafted, stats.accepted);
    }
}
