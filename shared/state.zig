const std = @import("std");
const accept = @import("accept");
const device = @import("device.zig");
const Buf = device.Buf;
const Plan = @import("graph.zig").Plan;

pub const capacity: usize = 8192;
pub const window: usize = 32;
pub const wide_bytes: usize = 8192 * 4;
const vocab = 248320;
const conv_bytes: usize = 3 * 8192 * 2;
const delta_bytes: usize = 32 * 128 * 128 * 4;
const tail_bytes: usize = 9 * 8192 * 2;
const block_bytes = conv_bytes + delta_bytes;
const frame_bytes = 30 * block_bytes + tail_bytes;

pub const Stats = struct {
    cached: usize,
    drafted: usize = 0,
    accepted: usize = 0,
};

pub const State = struct {
    workspace: Buf,
    recurrent: Buf,
    checkpoint: Buf,
    features: Buf,
    picks: Buf,
    mtp: bool,
    saved: [capacity]u32 = undefined,
    saved_len: usize = 0,

    pub fn init(mtp: bool) !State {
        const size = frame_bytes * frames(mtp);
        const workspace = try device.alloc(64 * 1024 * 1024);
        const recurrent = try device.alloc(size);
        const checkpoint = try device.alloc(size + wide_bytes + 4);
        const features = try device.alloc((window + 1) * wide_bytes);
        const picks = try device.alloc(window * 4);
        return .{
            .workspace = workspace,
            .recurrent = recurrent,
            .checkpoint = checkpoint,
            .features = features,
            .picks = picks,
            .mtp = mtp,
        };
    }

    fn frames(mtp: bool) usize {
        return if (mtp) 2 else 1;
    }

    // With MTP, each live image is followed by its state after the pending row.
    pub fn delta(self: *const State, layer: usize, conv: bool, verify: bool) !Buf {
        if (layer >= 40 or layer % 4 == 3 or (verify and !self.mtp)) return error.InvalidDeltaView;
        const index = layer - layer / 4;
        const offset = index * block_bytes + (if (conv) 0 else conv_bytes);
        const size = if (conv) conv_bytes else delta_bytes;
        return self.recurrent.sub(offset * frames(self.mtp), size * frames(verify));
    }

    pub fn tail(self: *const State, backup: bool) !Buf {
        const offset = 30 * block_bytes * frames(self.mtp);
        return self.recurrent.sub(offset + (if (backup) tail_bytes else 0), tail_bytes);
    }

    fn rollbackPair(self: *const State) !void {
        if (!self.mtp) return error.MissingMtpState;
        for (0..40) |layer| {
            if (layer % 4 == 3) continue;
            for ([_]bool{ true, false }) |conv| {
                const pair = try self.delta(layer, conv, true);
                const half = pair.size / 2;
                try device.copy(try pair.sub(half, half), try pair.sub(0, half));
            }
        }
        try device.copy(try self.tail(true), try self.tail(false));
    }

    fn restore(self: *State, prompt: []const u32) !usize {
        const cached = self.saved_len;
        if (cached == 0 or !std.mem.startsWith(u32, prompt, self.saved[0..cached])) {
            // Replaying from zero overwrites the checkpoint's causal KV prefix.
            try device.clear(self.recurrent);
            self.saved_len = 0;
            return 0;
        }
        const n = self.recurrent.size;
        try device.copy(try self.checkpoint.sub(0, n), self.recurrent);
        if (self.mtp) try device.copy(try self.checkpoint.sub(n, wide_bytes), try self.features.sub(0, wide_bytes));
        if (cached == prompt.len) {
            try device.copy(try self.checkpoint.sub(n + wide_bytes, 4), try self.picks.sub(0, 4));
            try device.submit();
        }
        return cached;
    }

    fn savePrefix(self: *State, prompt: []const u32) !void {
        const n = self.recurrent.size;
        try device.copy(self.recurrent, try self.checkpoint.sub(0, n));
        if (self.mtp) try device.copy(try self.features.sub(0, wide_bytes), try self.checkpoint.sub(n, wide_bytes));
        try device.copy(try self.picks.sub(0, 4), try self.checkpoint.sub(n + wide_bytes, 4));
        @memcpy(self.saved[0..prompt.len], prompt);
        self.saved_len = prompt.len;
    }

    fn prefill(self: *State, p: *const Plan, prompt: []const u32, cached: usize) !void {
        var pos = cached;
        while (pos < prompt.len) {
            const end = @min(pos + window, prompt.len);
            const finish = end == prompt.len;
            const n = end - pos;
            try p.forward(self, prompt[0..pos], prompt[pos..end], @intFromBool(finish), false);
            if (self.mtp) {
                // Slot zero carries the last target row of the preceding window.
                const skip: usize = @intFromBool(pos == 0);
                if (n > skip) {
                    const hidden = try self.features.sub(skip * wide_bytes, (n - skip) * wide_bytes);
                    try p.draft(self, hidden, prompt[pos + skip .. end], pos + skip - 1, false);
                }
                try device.copy(try self.features.sub(n * wide_bytes, wide_bytes), try self.features.sub(0, wide_bytes));
            }
            if (finish) try self.savePrefix(prompt);
            try device.submit();
            pos = end;
        }
    }

    fn readPicks(self: *const State, pair: bool) ![2]u32 {
        var bytes: [8]u8 = undefined;
        const count: usize = if (pair) 8 else 4;
        try device.download(self.picks, bytes[0..count]);
        const first = std.mem.readInt(u32, bytes[0..4], .little);
        const bonus = if (pair) std.mem.readInt(u32, bytes[4..8], .little) else 0;
        if (first >= vocab or bonus >= vocab) return error.InvalidVocabularyPick;
        return .{ first, bonus };
    }

    pub fn generate(self: *State, p: *const Plan, prompt: []const u32, out: []u32) !Stats {
        if (prompt.len == 0 or out.len == 0 or prompt.len > capacity or out.len > capacity - prompt.len)
            return error.InvalidContextLength;
        for (prompt) |id| if (id >= vocab) return error.InvalidPromptToken;
        errdefer {
            device.discard();
            self.saved_len = 0;
            device.phase(0);
        }

        device.phase(1);
        const cached = try self.restore(prompt);
        try self.prefill(p, prompt, cached);
        const first = (try self.readPicks(false))[0];
        device.phase(2);

        var stats = Stats{ .cached = cached };
        var history: [capacity]u32 = undefined;
        @memcpy(history[0..prompt.len], prompt);
        history[prompt.len] = first;
        var len = prompt.len + 1;
        const end = prompt.len + out.len;
        var feature_start: usize = 0;
        var fresh: usize = 1;
        while (len < end) {
            const pos = len - 1;
            const pair = self.mtp and len + 2 <= end;
            var rows = [2]u32{ history[pos], 0 };
            if (pair) {
                const tapped = try self.features.sub(feature_start * wide_bytes, fresh * wide_bytes);
                try p.draft(self, tapped, history[len - fresh .. len], pos - fresh, true);
                try device.submit();
                rows[1] = (try self.readPicks(false))[0];
                stats.drafted += 1;
                try p.forward(self, history[0..pos], &rows, 2, true);
            } else {
                try p.forward(self, history[0..pos], history[pos..len], 1, false);
            }
            try device.submit();
            const target = try self.readPicks(pair);
            var follow = target;
            fresh = 1;
            if (pair) {
                fresh = try verifyPair(rows, target, &follow);
                if (fresh == 2) {
                    stats.accepted += 1;
                } else {
                    try self.rollbackPair();
                }
            }
            feature_start = 1;
            @memcpy(history[len..][0..fresh], follow[0..fresh]);
            len += fresh;
        }
        try device.submit();
        device.phase(0);
        @memcpy(out, history[prompt.len..end]);
        return stats;
    }
};

fn verifyPair(rows: [2]u32, target: [2]u32, follow: *[2]u32) !usize {
    const parents = [_]i32{ -1, 0 };
    var storage: [std.ArrayList(u32).growCapacity(2)]u32 = undefined;
    var arena = std.heap.FixedBufferAllocator.init(std.mem.asBytes(&storage));
    const path = try accept.acceptPath(arena.allocator(), &rows, &parents, &target);
    if (path.len == 0 or path.len > rows.len) return error.InvalidVerificationPath;
    for (path[1..], 0..) |row, i| follow[i] = accept.targetPick(&target, &parents, row);
    // The final target pick corrects a miss or supplies the bonus after a match.
    follow[path.len - 1] = target[path[path.len - 1]];
    return path.len;
}
