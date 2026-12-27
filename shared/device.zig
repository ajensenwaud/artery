//! Same command bridge as Bloodflow. All sizes and offsets at the ABI are bytes.
const std = @import("std");

pub const Buf = extern struct {
    id: usize,
    offset: usize = 0,
    size: usize,

    pub fn sub(b: Buf, offset: usize, size: usize) !Buf {
        if (offset > b.size or size > b.size - offset) return error.BufferRange;
        return .{ .id = b.id, .offset = try std.math.add(usize, b.offset, offset), .size = size };
    }
};

pub const Arena = struct {
    buffer: Buf,
    used: usize = 0,

    pub fn scratch(a: *Arena, floats: usize) !Buf {
        if (floats == 0 or floats > a.buffer.size / 4) return error.ScratchRange;
        const at = std.mem.alignForward(usize, a.used, 64);
        const b = try a.buffer.sub(at, floats * 4);
        a.used = at + b.size;
        return b;
    }
};

// The build derives this enum from the actual Blood slot table.
pub const Kernel = @import("slots").Kernel;
extern fn bf_open() u8;
extern fn bf_close() void;
extern fn bf_time() u64;
extern fn bf_phase(id: u32) u64;
extern fn bf_pipeline(slot: u32, name: [*]const u8, len: usize) u8;
extern fn bf_alloc(size: usize) usize;
extern fn bf_map(path: [*]const u8, len: usize, size: *usize) usize;
extern fn bf_upload(b: *const Buf, data: [*]const u8, len: usize) u8;
extern fn bf_download(b: *const Buf, data: [*]u8, len: usize) u8;
extern fn bf_host_copy(src: *const Buf, dst: *const Buf) u8;
extern fn bf_blit(src: *const Buf, dst: *const Buf, zero: u8) u8;
extern fn bf_dispatch(slot: u32, bufs: [*]const Buf, count: usize, args: [*]const u32, nargs: usize, x: usize, y: usize, threads: usize) u8;
extern fn bf_end(commit: u8) u8;

pub fn open() !void {
    if (bf_open() == 0) return error.Device;
    errdefer close();
    for (std.enums.values(Kernel)) |kernel| {
        const name = @tagName(kernel);
        if (bf_pipeline(@backingInt(kernel), name.ptr, name.len) == 0) return error.MissingPipeline;
    }
}
pub const close = bf_close;
pub const time = bf_time;
pub fn phase(id: u32) void {
    _ = bf_phase(id);
}
pub fn alloc(size: usize) !Buf {
    const id = bf_alloc(size);
    if (id == 0) return error.MetalAllocation;
    return .{ .id = id, .size = size };
}
pub fn map(path: []const u8) !Buf {
    var size: usize = 0;
    const id = bf_map(path.ptr, path.len, &size);
    if (id == 0) return error.WeightMap;
    return .{ .id = id, .size = size };
}
pub fn upload(b: Buf, data: []const u8) !void {
    if (bf_upload(&b, data.ptr, data.len) == 0) return error.Upload;
}
pub fn download(b: Buf, data: []u8) !void {
    if (bf_download(&b, data.ptr, data.len) == 0) return error.Download;
}
pub fn hostCopy(src: Buf, dst: Buf) !void {
    if (bf_host_copy(&src, &dst) == 0) return error.HostCopy;
}
pub fn copy(src: Buf, dst: Buf) !void {
    if (bf_blit(&src, &dst, 0) == 0) return error.Copy;
}
pub fn clear(b: Buf) !void {
    if (bf_blit(&b, &b, 1) == 0) return error.Clear;
}
pub fn dispatch(kernel: Kernel, bufs: []const Buf, args: []const u32, x: usize, y: usize, threads: usize) !void {
    if (bf_dispatch(@backingInt(kernel), bufs.ptr, bufs.len, args.ptr, args.len, x, y, threads) == 0) return error.Dispatch;
}
pub fn submit() !void {
    if (bf_end(1) == 0) return error.Submit;
}
pub fn discard() void {
    _ = bf_end(0);
}
