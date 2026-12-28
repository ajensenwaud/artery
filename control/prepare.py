"""Apply exact, host-only edits to an isolated copy of TensorFold. Never edit a source checkout."""
import hashlib
import json
from pathlib import Path
import shutil


ROOT = Path('build/control/upstream')
ZIG = ROOT / 'zig'
SRC = ZIG / 'src'
Q = SRC / 'families/qwen4'
METAL = SRC / 'metal'
changes = {}


def replace(path, old, new):
    text = path.read_text()
    if text.count(old) != 1:
        raise ValueError(f'unexpected source in {path}: {old[:70]}')
    changes.setdefault(str(path.relative_to(ROOT)), hashlib.sha256(path.read_bytes()).hexdigest())
    path.write_text(text.replace(old, new))


def hook(path, name, line):
    signature = next(s for s in path.read_text().splitlines() if f'pub fn {name}(' in s)
    replace(path, signature, signature + '\n        ' + line)


def declare(path, declarations):
    anchor = 'const std = @import("std");'
    replace(path, anchor, anchor + '\n' + declarations)


def install():
    anchor = '    const bom = build_options.createModule();'
    replace(ZIG / 'build/metal_server.zig', anchor, '''    exe.root_module.addObjectFile(b.path("control.a"));
    exe.root_module.addObjectFile(b.path("trace.o"));
''' + anchor)
    p = Q.parent / 'flashnext/forward_graph.zig'
    replace(p, '\nfn hyper(', '\npub fn hyper(')
    shutil.copyfile('control/bridge.zig', Q / 'control.zig')
    replace(Q / 'graph.zig', 'pub const forward = shared.forward;', 'pub const forward = @import("control.zig").forward;')
    mode = 'extern fn control_mode() u32;'
    p = Q / 'lanes_adapter.zig'
    declare(p, mode + '''
extern fn control_blood_cut(pos: usize, len: usize, width: usize, chunks: [*]const u32, nc: usize, marks: [*]const u32, nm: usize) usize;
noinline fn zigCut(pos: usize, len: usize, width: usize, chunks: [*]const u32, nc: usize, marks: [*]const u32, nm: usize) callconv(.c) usize {
    var end = @min(len, pos + width);
    for (chunks[0..nc]) |cut| if (cut > pos) { end = @min(end, cut); break; };
    for (marks[0..nm]) |cut| if (cut > pos) { end = @min(end, cut); break; };
    return end;
}''')
    text = p.read_text()
    old = text[text.index('            var end = @min(s.prompt_len, lane.filled + step_win);'):text.index('            if (s.readout) |spec| {', text.index('            const step_win ='))]
    replace(p, old, '''            const end = if (control_mode() == 0) stock: {
''' + old.replace('end =', 'limit =').replace('@min(end,', '@min(limit,') + '''                break :stock limit;
            } else controlled: {
                const marks: []const u32 = if (s.readout == null) s.reuse.marks else &.{};
                const cut = if (control_mode() == 1) zigCut(lane.filled, s.prompt_len, step_win, s.chunks.ptr, s.chunks.len, marks.ptr, marks.len)
                    else control_blood_cut(lane.filled, s.prompt_len, step_win, s.chunks.ptr, s.chunks.len, marks.ptr, marks.len);
                if (cut <= lane.filled or cut > s.prompt_len or cut - lane.filled > step_win) return error.ControlCut;
                break :controlled cut;
            };
''')
    p = SRC / 'core/lanes/engine.zig'
    declare(p, mode + '''
extern fn control_blood_verify(tokens: [*]const u32, n: usize, picks: [*]const u32, np: usize, path: [*]u32, nr: usize, follow: [*]u32, nf: usize) usize;
noinline fn zigVerify(tokens: [*]const u32, n: usize, picks: [*]const u32, np: usize, path: [*]u32, nr: usize, follow: [*]u32, nf: usize) callconv(.c) usize {
    if (n > 16 or np != n or nr != n or nf != n) return 0;
    for (0..n) |i| {
        path[i] = @intCast(i);
        follow[i] = picks[i];
        if (i + 1 == n or tokens[i + 1] != picks[i]) return i + 1;
    }
    return 0;
}''')
    stock = '''            path = try accept.acceptPath(a, tokens, parents, sampled);
            for (path[1..]) |r| try committed.append(a, accept.targetPick(sampled, parents, r));
            try committed.append(a, sampled[path[path.len - 1]]);'''
    replace(p, stock, '''            if (control_mode() != 0 and p.kind == .head and accept.isChain(parents)) {
                path = try a.alloc(u32, rows);
                try committed.resize(a, rows);
                const n = if (control_mode() == 1) zigVerify(tokens.ptr, rows, sampled.ptr, sampled.len, path.ptr, rows, committed.items.ptr, rows)
                    else control_blood_verify(tokens.ptr, rows, sampled.ptr, sampled.len, path.ptr, rows, committed.items.ptr, rows);
                if (n == 0 or n > rows) return error.ControlVerify;
                path = path[0..n];
                committed.shrinkRetainingCapacity(n);
            } else {
''' + stock + '''
            }''')
    p = Q / 'state.zig'
    declare(p, mode + '''
extern fn control_blood_frame(rows: usize, keep: usize, last: u32) usize;
noinline fn zigFrame(rows: usize, keep: usize, last: u32) callconv(.c) usize {
    if (keep > rows) return 0;
    if (keep == 0) return 1;
    if (last != 0) return if (keep == rows) 2 else 0;
    return keep + 1;
}''')
    replace(p, '            const source = if (count == 0) @as(usize, 1) else if (s.last_only_run) @as(usize, 2) else count + 1;', '''            const source = switch (control_mode()) {
                0 => if (count == 0) @as(usize, 1) else if (s.last_only_run) @as(usize, 2) else count + 1,
                1 => zigFrame(s.rows, count, @intFromBool(s.last_only_run)),
                else => control_blood_frame(s.rows, count, @intFromBool(s.last_only_run)),
            };
            if (source == 0 or source > s.rows + 1) return error.ControlFrame;''')


def trace():
    p = METAL / 'library.zig'
    declare(p, 'extern fn control_register(key: usize, name: [*]const u8, len: usize) void;')
    replace(p, '        built.reportPipeline(name, indirect);', '''        built.reportPipeline(name, indirect);
        control_register(@intFromPtr(resolved), name.ptr, name.len);''')
    p = METAL / 'command.zig'
    declare(p, '''extern fn control_bind(enc: usize, key: usize) void;
extern fn control_grid(enc: usize, kind: usize, x: usize, y: usize, z: usize, a: usize, b: usize, c: usize) void;
extern fn control_event(kind: usize, size: usize) void;''')
    hook(p, 'setPipeline', 'control_bind(@intFromPtr(self.id), @intFromPtr(pipeline.id));')
    for fn, kind, g in [('dispatchGroups', 1, 'groups'), ('dispatchThreads', 2, 'grid')]:
        hook(p, fn, f'control_grid(@intFromPtr(self.id), {kind}, {g}.width, {g}.height, {g}.depth, threads.width, threads.height, threads.depth);')
    for kind, fn in enumerate(['barrier', 'copy', 'fill', 'commit', 'execute', 'dispatchIndirect'], 3):
        size = 'size' if fn in ('copy', 'fill') else '0'
        hook(p, fn, f'control_event({kind}, {size});')
    p = SRC / 'server/chat_generation.zig'
    declare(p, 'extern fn control_report() void;')
    anchor = '        log.line("done {f} prompt='
    replace(p, anchor, '        control_report();\n' + anchor)


if __name__ == '__main__':
    install()
    trace()
    (ROOT.parent / 'hooks.json').write_text(json.dumps(changes, indent=2) + '\n')
