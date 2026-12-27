const std = @import("std");
const st = @import("core").safetensors;
const family = @import("qwen4");
const Geometry = @import("hybrid_graph").Geometry;
const tfq = @import("tfq6_format");
const device = @import("device.zig");
const Buf = device.Buf;
const Allocator = std.mem.Allocator;
const max_header = 1 << 20;
const layers = 40;
const embed = "model.language_model.embed_tokens";

pub const Matrix = struct {
    weight: Buf,
    scales: Buf,
    biases: Buf,
    bits: u32,
    k: usize,
    n: usize,
};

const Tensor = struct {
    data: Buf,
    entry: st.Entry,
};

const Index = struct {
    metadata: struct { total_size: usize },
    weight_map: std.json.ArrayHashMap([]const u8),
};

pub const Weights = struct {
    tensors: std.StringArrayHashMapUnmanaged(Tensor) = .empty,
    experts: [layers]Buf,
    geometry: Geometry,

    /// The caller's arena retains the index names and tensor views. Only the files are mapped on Metal.
    pub fn load(a: Allocator, io: std.Io, dir: []const u8) !Weights {
        const geometry = try readGeometry(a, io, dir);
        var index = try readJson(Index, a, io, dir, "model.safetensors.index.json", max_header);
        const map = &index.weight_map.map;
        const shard = map.get(embed ++ ".weight") orelse return error.MissingEmbedding;
        for ([_][]const u8{ embed ++ ".scales", embed ++ ".biases" }) |name| {
            if (!std.mem.eql(u8, shard, map.get(name) orelse return error.MissingEmbedding)) return error.SplitEmbedding;
        }

        var w: Weights = .{ .experts = undefined, .geometry = geometry };
        try w.tensors.ensureTotalCapacity(a, map.count());
        for (1..7) |i| {
            var buf: [64]u8 = undefined;
            const name = try std.fmt.bufPrint(&buf, "model-nonmoe-{d:0>5}-of-00006.safetensors", .{i});
            const file = try device.map(try std.fs.path.join(a, &.{ dir, name }));
            try w.indexShard(a, &index, name, file);
        }
        if (map.count() != 0 or index.metadata.total_size != 0) return error.BadCheckpointIndex;
        for ([_][]const u8{ embed, "lm_head" }) |stem| {
            if ((try w.matrix(stem, 2048, 248320)).bits != 8) return error.ExpectedQ8Vocabulary;
        }

        const descriptors = try a.create(ExpertHeader);
        var words: u64 = 0;
        for (&w.experts, 0..) |*file, layer| {
            var buf: [32]u8 = undefined;
            const name = try std.fmt.bufPrint(&buf, "moe_L{d:0>2}.tffp6", .{layer});
            file.* = try device.map(try std.fs.path.join(a, &.{ dir, name }));
            try device.download(try file.sub(0, @sizeOf(ExpertHeader)), std.mem.asBytes(descriptors));
            words += try descriptors.validate(file.size);
        }
        if (words != 4_653_842_432) return error.ExpectedUltra450;
        return w;
    }

    fn indexShard(w: *Weights, a: Allocator, index: *Index, name: []const u8, file: Buf) !void {
        if (file.size > index.metadata.total_size or file.offset > std.math.maxInt(usize) - file.size) return error.BadShardSize;
        var prefix: [8]u8 = undefined;
        try device.download(try file.sub(0, 8), &prefix);
        const len = try st.headerSize(std.mem.readInt(u64, &prefix, .little), file.size);
        if (len == 0 or len > max_header or 8 + len >= file.size) return error.BadHeaderSize;
        const base = 8 + len;
        const text = try a.alloc(u8, len);
        try device.download(try file.sub(8, len), text);

        // TensorFold checks shape products, byte lengths, bounds and overlap. Full coverage then excludes gaps.
        const header = try st.parseHeader(a, text, file.size - base);
        var covered: usize = 0;
        for (header.keys(), header.values()) |key, entry| {
            const expected = index.weight_map.map.fetchSwapRemove(key) orelse return error.UnknownOrDuplicateTensor;
            if (!std.mem.eql(u8, expected.value, name)) return error.WrongShard;
            if (entry.rank == 0 or entry.begin == entry.end or !rawLayout(key, entry)) return error.BadTensorLayout;
            const start = base + entry.begin;
            if ((file.offset + start) % entry.dtype.size() != 0) return error.MisalignedTensor;
            const data = try file.sub(start, entry.end - entry.begin);
            covered += data.size;
            w.tensors.putAssumeCapacityNoClobber(expected.key, .{ .data = data, .entry = entry });
        }
        if (covered != file.size - base) return error.BadShardPayload;
        index.metadata.total_size -= file.size;
    }

    pub fn tensor(w: *const Weights, name: []const u8, bytes: usize) !Buf {
        const t = w.tensors.get(name) orelse return error.MissingTensor;
        if (bytes != 0 and bytes != t.data.size) return error.BadTensorSize;
        return t.data;
    }

    pub fn sidecar(w: *const Weights, layer: usize) !Buf {
        if (layer >= w.experts.len) return error.NoSidecar;
        return w.experts[layer];
    }

    fn component(w: *const Weights, stem: []const u8, suffix: []const u8) !Tensor {
        var buf: [256]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, "{s}.{s}", .{ stem, suffix });
        return w.tensors.get(name) orelse error.MissingTensor;
    }

    pub fn matrix(w: *const Weights, stem: []const u8, k: usize, n: usize) !Matrix {
        if (k == 0 or k % 4 != 0 or n == 0 or n > std.math.maxInt(u32) / k) return error.BadMatrixDimensions;
        const t = try w.component(stem, "weight");
        if (matches(t.entry, .bf16, &.{ n, k })) {
            return .{ .weight = t.data, .scales = t.data, .biases = t.data, .bits = 16, .k = k, .n = n };
        }
        if (k % 64 != 0 or !matches(t.entry, .u32, &.{ n, k / 4 })) return error.BadMatrixLayout;
        const scales = try w.component(stem, "scales");
        const biases = try w.component(stem, "biases");
        const shape = [_]usize{ n, k / 64 };
        if (!matches(scales.entry, .bf16, &shape) or !matches(biases.entry, .bf16, &shape)) return error.BadQ8Parameters;
        return .{ .weight = t.data, .scales = scales.data, .biases = biases.data, .bits = 8, .k = k, .n = n };
    }
};

fn matches(t: st.Entry, dtype: st.DType, shape: []const usize) bool {
    return t.dtype == dtype and std.mem.eql(usize, t.shape[0..t.rank], shape);
}

// Raw tensors go straight to kernels. Matrix orientation is checked separately when binding the graph.
fn rawLayout(name: []const u8, t: st.Entry) bool {
    const ends = std.mem.endsWith;
    if (std.mem.find(u8, name, ".ngram_embedding.shard_") != null) return matches(t, .f8_e4m3, &.{ 1_250_028, 128 });
    if (ends(u8, name, ".layer_multipliers")) return matches(t, .i64, &.{3});
    if (ends(u8, name, ".ngram_heads_offsets") or ends(u8, name, ".ngram_heads_vocab_sizes")) return matches(t, .i64, &.{16});
    if (ends(u8, name, ".scales") or ends(u8, name, ".biases")) return t.dtype == .bf16 and t.rank == 2;
    if (ends(u8, name, ".conv1d.weight")) return matches(t, .bf16, &.{ 8192, 1, 4 });
    if (ends(u8, name, ".A_log") or ends(u8, name, ".dt_bias")) return matches(t, .bf16, &.{32});
    if (ends(u8, name, ".weight_scale")) return matches(t, .bf16, &.{1});
    if (ends(u8, name, ".experts.down_proj")) return matches(t, .bf16, &.{ 256, 2048, 512 });
    if (ends(u8, name, ".experts.gate_up_proj")) return matches(t, .bf16, &.{ 256, 1024, 2048 });
    if (ends(u8, name, ".linear_attn.norm.weight") or ends(u8, name, "_layernorm.weight")) return matches(t, .bf16, &.{128});
    if (ends(u8, name, ".q_norm.weight") or ends(u8, name, ".k_norm.weight")) return matches(t, .bf16, &.{256});
    if (ends(u8, name, ".hc_norm.weight") or std.mem.find(u8, name, ".ple.norm_") != null or
        std.mem.eql(u8, name, "mtp.pre_fc_norm_hidden.weight")) return matches(t, .bf16, &.{8192});
    if (std.mem.eql(u8, name, "mtp.pre_fc_norm_embedding.weight")) return matches(t, .bf16, &.{2048});
    if (ends(u8, name, ".weight") and t.rank == 2) return t.dtype == .bf16 or (t.dtype == .u32 and t.shape[1] % 16 == 0);
    return t.dtype == .bf16 and std.mem.startsWith(u8, name, "model.visual.");
}

// Metal addresses each projection by ordinal and uses fixed starts for the three payload sections.
const ExpertHeader = extern struct {
    header: tfq.Tfp6Header,
    projections: [257 * 3]tfq.Tfp6TensorMeta,

    fn validate(self: *const ExpertHeader, size: usize) !u64 {
        const h = self.header;
        if (h.magic != tfq.magic_tfp6 or h.version != tfq.format_version or h.num_tensors != self.projections.len or
            h.flags != tfq.flag_a8_hadamard or h.off_meta != 64 or h.off_scales != 114688 or h.off_su_sv != 229376 or
            h.off_weights != 4177920 or h.total_scale_halfs != self.projections.len * 64) return error.BadExpertHeader;
        const suffixes = [_][]const u8{ "gate", "up", "down" };
        var words: u64 = 0;
        for (&self.projections, 0..) |*m, i| {
            const shared = i / 3 == 256;
            var buf: [16]u8 = undefined;
            const key = if (shared)
                try std.fmt.bufPrint(&buf, "shared.{s}", .{suffixes[i % 3]})
            else
                try std.fmt.bufPrint(&buf, "e{d:0>3}.{s}", .{ i / 3, suffixes[i % 3] });
            const rows: u32 = if (i % 3 == 2) 2048 else 512;
            const cols = 2560 - rows;
            if (!std.mem.eql(u8, key, m.nameSlice()) or m.r != rows or m.c != cols or m.orig_r != rows or m.orig_c != cols or
                m.rate_x2 < 7 or m.rate_x2 > 12 or (shared and m.rate_x2 != 12) or
                m.flags != (tfq.flag_has_su | tfq.flag_has_sv | tfq.flag_a8_hadamard) or m.sc_off != i * 64 or
                m.su_off != i * 2560 or m.sv_off != i * 2560 + cols or m.word_off != words or
                m.word_count != try tfq.tensorU32Words(rows, cols, m.rate_x2)) return error.BadExpertProjection;
            words += m.word_count;
        }
        if (h.total_weight_words != words or size != h.off_weights + words * 4) return error.BadExpertPayload;
        return words;
    }
};

fn readJson(comptime T: type, a: Allocator, io: std.Io, dir: []const u8, name: []const u8, limit: usize) !T {
    const path = try std.fs.path.join(a, &.{ dir, name });
    const text = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(limit));
    return std.json.parseFromSliceLeaky(T, a, text, .{ .ignore_unknown_fields = true });
}

// Use TensorFold's admission and layer layout. Only the dimensions baked into
// this particular shader library are narrower than the upstream config parser.
fn readGeometry(a: Allocator, io: std.Io, dir: []const u8) !Geometry {
    const path = try std.fs.path.join(a, &.{ dir, "config.json" });
    const text = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(65536));
    var problem: family.config.Problem = .{};
    var c = try family.config.parse(a, text, &problem);
    defer c.deinit();
    if (family.mtp.refusal(&c) != null) return error.BadDraftConfig;
    if (c.quant.default.format != .mlx8 or c.quant.default.group != 64) return error.BadQuantization;
    if (c.layers != layers or c.vocab != 248320 or c.hidden != 2048 or c.streams != 4 or c.lowrank != 256 or
        c.experts != 256 or c.top_k != 8 or c.intermediate != 512 or c.mtp_layers != 1 or c.context != 1 << 20 or
        c.heads != 16 or c.kv_heads != 2 or c.head_dim != 256 or c.rotary != 64 or c.theta != 10000000 or
        c.key_heads != 16 or c.value_heads != 32 or c.key_dim != 128 or c.value_dim != 128 or c.conv != 4 or
        c.index_heads != 4 or c.index_dim != 128 or c.index_ratio != 4 or c.index_budget != 2048 or
        c.eps != 1e-6 or c.gate != .sigmoid or c.ple_eos != 248044 or c.ple_count != 1 or !c.ple[1] or
        c.ple_dim != 2048 or c.ple_conv != 4 or c.ngram != 3 or c.ngram_heads != 8 or c.ngram_parts != 128)
        return error.BadGeometry;
    const layout = try family.graph.layers(&c, try a.alloc(family.graph.Layer, layers));
    for (layout, 0..) |layer, i| {
        if ((layer.kind == .indexed_attention) != (i % 4 == 3)) return error.BadAttentionLayers;
    }
    return family.graph.geometry(&c, layout);
}
