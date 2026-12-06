//! MLIR IR verification tests for FlyDSL Sparse Paged Attention kernels (RDNA4 wave32).
const std = @import("std");

const zml = @import("zml/core");
const Shape = zml.Shape;
const fly_pa = @import("zml/kernels/paged_attention/fly");

test "FlyDSL sparse_attention 2D, 3D, and reduce emit verified wave32 MLIR" {
    const allocator = std.testing.allocator;

    const cfg_2d: fly_pa.sparse.SparseAttentionConfig = .{
        .dtype = .bf16,
        .num_seqs = 1,
        .num_query_heads = 8,
        .num_queries_per_kv = 8,
        .head_size = 256,
        .head_size_padded = 256,
        .block_size = 16,
        .tile_size = 32,
        .indices_count = 2051,
        .num_segments = 1,
        .decode_sequence_grid = false,
        .use_sinks = false,
        .scale = 0.0625,
        .block_table_stride = 256,
        .query_strides = .{ 2048, 256, 1 },
        .key_strides = .{ 4096, 256, 256, 1 },
        .value_strides = .{ 4096, 256, 256, 1 },
        .indices_strides = .{ 2051, 1 },
        .waves_per_cta = 4,
        .wave_size = 32,
    };
    {
        const ir = try fly_pa.sparse.KernelSparseAttention2dPtr.Kernel.emit(allocator, cfg_2d, &.{
            Shape.init(.{ .b = 256, .hkv = 1, .hg = 8, .hd = 256 }, .bf16),
            Shape.init(.{ .page = 256, .k_chunk = 16, .hkv = 1, .hd = 256 }, .bf16),
            Shape.init(.{ .page = 256, .k_chunk = 16, .hkv = 1, .hd = 256 }, .bf16),
            Shape.init(.{ .b = 256, .topk = 2051 }, .i32),
            Shape.init(.{ .b = 1, .p = 256 }, .i32),
            Shape.init(.{ .b = 1 }, .i32),
            Shape.init(.{ .b = 2 }, .i32),
            Shape.init(.{1}, .f32),
            Shape.init(.{ .b = 256, .hkv = 1, .hg = 8, .hd = 256 }, .bf16),
        });
        defer allocator.free(ir);
        try std.testing.expect(std.mem.indexOf(u8, ir, "fly_sparse_attention_2d") != null);
    }

    var cfg_3d = cfg_2d;
    cfg_3d.num_segments = 32;
    cfg_3d.decode_sequence_grid = true;
    {
        const ir = try fly_pa.sparse.KernelSparseAttention3dPtr.Kernel.emit(allocator, cfg_3d, &.{
            Shape.init(.{ .b = 1, .hkv = 1, .hg = 8, .hd = 256 }, .bf16),
            Shape.init(.{ .page = 256, .k_chunk = 16, .hkv = 1, .hd = 256 }, .bf16),
            Shape.init(.{ .page = 256, .k_chunk = 16, .hkv = 1, .hd = 256 }, .bf16),
            Shape.init(.{ .b = 1, .topk = 2051 }, .i32),
            Shape.init(.{ .b = 1, .p = 256 }, .i32),
            Shape.init(.{ .b = 1 }, .i32),
            Shape.init(.{ .b = 2 }, .i32),
            Shape.init(.{1}, .f32),
            Shape.init(.{ 1, 8, 32, 256 }, .f32),
            Shape.init(.{ 1, 32, 8 }, .f32),
            Shape.init(.{ 1, 32, 8 }, .f32),
        });
        defer allocator.free(ir);
        try std.testing.expect(std.mem.indexOf(u8, ir, "fly_sparse_attention_3d") != null);
    }

    {
        const ir = try fly_pa.sparse.SparseReducePtr.Kernel.emit(allocator, .{
            .dtype = .bf16,
            .num_seqs = 1,
            .num_query_heads = 8,
            .head_size = 256,
            .head_size_padded = 256,
            .num_segments = 32,
            .launched_segments = 26,
            .output_strides = .{ 2048, 256, 1 },
            .wave_size = 32,
        }, &.{
            Shape.init(.{ 1, 8, 32, 256 }, .f32),
            Shape.init(.{ 1, 32, 8 }, .f32),
            Shape.init(.{ 1, 32, 8 }, .f32),
            Shape.init(.{ .b = 2 }, .i32),
            Shape.init(.{ .b = 1, .hkv = 1, .hg = 8, .hd = 256 }, .bf16),
        });
        defer allocator.free(ir);
        try std.testing.expect(std.mem.indexOf(u8, ir, "fly_sparse_attention_reduce") != null);
    }

    // Wave64 CDNA3 portable FMA fast BF16 path (no gfx120x.wmma, no fdot2)
    {
        var cfg_w64 = cfg_2d;
        cfg_w64.wave_size = 64;
        cfg_w64.waves_per_cta = 8;
        cfg_w64.tile_size = 16;
        cfg_w64.use_fdot2 = false;
        cfg_w64.use_wmma_rdna4 = false;
        const ir = try fly_pa.sparse.KernelSparseAttention2dPtr.Kernel.emit(allocator, cfg_w64, &.{
            Shape.init(.{ .b = 256, .hkv = 1, .hg = 8, .hd = 256 }, .bf16),
            Shape.init(.{ .page = 256, .k_chunk = 16, .hkv = 1, .hd = 256 }, .bf16),
            Shape.init(.{ .page = 256, .k_chunk = 16, .hkv = 1, .hd = 256 }, .bf16),
            Shape.init(.{ .b = 256, .topk = 2051 }, .i32),
            Shape.init(.{ .b = 1, .p = 256 }, .i32),
            Shape.init(.{ .b = 1 }, .i32),
            Shape.init(.{ .b = 2 }, .i32),
            Shape.init(.{1}, .f32),
            Shape.init(.{ .b = 256, .hkv = 1, .hg = 8, .hd = 256 }, .bf16),
        });
        defer allocator.free(ir);
        try std.testing.expect(std.mem.indexOf(u8, ir, "fly_sparse_attention_2d") != null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "gfx120x.wmma") == null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "rocdl.fdot2.f32.bf16") == null);
    }
}
