const std = @import("std");
const mlir = @import("mlir");

/// Element types supported by Intel XeGPU (`XeGPU_ScalarType`).
pub const DType = enum {
    i1,
    i4,
    i8,
    i16,
    i32,
    i64,
    f16,
    bf16,
    f32,
    tf32,
    f64,
    f8e4m3fn,
    f8e5m2,
    f8e8m0fnu,
    f4e2m1fn,

    pub fn toMlir(self: DType, ctx: *mlir.Context) *const mlir.Type {
        return switch (self) {
            .i1 => .int(ctx, .i1),
            .i4 => .int(ctx, .i4),
            .i8 => .int(ctx, .i8),
            .i16 => .int(ctx, .i16),
            .i32 => .int(ctx, .i32),
            .i64 => .int(ctx, .i64),
            .f16 => .float(ctx, .f16),
            .bf16 => .float(ctx, .bf16),
            .f32 => .float(ctx, .f32),
            .tf32 => .float(ctx, .tf32),
            .f64 => .float(ctx, .f64),
            .f8e4m3fn => .float(ctx, .f8e4m3fn),
            .f8e5m2 => .float(ctx, .f8e5m2),
            .f8e8m0fnu => .float(ctx, .f8e8m0fnu),
            .f4e2m1fn => .float(ctx, .f4e2m1fn),
        };
    }

    pub fn bitWidth(self: DType) u32 {
        return switch (self) {
            .i1 => 1,
            .i4, .f4e2m1fn => 4,
            .i8, .f8e4m3fn, .f8e5m2, .f8e8m0fnu => 8,
            .i16, .f16, .bf16 => 16,
            .i32, .f32, .tf32 => 32,
            .i64, .f64 => 64,
        };
    }

    pub fn isFloat(self: DType) bool {
        return switch (self) {
            .f16, .bf16, .f32, .tf32, .f64, .f8e4m3fn, .f8e5m2, .f8e8m0fnu, .f4e2m1fn => true,
            else => false,
        };
    }

    /// XLA stores boolean buffers as 1-byte `i8` values on device.
    pub fn storageElem(self: DType) DType {
        return switch (self) {
            .i1 => .i8,
            else => self,
        };
    }
};

/// Inverse of `DType.toMlir`.
pub fn fromMlir(ctx: *mlir.Context, ty: *const mlir.Type) ?DType {
    inline for (comptime std.enums.values(DType)) |dt| {
        if (ty.eql(dt.toMlir(ctx))) return dt;
    }
    return null;
}

test "xegpu dtype round-trips" {
    const registry = try mlir.DialectRegistry.init();
    defer registry.deinit();
    const ctx = try mlir.Context.init(.{ .registry = registry, .threading = false });
    defer ctx.deinit();
    inline for (comptime std.enums.values(DType)) |dt| {
        try std.testing.expectEqual(dt, fromMlir(ctx, dt.toMlir(ctx)).?);
    }
    try std.testing.expectEqual(DType.i8, DType.i1.storageElem());
    try std.testing.expect(DType.bf16.isFloat());
    try std.testing.expect(!DType.i32.isFloat());
}
