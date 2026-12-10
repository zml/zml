///! Conversion utilities between different Floating point formats.
const std = @import("std");

fn FloatConversionHelpers(Float: type) type {
    const info = @typeInfo(Float);
    const err_msg = "FloatHelpers expect a packed struct { mantissa: uXX, exponent: uXX, sign: u1}";
    if (info != .@"struct" or info.@"struct".backing_integer == null) {
        @compileError(err_msg);
    }
    comptime {
        for (info.@"struct".field_names, &.{ "mantissa", "exponent", "sign" }) |field_name, expected_name| {
            if (!std.mem.eql(u8, field_name, expected_name))
                @compileError(err_msg);
        }
    }

    return struct {
        const mantissa_bits: u8 = @typeInfo(@FieldType(Float, "mantissa")).int.bits;
        const exponent_bits: u8 = @typeInfo(@FieldType(Float, "exponent")).int.bits;
        const f32_mantissa_bits: u8 = @typeInfo(@FieldType(Float32, "mantissa")).int.bits;
        const exp_bias: i16 = if (@hasDecl(Float, "exp_bias")) Float.exp_bias else std.math.maxInt(@Int(.unsigned, exponent_bits - 1));
        const exp_off: u8 = FloatConversionHelpers(Float32).exp_bias - exp_bias;
        const Bits = info.@"struct".backing_integer.?;
        const max_bits: Bits = @bitCast(Float.max);
        const zero = FloatHelpers(Float).zero;
        const neg = FloatHelpers(Float).neg;
        // Like ml_dtypes, formats without NaN convert it to a negative zero,
        // and formats without infinity overflow to NaN, or to max without NaN.
        const nan: Float = if (@hasDecl(Float, "nan")) Float.nan else neg(zero);
        const overflow: Float = if (@hasDecl(Float, "inf")) Float.inf else if (@hasDecl(Float, "nan")) Float.nan else Float.max;

        /// Lossy conversion from f32, similar to @floatCast
        pub fn fromF32(f: f32) Float {
            @setRuntimeSafety(false);

            const vf32: Float32 = @bitCast(f);
            const abs: Float = if (vf32.isNan()) nan else blk: {
                // Round to nearest even on the exponent and mantissa bits together,
                // so that a mantissa carry bumps the exponent.
                const exponent: i16 = @as(i16, vf32.exponent) - exp_off;
                const stored_exponent: i16 = @max(exponent, 1);
                const dropped_bits: i16 = f32_mantissa_bits - mantissa_bits + stored_exponent - exponent;
                if (dropped_bits > f32_mantissa_bits + 2) break :blk zero;

                const full_mantissa: u32 = @as(u32, vf32.mantissa) | (1 << f32_mantissa_bits);
                const kept = full_mantissa >> @intCast(dropped_bits);
                const dropped = full_mantissa << @intCast(32 - dropped_bits);
                const half: u32 = 1 << 31;
                const round_up = dropped > half or (dropped == half and kept & 1 == 1);
                const bits = (@as(u32, @intCast(stored_exponent - 1)) << mantissa_bits) + kept + @intFromBool(round_up);
                break :blk if (bits > max_bits) overflow else @bitCast(@as(Bits, @truncate(bits)));
            };
            return if (vf32.sign == 0) abs else neg(abs);
        }

        /// Lossless conversion to f32.
        pub fn toF32(x: Float) f32 {
            @setRuntimeSafety(false);

            if (x.isNan()) {
                @branchHint(.unlikely);
                return @bitCast(Float32{ .sign = x.sign, .exponent = Float32.nan.exponent, .mantissa = Float32.nan.mantissa });
            }
            if (x.exponent == 0 and x.mantissa == 0) {
                return if (x.sign == 0) 0.0 else -0.0;
            }
            if (isInf(x)) {
                @branchHint(.unlikely);
                return if (x.sign == 0) std.math.inf(f32) else -std.math.inf(f32);
            }

            const vf32: Float32 = if (x.exponent > 0)
                .{
                    .sign = x.sign,
                    .exponent = @as(u8, x.exponent) + exp_off,
                    .mantissa = f32Mantissa(x),
                }
            else blk: {
                const lz = @clz(x.mantissa);
                const shift: u5 = @intCast((f32_mantissa_bits - mantissa_bits) + lz + 1);
                break :blk .{
                    .sign = x.sign,
                    .exponent = exp_off - lz,
                    .mantissa = @truncate(@as(u32, x.mantissa) << shift),
                };
            };
            return @bitCast(vf32);
        }

        fn f32Mantissa(x: Float) @FieldType(Float32, "mantissa") {
            const T = @FieldType(Float32, "mantissa");
            return @as(T, x.mantissa) << f32_mantissa_bits - mantissa_bits;
        }
    };
}

fn FloatHelpers(Float: type) type {
    const info = @typeInfo(Float);
    const err_msg = "FloatHelpers expect a packed struct { mantissa: uXX, exponent: uXX, sign: u1}";
    if (info != .@"struct" or info.@"struct".backing_integer == null) {
        @compileError(err_msg);
    }
    comptime {
        for (info.@"struct".field_names, &.{ "mantissa", "exponent", "sign" }) |field_name, expected_name| {
            if (!std.mem.eql(u8, field_name, expected_name))
                @compileError(err_msg);
        }
    }

    return struct {
        pub const zero: Float = .{ .sign = 0, .exponent = 0, .mantissa = 0 };
        // FNUZ formats have no negative zero: its encoding is NaN.
        const negative_zero_is_nan = @hasDecl(Float, "nan") and Float.nan == Float{ .sign = 1, .exponent = 0, .mantissa = 0 };

        pub fn neg(x: Float) Float {
            if (negative_zero_is_nan and x.exponent == 0 and x.mantissa == 0) return x;
            return .{
                .sign = x.sign ^ 1,
                .exponent = x.exponent,
                .mantissa = x.mantissa,
            };
        }

        pub fn formatNumber(x: Float, writer: *std.Io.Writer, n: std.fmt.Number) std.Io.Writer.Error!void {
            switch (n.mode) {
                .binary, .octal, .hex => try writer.print("{{ .sign={}, .exp={}, .mantissa={} }}", .{ x.sign, x.exponent, x.mantissa }),
                else => try writer.printFloat(x.toF32(), n),
            }
        }
    };
}

pub const Float32 = packed struct(u32) {
    mantissa: u23,
    exponent: u8,
    sign: u1,

    pub const nan: Float32 = .{ .sign = 0, .exponent = std.math.maxInt(u8), .mantissa = 1 << 22 };
    pub const max: Float32 = .{ .sign = 0, .exponent = std.math.maxInt(u8) - 1, .mantissa = std.math.maxInt(u23) };
    pub const min: Float32 = neg(max);
    pub const inf: Float32 = .{ .sign = 0, .exponent = std.math.maxInt(u8), .mantissa = 0 };
    pub const minus_inf = neg(inf);

    pub fn isNan(self: Float32) bool {
        return self.exponent == nan.exponent and self.mantissa != 0;
    }

    const Helpers = FloatHelpers(@This());
    pub const zero = Helpers.zero;
    pub const neg = Helpers.neg;

    pub fn fromF32(f: f32) Float32 {
        return @bitCast(f);
    }

    pub fn toF32(x: Float32) f32 {
        return @bitCast(x);
    }

    pub const formatNumber = Helpers.formatNumber;
};

pub const Float64 = packed struct(u64) {
    mantissa: u52,
    exponent: u11,
    sign: u1,

    pub const nan: Float64 = .{ .sign = 0, .exponent = std.math.maxInt(u11), .mantissa = 1 << 51 };
    pub const max: Float64 = .{ .sign = 0, .exponent = std.math.maxInt(u11) - 1, .mantissa = std.math.maxInt(u52) };
    pub const min: Float64 = neg(max);
    pub const inf: Float64 = .{ .sign = 0, .exponent = std.math.maxInt(u11), .mantissa = 0 };
    pub const minus_inf = neg(inf);

    pub fn isNan(self: Float64) bool {
        return self.exponent == nan.exponent and self.mantissa != 0;
    }

    const Helpers = FloatHelpers(@This());
    pub const zero = Helpers.zero;
    pub const neg = Helpers.neg;
    pub fn fromF32(f: f32) Float64 {
        return @bitCast(@as(f64, @floatCast(f)));
    }

    pub fn toF32(x: Float64) f32 {
        return @floatCast(@as(f64, @bitCast(x)));
    }

    pub const formatNumber = Helpers.formatNumber;
};

pub const Float8E4M3B11FNUZ = packed struct(u8) {
    mantissa: u3,
    exponent: u4,
    sign: u1,

    pub const exp_bias = 11;
    pub const nan: Float8E4M3B11FNUZ = .{ .sign = 1, .exponent = 0, .mantissa = 0 };
    pub const max: Float8E4M3B11FNUZ = .{ .sign = 0, .exponent = std.math.maxInt(u4), .mantissa = std.math.maxInt(u3) };
    pub const min: Float8E4M3B11FNUZ = neg(max);

    pub fn isNan(self: Float8E4M3B11FNUZ) bool {
        return self == nan;
    }

    const Helpers = FloatHelpers(@This());
    pub const zero = Helpers.zero;
    pub const neg = Helpers.neg;
    pub const fromF32 = FloatConversionHelpers(@This()).fromF32;
    pub const toF32 = FloatConversionHelpers(@This()).toF32;
    pub const formatNumber = Helpers.formatNumber;
};

pub const Float8E4M3FN = packed struct(u8) {
    mantissa: u3,
    exponent: u4,
    sign: u1,

    pub const nan: Float8E4M3FN = .{ .sign = 0, .exponent = std.math.maxInt(u4), .mantissa = std.math.maxInt(u3) };
    pub const max: Float8E4M3FN = .{ .sign = 0, .exponent = std.math.maxInt(u4), .mantissa = 0b110 };
    pub const min: Float8E4M3FN = neg(max);

    pub fn isNan(self: Float8E4M3FN) bool {
        return self.exponent == nan.exponent and self.mantissa == nan.mantissa;
    }

    const Helpers = FloatHelpers(@This());
    pub const zero = Helpers.zero;
    pub const neg = Helpers.neg;
    pub const fromF32 = FloatConversionHelpers(@This()).fromF32;
    pub const toF32 = FloatConversionHelpers(@This()).toF32;
    pub const formatNumber = Helpers.formatNumber;
};

pub const Float8E4M3FNUZ = packed struct(u8) {
    mantissa: u3,
    exponent: u4,
    sign: u1,

    pub const exp_bias = 8;
    pub const nan: Float8E4M3FNUZ = .{ .sign = 1, .exponent = 0, .mantissa = 0 };
    pub const max: Float8E4M3FNUZ = .{ .sign = 0, .exponent = std.math.maxInt(u4), .mantissa = std.math.maxInt(u3) };
    pub const min: Float8E4M3FNUZ = neg(max);

    pub fn isNan(self: Float8E4M3FNUZ) bool {
        return self == nan;
    }

    const Helpers = FloatHelpers(@This());
    pub const zero = Helpers.zero;
    pub const neg = Helpers.neg;
    pub const fromF32 = FloatConversionHelpers(@This()).fromF32;
    pub const toF32 = FloatConversionHelpers(@This()).toF32;
    pub const formatNumber = Helpers.formatNumber;
};

test "Float8E4" {
    // Float8E4M3B11FNUZ has the smallest range: up to 30.
    const test_case_e4: TestCase = .{
        .lossless = &[_]f32{ 0, 1.0, -2, 1.0 / 64.0, -16, -1.125 / 64.0, 1.0 / 128.0, 1.0 / 512.0 },
        .lossy = &[_]f32{3.02344107628},
    };

    inline for (.{
        Float8E4M3B11FNUZ,
        Float8E4M3FN,
        Float8E4M3FNUZ,
    }) |Float8T| {
        try testCustomFloat(Float8T, test_case_e4);
        try std.testing.expectEqual(0.0, Float8T.fromF32(1.0 / 32768.0).toF32());

        if (@hasDecl(Float8T, "inf")) @compileError("Float8E4 don't have ±∞ representations");
    }
}

pub const Float8E5M2 = packed struct(u8) {
    mantissa: u2,
    exponent: u5,
    sign: u1,

    pub const nan: Float8E5M2 = .{ .sign = 0, .exponent = std.math.maxInt(u5), .mantissa = 0b10 };
    pub const max: Float8E5M2 = .{ .sign = 0, .exponent = 0b11110, .mantissa = std.math.maxInt(u2) };
    pub const min: Float8E5M2 = neg(max);
    pub const inf: Float8E5M2 = .{ .sign = 0, .exponent = std.math.maxInt(u5), .mantissa = 0 };
    pub const minus_inf: Float8E5M2 = .neg(inf);

    pub fn isNan(self: Float8E5M2) bool {
        return self.exponent == nan.exponent and self.mantissa != 0;
    }

    const Helpers = FloatHelpers(@This());
    pub const zero = Helpers.zero;
    pub const neg = Helpers.neg;
    pub const fromF32 = FloatConversionHelpers(@This()).fromF32;
    pub const toF32 = FloatConversionHelpers(@This()).toF32;
    pub const formatNumber = Helpers.formatNumber;
};

pub const Float8E5M2FNUZ = packed struct(u8) {
    mantissa: u2,
    exponent: u5,
    sign: u1,

    pub const exp_bias = 16;
    pub const nan: Float8E5M2FNUZ = .{ .sign = 1, .exponent = 0, .mantissa = 0 };
    pub const max: Float8E5M2FNUZ = .{ .sign = 0, .exponent = std.math.maxInt(u5), .mantissa = std.math.maxInt(u2) };
    pub const min: Float8E5M2FNUZ = neg(max);

    pub fn isNan(self: Float8E5M2FNUZ) bool {
        return self == nan;
    }

    const Helpers = FloatHelpers(@This());
    pub const zero = Helpers.zero;
    pub const neg = Helpers.neg;
    pub const fromF32 = FloatConversionHelpers(@This()).fromF32;
    pub const toF32 = FloatConversionHelpers(@This()).toF32;
    pub const formatNumber = Helpers.formatNumber;
};

test "Float8E5" {
    const test_case_e5: TestCase = .{
        .lossless = &[_]f32{ 0, 1.0, -2, 1.0 / 128.0, -128 },
        .lossy = &[_]f32{3.02344107628},
    };
    inline for (.{ Float8E5M2, Float8E5M2FNUZ }) |Float8T| {
        try testCustomFloat(Float8T, test_case_e5);
    }
}

pub const BFloat16 = packed struct(u16) {
    mantissa: u7,
    exponent: u8,
    sign: u1,

    pub const nan: BFloat16 = .{ .sign = 0, .exponent = std.math.maxInt(u8), .mantissa = 1 << 6 };
    pub const max: BFloat16 = .{ .sign = 0, .exponent = 0b11111110, .mantissa = std.math.maxInt(u7) };
    pub const min: BFloat16 = neg(max);
    pub const inf: BFloat16 = .{ .sign = 0, .exponent = std.math.maxInt(u8), .mantissa = 0 };
    pub const minus_inf: BFloat16 = .neg(inf);

    pub fn isNan(self: BFloat16) bool {
        return self.exponent == nan.exponent and self.mantissa != 0;
    }

    // Specialized versions of to/from F32. Since BFloat16 has the same exponent range than F32,
    // no overflow/underflow can happen, simplifiying conversion logic.
    pub fn toF32(self: BFloat16) f32 {
        // Pad the BF16 with zeros 0
        return @bitCast([2]u16{ 0, @bitCast(self) });
    }

    pub fn fromF32(float32: f32) BFloat16 {
        var int: u32 = @bitCast(float32);
        if (std.math.isNan(float32)) return if (int >> 31 == 0) nan else neg(nan);
        // Round to nearest even.
        int += 0x7fff + ((int >> 16) & 1);
        return @bitCast(@as(u16, @truncate(int >> 16)));
    }

    const Helpers = FloatHelpers(@This());
    pub const zero = Helpers.zero;
    pub const neg = Helpers.neg;
    pub const formatNumber = Helpers.formatNumber;
};

test BFloat16 {
    // From https://en.wikipedia.org/wiki/Bfloat16_floating-point_format#Examples
    try std.testing.expectEqual(BFloat16.fromF32(0), BFloat16{ .sign = 0, .exponent = 0, .mantissa = 0 });
    try std.testing.expectEqual(BFloat16.fromF32(-2), BFloat16{ .sign = 1, .exponent = 127 + 1, .mantissa = 0 });
    try std.testing.expectEqual(BFloat16.fromF32(3.02344107628), BFloat16{ .sign = 0, .exponent = 127 + 1, .mantissa = 66 });
    try std.testing.expectEqual(BFloat16.fromF32(1.0 / 128.0), BFloat16{ .sign = 0, .exponent = 127 - 7, .mantissa = 0 });
    try std.testing.expectEqual(std.mem.toBytes(BFloat16.inf.neg()), [_]u8{ 0x80, 0xff });
    try std.testing.expectEqual(BFloat16.inf, BFloat16.fromF32(std.math.inf(f32)));
    // Ties round to even, NaNs keep their sign.
    try std.testing.expectEqual(BFloat16.fromF32(1.0), BFloat16.fromF32(1.0 + 0x1p-8));
    try std.testing.expectEqual(BFloat16.fromF32(1.0 + 0x1p-6), BFloat16.fromF32(1.0 + 0x3p-8));
    try std.testing.expectEqual(BFloat16.nan.neg(), BFloat16.fromF32(@bitCast(@as(u32, 0xffff_ffff))));

    try testCustomFloat(BFloat16, .{
        .lossless = &[_]f32{ 0, -2, 1.0 / 128.0, -1e64, std.math.inf(f32) },
        .lossy = &[_]f32{3.02344107628},
    });
}

pub const Float8E4M3 = packed struct(u8) {
    mantissa: u3,
    exponent: u4,
    sign: u1,

    pub const nan: Float8E4M3 = .{ .sign = 0, .exponent = std.math.maxInt(u4), .mantissa = 0b100 };
    pub const max: Float8E4M3 = .{ .sign = 0, .exponent = 0b1110, .mantissa = std.math.maxInt(u3) };
    pub const min: Float8E4M3 = neg(max);
    pub const inf: Float8E4M3 = .{ .sign = 0, .exponent = std.math.maxInt(u4), .mantissa = 0 };
    pub const minus_inf = neg(inf);

    pub fn isNan(self: Float8E4M3) bool {
        return self.exponent == nan.exponent and self.mantissa != 0;
    }

    const Helpers = FloatHelpers(@This());
    pub const zero = Helpers.zero;
    pub const neg = Helpers.neg;
    pub const fromF32 = FloatConversionHelpers(@This()).fromF32;
    pub const toF32 = FloatConversionHelpers(@This()).toF32;
    pub const formatNumber = Helpers.formatNumber;
};

pub const Float8E3M4 = packed struct(u8) {
    mantissa: u4,
    exponent: u3,
    sign: u1,

    pub const nan: Float8E3M4 = .{ .sign = 0, .exponent = std.math.maxInt(u3), .mantissa = 0b1000 };
    pub const max: Float8E3M4 = .{ .sign = 0, .exponent = 0b110, .mantissa = std.math.maxInt(u4) };
    pub const min: Float8E3M4 = neg(max);
    pub const inf: Float8E3M4 = .{ .sign = 0, .exponent = std.math.maxInt(u3), .mantissa = 0 };
    pub const minus_inf = neg(inf);

    pub fn isNan(self: Float8E3M4) bool {
        return self.exponent == nan.exponent and self.mantissa != 0;
    }

    const Helpers = FloatHelpers(@This());
    pub const zero = Helpers.zero;
    pub const neg = Helpers.neg;
    pub const fromF32 = FloatConversionHelpers(@This()).fromF32;
    pub const toF32 = FloatConversionHelpers(@This()).toF32;
    pub const formatNumber = Helpers.formatNumber;
};

pub const Float8E8M0 = packed struct(u8) {
    mantissa: u0 = 0,
    exponent: u8,
    sign: u0 = 0,

    pub const nan: Float8E8M0 = .{ .exponent = std.math.maxInt(u8) };
    pub const max: Float8E8M0 = .{ .exponent = std.math.maxInt(u8) - 1 };
    pub const min: Float8E8M0 = .{ .exponent = 0 };
    pub const min_scale: f32 = @bitCast(Float32{ .sign = 0, .exponent = 0, .mantissa = 0b1 << 22 });

    pub fn isNan(self: Float8E8M0) bool {
        return self == nan;
    }

    /// Lossy conversion from f32, similar to @floatCast.
    /// Zero, negative and infinite values aren't representable and convert to NaN.
    pub fn fromF32(f: f32) Float8E8M0 {
        const vf32: Float32 = @bitCast(f);
        if (!(f > 0) or vf32.exponent == nan.exponent) return nan;
        // Round to the nearest power of two, min_scale being a f32 subnormal.
        const half: u23 = if (vf32.exponent == 0) 0b11 << 21 else 1 << 22;
        return .{ .exponent = vf32.exponent + @intFromBool(vf32.mantissa >= half) };
    }

    /// Lossless conversion to f32.
    pub fn toF32(x: Float8E8M0) f32 {
        if (x.isNan()) return std.math.nan(f32);
        if (x.exponent == 0) return min_scale;
        const vf32: Float32 = .{
            .sign = 0,
            .exponent = x.exponent,
            .mantissa = 0,
        };
        return @bitCast(vf32);
    }

    const Helpers = FloatHelpers(@This());
    pub const formatNumber = Helpers.formatNumber;
};

test Float8E8M0 {
    try std.testing.expectEqual(Float8E8M0{ .exponent = 127 }, Float8E8M0.fromF32(1.0));
    // try std.testing.expectEqual(5.877472e-39, Float8E8M0.toF32(.{ .exponent = 0}));

    try testCustomFloat(Float8E8M0, .{
        .lossless = &[_]f32{ Float8E8M0.min_scale, 1.0, 64.0, 1.0 / 128.0, std.math.pow(f32, 2.0, 127) },
        .lossy = &[_]f32{1.00001},
    });
}

pub const Float4E2M1 = packed struct(u4) {
    mantissa: u1,
    exponent: u2,
    sign: u1,

    pub const max: Float4E2M1 = .{ .sign = 0, .exponent = std.math.maxInt(u2), .mantissa = std.math.maxInt(u1) };
    pub const min: Float4E2M1 = neg(max);
    const Helpers = FloatHelpers(@This());
    pub const zero = Helpers.zero;
    pub const neg = Helpers.neg;
    pub const fromF32 = FloatConversionHelpers(@This()).fromF32;
    pub const formatNumber = Helpers.formatNumber;

    pub const values = [_]f32{ 0.0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6 };

    pub fn toF32(x: Float4E2M1) f32 {
        // faster implementation
        return values[@as(u4, @bitCast(x))];
    }

    test toF32 {
        var to_f32_res: [16]f32 = undefined;
        for (&to_f32_res, 0..) |*r, i| {
            const x_f4: Float4E2M1 = @bitCast(@as(u4, @intCast(i)));
            r.* = x_f4.toF32();
        }
        try std.testing.expectEqualSlices(f32, &Float4E2M1.values, &to_f32_res);
    }

    test fromF32 {
        var from_f32_res: [16]Float4E2M1 = undefined;
        for (&from_f32_res, 0..) |*r, i| {
            r.* = .fromF32(Float4E2M1.values[i]);
        }
        try std.testing.expectEqualSlices(u4, &.{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 }, @ptrCast(&from_f32_res));
    }

    pub const Packed = packed struct(@Int(.unsigned, @bitSizeOf(Float4E2M1) * 2)) {
        x: Float4E2M1,
        y: Float4E2M1,

        pub fn fromF32(x: f32, y: f32) Packed {
            return .{ .x = .fromF32(x), .y = .fromF32(y) };
        }

        pub fn toF32(xy: Packed) [2]f32 {
            return .{ xy.x.toF32(), xy.y.toF32() };
        }

        pub fn formatNumber(xy: Packed, w: *std.Io.Writer, n: std.fmt.Number) std.Io.Writer.Error!void {
            try xy.x.formatNumber(w, n);
            try w.writeByte(',');
            try xy.y.formatNumber(w, n);
        }
    };
};

test "conversions match ml_dtypes" {
    const golden = @import("floats_golden.zig");
    inline for (.{
        "Float4E2M1",     "Float8E3M4", "Float8E4M3",     "Float8E4M3B11FNUZ", "Float8E4M3FN",
        "Float8E4M3FNUZ", "Float8E5M2", "Float8E5M2FNUZ", "Float8E8M0",
    }) |name| {
        const Float = @field(@This(), name);
        const Bits = @typeInfo(Float).@"struct".backing_integer.?;
        const expected = @field(golden, name);

        for (expected.decoded, 0..) |f32_bits, bits| {
            const x: Float = @bitCast(@as(Bits, @intCast(bits)));
            try std.testing.expectEqual(f32_bits, @as(u32, @bitCast(x.toF32())));
        }
        for (expected.run_first, expected.run_encoded, 0..) |first, encoded, i| {
            const last = if (i + 1 < expected.run_first.len) expected.run_first[i + 1] - 1 else std.math.maxInt(u32);
            for ([_]u32{ first, last }) |f32_bits| {
                const x: Float = .fromF32(@bitCast(f32_bits));
                try std.testing.expectEqual(encoded, @as(Bits, @bitCast(x)));
            }
        }
    }
}

pub fn floatCast(T: type, x: anytype) T {
    return switch (T) {
        f64, f32, f16 => switch (@TypeOf(x)) {
            f64, f32, f16 => @floatCast(x),
            else => @floatCast(x.toF32()),
        },
        else => switch (@TypeOf(x)) {
            f64, f32, f16 => .fromF32(x),
            else => .fromF32(x.toF32()),
        },
    };
}

pub fn isInf(x: anytype) bool {
    const Float = @TypeOf(x);
    switch (Float) {
        f64, f32, f16 => return std.math.isInf(x),
        else => {},
    }
    if (!@hasDecl(Float, "inf")) return false;

    const FBits = @Int(.unsigned, @bitSizeOf(Float));
    const remove_sign = ~@as(FBits, 0) >> 1;
    return @as(FBits, @bitCast(x)) & remove_sign == @as(FBits, @bitCast(Float.inf));
}

const TestCase = struct {
    lossless: []const f32,
    lossy: []const f32,
    tolerance: f32 = 1e-2,
};

fn testCustomFloat(FloatT: type, test_case: TestCase) !void {
    for (test_case.lossless) |x| {
        try std.testing.expectEqual(x, FloatT.fromF32(x).toF32());
    }
    for (test_case.lossy) |x| {
        try expectApproxEqRel(f32, x, FloatT.fromF32(x).toF32(), test_case.tolerance);
    }
}

fn expectApproxEqRel(FloatT: type, x: FloatT, y: FloatT, tolerance: FloatT) !void {
    if (!std.math.approxEqRel(f32, x, y, tolerance)) {
        std.log.err("expected ~{d}, got {d}", .{ x, y });
        return error.TestUnexpectedResult;
    }
}
