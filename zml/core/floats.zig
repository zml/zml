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

    const Helpers = FloatHelpers(Float);
    const zero = Helpers.zero;
    const unsigned_zero = Helpers.unsigned_zero;
    const exp_bias = Helpers.exp_bias;

    return struct {
        const mantissa_bits: u8 = @typeInfo(@FieldType(Float, "mantissa")).int.bits;
        const f32_mantissa_bits: u8 = @typeInfo(@FieldType(Float32, "mantissa")).int.bits;
        const exp_off: u8 = FloatHelpers(Float32).exp_bias - exp_bias;

        /// Lossy conversion from f32 with round-to-nearest, ties-to-even.
        pub fn fromF32(f: f32) Float {
            @setRuntimeSafety(false);

            const vf32: Float32 = @bitCast(f);
            const rounded_mantissa, const exponent_with_carry = roundF32Mantissa(vf32.mantissa, vf32.exponent);

            const exponent_overflow = if (comptime @hasDecl(Float, "inf"))
                exponent_with_carry >= Float.inf.exponent
            else
                exponent_with_carry > std.math.maxInt(@FieldType(Float, "exponent"));
            const overflow = std.math.isInf(f) or exponent_overflow;

            if (overflow) {
                @branchHint(.unlikely);
                return if (@hasDecl(Float, "inf") and !std.math.isNan(f))
                    if (vf32.sign == 0) Float.inf else Float.minus_inf
                else if (@hasDecl(Float, "nan"))
                    Float.nan
                else
                    std.debug.panic("{} doesn't have infinite representations", .{Float});
            }

            if (unsigned_zero and exponent_with_carry == 0 and rounded_mantissa == 0) return zero;

            return .{
                .sign = vf32.sign,
                .exponent = @intCast(exponent_with_carry),
                .mantissa = rounded_mantissa,
            };
        }

        /// Lossless conversion to f32.
        pub fn toF32(x: Float) f32 {
            @setRuntimeSafety(false);

            if (x == zero) return 0.0;
            if (x == zero.neg()) return -0.0;

            if (@hasDecl(Float, "isNan") and x.isNan()) {
                @branchHint(.unlikely);
                return std.math.nan(f32);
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
                const leading_zeros: u8 = @clz(x.mantissa);
                const shift = f32_mantissa_bits - mantissa_bits + leading_zeros + 1;
                break :blk .{
                    .sign = x.sign,
                    .exponent = exp_off - leading_zeros,
                    .mantissa = @truncate(@as(FullMantissa, x.mantissa) << @intCast(shift)),
                };
            };
            return @bitCast(vf32);
        }

        fn roundF32Mantissa(f32_mantissa: u23, f32_exponent: u8) struct { @FieldType(Float, "mantissa"), u8 } {
            const hidden_bit: FullMantissa = @as(FullMantissa, 1) << f32_mantissa_bits;
            const full_mantissa: FullMantissa = hidden_bit | f32_mantissa;

            const rounded_full_mantissa = roundFullMantissa(full_mantissa, f32_exponent);
            const rounded_mantissa: @FieldType(Float, "mantissa") = @truncate(rounded_full_mantissa);

            const exponent_base = f32_exponent -| (exp_off + 1);
            const exponent_with_carry = exponent_base + @as(u8, @intCast(rounded_full_mantissa >> mantissa_bits));

            return .{ rounded_mantissa, exponent_with_carry };
        }

        /// Holds the 23 stored fraction bits and the implicit leading 1 of a normal f32.
        const FullMantissa = @Int(.unsigned, f32_mantissa_bits + 1);

        /// Rounds using the half and sticky bits of Cox's unrounded representation.
        /// https://research.swtch.com/fp#unround
        fn roundFullMantissa(full_mantissa: FullMantissa, f32_exponent: u8) FullMantissa {
            const precision_shift: u8 = f32_mantissa_bits - mantissa_bits;
            const shift = precision_shift + ((exp_off + 1) -| f32_exponent);
            if (shift > @bitSizeOf(FullMantissa)) return 0;

            const discarded_bits: std.math.Log2Int(FullMantissa) = @intCast(shift - 1);
            const with_half_bit: @Int(.unsigned, @bitSizeOf(FullMantissa) + 2) = full_mantissa >> discarded_bits;
            const sticky = (with_half_bit << discarded_bits) != full_mantissa;
            const unrounded = (with_half_bit << 1) | @intFromBool(sticky);

            const odd = (unrounded >> 2) & 1;
            return @intCast((unrounded + 1 + odd) >> 2);
        }

        fn f32Mantissa(x: Float) u23 {
            return @as(u23, x.mantissa) << (f32_mantissa_bits - mantissa_bits);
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
        const exp_bias: i16 = if (@hasDecl(Float, "exp_bias"))
            Float.exp_bias
        else
            std.math.maxInt(@Int(.unsigned, @bitSizeOf(@FieldType(Float, "exponent")) - 1));
        const unsigned_zero = @hasDecl(Float, "unsigned_zero") and Float.unsigned_zero;

        pub const zero: Float = .{ .sign = 0, .exponent = 0, .mantissa = 0 };

        pub fn neg(x: Float) Float {
            if (unsigned_zero and x.exponent == 0 and x.mantissa == 0) return x;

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

    pub const nan: Float32 = .{ .sign = 0, .exponent = std.math.maxInt(u8), .mantissa = 1 };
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

    pub const nan: Float64 = .{ .sign = 0, .exponent = std.math.maxInt(u11), .mantissa = 1 };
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

    pub const exp_bias: i16 = 11;
    pub const unsigned_zero = true;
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

    pub const exp_bias: i16 = 8;
    pub const unsigned_zero = true;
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
    inline for (.{ Float8E4M3B11FNUZ, Float8E4M3FNUZ }) |Float| {
        try std.testing.expectEqual(Float.zero, Float.zero.neg());
        try std.testing.expectEqual(Float.nan, Float.nan.neg());
        try std.testing.expect(std.math.isNan(Float.nan.toF32()));
    }

    try std.testing.expect(std.math.isNan(Float8E4M3FN.nan.toF32()));
    const negative_zero: Float8E4M3FN = @bitCast(@as(u8, 0x80));
    try std.testing.expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(negative_zero.toF32())));

    // With 4 bits of exponents power of two can be represented exactly up to 64.
    const test_case_e4: TestCase = .{
        .lossless = &[_]f32{ 0, 1.0, -2, 1.0 / 64.0, -128, -1.125 / 64.0 },
        .lossy = &[_]f32{ 3.02344107628, 1.0 / 128.0, 1.0 / 512.0 },
    };

    inline for (.{ Float8E4M3FN, Float8E4M3FNUZ }) |Float8T| {
        try testCustomFloat(Float8T, test_case_e4);
        try std.testing.expectEqual(0.0, Float8T.fromF32(1.0 / 2048.0).toF32());

        if (@hasDecl(Float8T, "inf")) @compileError("Float8E4 don't have ±∞ representations");
    }

    try testCustomFloat(Float8E4M3B11FNUZ, .{
        .lossless = &.{ 0, 1.0, -2, 1.0 / 64.0, -16, -1.125 / 64.0 },
        .lossy = test_case_e4.lossy,
    });
    try std.testing.expectEqual(Float8E4M3B11FNUZ.zero, Float8E4M3B11FNUZ.fromF32(0x1p-14));
    try std.testing.expectEqual(Float8E4M3B11FNUZ.zero, Float8E4M3B11FNUZ.fromF32(-0x1p-14));
    try std.testing.expectEqual(Float8E4M3B11FNUZ.zero, Float8E4M3B11FNUZ.fromF32(-0.0));

    const b11_one: Float8E4M3B11FNUZ = @bitCast(@as(u8, 0x58));
    try std.testing.expectEqual(b11_one, Float8E4M3B11FNUZ.fromF32(1.0));
    try std.testing.expectEqual(1.0, b11_one.toF32());
    const b11_subnormal: Float8E4M3B11FNUZ = @bitCast(@as(u8, 0x03));
    try std.testing.expectEqual(3 * 0x1p-13, b11_subnormal.toF32());

    const fnuz_one: Float8E4M3FNUZ = @bitCast(@as(u8, 0x40));
    try std.testing.expectEqual(fnuz_one, Float8E4M3FNUZ.fromF32(1.0));
    try std.testing.expectEqual(1.0, fnuz_one.toF32());
    const fnuz_subnormal: Float8E4M3FNUZ = @bitCast(@as(u8, 0x03));
    try std.testing.expectEqual(3 * 0x1p-10, fnuz_subnormal.toF32());
    try std.testing.expectEqual(Float8E4M3FNUZ.zero, Float8E4M3FNUZ.fromF32(-0x1p-11));
    try std.testing.expectEqual(Float8E4M3FNUZ.zero, Float8E4M3FNUZ.fromF32(-0.0));
}

pub const Float8E5M2 = packed struct(u8) {
    mantissa: u2,
    exponent: u5,
    sign: u1,

    pub const nan: Float8E5M2 = .{ .sign = 0, .exponent = std.math.maxInt(u5), .mantissa = 0b01 };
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

    pub const exp_bias: i16 = 16;
    pub const unsigned_zero = true;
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
    try std.testing.expectEqual(Float8E5M2FNUZ.zero, Float8E5M2FNUZ.zero.neg());
    try std.testing.expectEqual(Float8E5M2FNUZ.nan, Float8E5M2FNUZ.nan.neg());
    try std.testing.expect(std.math.isNan(Float8E5M2FNUZ.nan.toF32()));
    try std.testing.expect(std.math.isNan(Float8E5M2.nan.toF32()));

    const negative_zero: Float8E5M2 = @bitCast(@as(u8, 0x80));
    try std.testing.expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(negative_zero.toF32())));

    const test_case_e5: TestCase = .{
        .lossless = &[_]f32{ 0, 1.0, -2, 1.0 / 128.0, -128 },
        .lossy = &[_]f32{3.02344107628},
    };
    inline for (.{ Float8E5M2, Float8E5M2FNUZ }) |Float8T| {
        try testCustomFloat(Float8T, test_case_e5);
    }
    try std.testing.expectEqual(Float8E5M2.max, Float8E5M2.fromF32(61439));
    try std.testing.expectEqual(Float8E5M2.inf, Float8E5M2.fromF32(61440));

    const fnuz_one: Float8E5M2FNUZ = @bitCast(@as(u8, 0x40));
    try std.testing.expectEqual(fnuz_one, Float8E5M2FNUZ.fromF32(1.0));
    try std.testing.expectEqual(1.0, fnuz_one.toF32());
    const fnuz_subnormal: Float8E5M2FNUZ = @bitCast(@as(u8, 0x03));
    try std.testing.expectEqual(3 * 0x1p-17, fnuz_subnormal.toF32());
    try std.testing.expectEqual(Float8E5M2FNUZ.zero, Float8E5M2FNUZ.fromF32(-0x1p-18));
    try std.testing.expectEqual(Float8E5M2FNUZ.zero, Float8E5M2FNUZ.fromF32(-0.0));
}

pub const BFloat16 = packed struct(u16) {
    mantissa: u7,
    exponent: u8,
    sign: u1,

    pub const nan: BFloat16 = .{ .sign = 0, .exponent = std.math.maxInt(u8), .mantissa = 1 };
    pub const max: BFloat16 = .{ .sign = 0, .exponent = 0b11111110, .mantissa = std.math.maxInt(u7) };
    pub const min: BFloat16 = neg(max);
    pub const inf: BFloat16 = .{ .sign = 0, .exponent = std.math.maxInt(u8), .mantissa = 0 };
    pub const minus_inf: BFloat16 = .neg(inf);

    pub fn isNan(self: BFloat16) bool {
        return self.exponent == nan.exponent and self.mantissa != 0;
    }

    // BF16 shares f32's sign and exponent layout and keeps the top seven fraction bits.
    pub fn toF32(self: BFloat16) f32 {
        // Pad the BF16 with zeros 0
        return @bitCast([2]u16{ 0, @bitCast(self) });
    }

    /// Rounds to nearest BF16, ties to even, and sets the quiet bit for NaNs.
    pub fn fromF32(float32: f32) BFloat16 {
        const bits: u32 = @bitCast(float32);
        const magnitude = bits & 0x7fff_ffff;

        if (magnitude > 0x7f80_0000) {
            @branchHint(.unlikely);
            const quiet_nan: u16 = @truncate((bits >> 16) | 0x0040);
            return @bitCast(quiet_nan);
        }

        // A halfway value carries only when the retained low bit is odd.
        const rounding_bias = 0x7fff + ((bits >> 16) & 1);
        const result: u16 = @truncate((bits + rounding_bias) >> 16);
        return @bitCast(result);
    }

    const Helpers = FloatHelpers(@This());
    pub const zero = Helpers.zero;
    pub const neg = Helpers.neg;
    pub const formatNumber = Helpers.formatNumber;
};

test BFloat16 {
    // Finite conversion examples from https://en.wikipedia.org/wiki/Bfloat16_floating-point_format#Examples
    try std.testing.expectEqual(BFloat16.fromF32(0), BFloat16{ .sign = 0, .exponent = 0, .mantissa = 0 });
    try std.testing.expectEqual(BFloat16.fromF32(-2), BFloat16{ .sign = 1, .exponent = 127 + 1, .mantissa = 0 });
    try std.testing.expectEqual(BFloat16.fromF32(3.02344107628), BFloat16{ .sign = 0, .exponent = 127 + 1, .mantissa = 66 });
    try std.testing.expectEqual(BFloat16.fromF32(1.0 / 128.0), BFloat16{ .sign = 0, .exponent = 127 - 7, .mantissa = 0 });

    // Rounding on either side of a midpoint, with ties to even.
    try std.testing.expectEqual(BFloat16.fromF32(@bitCast(@as(u32, 0x3f80_7fff))), BFloat16{ .sign = 0, .exponent = 127, .mantissa = 0 });
    try std.testing.expectEqual(BFloat16.fromF32(@bitCast(@as(u32, 0x3f80_8000))), BFloat16{ .sign = 0, .exponent = 127, .mantissa = 0 });
    try std.testing.expectEqual(BFloat16.fromF32(@bitCast(@as(u32, 0x3f80_8001))), BFloat16{ .sign = 0, .exponent = 127, .mantissa = 1 });
    try std.testing.expectEqual(BFloat16.fromF32(@bitCast(@as(u32, 0x3f81_8000))), BFloat16{ .sign = 0, .exponent = 127, .mantissa = 2 });
    try std.testing.expectEqual(BFloat16.fromF32(@bitCast(@as(u32, 0xbf81_8000))), BFloat16{ .sign = 1, .exponent = 127, .mantissa = 2 });

    // Subnormal ties at signed zero and the smallest normal value.
    try std.testing.expectEqual(BFloat16.fromF32(@bitCast(@as(u32, 0x8000_8000))), BFloat16{ .sign = 1, .exponent = 0, .mantissa = 0 });
    try std.testing.expectEqual(BFloat16.fromF32(@bitCast(@as(u32, 0x007f_8000))), BFloat16{ .sign = 0, .exponent = 1, .mantissa = 0 });

    // Infinity encodings and finite overflow to signed infinity.
    try std.testing.expectEqual(std.mem.toBytes(BFloat16.inf.neg()), [_]u8{ 0x80, 0xff });
    try std.testing.expectEqual(BFloat16.inf, BFloat16.fromF32(std.math.inf(f32)));
    try std.testing.expectEqual(BFloat16.inf, BFloat16.fromF32(@bitCast(@as(u32, 0x7f7f_ffff))));
    try std.testing.expectEqual(BFloat16.minus_inf, BFloat16.fromF32(@bitCast(@as(u32, 0xff7f_ffff))));

    // NaN sign and retained payload bits, with the quiet bit set.
    try std.testing.expectEqual(BFloat16.fromF32(@bitCast(@as(u32, 0x7f80_0001))), BFloat16{ .sign = 0, .exponent = 255, .mantissa = 0x40 });
    try std.testing.expectEqual(BFloat16.fromF32(@bitCast(@as(u32, 0xff80_0001))), BFloat16{ .sign = 1, .exponent = 255, .mantissa = 0x40 });
    try std.testing.expectEqual(BFloat16.fromF32(@bitCast(@as(u32, 0x7fff_f000))), BFloat16{ .sign = 0, .exponent = 255, .mantissa = 127 });
    try std.testing.expectEqual(BFloat16.fromF32(@bitCast(@as(u32, 0xffff_8000))), BFloat16{ .sign = 1, .exponent = 255, .mantissa = 127 });
    try std.testing.expectEqual(BFloat16.fromF32(@bitCast(@as(u32, 0xffff_ffff))), BFloat16{ .sign = 1, .exponent = 255, .mantissa = 127 });

    // Exact and approximate f32 round trips.
    try testCustomFloat(BFloat16, .{
        .lossless = &[_]f32{ 0, -2, 1.0 / 128.0, -1e64, std.math.inf(f32) },
        .lossy = &[_]f32{3.02344107628},
    });
}

pub const Float8E4M3 = packed struct(u8) {
    mantissa: u3,
    exponent: u4,
    sign: u1,

    pub const nan: Float8E4M3 = .{ .sign = 0, .exponent = std.math.maxInt(u4), .mantissa = 1 };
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

    pub const nan: Float8E3M4 = .{ .sign = 0, .exponent = std.math.maxInt(u3), .mantissa = 1 };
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

    pub const max: Float8E8M0 = .{ .exponent = std.math.maxInt(u8) };
    pub const min: Float8E8M0 = .{ .exponent = 0 };
    pub const min_scale: f32 = @bitCast(Float32{ .sign = 0, .exponent = 0, .mantissa = 0b1 << 22 });

    /// Lossy conversion from f32, similar to @floatCast
    pub fn fromF32(f: f32) Float8E8M0 {
        const vf32: Float32 = @bitCast(f);
        return .{ .exponent = @intCast(vf32.exponent) };
    }

    /// Lossless conversion to f32.
    pub fn toF32(x: Float8E8M0) f32 {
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

        for ([_]struct { f32, u4 }{
            .{ 0.25, 0 },
            .{ 0x1.000002p-2, 1 },
            .{ 0.75, 2 },
            .{ 1.25, 2 },
            .{ 1.75, 4 },
            .{ 0x1.8p-32, 0 },
        }) |case| {
            const input, const magnitude = case;
            try std.testing.expectEqual(magnitude, @as(u4, @bitCast(fromF32(input))));
            try std.testing.expectEqual(magnitude | 8, @as(u4, @bitCast(fromF32(-input))));
        }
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
