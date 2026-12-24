const std = @import("std");

const xegpu = @import("zml/kernels/flash_attention/xegpu");

test "planDecode scales splits with batch and key length" {
    const p1 = xegpu.planDecode(1, 4096, 32, 8, 128, 32);
    try std.testing.expect(p1.splits == 32 and p1.sg_k == 2 and p1.m_rows == 4);

    const p1_xve = xegpu.planDecode(1, 4096, 32, 8, 128, 256);
    try std.testing.expectEqual(p1, p1_xve);

    const p_short = xegpu.planDecode(1, 64, 32, 8, 128, 32);
    try std.testing.expectEqual(@as(i64, 1), p_short.splits);

    const p_big_batch = xegpu.planDecode(16, 4096, 32, 8, 128, 32);
    try std.testing.expectEqual(@as(i64, 1), p_big_batch.splits);
}
