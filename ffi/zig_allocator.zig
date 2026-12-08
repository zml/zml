const std = @import("std");

const c = @import("c");

pub const ZigAllocator = struct {
    pub fn from(allocator: *const std.mem.Allocator) c.zig_allocator {
        return .{
            .ctx = allocator,
            .alloc = &alloc,
            .free = &free,
        };
    }

    pub fn alloc(ctx: ?*const anyopaque, elem: usize, nelems: usize, alignment: usize) callconv(.c) ?*anyopaque {
        const self: *const std.mem.Allocator = @ptrCast(@alignCast(ctx));
        const size = std.math.mul(usize, elem, nelems) catch return null;
        const ret = self.rawAlloc(size, .fromByteUnits(alignment), @returnAddress()) orelse return null;
        return @ptrCast(ret);
    }

    pub fn free(ctx: ?*const anyopaque, ptr: ?*anyopaque, elem: usize, nelems: usize, alignment: usize) callconv(.c) void {
        const self: *const std.mem.Allocator = @ptrCast(@alignCast(ctx));
        const memory: [*]u8 = @ptrCast(ptr orelse return);
        const size = std.math.mul(usize, elem, nelems) catch return;
        self.rawFree(memory[0..size], .fromByteUnits(alignment), @returnAddress());
    }
};
