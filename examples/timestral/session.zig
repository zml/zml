const std = @import("std");

const zml = @import("zml");
const stdx = zml.stdx;

const model = @import("./model.zig");
const assertTags = @import("./debug.zig").assertTags;

pub const Role = @import("./domain.zig").Role;

fn assertDtype(x: zml.Tensor, dtype: zml.DataType) void {
    stdx.debug.assert(x.dtype() == dtype, "Expected dtype {t}, got {f}", .{ dtype, x });
}

fn assertDimsFitU32(x: zml.Tensor) void {
    for (x.dims()) |d| {
        stdx.debug.assert(d <= std.math.maxInt(u32), "Expected dims to fit in u32, got {f}", .{x});
    }
}

/// Ragged times series.
///
/// Folding batch and times
pub const HostTimeSeries = struct {
    pub const RaggedInputs = model.RaggedInputs;

    /// Time series ragged values: a `{.row, .time}` slice.
    /// Each time serie variate is flushed right and previous values are `NaN`.
    _values: zml.Slice,
    /// Group index for each time serie variate, that is it batch axis index if it was
    /// shaped as such. They start at 0 increase by 0 or 1 in each index, such as
    ///     [0, 0, 0, 1, 2, 2]
    _groups: zml.Slice,
    /// Roles for each time series variate. Kept increasing within each group.
    _roles: zml.Slice,
    /// Number of row filled, beyond is unused capacity.
    _rows_count: u32 = 0,
    /// Group of the last inserted row cached locally.
    _last_group: u32 = 0,
    /// Role of the last inserted row cached locally.
    _last_role: u8 = 0,

    pub fn init(allocator: std.mem.Allocator, in: RaggedInputs) !HostTimeSeries {
        assertTags(in.values, .{ .row, .time });
        assertDtype(in.values, .f32);
        assertDimsFitU32(in.values);
        const values: zml.Slice = try .alloc(allocator, in.values.shape());
        errdefer values.free(allocator);

        assertTags(in.ragged.groups, .{.row});
        assertDtype(in.ragged.groups, .u32);
        assertDimsFitU32(in.ragged.groups);
        const groups: zml.Slice = try .alloc(allocator, in.ragged.groups.shape());
        errdefer groups.free(allocator);

        assertTags(in.ragged.roles, .{.row});
        assertDtype(in.ragged.roles, .u8);
        assertDimsFitU32(in.ragged.roles);
        const roles: zml.Slice = try .alloc(allocator, in.ragged.roles.shape());
        errdefer roles.free(allocator);

        var out = HostTimeSeries{ ._values = values, ._groups = groups, ._roles = roles };
        out.clear(); // NaN invariant
        return out;
    }

    pub fn deinit(self: *HostTimeSeries, allocator: std.mem.Allocator) void {
        self._values.free(allocator);
        self._roles.free(allocator);
        self._groups.free(allocator);
        self.* = undefined;
    }

    /// Total number of times series variates (rows) the buffer can fit.
    pub fn rowsTotalCapacity(self: HostTimeSeries) u32 {
        return @intCast(self._values.shape.dim(.row));
    }

    /// Remaining number of times series variates (rows) available.
    pub fn rowsAvailables(self: HostTimeSeries) u32 {
        return self.rowsTotalCapacity() - self._rows_count;
    }

    /// Maximum length of a row that can fit in the buffer.
    pub fn rowsMaxLen(self: HostTimeSeries) u32 {
        return @intCast(self._values.shape.dim(.time));
    }

    pub fn clear(self: *HostTimeSeries) void {
        @memset(self._values.items(f32), std.math.nan(f32));
        self._rows_count = 0;
        @memset(self._groups.items(u32), std.math.maxInt(u32));
        self._last_group = 0;
        @memset(self._roles.items(u8), std.math.maxInt(u8));
        self._last_role = 0;
    }

    /// Append a row with given group and values
    pub fn appendRow(self: *HostTimeSeries, values: []const f32, role: Role, group: u32) !void {
        try self.checkCapacity(1, values.len);
        try self.checkInvariant(role, group);

        self.groupPtr(self._rows_count).* = group;
        self.rolePtr(self._rows_count).* = @backingInt(role);

        const offset = self.rowsMaxLen() - values.len;
        // Filled with NaN. Done last so it stays that way in case of errors.
        const row = self.valueSlice(self._rows_count);
        @memcpy(row[offset..], values);

        self._rows_count += 1;
        self._last_group = group;
        self._last_role = @backingInt(role);
    }

    pub const Batch = struct {
        target_rows: []const f32,
        past_cov_rows: []const f32,
        known_fut_cov_rows: []const f32,
        row_size: u32,
    };

    /// Append a batch of rows with a new group. The batch must have at least one target.
    pub fn appendRowBatch(self: *HostTimeSeries, b: Batch) !void {
        if (b.row_size == 0) return error.InvalidRow;
        if (b.target_rows.len == 0) return error.InvalidRow;
        // Validated upfront so that no row is appended on error.
        for ([_][]const f32{ b.target_rows, b.past_cov_rows, b.known_fut_cov_rows }) |rows| {
            if (rows.len % b.row_size != 0) return error.InvalidRow;
        }
        const n_values = b.target_rows.len + b.past_cov_rows.len + b.known_fut_cov_rows.len;
        const n_rows = n_values / b.row_size;
        try self.checkCapacity(n_rows, b.row_size);

        const group = if (self._rows_count == 0) 0 else self._last_group + 1;
        self.appendRowRoleBatch(b.target_rows, b.row_size, Role.target, group);
        self.appendRowRoleBatch(b.past_cov_rows, b.row_size, Role.past_cov, group);
        self.appendRowRoleBatch(b.known_fut_cov_rows, b.row_size, Role.know_fut_cov, group);
    }

    fn appendRowRoleBatch(
        self: *HostTimeSeries,
        values: []const f32,
        row_size: u32,
        role: Role,
        group: u32,
    ) void {
        const n_rows = values.len / row_size;

        for (0..n_rows) |k| {
            const row = values[k * row_size .. (k + 1) * row_size];
            self.appendRow(row, role, group) catch unreachable; // Checked in batch
        }
    }

    /// Copy the host data to device buffers matching the `RaggedInputs` given at `init`.
    pub fn toBuffers(self: HostTimeSeries, io: std.Io, platform: *const zml.Platform) !zml.Bufferized(RaggedInputs) {
        var values: zml.Buffer = try .fromSlice(io, platform, self._values);
        errdefer values.deinit();
        var roles: zml.Buffer = try .fromSlice(io, platform, self._roles);
        errdefer roles.deinit();
        const groups: zml.Buffer = try .fromSlice(io, platform, self._groups);
        return .{ .values = values, .ragged = .{ .roles = roles, .groups = groups } };
    }

    fn checkInvariant(self: *HostTimeSeries, role: Role, group: u32) !void {
        // Groups start at 0 and increase by 0 or 1.
        if (self._rows_count == 0) {
            if (group != 0) return error.InvalidRow;
            return;
        }
        if (group != self._last_group and group != self._last_group + 1) return error.InvalidRow;
        // Roles must be increasing within a group.
        if (group == self._last_group and @backingInt(role) < self._last_role) return error.InvalidRow;
    }

    fn checkCapacity(self: *HostTimeSeries, n_rows: usize, row_size: usize) !void {
        if (n_rows > self.rowsAvailables()) return error.NoCapacity;
        if (row_size > self.rowsMaxLen()) return error.SerieTooLarge;
    }

    fn valueSlice(self: *HostTimeSeries, idx: u32) []f32 {
        const axis = self._values.shape.axis(.row);
        return self._values.subSlice(axis, idx, 1).squeeze(.row).items(f32);
    }

    fn rolePtr(self: *HostTimeSeries, idx: u32) *u8 {
        return &self._roles.items(u8)[idx];
    }

    fn groupPtr(self: *HostTimeSeries, idx: u32) *u32 {
        return &self._groups.items(u32)[idx];
    }
};
