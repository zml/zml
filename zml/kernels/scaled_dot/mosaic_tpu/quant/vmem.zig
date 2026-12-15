//! Zero-overhead 2D VMEM view bridging `scaled_dot` 2D memrefs and `gmm_ep` 3D slotted windows.
const mtt = @import("dsl/mosaic_tpu/builder");
const pipeline = mtt.pipeline;

pub const Vmem2D = union(enum) {
    /// Plain 2D VMEM memref (`[rows, cols]`), as used by `scaled_dot` pipeline views and scratch buffers.
    ref2d: mtt.Value,
    /// Slotted 3D VMEM pipeline window (`[slots, rows, cols]`), as used by `moe/gmm_ep`.
    window3d: pipeline.RefWindow,

    pub fn fromRef(ref: mtt.Value) Vmem2D {
        return .{ .ref2d = ref };
    }

    pub fn fromWindow(win: pipeline.RefWindow) Vmem2D {
        return .{ .window3d = win };
    }

    /// Static-offset load of `<rows x cols x dt>` from `(row, col)`.
    pub fn load(self: Vmem2D, b: *mtt.Builder, row: i64, col: i64, rows: i64, cols: i64) mtt.Value {
        return switch (self) {
            .ref2d => |ref| b.vectorLoadShape(ref, &.{ b.constIndex(row), b.constIndex(col) }, &.{ rows, cols }),
            .window3d => |win| b.shapeCast(
                b.vectorLoadShape(win.buf.?, &.{ b.toIndex(win.slot.?), b.constIndex(row), b.constIndex(col) }, &.{ 1, rows, cols }),
                &.{ rows, cols },
            ),
        };
    }

    /// Dynamic-offset slice + load of `<rows x cols x dt>` at `(row_i32, col_i32)`.
    /// Both `row` and `col` must satisfy Mosaic TPU sublane/lane alignment (or carry `assumeMultiple`).
    pub fn sliceLoadDyn(self: Vmem2D, b: *mtt.Builder, row: mtt.Value, col: mtt.Value, rows: i64, cols: i64) mtt.Value {
        const c0 = b.constIndex(0);
        return switch (self) {
            .ref2d => |ref| blk: {
                const s = b.memRefSlice(ref, &.{ row, col }, &.{ rows, cols }, &.{});
                break :blk b.vectorLoadShape(s, &.{ c0, c0 }, &.{ rows, cols });
            },
            .window3d => |win| blk: {
                const s = b.memRefSlice(win.buf.?, &.{ win.slot.?, row, col }, &.{ 1, rows, cols }, &.{});
                break :blk b.shapeCast(
                    b.vectorLoadShape(s, &.{ c0, c0, c0 }, &.{ 1, rows, cols }),
                    &.{ rows, cols },
                );
            },
        };
    }
};
