# Intel XeGPU kernels in Zig

`dsl/xegpu` is a Zig DSL that emits upstream MLIR's `xegpu` dialect for Intel
Xe GPUs (XeHPC / PVC, Xe2 / Battlemage, Xe3P). Kernels are lowered by ZML's
oneAPI/SYCL PJRT plugin through `__gpu$xla.gpu.xegpu` (`XeGPU` -> `XeVM` ->
LLVM -> SPIR-V -> Level Zero native binary).

Two layers define the surface:

- **Low layer** — `dsl/xegpu/builder.zig`: `Builder`, `Value`, `DType`,
  `Layout` / `LayoutSpec`, and shared `dsl/common` SCF control flow.
- **High layer** — `zml.kernel.xegpu.Kernel(Config, spec)`: binds ZML input
  and output tensors to bare-pointer static `memref` arguments and emits
  `__gpu$xla.gpu.xegpu` via `zml.ops.xegpu`.

## Skeleton of a kernel

```zig
const zml = @import("zml");
const xe = zml.kernel.xegpu;

pub const GemmDpas = xe.Kernel(struct { k: i64 }, .{
    .name = "gemm_dpas",
    .inputs = &.{ "a", "b" },
    .outputs = &.{"c"},
    .run = run,
});

fn run(b: *xe.Builder, cfg: struct { k: i64 }) xe.FinishError!void {
    const a = GemmDpas.args(b);
    const row = b.blockId(.x).mul(8);
    const col = b.blockId(.y).mul(16);

    const td_a = a.a.ndDesc(&.{ 8, 16 }, .{});
    const td_b = a.b.ndDesc(&.{ 16, 16 }, .{});
    const td_c = a.c.ndDesc(&.{ 8, 16 }, .{});

    const zero = b.splat(&.{8}, .f32, 0.0);
    var loop = b.openFor(0, cfg.k, 16, .{zero});
    {
        const va = td_a.load(.{ row, loop.iv }, .{});
        const vb = td_b.load(.{ loop.iv, col }, .{ .packed_ = true });
        loop.yield(.{b.dpas(va, vb, loop.carried[0], .{})});
    }
    td_c.store(loop.results[0], .{ row, col }, .{});
}

// In a model:
const c = GemmDpas.call(.{ .a = a, .b = b }, .{ .c = out_shape }, .{
    .cfg = .{ .k = 64 },
    .grid = .{ m / 8, n / 16, 1 },
    .block = .{ 16, 1, 1 },
}).c;
```

## Programming levels

The XLA XeGPU lowering pipeline accepts all three upstream XeGPU levels:

- **Lane / SIMT level** (no `#xegpu.layout`): `td.load` infers the per-lane
  1D register fragment (`vector<tile_elems / subgroup_size x T>`), and
  `xegpu.dpas` maps 1:1 to XeVM MMA instructions.
- **Subgroup level** (`lane_layout` / `lane_data`, optional `inst_data`):
  `td.load` infers the full 2D tile vector, and XLA runs peephole, blocking,
  and `xegpu-sg-to-lane-distribute`.
- **Workgroup level** (`sg_layout` / `sg_data`): XLA runs
  `xegpu-wg-to-sg-distribute` before subgroup/lane lowering.

## The custom call ABI

`Kernel.emit` emits:

```mlir
module attributes {gpu.container_module} {
  gpu.module @zml_xegpu_kernels {
    gpu.func @name(%a: memref<...>, ..., %out: memref<...>) kernel { ... gpu.return }
  }
}
```

XLA compiles `gpu.func` with bare-pointer memref calling conventions, so each
static `memref` parameter lowers to a single global device pointer
(`!llvm.ptr<1>`), inputs first then outputs, in row-major layout. Static SLM
allocations created with `b.allocSlm` (`memref.alloca` in address space 3)
lower to internal address-space-3 globals with `shared_mem_bytes = 0`. When
`CallOpts.shared_mem_bytes > 0`, `emitOpts` appends a trailing
`memref<Nxi8, 3>` parameter (bound as SYCL dynamic local memory at launch)
accessed inside `run` via `b.dynamicSlm()`.
