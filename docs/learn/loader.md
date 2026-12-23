# Loading checkpoints

`zml.io.Loader` reads a model's weights from its checkpoint into device
buffers. Model code binds each tensor to checkpoint bytes through a
`TensorStore` view; the loader fills the buffers, assembles the tensors made
of several checkpoint tensors, and runs the programs that compute others.
The doc comments of `zml/core/io/loader.zig`, `TensorStore.zig`, `Source.zig` and
`vfs/vfs.zig` are the contract; the internals are in the `//!` header of
each file `zml/core/io.zig` lists.

## The recipe

```zig
// Local paths, and hf://, s3://, gs:// and https:// through `Remotes`,
// configured from the environment (tokens, credentials, proxies).
var vfs: zml.io.VFS = try .init(allocator, init.io);
defer vfs.deinit();
var remotes: zml.io.VFS.Remotes = undefined; // initialized in place
try remotes.init(allocator, &vfs, init.environ_map);
defer remotes.deinit();
const io = vfs.io(); // for the platform, the registry and the loader

const platform: *zml.Platform = try .auto(allocator, io, .{});
defer platform.deinit(allocator, io);

// Returns at once: calibration runs while the model is built and compiled.
var loader: zml.io.Loader = try .init(allocator, io, platform, .{ .checkpoint = path });
defer loader.deinit();

// The store takes the entries of the checkpoint's headers. The registry
// ends with the block: nothing can read or fill it once it is empty.
var store: zml.io.TensorStore = store: {
    var registry: zml.safetensors.TensorRegistry = try .fromPath(allocator, io, path);
    defer registry.deinit();
    break :store .init(allocator, &registry, .{});
};
defer store.deinit();

const model: Model = .init(store.view()); // binds every tensor
// ... compile the model ...

var buffers = try zml.mem.bufferize(allocator, &model);
defer zml.mem.deinitBufferized(allocator, &buffers);
try loader.load(&model, &buffers, &store, .none); // logs "Loaded weights [bytes, time, rate]"
```

`.checkpoint` lets the VFS backend serving the path size the reads, and the
loader place its pinned memory for how a local checkpoint reads; without it,
or without a VFS, reads are sized for local files. `load` adds its own items
to the progress node it is given. A single `Loader` may be reused across
sequential `load` calls against one store or several. A second checkpoint,
such as a drafter's, joins the registry under a prefix before the store takes
it: `registry.addRepo(io, drafter_repo, "drafter")` (or
`registry.addFile(io, file, name)` for an open `.safetensors` file), then
`store.view().withPrefix("drafter")` reaches its tensors.

## Placement

A tensor is placed by its shape. `View.createTensor(subkey, tags, .tp,
partitioning)` places the checkpoint tensor on the mesh named `.tp` among the
store's `meshes` (`View.mesh(.tp)` returns it); `partitioning` is either a
struct keyed by the tensor's tags (`Sharding.Partitioning.Logical.parse`, each
value naming the mesh axis that splits that tag) or a `Sharding.Partitioning`.
`createReplicatedTensor` puts it whole on every device. It lands in default
device memory, unless `View.setMemory`, called after binding, names a host
kind (`TensorStore.Memory`): `.host_pinned` gives buffers in pinned host
memory, and `.host_mapped` gives device buffers that are views of pinned host
memory, which kernels read in place (when `platform.supportsHostMapped()` is
true; `Buffer.splatHostMapped` creates constant host-mapped buffers without a
checkpoint). `.host_mapped` suits a table too large for device memory, of
which each step reads a few rows; the memory goes with the last view. XLA
counts those views against device memory: give their size on one device,
`store.hostMappedBytes()`, back through the compile option
`extra_device_memory_bytes`.

When binding FP8 weights for a target platform, pass
`.fp8_target = platform.fp8Target()` in `TensorStore.Options` so model code
can query `view.fp8Target()` (`Platform.Fp8Target`: `.none`, `.e4m3fnuz`,
`.e4m3fn`, or `.e4m3fn_swizzled_scales`).

```zig
const tp = try platform.registerMesh("tp", .mesh(.{ .model = .high_bandwidth }));
var store: zml.io.TensorStore = .init(allocator, &registry, .{
    .meshes = &.{tp},
    .fp8_target = platform.fp8Target(),
});
const view = store.view();
const w = view.createTensor("w", .{ .out, .in }, .tp, .{ .out = .model });
const b = view.createReplicatedTensor("b", .{.out});
const rows = view.createReplicatedTensor("rows", .{ .row, .d });
view.setMemory(rows, .host_mapped);
```

`View.get(subkey)` returns the registry's entry for a key, or null, and
`count()` the number of keys under the view's prefix. Binding cannot fail:
`createTensor` and `source` panic on a missing key, `maybeCreateTensor` and
`maybeSource` return null.

## Composite tensors

A composite tensor is one destination filled from several checkpoint byte
ranges, every byte no range covers set to zero, with no program and no
buffer per source. It is a `TensorStore.Source`: a checkpoint tensor
(`View.source(subkey, tags)`) and `zml.Tensor`'s shape ops over it, with the
same names, tags and arguments: `withTags`, `rename`, `slice`,
`splitAxis`, `merge`, `reshape`, `insertAxes`, `transpose`, `pad` (with
zeros), `broad`, `bitCast`, `concatenate` and `stack`. Placement comes last,
after every op:
`withPartitioning(mesh, partitioning)`, keyed by the source's final tags, or
`as(shape)`, a shape built elsewhere with the source's element count and
dtype. Both return a `Source.Placed`, which has no shape ops (its `.shape`
is the placed shape) and drops its placement with `unplaced()`; its
`bind()` makes the model tensor.

```zig
const Source = zml.io.TensorStore.Source;
// a, b and c end to end along the rows, padded to 16 rows, row-sharded.
const abc = Source.concatenate(&.{ view.source("a", .{ .row, .d }), view.source("b", .{ .row, .d }), view.source("c", .{ .row, .d }) }, .row);
const table = abc.pad(0, .{ .row = Source.Pad{ .high = 16 - abc.dim(.row) } })
    .withPartitioning(.tp, .{ .row = .model }).bind();
// q, k and v cut in one group per device and interleaved, so that each
// device holds its rows of every projection.
const devices = view.mesh(.tp).numPartitionsForLogicalAxis(.model);
var members: [3]Source = undefined;
for (&members, [_][]const u8{ "q.weight", "k.weight", "v.weight" }) |*m, key| {
    m.* = view.source(key, .{ .dout, .d }).splitAxis(.dout, .{ .group = devices, .r = -1 });
}
const qkv = Source.concatenate(&members, .r).merge(.{ .dout = .{ .group, .r } }).withPartitioning(.tp, .{ .dout = .model }).bind();
```

Sources live in their store's arena, and sources of two stores do not mix.
The loader only moves bytes: large runs are cheap, runs under 4 KiB cost
host copies. For a layout of many small runs, a program over sources read
in large runs may load faster, at the cost of a compile and staging memory
(measured on `appendGatherJobs` in `zml/core/io/direct_loader.zig`).

## Programs

What computes rather than moves bytes is a program: a dtype conversion, a
dequantization, a global scale. A program is a value of its own type, plain
data (checked at compile time), with a `forward` method; its type name
names the compiled module in traces and logs.

```zig
const Dequantize = struct {
    block_size: i64,

    pub fn forward(self: @This(), output: zml.Shape, inputs: []const zml.Tensor) zml.Tensor {
        // One scale per row and block of `block_size` columns, in f32.
        const blocks = inputs[0].convert(.f32).splitAxis(.in, .{ .block = -1, .k = self.block_size });
        const y = blocks.mul(inputs[1].convert(.f32).broad(blocks.shape())).merge(.{ .in = .{ .block, .k } });
        return y.convert(output.dtype()).withPartitioningOf(output);
    }
};
const w = view.source("w", .{ .out, .in });
const s = view.source("w_scale", .{ .out, .block });
// Each device reads its rows of `w`, and all of `s`.
const w_placed = w.withPartitioning(.tp, .{ .out = .model });
const weight = Source.bindProgram(&.{ w_placed, s.withPartitioning(.replicated, .{}) }, w_placed.shape.withDtype(.bf16), Dequantize{ .block_size = 128 });
```

`bindProgram(inputs, output, program)` binds a tensor of `output` that
`program.forward(output, inputs)` computes during the load and returns
placed as `output` is (`withPartitioningOf(output)` handles both sharded and
replicated outputs). Each input is a `Source.Placed` and lands placed by its
own shape, so every device reads only its slice; a whole checkpoint tensor,
replicated, is `view.source(key, null).withPartitioning(.replicated, .{})`.
`load` starts one compile for all the tensors of an equal program (same type,
equal value) over the same placed shapes, lands the inputs of consecutive
programs in groups of at most `Loader.Options.program_group_bytes` of outputs
(8 GiB), runs the programs on the calling task and frees the inputs. A group
that does not fit a device fails `load` with the device's error (measured
against device room in `Loader`). A program's output lands in default device
memory: `setMemory` panics on it.

## Lifetime and failure

| Handle | Borrows | Until |
| --- | --- | --- |
| `Loader` | the platform; `io`, and the VFS behind it, through which it may keep its source files open | its `deinit` |
| `Loader.load` | the model, the store, the buffers and the progress node | `load` returns |
| `TensorStore` | the meshes; it owns the registry's entries, the bindings, sources and programs | its `deinit` |
| `View`, `Source`, `Source.Placed` | their store, which must not move | their last use |
| `VFS.Remotes` | the VFS; it must not move | its `deinit`, once every file opened through it is closed |
| Loaded buffers | the platform | `deinitBufferized` |

`init` reads its options during the call only. The loader copies each file's
path, so nothing of the store is kept past `load`. The loaded buffers are the
caller's and outlive the loader, which holds its pinned memory and workers
until `deinit`: the recipe's deferred `deinit` keeps them until the function
returns, which suits a program that does little after the load; one that keeps
running frees the loader right after `load`, or loads in a block of its own.
Deferred cleanup in the recipe's order is right. The loader is a value. Call
`load` serially on the owning task: the backend reads and transfers
concurrently.

Every error of `load` fails the loader: active backend work is aborted and
drained before returning, queued program groups are dropped without running,
and every later `load` returns the first error. Whatever failed, each buffer
is empty or holds shards whose contents are unspecified: read none, and free
the tree with `zml.mem.deinitBufferized`. That holds for the buffers
`bufferize` made; `load` panics on a buffer that holds shards.

## Errors

`Loader.init` returns `InvalidOptions` or `OutOfMemory`, and the first
`load` returns an error of the set-up. Each error is logged once, where it
is detected; allocation failures and `Canceled` are returned unlogged. A
wrong binding is `InvalidBinding`, logged with the tensor's field path, the
key its source reads and the rule it breaks. The errors a caller can act on
are listed in `Loader`'s doc comment.
