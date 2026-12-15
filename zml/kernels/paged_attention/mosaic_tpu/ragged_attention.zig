const ragged_paged = @import("platforms/tpu/ragged_paged");

const zml = @import("zml/core");

test {
    _ = Kernel;
    _ = KernelWithBias;
}

pub const Kernel = zml.kernel.mosaic_tpu.Kernel(ragged_paged.Cfg, .{
    .name = "ragged_paged_attention_kernel",
    .inputs = &.{ "kv_lens", "page_indices", "cu_q_lens", "seq_buf_idx", "num_seqs", "q", "kv_pages" },
    .outputs = &.{"o"},
    .run = ragged_paged.run,
});

pub const KernelWithBias = zml.kernel.mosaic_tpu.Kernel(ragged_paged.Cfg, .{
    .name = "ragged_paged_attention_bias_kernel",
    .inputs = &.{ "kv_lens", "page_indices", "cu_q_lens", "seq_buf_idx", "num_seqs", "q", "kv_pages", "sink", "rel_bias" },
    .outputs = &.{"o"},
    .run = ragged_paged.runWithBias,
});
