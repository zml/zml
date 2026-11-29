const std = @import("std");

const zml = @import("zml");

const inference = @import("inference.zig");
const model = @import("model.zig");

pub const Session = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    compiled_model: *inference.CompiledModel,
    prefill: inference.KernelRunner,
    decode: inference.KernelRunner,
    decode_chunk: ?inference.KernelRunner = null,
    kv_cache_buffers: zml.Bufferized(model.KvCache),
    token_index_buffers: []zml.Buffer,
    rng_buffers: zml.Bufferized(zml.Tensor.Rng),
    tokenizer: zml.tokenizer.Tokenizer,
    config: *const model.Config,
    seqlen: u32,
    last_generated_token: u32 = 0,
    conversation_id: u64,
    decode_graph_calls: usize = 0,
    decode_computed_steps: usize = 0,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        platform: *const zml.Platform,
        tokenizer: zml.tokenizer.Tokenizer,
        compiled_model: *inference.CompiledModel,
        model_buffers: *model.Buffers,
    ) !Session {
        var kv_cache_buffers = try compiled_model.params.kv_cache.initBuffer(io, platform);
        errdefer model.KvCache.deinitBuffer(&kv_cache_buffers);

        const token_index_buffers = try allocator.alloc(zml.Buffer, compiled_model.params.seqlen);
        errdefer allocator.free(token_index_buffers);
        var initialized_token_index_buffers: usize = 0;
        errdefer {
            for (token_index_buffers[0..initialized_token_index_buffers]) |*token_index_buffer| {
                token_index_buffer.deinit();
            }
        }
        for (token_index_buffers, 0..) |*token_index_buffer, i| {
            token_index_buffer.* = try zml.Buffer.scalar(io, platform, i, .u32);
            initialized_token_index_buffers = i + 1;
        }

        const conversation_id: u64 = @bitCast(std.Io.Clock.now(.real, io).toMicroseconds());

        const seed: u128 = @intCast(std.Io.Clock.now(.real, io).toNanoseconds());
        var rng_buffers = try zml.Tensor.Rng.init().initBuffer(io, platform, seed);
        errdefer zml.Tensor.Rng.deinitBuffer(&rng_buffers);

        var prefill = try inference.KernelRunner.init(allocator, &compiled_model.prefill, model_buffers);
        errdefer prefill.deinit(allocator);
        var decode = try inference.KernelRunner.init(allocator, &compiled_model.decode, model_buffers);
        errdefer decode.deinit(allocator);
        const decode_chunk = if (compiled_model.decode_chunk) |*chunk|
            try inference.KernelRunner.init(allocator, chunk, model_buffers)
        else
            null;

        return .{
            .allocator = allocator,
            .io = io,
            .platform = platform,
            .compiled_model = compiled_model,
            .prefill = prefill,
            .decode = decode,
            .decode_chunk = decode_chunk,
            .kv_cache_buffers = kv_cache_buffers,
            .token_index_buffers = token_index_buffers,
            .rng_buffers = rng_buffers,
            .tokenizer = tokenizer,
            .config = &compiled_model.loaded_model.parsed_config.value,
            .seqlen = @intCast(compiled_model.params.seqlen),
            .conversation_id = conversation_id,
        };
    }

    pub fn deinit(self: *Session) void {
        self.prefill.deinit(self.allocator);
        self.decode.deinit(self.allocator);
        if (self.decode_chunk) |*chunk| chunk.deinit(self.allocator);
        model.KvCache.deinitBuffer(&self.kv_cache_buffers);
        for (self.token_index_buffers) |*token_index_buffer| {
            token_index_buffer.deinit();
        }
        self.allocator.free(self.token_index_buffers);
        zml.Tensor.Rng.deinitBuffer(&self.rng_buffers);
    }

    pub fn tokenizePrompt(self: *const Session, allocator: std.mem.Allocator, prompt: []const u8) ![]const u32 {
        var encoder = try self.tokenizer.encoder();
        defer encoder.deinit();

        const start_header = self.tokenizer.tokenId("<|start_header_id|>") orelse return error.NoSuchToken;
        const end_header = self.tokenizer.tokenId("<|end_header_id|>") orelse return error.NoSuchToken;
        const eot = self.tokenizer.tokenId("<|eot_id|>") orelse return error.NoSuchToken;
        const newline = self.tokenizer.tokenId("\\n") orelse return error.NoSuchToken;

        var tokens = std.Io.Writer.Allocating.initAligned(allocator, .of(u32));
        try tokens.ensureUnusedCapacity(prompt.len);

        const w: *std.Io.Writer = &tokens.writer;
        try encoder.appendTokens(w, &.{ self.config.bos_token_id, start_header });
        try encoder.encode(w, "user");
        try encoder.appendTokens(w, &.{ end_header, newline });
        try encoder.encode(w, prompt);
        try encoder.appendTokens(w, &.{ eot, newline, start_header });
        try encoder.encode(w, "assistant");
        try encoder.appendTokens(w, &.{ end_header, newline });

        return @ptrCast(@alignCast(try tokens.toOwnedSlice()));
    }

    pub fn tokenizeTurn(self: *const Session, allocator: std.mem.Allocator, prompt: []const u8) ![]const u32 {
        var encoder = try self.tokenizer.encoder();
        defer encoder.deinit();

        const start_header = self.tokenizer.tokenId("<|start_header_id|>") orelse return error.NoSuchToken;
        const end_header = self.tokenizer.tokenId("<|end_header_id|>") orelse return error.NoSuchToken;
        const eot = self.tokenizer.tokenId("<|eot_id|>") orelse return error.NoSuchToken;
        const newline = self.tokenizer.tokenId("\\n") orelse return error.NoSuchToken;

        var tokens = std.Io.Writer.Allocating.initAligned(allocator, .of(u32));
        try tokens.ensureUnusedCapacity(prompt.len);

        const w: *std.Io.Writer = &tokens.writer;
        try encoder.appendTokens(w, &.{ eot, newline, start_header });
        try encoder.encode(w, "user");
        try encoder.appendTokens(w, &.{ end_header, newline });
        try encoder.encode(w, prompt);
        try encoder.appendTokens(w, &.{ eot, newline, start_header });
        try encoder.encode(w, "assistant");
        try encoder.appendTokens(w, &.{ end_header, newline });

        return @ptrCast(@alignCast(try tokens.toOwnedSlice()));
    }

    pub fn runPrefill(self: *Session, all_tokens: []const u32) !void {
        const prefill_tokens_slice: zml.Slice = try .alloc(self.allocator, .init(.{self.seqlen}, .u32));
        defer prefill_tokens_slice.free(self.allocator);
        @memset(prefill_tokens_slice.items(u32), 0);
        @memcpy(prefill_tokens_slice.items(u32)[0..all_tokens.len], all_tokens);

        var prefill_tokens_buffer: zml.Buffer = try .fromSlice(self.io, self.platform, prefill_tokens_slice);
        defer prefill_tokens_buffer.deinit();
        var active_length_buffer: zml.Buffer = try .scalar(self.io, self.platform, all_tokens.len, .u32);
        defer active_length_buffer.deinit();

        const params = self.compiled_model.params;
        var attention_metadata_buffers: zml.Bufferized(zml.attention.Metadata) = switch (params.attention_metadata) {
            .stablehlo => try params.attention_metadata.initBuffer(self.io, self.platform),
            .flash_attention => |metadata| .{ .flash_attention = switch (metadata) {
                .metal => .{ .metal = .{ .num_tokens = try .scalar(self.io, self.platform, all_tokens.len, .u32) } },
                else => try metadata.initBuffer(self.io, self.platform),
            } },
        };
        defer zml.attention.Metadata.deinitBuffer(&attention_metadata_buffers);

        var next_token_buffer: zml.Buffer = undefined;
        inference.run(&self.prefill, .{
            .io = self.io,
            .tokens_buf = &prefill_tokens_buffer,
            .next_token_buf = &next_token_buffer,
            .token_index_buf = &self.token_index_buffers[0],
            .active_length_buf = &active_length_buffer,
            .kv_cache_buffers = &self.kv_cache_buffers,
            .rng_buffers = &self.rng_buffers,
            .attention_metadata_buffers = &attention_metadata_buffers,
        });

        defer next_token_buffer.deinit();
        self.last_generated_token = try next_token_buffer.getValue(u32, self.io);
    }

    pub fn runDecode(self: *Session, all_tokens: *std.ArrayList(u32), stdout: *std.Io.Writer) !void {
        self.decode_graph_calls = 0;
        self.decode_computed_steps = 0;
        var decoder: zml.tokenizer.Tokenizer.Decoder = try self.tokenizer.decoder();
        defer decoder.deinit();

        const decoder_out_buffer: []u8 = try self.allocator.alloc(u8, 256);
        defer self.allocator.free(decoder_out_buffer);

        var last_token_id: u32 = self.last_generated_token;
        var current_token_buffer: zml.Buffer = undefined;
        var current_token_initialized = false;
        defer if (current_token_initialized) current_token_buffer.deinit();
        var pending_tokens: [16]u32 = @splat(last_token_id);
        var pending_count: usize = 1;
        var pending_index: usize = 0;
        const chunk_size = self.compiled_model.params.decode_chunk_size;
        var chunk_token_buffer: ?zml.Buffer = if (self.decode_chunk != null)
            try .fromBytes(self.io, self.platform, .init(.{ .s = chunk_size }, .u32), std.mem.sliceAsBytes(pending_tokens[0..chunk_size]))
        else
            null;
        defer if (chunk_token_buffer) |*buffer| buffer.deinit();
        var active_length_buffer: zml.Buffer = try .scalar(self.io, self.platform, 1, .u32);
        defer active_length_buffer.deinit();

        const params = self.compiled_model.params;
        var attention_metadata_buffers = try params.attention_metadata.initBuffer(self.io, self.platform);
        defer zml.attention.Metadata.deinitBuffer(&attention_metadata_buffers);

        generation: while (true) {
            if (pending_index < pending_count) {
                last_token_id = pending_tokens[pending_index];
                pending_index += 1;
                if (isEosToken(self.config, last_token_id)) break :generation;

                try stdout.writeAll(try decoder.feedOne(last_token_id, decoder_out_buffer));
                try stdout.flush();

                try all_tokens.append(self.allocator, last_token_id);
                if (all_tokens.items.len >= self.seqlen) break :generation;
                continue;
            }

            pending_index = 0;
            if (self.decode_chunk != null and self.seqlen - all_tokens.items.len >= chunk_size) {
                // Delay EOS inspection until readback, then discard the suffix
                // after the first EOS. Greedy sampling needs no RNG rollback;
                // future prefills overwrite these extra KV positions.
                const chunk_buffer = &chunk_token_buffer.?;
                inference.run(&self.decode_chunk.?, .{
                    .io = self.io,
                    .tokens_buf = chunk_buffer,
                    .next_token_buf = chunk_buffer,
                    .token_index_buf = &self.token_index_buffers[all_tokens.items.len],
                    .active_length_buf = &active_length_buffer,
                    .kv_cache_buffers = &self.kv_cache_buffers,
                    .rng_buffers = &self.rng_buffers,
                    .attention_metadata_buffers = &attention_metadata_buffers,
                });
                self.decode_graph_calls += 1;
                self.decode_computed_steps += chunk_size;
                try chunk_buffer.toSlice(self.io, .init(chunk_buffer.shape(), std.mem.sliceAsBytes(pending_tokens[0..chunk_size])));
                pending_count = chunk_size;
                continue;
            }

            if (!current_token_initialized) {
                current_token_buffer = try .fromBytes(self.io, self.platform, .init(.{ .s = 1 }, .u32), @ptrCast(&last_token_id));
                current_token_initialized = true;
            }

            inference.run(&self.decode, .{
                .io = self.io,
                .tokens_buf = &current_token_buffer,
                .next_token_buf = &current_token_buffer,
                .token_index_buf = &self.token_index_buffers[all_tokens.items.len],
                .active_length_buf = &active_length_buffer,
                .kv_cache_buffers = &self.kv_cache_buffers,
                .rng_buffers = &self.rng_buffers,
                .attention_metadata_buffers = &attention_metadata_buffers,
            });
            self.decode_graph_calls += 1;
            self.decode_computed_steps += 1;
            pending_tokens[0] = try current_token_buffer.getValue(u32, self.io);
            pending_count = 1;
        }

        try stdout.writeAll(try decoder.finalize(decoder_out_buffer));
        try stdout.flush();
    }
};

fn isEosToken(config: *const model.Config, token_id: u32) bool {
    return switch (config.eos_token_id) {
        .int => |eos| token_id == eos,
        .ints => |eos_list| for (eos_list) |eos| {
            if (token_id == eos) break true;
        } else false,
    };
}
