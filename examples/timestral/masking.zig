const std = @import("std");

const zml = @import("zml");

const debug = @import("./debug.zig");
const domain = @import("./domain.zig");

const assertTags = debug.assertTags;
const assertedTags = debug.assertedTags;
const Tensor = zml.Tensor;
const Role = domain.Role;
const RaggedIndices = domain.RaggedIndices;

pub const Context = struct {
    pub const Masks = struct {
        observed: Tensor, // PY: obs_per_patch
        attended: Tensor, // PY: key_valid
    };

    pub fn forward(observed_patches: Tensor, attend_missing_patches: bool) Masks {
        assertTags(observed_patches, .{ .row, .token });

        // Leading all-unobserved patches are left-padded and are never valid keys.
        const key_valid: Tensor = if (attend_missing_patches)
            // A patch is a valid key if the row's series has started at or before it.
            .logical(observed_patches, .OR, observed_patches.cumulativeMax(.token))
        else
            // A patch is a valid key if it is observed
            observed_patches;
        return .{
            .observed = assertedTags(observed_patches, .{ .row, .token }),
            .attended = assertedTags(key_valid, .{ .row, .token }),
        };
    }
};

pub const Window = struct {
    /// Time mask `(R, L+h, L+h)` for one block without covariates.
    ///
    /// The encoder is causal; every decoder token reads the whole valid context and its
    /// own causal decoder chain; the context never reads the horizon.
    pub fn forward(attended: Tensor, horizon_patches: u32) Tensor {
        assertTags(attended, .{ .row, .token });
        const rows = attended.dim(.row);
        const n_past = attended.dim(.token);
        const n_fut = horizon_patches;

        const key_valid_mask = keyValidityAsMask(attended);
        const enc_enc = assertedTags(encoderCausalMask(key_valid_mask), .{ .row, .token_q, .token_k });
        const enc_dec: Tensor = .zeroes(.init(.{ .row = rows, .token_q = n_past, .token_k = n_fut }, .bool));
        const dec_enc = attended.broad(attended.shape().insert(.token, .{ .token_q = n_fut }))
            .renameTag(.token, .token_k);
        var dec_dec = zml.nn.causalAttnMask(.{ .token_q = n_fut, .token_k = n_fut }, .bool, null);
        dec_dec = dec_dec.broad(dec_dec.shape().insert(.token_q, .{ .row = rows }));

        const top: Tensor = .concatenate(&.{ enc_enc, enc_dec }, .token_k);
        const bottom: Tensor = .concatenate(&.{ dec_enc, dec_dec }, .token_k);
        const out: Tensor = .concatenate(&.{ top, bottom }, .token_q);
        return assertedTags(out, .{ .row, .token_q, .token_k });
    }

    /// Causal encoder-encoder mask `(R, L, L)` over valid keys, with the diagonal always open.
    fn encoderCausalMask(key_valid: Tensor) Tensor {
        assertTags(key_valid, .{ .row, .token_q, .token_k });
        const shape = key_valid.shape();

        const l = key_valid.dim(.token_k);
        const causal = zml.nn.causalAttnMask(.{ .token_q = l, .token_k = l }, .bool, null)
            .broad(shape);
        const eye: Tensor = .cmp(.iota(shape, .token_q), .EQ, .iota(shape, .token_k));
        const out = causal.logical(.AND, key_valid).logical(.OR, eye);

        assertTags(out, .{ .row, .token_q, .token_k });
        return out;
    }

    fn keyValidityAsMask(key_valid: Tensor) Tensor {
        assertTags(key_valid, .{ .row, .token });
        const shape = key_valid.shape();
        const n = shape.dim(.token);
        const out = key_valid.broad(shape.insert(.token, .{ .token_q = n }))
            .renameTag(.token, .token_k);
        return assertedTags(out, .{ .row, .token_q, .token_k });
    }
};

pub const Variate = struct {
    pub fn singleStream(attended: Tensor, ragged: RaggedIndices, horizon: u32) Tensor {
        assertTags(attended, .{ .row, .token });
        assertTags(ragged.groups, .{.row});
        assertTags(ragged.roles, .{.row});

        const n_rows = attended.dim(.row);
        const n_token_past = attended.dim(.token);
        const n_token = n_token_past + horizon;
        const shape: zml.Shape = .init(.{ .token = n_token, .row_q = n_rows, .row_k = n_rows }, .bool);

        // Same at every token: depends only on groups and roles.
        const mask = variateMask(ragged).broad(shape);

        // Key validity per token: past tokens use `attended`, future tokens are always valid.
        const fut_valid = Tensor.scalar(true, .bool).broad(.init(.{ .row = n_rows, .token = horizon }, .bool));
        const key_valid: Tensor = .concatenate(&.{ attended, fut_valid }, .token);
        const key_mask = key_valid.renameTag(.row, .row_k).broad(shape);

        // A row always reads itself, even on its own padding tokens.
        const idx_shape = shape.withDtype(.i32);
        const eye: Tensor = .cmp(.iota(idx_shape, .row_q), .EQ, .iota(idx_shape, .row_k));

        const out: Tensor = .logical(.logical(mask, .AND, key_mask), .OR, eye);
        return assertedTags(out, .{ .token, .row_q, .row_k });
    }

    /// Build the variate to variate mask.
    fn variateMask(ragged: RaggedIndices) Tensor {
        assertTags(ragged.roles, .{.row});
        assertTags(ragged.groups, .{.row});

        const cov_mask = variateRoleMask(ragged.roles);
        const group_mask = variateGroupMask(ragged.groups);
        const out: Tensor = .logical(cov_mask, .AND, group_mask);
        return assertedTags(out, .{ .row_q, .row_k });
    }

    /// Variate to variate mask (firewall).
    ///
    /// A covariate row may not read a target row (covariates are exogenous).
    /// A known-future (bidirectional) row may not read a causal row. Without this, a
    /// covariate's view of the future could relay a target's own future back into it.
    fn variateRoleMask(roles: Tensor) Tensor {
        // We assume this order of the role to build the variate attention matrix
        std.debug.assert(@backingInt(Role.target) < @backingInt(Role.past_cov));
        std.debug.assert(@backingInt(Role.past_cov) < @backingInt(Role.know_fut_cov));

        assertTags(roles, .{.row});
        const n_rows = roles.dim(.row);
        const shape: zml.Shape = .init(.{ .row_q = n_rows, .row_k = n_rows }, .bool);

        const q = roles.renameTag(.row, .row_q).broad(shape);
        const k = roles.renameTag(.row, .row_k).broad(shape);
        const out: Tensor = .cmp(q, .LE, k);
        return assertedTags(out, .{ .row_q, .row_k });
    }

    /// Variate group mask matrix.
    ///
    /// A row only reads another row of the same series. Assuming the group are increasing,
    /// the matrix will be block diagonal.
    fn variateGroupMask(groups: Tensor) Tensor {
        assertTags(groups, .{.row});
        const n_rows = groups.dim(.row);
        const shape: zml.Shape = .init(.{ .row_q = n_rows, .row_k = n_rows }, groups.dtype());

        const q = groups.renameTag(.row, .row_q).broad(shape);
        const k = groups.renameTag(.row, .row_k).broad(shape);
        const out: Tensor = .cmp(q, .EQ, k);
        return assertedTags(out, .{ .row_q, .row_k });
    }

    pub const TwoStreamVariateMaskInputs = struct {
        /// `{.row}` series index of each row.
        group_ids: Tensor,
        /// `{.row, .token}` encoder key validity.
        enc_key_valid: Tensor,
        /// Number of decoder slots.
        n_dec: u32,
        /// `{.row}` bool, rows that are targets.
        target_rows: Tensor,
        /// `{.row}` bool, rows that are known-future (bidirectional).
        bidirectional_rows: Tensor,
    };

    /// `(N_enc + N_dec, R, R)` variate mask.
    ///
    /// A row reads another row of the same series; on encoder slots the key row must also
    /// be a valid key. The firewalls apply on every slot; the diagonal is always open.
    fn buildTwoStreamVariateMask(inputs: TwoStreamVariateMaskInputs) Tensor {
        var mask = variateGroupMask(inputs.group_ids, inputs.enc_key_valid, inputs.n_dec);
        const forbid = variateRoleMask(inputs.target_rows, inputs.bidirectional_rows);
        mask = mask.logical(.AND, forbid.not().broad(mask.shape()));

        const idx_shape = mask.shape().withDtype(.i32);
        const eye: Tensor = .cmp(.iota(idx_shape, .row_q), .EQ, .iota(idx_shape, .row_k));
        const out = mask.logical(.OR, eye);
        return assertedTags(out, .{ .token, .row_q, .row_k });
    }
};

pub const Position = struct {
    pub fn forward(observed: Tensor, group: Tensor, horizon_patches: u32) Tensor {
        assertTags(observed, .{ .row, .token });
        const n_past = observed.dim(.token);
        const n_fut = horizon_patches;

        const first_obs = rowFirstObservedPatch(observed, group);
        const position = buildTimePosition(@intCast(n_past + n_fut), first_obs);
        return assertedTags(position, .{ .row, .token });
    }

    fn buildTimePosition(window_size: u63, offsets: Tensor) Tensor {
        assertTags(offsets, .{.row});
        const dtype = offsets.dtype();
        const shape = offsets.shape().append(.{ .token = window_size });

        const pos = Tensor.arange(.{ .end = window_size }, dtype).withTags(.{.token});
        const out: Tensor = .sub(pos.broad(shape), offsets.broad(shape));
        return assertedTags(out, .{ .row, .token });
    }

    /// `(R,)` first patch observed by any row of the same series (0 if none).
    fn rowFirstObservedPatch(obs_per_patch: Tensor, group_ids: Tensor) Tensor {
        // TODO: this could be computed based on the user offset of times series in the tensor.
        assertTags(obs_per_patch, .{ .row, .token });
        assertTags(group_ids, .{.row});
        const r = obs_per_patch.dim(.row);
        const n = obs_per_patch.dim(.token);

        // `{.row, .peer}` whether `.peer` belongs to the same series as `.row`.
        const group_shape: zml.Shape = .init(.{ .row = r, .peer = r }, group_ids.dtype());
        const same_group: Tensor = .cmp(
            group_ids.broad(group_shape),
            .EQ,
            group_ids.renameTag(.row, .peer).broad(group_shape),
        );

        // `{.row, .token}` patches observed by any peer of the row's series.
        const shape: zml.Shape = .init(.{ .row = r, .peer = r, .token = n }, .bool);
        const peer_obs = obs_per_patch.renameTag(.row, .peer).broad(shape);
        const group_obs = same_group.broad(shape).logical(.AND, peer_obs).any(.peer).squeeze(.peer);

        // argMax returns the first maximum, hence the first observed patch (0 if none).
        const first = group_obs.argMax(.token).indices.squeeze(.token);
        return assertedTags(first, .{.row});
    }
};
