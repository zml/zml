const zml = @import("zml");

const Tensor = zml.Tensor;

/// Role of each variate of a time series, ordered by information flow.
pub const Role = enum(u8) {
    /// A time serie variable to predict.
    target = 0,
    /// A time serie covariate known only in the past.
    past_cov = 1,
    /// A time serie covariate known in the past and future (in the prediction horizon).
    know_fut_cov = 2,

    pub fn intoTensor(self: Role) Tensor {
        return .scalar(@backingInt(self), .u8);
    }

    pub fn selectIn(self: Role, roles: Tensor) Tensor {
        const dtype = roles.dtype();
        return .cmp(roles, .EQ, self.intoTensor().convert(dtype));
    }
};

pub const MaskedTensor = struct {
    values: Tensor,
    mask: Tensor,
};

pub const RaggedIndices = struct {
    /// Increasing indices in the batch.
    groups: Tensor,
    /// Type of the time series covariate (target, past only, or known future).
    /// Increasing within each group.
    roles: Tensor,
};

pub const TwoStreamsTensor = struct {
    enc_to_enc: Tensor,
    dec_to_enc: Tensor,
    dec_to_dec: Tensor,

    pub fn renameTag(self: TwoStreamsTensor, from: anytype, to: anytype) TwoStreamsTensor {
        return .{
            .enc_to_enc = self.enc_to_enc.renameTag(from, to),
            .dec_to_enc = self.dec_to_enc.renameTag(from, to),
            .dec_to_dec = self.dec_to_dec.renameTag(from, to),
        };
    }

    pub fn decToAll(self: TwoStreamsTensor, k_axis: anytype) Tensor {
        return .concatenate(&.{ self.dec_to_enc, self.dec_to_dec }, k_axis);
    }

    pub fn encToAll(self: TwoStreamsTensor, k_axis: anytype) Tensor {
        const n_fut = self.dec_to_dec.dim(k_axis);
        const enc_to_dec_shape = self.enc_to_enc.shape().setDim(k_axis, n_fut);
        const enc_to_dec: Tensor = .zeroes(enc_to_dec_shape);
        return .concatenate(&.{ self.enc_to_enc, enc_to_dec }, k_axis);
    }

    pub fn all(self: TwoStreamsTensor, k_axis: anytype, q_axis: anytype) Tensor {
        return .concatenate(&.{ self.encToAll(k_axis), self.decToAll(k_axis) }, q_axis);
    }
};
