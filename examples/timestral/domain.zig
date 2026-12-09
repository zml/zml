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
