const c = @import("c");
const mlir = @import("mlir");

pub fn registerDialect(registry: *mlir.DialectRegistry) void {
    registry.registerDialect("enzyme");
}

pub fn registerStablehloExtensions(registry: *mlir.DialectRegistry) void {
    c.mlirEnzymeRegisterStablehloExtensions(registry.ptr());
}

pub fn registerPasses() void {
    mlir.registerPasses("Enzyme");
}

// =============================================================================
// Attributes
// =============================================================================

/// Activity state of an argument or result in an Enzyme AD op.
/// Values match `mlir::enzyme::Activity`.
pub const Activity = enum(u32) {
    enzyme_active = 0,
    enzyme_dup = 1,
    enzyme_const = 2,
    enzyme_dupnoneed = 3,
    enzyme_activenoneed = 4,
    enzyme_constnoneed = 5,
};

/// `#enzyme.activity<...>`: Possible activity states for variables.
pub const ActivityAttr = opaque {
    const Self = @This();
    const M = mlir.Methods(Self, c.MlirAttribute);
    pub const isAFn = c.mlirAttributeIsAEnzymeActivity;
    pub const ptr = M.ptr;
    pub const eql = M.eql(c.mlirAttributeEqual);
    pub const format = M.format(c.mlirAttributePrint);
    pub const isA = M.isA;
    pub const mnemonic = "activity";
    pub fn attribute(self: *const Self) *const mlir.Attribute {
        return @ptrCast(self);
    }
    pub const InitArgs = struct {
        value: Activity,
    };
    pub fn get(ctx: *mlir.Context, args: InitArgs) mlir.Error!*const Self {
        const result = c.mlirEnzymeActivityAttrGet(ctx.ptr(), @backingInt(args.value));
        return @ptrCast(result.ptr orelse return error.InvalidMlir);
    }
    pub fn value(self: *const Self) Activity {
        return @fromBackingInt(@intCast(c.mlirEnzymeActivityAttrGetValue(self.ptr())));
    }
};

pub fn activityAttr(ctx: *mlir.Context, value: Activity) *const mlir.Attribute {
    const attr = ActivityAttr.get(ctx, .{ .value = value }) catch unreachable;
    return attr.attribute();
}

// =============================================================================
// Operations
// =============================================================================

pub const AutodiffOpts = struct {
    width: i64 = 1,
    strong_zero: bool = false,
    atomic_add: bool = false,
};

/// `enzyme.autodiff`. Perform reverse mode AD on a funcop.
///
/// `inputs` holds one value per `activity` entry (an active argument passes its
/// primal only), followed by one seed per active result. The op returns the
/// primal results kept by `ret_activity`, then one gradient per active argument.
pub fn autodiff(
    ctx: *mlir.Context,
    inputs: []const *const mlir.Value,
    result_types: []const *const mlir.Type,
    fn_name: []const u8,
    activity: []const *const mlir.Attribute,
    ret_activity: []const *const mlir.Attribute,
    opts: AutodiffOpts,
    location: *const mlir.Location,
) *mlir.Operation {
    return mlir.Operation.make(ctx, "enzyme.autodiff", .{
        .operands = .{ .flat = inputs },
        .results = .{ .flat = result_types },
        .attributes = &.{
            .named(ctx, "fn", .flatSymbolRef(ctx, fn_name)),
            .named(ctx, "activity", .array(ctx, activity)),
            .named(ctx, "ret_activity", .array(ctx, ret_activity)),
            .named(ctx, "width", .int(ctx, .i64, opts.width)),
            .named(ctx, "strong_zero", .boolean(ctx, opts.strong_zero)),
            .named(ctx, "atomic_add", .boolean(ctx, opts.atomic_add)),
        },
        .location = location,
    });
}

// =============================================================================
// Passes
// =============================================================================

pub const DifferentiateOpts = struct {
    postpasses: []const []const u8 = &.{},
    verify_postpasses: bool = true,
};

pub fn differentiatePass(comptime opts: DifferentiateOpts) *mlir.Pass {
    const postpasses = comptime blk: {
        if (opts.postpasses.len == 0) break :blk "";

        var out: []const u8 = opts.postpasses[0];
        for (opts.postpasses[1..]) |pass| {
            out = out ++ "," ++ pass;
        }

        break :blk out;
    };

    return @ptrCast(c.mlirEnzymeCreateDifferentiatePass(
        mlir.stringRef(postpasses),
        opts.verify_postpasses,
    ).ptr);
}

pub fn addStablehloGradientPipeline(opm: *mlir.OpPassManager) !void {
    try opm.addPipeline("enzyme-batch");

    opm.addPass(differentiatePass(.{
        .postpasses = &.{
            "arith-raise{stablehlo=true}",
            "enzyme-batch-to-stablehlo",
            "canonicalize",
            "remove-unnecessary-enzyme-ops",
            "enzyme-simplify-math",
        },
    }));

    try opm.addPipeline("arith-raise{stablehlo=true}");
    try opm.addPipeline("enzyme-batch-to-stablehlo");
}
