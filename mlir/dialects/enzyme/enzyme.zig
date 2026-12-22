const c = @import("c");
const mlir = @import("mlir");

pub const Activity = enum(u32) {
    active = 0,
    dup = 1,
    @"const" = 2,
    dupnoneed = 3,
    activenoneed = 4,
    constnoneed = 5,
};

pub const DifferentiateOptions = struct {
    postpasses: []const []const u8 = &.{},
    verify_postpasses: bool = true,
};

pub fn registerDialect(registry: *mlir.DialectRegistry) void {
    registry.registerDialect("enzyme");
    registry.registerDialect("enzymexla");
}

pub fn registerStablehloExtensions(registry: *mlir.DialectRegistry) void {
    c.mlirEnzymeRegisterStablehloExtensions(registry.ptr());
}

pub fn registerPasses() void {
    mlir.registerPasses("Enzyme");
    mlir.registerPasses("EnzymeXLA");
}

pub fn batchPass() *mlir.Pass {
    return @ptrCast(c.mlirCreateEnzymeBatchPass().ptr);
}

pub fn differentiatePass(comptime opts: DifferentiateOptions) *mlir.Pass {
    const postpasses = comptime blk: {
        if (opts.postpasses.len == 0) break :blk "";
        var out: []const u8 = opts.postpasses[0];
        for (opts.postpasses[1..]) |pass| {
            out = out ++ "," ++ pass;
        }
        break :blk out;
    };
    return @ptrCast(c.enzymeCreateDifferentiatePassWithOptions(
        mlir.stringRef(postpasses),
        opts.verify_postpasses,
    ).ptr);
}

pub fn addStablehloGradientPipeline(opm: *mlir.OpPassManager) !void {
    try opm.addPipeline("lower-enzyme-jacobian-stablehlo");
    opm.addPass(batchPass());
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

pub fn activityAttr(ctx: *mlir.Context, activity: Activity) *const mlir.Attribute {
    return @ptrCast(c.enzymeActivityAttrGet(ctx.ptr(), @backingInt(activity)).ptr);
}

/// `enzyme.autodiff`: reverse-mode derivative of the function `callee`.
///
/// `inputs` holds one value per `activity` entry (an active argument passes its
/// primal only), followed by one seed per active result. The op returns the
/// primal results kept by `ret_activity`, then one gradient per active argument.
pub fn autodiff(
    ctx: *mlir.Context,
    callee: []const u8,
    inputs: []const *const mlir.Value,
    result_types: []const *const mlir.Type,
    activity: []const *const mlir.Attribute,
    ret_activity: []const *const mlir.Attribute,
    location: *const mlir.Location,
) *mlir.Operation {
    return @ptrCast(c.enzymeAutoDiffOpCreate(
        ctx.ptr(),
        mlir.stringRef(callee),
        @ptrCast(result_types),
        @intCast(result_types.len),
        @ptrCast(inputs),
        @intCast(inputs.len),
        @ptrCast(activity),
        @intCast(activity.len),
        @ptrCast(ret_activity),
        @intCast(ret_activity.len),
        1,
        false,
        location.ptr(),
    ).ptr);
}
