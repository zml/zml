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
}

pub fn registerStablehloExtensions(registry: *mlir.DialectRegistry) void {
    c.mlirEnzymeRegisterStablehloExtensions(registry.ptr());
}

pub fn registerStablehloPasses() void {
    mlir.registerPasses("Transforms");
    c.mlirEnzymeRegisterStablehloPasses();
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

    const func_opm = opm.nestedUnder("func.func");
    try func_opm.addPipeline("chlo-legalize-to-stablehlo");
    try func_opm.addPipeline("stablehlo-aggressive-simplification");

    try opm.addPipeline("canonicalize");
    try opm.addPipeline("cse");
}

pub fn activityAttr(ctx: *mlir.Context, activity: Activity) *const mlir.Attribute {
    return @ptrCast(c.enzymeActivityAttrGet(ctx.ptr(), @backingInt(activity)).ptr);
}
