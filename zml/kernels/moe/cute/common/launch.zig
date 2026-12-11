//! Host launch of the boundary kernels shared by every architecture.
const zml = @import("zml/core");
const cute = zml.kernel.cute;
const B = cute.Builder;

/// Host launch of a boundary kernel: forward the buffer pointers, with PDL.
pub fn launchBoundary(b: *B, kernel_name: [:0]const u8, grid: [3]i32, args: anytype) cute.FinishError!void {
    const one = b.constant(.i32, 1);
    const config = b.makeLaunchConfig(.{
        .grid = .{ b.constant(.i32, grid[0]), b.constant(.i32, grid[1]), b.constant(.i32, grid[2]) },
        .block = .{ b.constant(.i32, 128), one, one },
        .dynamic_smem = b.kernelSmemSize(kernel_name),
        .stream = b.cudaStream(),
        .cluster = .{ one, one, one },
        .use_pdl = true,
    });
    const launch = b.launchEx(kernel_name, config, args);
    b.returnHostStatus(b.cudaResultStatus(launch));
}
