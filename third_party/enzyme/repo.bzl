load("@bazel_tools//tools/build_defs/repo:git.bzl", "git_repository")

ENZYME_COMMIT = "b5dbeedad7043c02ef6a13fcd741ffc8644e8587"
ENZYME_JAX_COMMIT = "88371e97733f6b9fd060339bda925d80a092acfe"

def repo():
    git_repository(
        name = "enzyme",
        remote = "https://github.com/EnzymeAD/Enzyme.git",
        commit = ENZYME_COMMIT,
        strip_prefix = "enzyme",
        patches = [Label("//third_party/enzyme:drop-hedron.patch")],
        patch_args = ["-p1"],
    )

    git_repository(
        name = "enzyme_jax",
        remote = "https://github.com/EnzymeAD/Enzyme-JAX.git",
        commit = ENZYME_JAX_COMMIT,
        build_file = Label("//third_party/enzyme:enzyme_jax.bazel"),
        sparse_checkout_patterns = [
            "src/enzyme_ad/jax/Dialect/*.cpp",
            "src/enzyme_ad/jax/Dialect/*.h",
            "src/enzyme_ad/jax/Dialect/*.td",
            "src/enzyme_ad/jax/Implementations/CHLO*",
            "src/enzyme_ad/jax/Implementations/HLODerivatives.td",
            "src/enzyme_ad/jax/Implementations/SHLOGenericBatchOpInterface.h",
            "src/enzyme_ad/jax/Implementations/SdyAutoDiffOpInterfaceImpl.cpp",
            "src/enzyme_ad/jax/Implementations/StableHLO*",
            "src/enzyme_ad/jax/Implementations/WhileLoopInfo.*",
            "src/enzyme_ad/jax/Implementations/XLADerivatives.h",
            "src/enzyme_ad/jax/Passes/ArithRaising.cpp",
            "src/enzyme_ad/jax/Passes/EnzymeBatchToStableHLOPass.cpp",
            "src/enzyme_ad/jax/Passes/LowerEnzymeJacobian.cpp",
            "src/enzyme_ad/jax/Passes/Passes.h",
            "src/enzyme_ad/jax/Passes/Passes.td",
            "src/enzyme_ad/jax/Utils.cpp",
            "src/enzyme_ad/jax/Utils.h",
        ],
    )
