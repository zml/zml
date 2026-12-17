load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

# Both commits must build against ZML's llvm-project. Enzyme-JaX gets its LLVM
# through JAX -> XLA, so pick an Enzyme-JaX commit whose JAX pins the same XLA
# LLVM as //third_party/xla, and the ENZYME_COMMIT of that Enzyme-JaX commit.
ENZYME_COMMIT = "b5dbeedad7043c02ef6a13fcd741ffc8644e8587"
ENZYME_JAX_COMMIT = "88371e97733f6b9fd060339bda925d80a092acfe"

def _enzyme_jax_repo_impl(rctx):
    rctx.download_and_extract(
        url = "https://github.com/EnzymeAD/Enzyme-JAX/archive/{}.tar.gz".format(rctx.attr.commit),
        stripPrefix = "Enzyme-JAX-{}".format(rctx.attr.commit),
    )

    # Upstream BUILD files load @jax; only ZML's overlay below is used.
    res = rctx.execute(["find", ".", "(", "-name", "BUILD", "-o", "-name", "BUILD.bazel", ")", "-delete"])
    if res.return_code != 0:
        fail("removing Enzyme-JaX BUILD files: " + res.stderr)
    rctx.file("BUILD.bazel", "")
    rctx.file("src/enzyme_ad/jax/BUILD.bazel", rctx.read(rctx.attr.build_file))

    # Upstream symlinks Enzyme's Common.td into this tree through a @jax macro;
    # include it from @enzyme instead.
    impl = "src/enzyme_ad/jax/Implementations/"
    for td in ["CHLODerivatives.td", "StableHLODerivatives.td"]:
        content = rctx.read(impl + td)
        rctx.file(impl + td, content.replace(
            "src/enzyme_ad/jax/Implementations/Common.td",
            "Enzyme/MLIR/Implementations/Common.td",
        ))

_enzyme_jax_repo = repository_rule(
    implementation = _enzyme_jax_repo_impl,
    attrs = {
        "commit": attr.string(mandatory = True),
        "build_file": attr.label(mandatory = True, allow_single_file = True),
    },
)

def _enzyme_impl(mctx):
    http_archive(
        name = "enzyme",
        urls = ["https://github.com/EnzymeAD/Enzyme/archive/{}.tar.gz".format(ENZYME_COMMIT)],
        strip_prefix = "Enzyme-{}/enzyme".format(ENZYME_COMMIT),
        patches = ["//third_party/enzyme:drop-hedron.patch"],
        patch_args = ["-p1"],
    )
    _enzyme_jax_repo(
        name = "enzyme_jax",
        commit = ENZYME_JAX_COMMIT,
        build_file = "//third_party/enzyme:enzyme_jax.BUILD",
    )
    return mctx.extension_metadata(
        reproducible = True,
        root_module_direct_deps = "all",
        root_module_direct_dev_deps = [],
    )

enzyme = module_extension(implementation = _enzyme_impl)
