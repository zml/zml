load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

ENZYME_COMMIT = "b5dbeedad7043c02ef6a13fcd741ffc8644e8587"

def _enzyme_impl(mctx):
    http_archive(
        name = "enzyme",
        urls = ["https://github.com/EnzymeAD/Enzyme/archive/{}.tar.gz".format(ENZYME_COMMIT)],
        strip_prefix = "Enzyme-{}/enzyme".format(ENZYME_COMMIT),
        patches = ["//third_party/enzyme:drop-hedron.patch"],
        patch_args = ["-p1"],
    )
    return mctx.extension_metadata(
        reproducible = True,
        root_module_direct_deps = "all",
        root_module_direct_dev_deps = [],
    )

enzyme = module_extension(implementation = _enzyme_impl)
