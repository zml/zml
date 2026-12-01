"""Consume the complete Intel oneAPI sandbox."""

load("@llvm//:http_bsdtar_archive.bzl", http_archive = "http_bsdtar_archive")

def _oneapi_impl(mctx):
    # Bootstrap from llmd 2026.11.4's published oneAPI runtime layer until the
    # first complete XLA archive is published. That archive starts at lib/.
    layer = "6db6a6b1d300151ee10da93b256dcbeaac5aaa3b09dc93c6db33702812781ec3"
    http_archive(
        name = "libzml_oneapi",
        build_file = "libzml_oneapi.BUILD.bazel",
        sha256 = layer,
        strip_prefix = "llmd/llmd.runfiles/zml++oneapi_packages+libzml_oneapi/sandbox",
        url = "https://mirror.gcr.io/v2/zmlai/llmd/blobs/sha256:" + layer,
    )

    return mctx.extension_metadata(
        reproducible = True,
        root_module_direct_deps = ["libzml_oneapi"],
        root_module_direct_dev_deps = [],
    )

oneapi_packages = module_extension(
    implementation = _oneapi_impl,
)
