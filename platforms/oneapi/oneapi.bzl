"""Consume the complete Intel oneAPI sandbox produced by XLA."""

load("@llvm//:http_bsdtar_archive.bzl", "http_bsdtar_archive")

def _oneapi_impl(mctx):
    http_bsdtar_archive(
        name = "libzml_oneapi",
        build_file = "libzml_oneapi.BUILD.bazel",
        sha256 = "8ae1c23bba9f644c1cefc2b52b3424f47a1a18021d6745e7ca224410d09762f5",
        url = "https://mirror.zml.ai/plugins/202612100055.439.1.40c95c53933d/zml-oneapi-linux-amd64.tar.zst",
    )

    return mctx.extension_metadata(
        reproducible = True,
        root_module_direct_deps = ["libzml_oneapi"],
        root_module_direct_dev_deps = [],
    )

oneapi_packages = module_extension(
    implementation = _oneapi_impl,
)
