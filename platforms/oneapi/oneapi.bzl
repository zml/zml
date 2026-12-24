"""Consume the complete Intel oneAPI sandbox produced by XLA."""

load("@llvm//:http_bsdtar_archive.bzl", "http_bsdtar_archive")

def _oneapi_impl(mctx):
    http_bsdtar_archive(
        name = "libzml_oneapi",
        build_file = "libzml_oneapi.BUILD.bazel",
        sha256 = "ddae8ff92cc1a9e413d7da3facf70d413eb6356b41f541c44a69ba91fbea0a3c",
        url = "https://mirror.zml.ai/plugins/202612231037.484.1.6f56e4dc3dc0/zml-oneapi-linux-amd64.tar.zst",
    )

    return mctx.extension_metadata(
        reproducible = True,
        root_module_direct_deps = ["libzml_oneapi"],
        root_module_direct_dev_deps = [],
    )

oneapi_packages = module_extension(
    implementation = _oneapi_impl,
)
