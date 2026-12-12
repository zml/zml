"""Consume the complete Intel oneAPI sandbox produced by XLA."""

load("@llvm//:http_bsdtar_archive.bzl", "http_bsdtar_archive")

def _oneapi_impl(mctx):
    http_bsdtar_archive(
        name = "libzml_oneapi",
        build_file = "libzml_oneapi.BUILD.bazel",
        sha256 = "41d3a6abf58af1818e3625fb7b683b60d65f1493314e88678769fc148e1ea8c9",
        url = "https://mirror.zml.ai/plugins/202612101613.441.1.0430e1b380fa/zml-oneapi-linux-amd64.tar.zst",
    )

    return mctx.extension_metadata(
        reproducible = True,
        root_module_direct_deps = ["libzml_oneapi"],
        root_module_direct_dev_deps = [],
    )

oneapi_packages = module_extension(
    implementation = _oneapi_impl,
)
