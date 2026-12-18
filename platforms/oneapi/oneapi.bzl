"""Consume the complete Intel oneAPI sandbox produced by XLA."""

load("@llvm//:http_bsdtar_archive.bzl", "http_bsdtar_archive")

def _oneapi_impl(mctx):
    http_bsdtar_archive(
        name = "libzml_oneapi",
        build_file = "libzml_oneapi.BUILD.bazel",
        sha256 = "b4384ae7c1beb1d4bc8ccf2205d8d33253cda5eb0318dceba7beb9814f9999aa",
        url = "https://mirror.zml.ai/plugins/202612181530.471.1.eba98f81411c/zml-oneapi-linux-amd64.tar.zst",
    )

    return mctx.extension_metadata(
        reproducible = True,
        root_module_direct_deps = ["libzml_oneapi"],
        root_module_direct_dev_deps = [],
    )

oneapi_packages = module_extension(
    implementation = _oneapi_impl,
)
