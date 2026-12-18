"""Consume the complete Intel oneAPI sandbox produced by XLA."""

load("@llvm//:http_bsdtar_archive.bzl", "http_bsdtar_archive")

def _oneapi_impl(mctx):
    http_bsdtar_archive(
        name = "libzml_oneapi",
        build_file = "libzml_oneapi.BUILD.bazel",
        sha256 = "2d22c2e150a6fe3e023a1fd98eaf5f96532bdb7a7cf36135a281634a803f1264",
        url = "https://mirror.zml.ai/plugins/202612151230.451.1.efabc1a1f957/zml-oneapi-linux-amd64.tar.zst",
    )

    return mctx.extension_metadata(
        reproducible = True,
        root_module_direct_deps = ["libzml_oneapi"],
        root_module_direct_dev_deps = [],
    )

oneapi_packages = module_extension(
    implementation = _oneapi_impl,
)
