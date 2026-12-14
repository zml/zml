"""libva and libvpl from Ubuntu, for the VAAPI and QSV decoders on Intel and AMD GPUs."""

load("//bazel:http_deb_archive.bzl", "http_deb_archive")
load("//platforms:packages.bzl", "packages")

_BUILD_FILE_DEFAULT_VISIBILITY = """\
package(default_visibility = ["//visibility:public"])
"""

_LIB = "usr/lib/x86_64-linux-gnu/"

_PACKAGES = {
    "libva-dev": packages.cc_library_hdrs_glob(name = "headers", hdrs_glob = ["usr/include/va/*.h"], includes = ["usr/include"]),
    "libva-drm2": packages.cc_import(name = "libva_drm", shared_library = _LIB + "libva-drm.so.2"),
    "libva2": packages.cc_import(name = "libva", shared_library = _LIB + "libva.so.2"),
    "libvpl-dev": packages.cc_library_hdrs_glob(name = "headers", hdrs_glob = ["usr/include/vpl/*.h"], includes = ["usr/include/vpl"]),
    "libvpl2": packages.cc_import(name = "libvpl", shared_library = _LIB + "libvpl.so.2"),
}

def _vaapi_impl(mctx):
    loaded_packages = packages.read(mctx, ["@zml//zml/av/ffmpeg:packages.lock.json"])

    for pkg_name, build_file_content in _PACKAGES.items():
        pkg = loaded_packages[pkg_name]["amd64"]
        http_deb_archive(
            name = pkg_name,
            urls = pkg["urls"],
            sha256 = pkg["sha256"],
            build_file_content = _BUILD_FILE_DEFAULT_VISIBILITY + build_file_content,
        )

    return mctx.extension_metadata(
        reproducible = True,
        root_module_direct_deps = _PACKAGES.keys(),
        root_module_direct_dev_deps = [],
    )

vaapi_packages = module_extension(
    implementation = _vaapi_impl,
)
