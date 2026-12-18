load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")
load("//bazel:http_deb_archive.bzl", "http_deb_archive")
load("//platforms:packages.bzl", "packages")

_BUILD_FILE_DEFAULT_VISIBILITY = """\
package(default_visibility = ["//visibility:public"])
"""

def _build_linux(arch):
    return "\n".join([
        packages.load_("@zml//bazel:patchelf.bzl", "patchelf"),
        packages.patchelf(
            name = "libzml_cpu_so",
            src = "lib/libzml_cpu.so",
            set_rpath = "$ORIGIN",
        ),
        packages.filegroup(
            name = "libzml_cpu",
            srcs = [":libzml_cpu_so", "@llvm-libunwind1_linux_{}//:libunwind".format(arch)],
            visibility = ["@zml//platforms/cpu:__subpackages__"],
        ),
    ])

_BUILD_DARWIN = packages.filegroup(
    name = "libzml_cpu",
    srcs = ["lib/libzml_cpu.dylib"],
    visibility = ["@zml//platforms/cpu:__subpackages__"],
)

def _cpu_plugin_impl(mctx):
    loaded_packages = packages.read(mctx, ["@zml//platforms/cpu:packages.lock.json"])
    for arch, triple in {"amd64": "x86_64-linux-gnu", "arm64": "aarch64-linux-gnu"}.items():
        pkg = loaded_packages["llvm-libunwind1"][arch]
        http_deb_archive(
            name = "llvm-libunwind1_linux_" + arch,
            urls = pkg["urls"],
            sha256 = pkg["sha256"],
            build_file_content = _BUILD_FILE_DEFAULT_VISIBILITY + packages.filegroup(
                name = "libunwind",
                srcs = ["usr/lib/{}/libunwind.so.1".format(triple)],
            ),
        )

    http_archive(
        name = "libzml_cpu_linux_amd64",
        build_file_content = _BUILD_FILE_DEFAULT_VISIBILITY + _build_linux("amd64"),
        sha256 = "5161b67c093b8befc5fb345064df84d446209cb6436f6110687d61fa1366774b",
        url = "https://mirror.zml.ai/plugins/202612151230.451.1.efabc1a1f957/zml-cpu-linux-amd64.tar.zst",
    )

    http_archive(
        name = "libzml_cpu_linux_arm64",
        build_file_content = _BUILD_FILE_DEFAULT_VISIBILITY + _build_linux("arm64"),
        sha256 = "082b8695e69c46f189be6b4708d647ad55a5a2661b6bfcc1f66d8e7078960b07",
        url = "https://mirror.zml.ai/plugins/202612151230.451.1.efabc1a1f957/zml-cpu-linux-arm64.tar.zst",
    )

    http_archive(
        name = "libzml_cpu_darwin_amd64",
        build_file_content = _BUILD_FILE_DEFAULT_VISIBILITY + _BUILD_DARWIN,
        sha256 = "95d374dcd24f06c7020ad381fdd219ff4be8c6f86c9bb648c747f14b70243ec1",
        url = "https://mirror.zml.ai/plugins/202612151230.451.1.efabc1a1f957/zml-cpu-darwin-amd64.tar.zst",
    )

    http_archive(
        name = "libzml_cpu_darwin_arm64",
        build_file_content = _BUILD_FILE_DEFAULT_VISIBILITY + _BUILD_DARWIN,
        sha256 = "ca405360f3fa4e74590c9c685ccb9ad53a3bbfbed7f32dfae5cbcf89dadc9230",
        url = "https://mirror.zml.ai/plugins/202612151230.451.1.efabc1a1f957/zml-cpu-darwin-arm64.tar.zst",
    )

    return mctx.extension_metadata(
        reproducible = True,
        root_module_direct_deps = [
            "libzml_cpu_linux_amd64",
            "libzml_cpu_linux_arm64",
            "libzml_cpu_darwin_amd64",
            "libzml_cpu_darwin_arm64",
        ],
        root_module_direct_dev_deps = [],
    )

cpu_plugin = module_extension(
    implementation = _cpu_plugin_impl,
)
