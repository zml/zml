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
        sha256 = "cc1c0234cca2f5c7c113952b9f997d710b9bed237407366b3afc6e015bdc6104",
        url = "https://mirror.zml.ai/plugins/202612181530.471.1.eba98f81411c/zml-cpu-linux-amd64.tar.zst",
    )

    http_archive(
        name = "libzml_cpu_linux_arm64",
        build_file_content = _BUILD_FILE_DEFAULT_VISIBILITY + _build_linux("arm64"),
        sha256 = "70745a865e47db493b0c5a474230d8318bff0380fdaad191919f09d66297f461",
        url = "https://mirror.zml.ai/plugins/202612181530.471.1.eba98f81411c/zml-cpu-linux-arm64.tar.zst",
    )

    http_archive(
        name = "libzml_cpu_darwin_amd64",
        build_file_content = _BUILD_FILE_DEFAULT_VISIBILITY + _BUILD_DARWIN,
        sha256 = "453a9c4d0562b9d8cd71cf880916aa58d2d4118bd84fcda6c8f2d0f9a083a2cc",
        url = "https://mirror.zml.ai/plugins/202612181530.471.1.eba98f81411c/zml-cpu-darwin-amd64.tar.zst",
    )

    http_archive(
        name = "libzml_cpu_darwin_arm64",
        build_file_content = _BUILD_FILE_DEFAULT_VISIBILITY + _BUILD_DARWIN,
        sha256 = "0adf63c3f6b1fb5653a0a18fa26659fbf8a7a2d63ccb049e18a64129d8bd8fae",
        url = "https://mirror.zml.ai/plugins/202612181530.471.1.eba98f81411c/zml-cpu-darwin-arm64.tar.zst",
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
