load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

def repo():
    http_archive(
        name = "libtorrent",
        build_file = "//third_party/libtorrent:libtorrent.BUILD.bazel",
        sha256 = "de05681acc564651211b4351af7d633a7a225587f0604611d657729dec299ae6",
        strip_prefix = "libtorrent-rasterbar-2.1.3",
        urls = ["https://github.com/arvidn/libtorrent/releases/download/v2.1.3/libtorrent-rasterbar-2.1.3.tar.gz"],
    )

    http_archive(
        name = "boost_headers",
        build_file = "//third_party/libtorrent:boost.BUILD.bazel",
        sha256 = "85a33fa22621b4f314f8e85e1a5e2a9363d22e4f4992925d4bb3bc631b5a0c7a",
        strip_prefix = "boost_1_89_0",
        urls = ["https://archives.boost.io/release/1.89.0/source/boost_1_89_0.tar.bz2"],
    )
