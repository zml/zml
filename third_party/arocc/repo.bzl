load("@bazel_tools//tools/build_defs/repo:git.bzl", "git_repository")

def repo():
    # benjamin/dpdk-0.17.1
    git_repository(
        name = "arocc",
        remote = "https://github.com/zml/arocc",
        commit = "774de1b14bff65fe4eac10ac4d775acd7068ce69",
        build_file = Label("//third_party/arocc:arocc.bazel"),
    )
