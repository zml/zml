load("@bazel_tools//tools/build_defs/repo:git.bzl", "git_repository")

def repo():
    git_repository(
        name = "zig-protobuf",
        remote = "https://github.com/Arwalk/zig-protobuf",
        commit = "cb44861e260a710d02f3560eef95644ff77a0d18",
        build_file = Label("//third_party/zig-protobuf:zig-protobuf.bazel"),
    )
