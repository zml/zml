load("@bazel_tools//tools/build_defs/repo:git.bzl", "git_repository")

def repo():
    git_repository(
        name = "libvaxis",
        remote = "https://github.com/rockorager/libvaxis.git",
        commit = "f5d0596d10984cfecfd592e163898afa6d68c89f",
        build_file = "//third_party/libvaxis:libvaxis.bazel",
        patches = ["//third_party/libvaxis:kitty-quiet.patch"],
        patch_args = ["-p1"],
    )
