load("@bazel_tools//tools/build_defs/repo:git.bzl", "git_repository")

def repo():
    git_repository(
        name = "translate-c",
        # Use the ZML GitHub mirror because Codeberg is unreliable.
        remote = "https://github.com/zml/translate-c",
        # benjamin/dpdk-0.17.1
        commit = "80d4c99be401632e6db4c43a26a97cea2da21715",
        build_file = Label("//third_party/translate-c:translate-c.bazel"),
    )
