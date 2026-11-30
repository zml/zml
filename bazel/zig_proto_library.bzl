"""Generates one Zig module from the transitive closure of proto_library targets."""

load("@com_google_protobuf//bazel/common:proto_info.bzl", "ProtoInfo")
load("@rules_zig//zig/private/common:escape_label.bzl", "escape_label")
load("@rules_zig//zig/private/providers:zig_module_info.bzl", "ZigModuleInfo", "zig_module_info")

def _import_path(proto_info, src):
    root = proto_info.proto_source_root
    if root == "" or root == ".":
        return src.path
    return src.path.removeprefix(root + "/")

def _zig_proto_library_impl(ctx):
    # protoc-gen-zig writes one file per proto package, and the files import
    # each other by relative path, so every package of the closure is generated
    # by one action into one directory.
    root = ctx.actions.declare_file("{0}/{0}.zig".format(ctx.label.name))
    outputs = []
    root_lines = []
    for package in ctx.attr.packages:
        output_path = package.replace(".", "/") + ".pb.zig"
        outputs.append(ctx.actions.declare_file("{}/{}".format(ctx.label.name, output_path)))
        root_lines.append('pub const {} = @import("{}");\n'.format(package.replace(".", "_"), output_path))
    ctx.actions.write(root, "".join(root_lines))

    proto_infos = [dep[ProtoInfo] for dep in ctx.attr.deps]
    descriptor_sets = depset(transitive = [info.transitive_descriptor_sets for info in proto_infos])

    args = ctx.actions.args()
    args.add(ctx.executable._generator, format = "--plugin=protoc-gen-zig=%s")
    args.add(root.dirname, format = "--zig_out=%s")
    args.add_joined(descriptor_sets, join_with = ctx.configuration.host_path_separator, format_joined = "--descriptor_set_in=%s")
    for info in proto_infos:
        args.add_all([_import_path(info, src) for src in info.direct_sources])

    ctx.actions.run(
        executable = ctx.executable._protoc,
        arguments = [args],
        inputs = descriptor_sets,
        tools = [ctx.executable._generator],
        outputs = outputs,
        mnemonic = "ZigProtoGen",
        progress_message = "Generating Zig protos %{label}",
    )

    return [DefaultInfo(files = depset([root] + outputs)), zig_module_info(
        name = ctx.attr.import_name or ctx.label.name,
        canonical_name = escape_label(label = ctx.label),
        main = root,
        srcs = outputs,
        deps = [ctx.attr._runtime[ZigModuleInfo]],
    )]

zig_proto_library = rule(
    doc = """
    Generates a Zig module with zig-protobuf from proto_library targets and
    everything they import. The module exposes each package in `packages`
    as a declaration named after it, dots replaced by underscores.
    """,
    implementation = _zig_proto_library_impl,
    attrs = {
        "deps": attr.label_list(providers = [ProtoInfo], mandatory = True),
        "packages": attr.string_list(
            doc = "Every proto package of the transitive closure of deps. Bazel fails on a missing one.",
            mandatory = True,
        ),
        "import_name": attr.string(doc = "The import name of the Zig module."),
        "_protoc": attr.label(
            default = "@com_google_protobuf//:protoc",
            executable = True,
            cfg = "exec",
        ),
        "_generator": attr.label(
            default = "@zig-protobuf//:protoc-gen-zig",
            executable = True,
            cfg = "exec",
        ),
        "_runtime": attr.label(
            default = "@zig-protobuf//:protobuf",
            providers = [ZigModuleInfo],
        ),
    },
    provides = [DefaultInfo, ZigModuleInfo],
)
