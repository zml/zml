# ZML's BUILD for src/enzyme_ad/jax in Enzyme-JaX: only the enzymexla dialect
# and the StableHLO/CHLO derivative rules. Rules are copied from upstream's
# src/enzyme_ad/jax/BUILD, without the parts that need @jax, Triton or Polly.

load("@llvm-project//mlir:tblgen.bzl", "gentbl_cc_library", "td_library")
load("@rules_cc//cc:defs.bzl", "cc_library")

package(default_visibility = ["//visibility:public"])

licenses(["notice"])

td_library(
    name = "EnzymeXLADialectTdFiles",
    srcs = [
        "Dialect/Dialect.td",
        "Dialect/EnzymeXLAAttrs.td",
        "Dialect/EnzymeXLAOps.td",
    ],
    includes = ["."],
    deps = [
        "@enzyme//:EnzymeDialectTdFiles",
        "@enzyme//:OffsetViewInterfaceTdFiles",
        "@llvm-project//mlir:ControlFlowInterfacesTdFiles",
        "@llvm-project//mlir:FunctionInterfacesTdFiles",
        "@llvm-project//mlir:InferTypeOpInterface",
        "@llvm-project//mlir:LoopLikeInterfaceTdFiles",
        "@llvm-project//mlir:MemorySlotInterfacesTdFiles",
        "@llvm-project//mlir:OpBaseTdFiles",
        "@llvm-project//mlir:SideEffectInterfacesTdFiles",
        "@llvm-project//mlir:ViewLikeInterfaceTdFiles",
    ],
)

gentbl_cc_library(
    name = "EnzymeXLAAttrsIncGen",
    tbl_outs = {
        "Dialect/EnzymeXLAAttrEnums.h.inc": [
            "--gen-enum-decls",
            "--attrdefs-dialect=enzymexla",
        ],
        "Dialect/EnzymeXLAAttrEnums.cpp.inc": [
            "--gen-enum-defs",
            "--attrdefs-dialect=enzymexla",
        ],
        "Dialect/EnzymeXLAAttrDefs.h.inc": [
            "--gen-attrdef-decls",
            "--attrdefs-dialect=enzymexla",
        ],
        "Dialect/EnzymeXLAAttrDefs.cpp.inc": [
            "--gen-attrdef-defs",
            "--attrdefs-dialect=enzymexla",
        ],
    },
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Dialect/EnzymeXLAAttrs.td",
    deps = [":EnzymeXLADialectTdFiles"],
)

gentbl_cc_library(
    name = "EnzymeXLAOpsIncGen",
    tbl_outs = [
        (
            ["-gen-op-decls"],
            "Dialect/EnzymeXLAOps.h.inc",
        ),
        (
            ["-gen-op-defs"],
            "Dialect/EnzymeXLAOps.cpp.inc",
        ),
        (
            [
                "-gen-dialect-decls",
                "-dialect=enzymexla",
            ],
            "Dialect/EnzymeXLADialect.h.inc",
        ),
        (
            [
                "-gen-dialect-defs",
                "-dialect=enzymexla",
            ],
            "Dialect/EnzymeXLADialect.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Dialect/EnzymeXLAOps.td",
    deps = [
        ":EnzymeXLAAttrsIncGen",
        ":EnzymeXLADialectTdFiles",
        "@enzyme//:EnzymeDialectTdFiles",
        "@llvm-project//mlir:GPUOpsTdFiles",
        "@stablehlo//:stablehlo_ops_td_files",
    ],
)

cc_library(
    name = "EnzymeXLADialectUtils",
    srcs = ["Dialect/Utils.cpp"],
    hdrs = ["Dialect/Utils.h"],
    deps = [
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:SideEffectInterfaces",
    ],
)

cc_library(
    name = "EnzymeXLACanonicalizers",
    hdrs = ["Dialect/Canonicalizers.h"],
    deps = [
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:LLVMDialect",
        "@stablehlo//:stablehlo_ops",
    ],
)

cc_library(
    name = "EnzymeXLADialect",
    srcs = [
        "Dialect/Dialect.cpp",
        "Dialect/Ops.cpp",
        "Utils.cpp",
    ],
    hdrs = [
        "Dialect/Dialect.h",
        "Dialect/Ops.h",
        "Utils.h",
    ],
    deps = [
        ":EnzymeXLAAttrsIncGen",
        ":EnzymeXLACanonicalizers",
        ":EnzymeXLADialectUtils",
        ":EnzymeXLAOpsIncGen",
        "@com_google_absl//absl/status",
        "@enzyme//:EnzymeMLIR",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:AffineDialect",
        "@llvm-project//mlir:Analysis",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:ArithUtils",
        "@llvm-project//mlir:BytecodeOpInterface",
        "@llvm-project//mlir:CallOpInterfaces",
        "@llvm-project//mlir:ControlFlowInterfaces",
        "@llvm-project//mlir:DataLayoutInterfaces",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:GPUDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:InferTypeOpInterface",
        "@llvm-project//mlir:InliningUtils",
        "@llvm-project//mlir:LLVMDialect",
        "@llvm-project//mlir:MemRefDialect",
        "@llvm-project//mlir:MemorySlotInterfaces",
        "@llvm-project//mlir:OpenMPDialect",
        "@llvm-project//mlir:QuantOps",
        "@llvm-project//mlir:SCFDialect",
        "@llvm-project//mlir:SideEffectInterfaces",
        "@llvm-project//mlir:Support",
        "@llvm-project//mlir:ViewLikeInterface",
        "@shardy//shardy/dialect/sdy/ir:dialect",
        "@stablehlo//:base",
        "@stablehlo//:chlo_ops",
        "@stablehlo//:stablehlo_ops",
    ],
)

gentbl_cc_library(
    name = "stablehlo-derivatives",
    tbl_outs = [(
        ["-gen-mlir-derivatives"],
        "Implementations/StableHLODerivatives.inc",
    )],
    tblgen = "@enzyme//:enzyme-tblgen",
    td_file = "Implementations/StableHLODerivatives.td",
    td_srcs = [
        "Implementations/HLODerivatives.td",
        "Implementations/StableHLODerivatives.td",
    ],
    deps = [
        # EnzymeDialectTdFiles puts @enzyme's root on the include path.
        "@enzyme//:EnzymeDialectTdFiles",
        "@enzyme//:ImplementationsCommonTdFiles",
    ],
)

gentbl_cc_library(
    name = "chlo-derivatives",
    tbl_outs = [(
        ["-gen-mlir-derivatives"],
        "Implementations/CHLODerivatives.inc",
    )],
    tblgen = "@enzyme//:enzyme-tblgen",
    td_file = "Implementations/CHLODerivatives.td",
    td_srcs = ["Implementations/CHLODerivatives.td"],
    deps = [
        # EnzymeDialectTdFiles puts @enzyme's root on the include path.
        "@enzyme//:EnzymeDialectTdFiles",
        "@enzyme//:ImplementationsCommonTdFiles",
    ],
)

cc_library(
    name = "StableHLODerivatives",
    srcs = [
        "Implementations/CHLOAutoDiffOpInterfaceImpl.cpp",
        "Implementations/StableHLOAutoDiffOpInterfaceImpl.cpp",
        "Implementations/WhileLoopInfo.cpp",
    ],
    hdrs = [
        "Implementations/SHLOGenericBatchOpInterface.h",
        "Implementations/WhileLoopInfo.h",
        "Implementations/XLADerivatives.h",
    ],
    deps = [
        ":EnzymeXLADialect",
        ":chlo-derivatives",
        ":stablehlo-derivatives",
        "@enzyme//:EnzymeMLIR",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:Analysis",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:MemorySlotInterfaces",
        "@llvm-project//mlir:Support",
        "@llvm-project//mlir:TransformUtils",
        "@stablehlo//:chlo_ops",
        "@stablehlo//:stablehlo_ops",
    ],
)
