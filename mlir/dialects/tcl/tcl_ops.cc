//===- tcl_ops.cc - Furiosa TCL operations --------------------------------===//

#include "mlir/dialects/tcl/tcl_ops.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>

#include "mlir/IR/Builders.h" // IWYU pragma: keep
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#define GET_OP_CLASSES
#include "mlir/dialects/tcl/tcl_ops.cc.inc"
namespace xla::furiosa::tcl {
using namespace mlir;
static bool Tensor(Type t) { return isa<LogicalType, MappedType>(t); }
static bool ScalarI32(Type t) {
  auto l = dyn_cast<LogicalType>(t);
  return l && l.getAxes().empty() && l.getElementType().isInteger(32);
}
static bool LoopIndex(Value v) {
  auto arg = dyn_cast<BlockArgument>(v);
  return arg && arg.getArgNumber() == 0 &&
         isa_and_nonnull<GraphForOp>(arg.getOwner()->getParentOp());
}
static LogicalResult InKernel(Operation *op) {
  if (!op->getParentOfType<KernelOp>())
    return op->emitOpError("requires a tcl.kernel region");
  return success();
}
// Exact graph operation schema. Optional operands occupy documented positions;
// the options dictionary never changes operand ordering.
static LogicalResult VerifyGraph(Operation *op, DictionaryAttr options) {
  auto e = [&] { return op->emitOpError(); };
  llvm::StringRef n = op->getName().getStringRef().drop_front(10);
  int min = 1, max = 1, results = 1;
  llvm::SmallVector<llvm::StringRef> fields;
  if (n == "all_gather") {
    fields = {"axis", "gather_axis", "dma_engine", "groups"};
  } else if (n == "all_reduce") {
    fields = {"axis", "reduce_op", "dma_engine", "groups"};
  } else if (n == "all_to_all") {
    fields = {"source_axis", "destination_axis", "dma_engine", "groups"};
  } else if (n == "reduce_scatter") {
    fields = {"reduction_axis", "scatter_axis", "reduce_op", "dma_engine",
              "partial_sum_policy", "groups"};
  } else if (n == "chip_shuffle") {
    fields = {"axis", "src", "dma_engine"};
  } else if (n == "gather") {
    min = 2;
    max = 3;
    fields = {"axis", "batch_axis", "table_dram_layout"};
  } else if (n == "scatter") {
    min = 2;
    max = 3;
    fields = {"axis", "batch_axis", "table_dram_layout", "oob"};
  } else if (n == "concat") {
    max = -1;
  } else if (n == "slice") {
    fields = {"axis", "offset"};
  } else if (n == "pad") {
    fields = {"value"};
  } else if (n == "arange") {
    min = max = 0;
    fields = {"start", "end", "step"};
  } else if (n == "vector") {
    min = max = 0;
    fields = {"values", "raw_values", "repeat_to"};
  } else if (n == "index_read") {
    min = max = 2;
  } else if (n == "index_write") {
    min = max = 3;
  } else if (n == "copy") {
    min = max = 2;
    results = 0;
  } else if (n == "scratchpad") {
    min = max = 0;
  } else if (n == "full") {
    min = max = 0;
    fields = {"value"};
  } else if (n == "sym_expr") {
    min = 0;
    max = -1;
    fields = {"expr"};
  }
  if (op->getNumOperands() < min || (max >= 0 && op->getNumOperands() > max) ||
      op->getNumResults() != results)
    return e() << "incorrect operand or result count";
  if (failed(VerifyKeys(e, options, fields)))
    return failure();
  for (Type t : op->getOperandTypes())
    if (!Tensor(t))
      return e() << "expected a native TCL tensor operand";
  for (Type t : op->getResultTypes())
    if (!Tensor(t))
      return e() << "expected a native TCL tensor result";
  for (auto f : options) {
    auto k = f.getName().strref();
    auto v = f.getValue();
    bool ok = false;
    if (k.ends_with("axis") || k == "repeat_to") {
      ok = IsAxis(v);
    } else if (k == "axes") {
      ok = IsAxes(v);
    } else if (k == "value") {
      ok = IsNumber(v);
    } else if (k == "values") {
      auto a = dyn_cast<ArrayAttr>(v);
      ok = a && !a.empty() && llvm::all_of(a, IsNumber);
    } else if (k == "raw_values") {
      auto dense = dyn_cast<DenseElementsAttr>(v);
      ok = dense && dense.getNumElements() > 0 &&
           !ElementName(dense.getElementType()).empty();
    } else if (k == "src") {
      if (auto dense = dyn_cast<DenseI64ArrayAttr>(v)) {
        auto vals = dense.asArrayRef();
        ok = !vals.empty() && llvm::all_of(vals, [&](int64_t r) {
          return r >= 0 && r < static_cast<int64_t>(vals.size());
        });
      } else if (auto a = dyn_cast<ArrayAttr>(v)) {
        ok = !a.empty() && llvm::all_of(a, [&](Attribute item) {
          auto i = dyn_cast<IntegerAttr>(item);
          return i && IsNumber(i) && i.getInt() >= 0 &&
                 i.getInt() < static_cast<int64_t>(a.size());
        });
      }
    } else if (k == "groups") {
      if (auto outer = dyn_cast<ArrayAttr>(v); outer && !outer.empty()) {
        size_t group_size = 0;
        llvm::SmallVector<int64_t> flat;
        ok = true;
        for (auto [gi, item] : llvm::enumerate(outer)) {
          llvm::SmallVector<int64_t> members;
          if (auto dense = dyn_cast<DenseI64ArrayAttr>(item)) {
            llvm::append_range(members, dense.asArrayRef());
          } else if (auto inner = dyn_cast<ArrayAttr>(item)) {
            for (Attribute elem : inner) {
              auto i = dyn_cast<IntegerAttr>(elem);
              if (!i || !IsNumber(i)) {
                ok = false;
                break;
              }
              members.push_back(i.getInt());
            }
          } else {
            ok = false;
          }
          if (!ok || members.empty() ||
              (gi > 0 && members.size() != group_size)) {
            ok = false;
            break;
          }
          group_size = members.size();
          llvm::append_range(flat, members);
        }
        if (ok) {
          llvm::SmallVector<bool> seen(flat.size(), false);
          for (int64_t chip : flat) {
            if (chip < 0 || chip >= static_cast<int64_t>(flat.size()) ||
                seen[chip]) {
              ok = false;
              break;
            }
            seen[chip] = true;
          }
        }
      }
    } else if (k == "reduce_op") {
      auto s = dyn_cast<StringAttr>(v);
      ok = s && llvm::is_contained(
                    {"sum", "max", "min", "and", "or", "xor", "bit_and",
                     "bit_or", "bit_xor"},
                    s.getValue());
    } else if (k == "dma_engine") {
      auto s = dyn_cast<StringAttr>(v);
      ok = s && llvm::is_contained({"tdma", "pdma"}, s.getValue());
    } else if (k == "partial_sum_policy") {
      if (auto d = dyn_cast<DictionaryAttr>(v)) {
        if (failed(VerifyKeys(e, d, {"axis", "size"})))
          return failure();
        auto size = d.getAs<IntegerAttr>("size");
        ok = IsAxis(d.get("axis")) && size && IsNumber(size) &&
             size.getInt() > 0;
      }
    } else if (k == "table_dram_layout") {
      ok = isa<TypeAttr>(v) && isa<MappedType>(cast<TypeAttr>(v).getValue());
    } else if (k == "oob") {
      auto s = dyn_cast<StringAttr>(v);
      ok = s && s.getValue() == "drop";
    } else {
      ok = IsExpression(v);
    }
    if (!ok)
      return e() << "invalid field " << k;
  }
  for (auto k : fields) {
    bool required = llvm::is_contained(
                        {"axis", "source_axis", "destination_axis",
                         "reduction_axis", "scatter_axis", "src", "offset",
                         "end", "expr"},
                        k) ||
                    (k == "value" && n == "full");
    if (required && !options.get(k))
      return e() << "missing required field " << k;
  }
  if (n == "vector") {
    if (static_cast<bool>(options.get("values")) ==
        static_cast<bool>(options.get("raw_values")))
      return e() << "vector requires exactly one of values or raw_values";
    if (auto raw = options.getAs<DenseElementsAttr>("raw_values")) {
      auto out = dyn_cast<LogicalType>(op->getResult(0).getType());
      if (!out || raw.getElementType() != out.getElementType())
        return e() << "raw_values element type must match result";
    }
  }
  if (n == "as_logical" && (!isa<MappedType>(op->getOperand(0).getType()) ||
                            !isa<LogicalType>(op->getResult(0).getType())))
    return e() << "as_logical requires storage -> logical";
  if (n == "as_dram" && (!isa<LogicalType>(op->getOperand(0).getType()) ||
                         !isa<MappedType>(op->getResult(0).getType())))
    return e() << "as_dram requires logical -> mapped";
  if (n == "index_read" || n == "index_write") {
    if (!LoopIndex(op->getOperand(1)))
      return e() << "requires the index of an enclosing loop";
    auto table = dyn_cast<LogicalType>(op->getOperand(0).getType());
    auto slice = dyn_cast<LogicalType>(
        (n == "index_read" ? op->getResult(0) : op->getOperand(2)).getType());
    if (!table || !slice || table.getAxes().empty() ||
        table.getElementType() != slice.getElementType() ||
        table.getAxes().getValue().drop_front() != slice.getAxes().getValue())
      return e() << "slice must be the table without its outermost axis";
    if (n == "index_write" &&
        (op->getResult(0).getType() != table || !op->getOperand(0).hasOneUse()))
      return e() << "writes in place: the table must have no other use";
  }
  if (n == "copy" &&
      (!isa<BlockArgument>(op->getOperand(1)) ||
       op->getOperand(0).getType() != op->getOperand(1).getType()))
    return e() << "copies a value into a kernel input of its type";
  if ((n == "reduce_max_i32" || n == "sym_expr") &&
      !ScalarI32(op->getResult(0).getType()))
    return e() << "requires a scalar i32 result";
  if (n == "sym_expr") {
    for (Value v : op->getOperands())
      if (!ScalarI32(v.getType()))
        return e() << "requires scalar i32 operands";
    llvm::SmallVector<Attribute> pending{options.get("expr")};
    while (!pending.empty()) {
      auto x = dyn_cast<ExprAttr>(pending.pop_back_val());
      if (!x)
        continue;
      if (x.getKind() == "arg") {
        if (cast<IntegerAttr>(x.getArgs()[0]).getInt() >= op->getNumOperands())
          return e() << "expression operand out of range";
        continue;
      }
      pending.append(x.getArgs().begin(), x.getArgs().end());
    }
  }
  return success();
}

static LogicalResult VerifyReduction(Operation *op, DictionaryAttr options) {
  if (failed(VerifyGraph(op, options)))
    return failure();
  Attribute scatter = options.get("scatter_axis");
  auto input = dyn_cast<LogicalType>(op->getOperand(0).getType());
  auto output = dyn_cast<LogicalType>(op->getResult(0).getType());
  if (!input || !output || input.getElementType() != output.getElementType())
    return op->emitOpError() << (scatter ? "reduce_scatter" : "all_reduce")
                             << " requires matching logical element types";
  Attribute reduction = options.get(scatter ? "reduction_axis" : "axis");
  const bool grouped = static_cast<bool>(options.get("groups"));
  if (grouped) {
    if (llvm::count(input.getAxes(), reduction) != 1)
      return op->emitOpError()
             << (scatter ? "subgroup reduce_scatter" : "subgroup all_reduce")
             << " requires its reduction axis to appear once in the input";
    if (!scatter) {
      if (output.getAxes().size() != input.getAxes().size())
        return op->emitOpError(
            "subgroup all_reduce output rank must match input rank");
      size_t pos =
          llvm::find(input.getAxes(), reduction) - input.getAxes().begin();
      for (size_t i = 0; i < input.getAxes().size(); ++i)
        if (i != pos && output.getAxes()[i] != input.getAxes()[i])
          return op->emitOpError(
              "subgroup all_reduce may only rename its chip axis");
    } else {
      llvm::SmallVector<Attribute> remaining;
      for (Attribute axis : input.getAxes())
        if (axis != reduction)
          remaining.push_back(axis);
      if (scatter == reduction || output.getAxes().size() != remaining.size() ||
          llvm::count(output.getAxes(), scatter) != 1)
        return op->emitOpError(
            "subgroup reduce_scatter must remove its reduction axis and keep "
            "its scatter axis in the output");
      size_t scat_pos =
          llvm::find(output.getAxes(), scatter) - output.getAxes().begin();
      for (size_t i = 0; i < remaining.size(); ++i)
        if (i != scat_pos && output.getAxes()[i] != remaining[i])
          return op->emitOpError(
              "subgroup reduce_scatter may only rename its chip scatter axis");
    }
  } else {
    llvm::SmallVector<Attribute> remaining;
    for (Attribute axis : input.getAxes())
      if (axis != reduction)
        remaining.push_back(axis);
    if (llvm::count(input.getAxes(), reduction) != 1 ||
        (scatter && (scatter == reduction ||
                     llvm::count(input.getAxes(), scatter) != 1)) ||
        output.getAxes().getValue() != ArrayRef<Attribute>(remaining))
      return op->emitOpError(
          scatter
              ? "reduce_scatter requires distinct reduction/scatter axes and "
                "must remove only the reduction axis"
              : "all_reduce must remove exactly its reduction axis from the "
                "input");
  }
  if (scatter) {
    if (auto policy = options.getAs<DictionaryAttr>("partial_sum_policy"))
      if (!llvm::is_contained(input.getAxes(), policy.get("axis")))
        return op->emitOpError(
            "partial_sum_policy axis must be present in the input");
  }
  return success();
}

LogicalResult KernelOp::verify() {
  if (getBody().empty() || getBody().front().empty() ||
      getBody().front().getNumArguments())
    return emitOpError("requires one body without block arguments");
  auto write = dyn_cast<WriteOp>(getBody().front().getTerminator());
  if (!write)
    return emitOpError("requires tcl.write terminator");
  for (auto input : getInputs())
    if (!Tensor(input.getType()))
      return emitOpError("requires native tensor inputs");
  for (Operation &op : getBody().front()) {
    if (!isa<ReadOp, DpeOp, VeOp, VeReduceOp, VeSelectOp, FilterCompactionOp,
             WriteOp>(op) &&
        op.getName().getStringRef() != "arith.constant")
      return emitOpError("unsupported kernel instruction ") << op.getName();
  }
  WalkResult captured = getBody().walk([&](Operation *op) {
    for (Value v : op->getOperands()) {
      if (getBody().isAncestor(v.getParentRegion()))
        continue;
      if (!isa<ReadOp>(op) || !llvm::is_contained(getInputs(), v)) {
        op->emitOpError(
            "external values must be explicit kernel inputs consumed by read");
        return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });
  if (captured.wasInterrupted())
    return failure();
  return success();
}
LogicalResult ReadOp::verify() {
  if (failed(InKernel(*this)))
    return failure();
  if (getInputs().empty() ||
      !llvm::all_of(getInputs(), [](Value v) { return Tensor(v.getType()); }))
    return emitOpError("requires tensor inputs");
  if (getOptions())
    for (auto k : {"subtraction", "table_lookup"})
      if (auto a = getOptions()->getFields().getAs<IntegerAttr>(k);
          a && a.getInt() >= getInputs().size())
        return emitOpError("auxiliary read operand index out of bounds");
  if (auto input = dyn_cast<LogicalType>(getInputs()[0].getType())) {
    SmallVector<Attribute> axes(input.getAxes().begin(), input.getAxes().end());
    Type element = input.getElementType();
    if (getOptions()) {
      auto fields = getOptions()->getFields();
      if (auto table = fields.getAs<IntegerAttr>("table_lookup")) {
        auto t = dyn_cast<LogicalType>(getInputs()[table.getInt()].getType());
        if (!t || t.getAxes().size() != 1)
          return emitOpError("lookup table must be a one-axis logical tensor");
        auto paired = fields.getAs<BoolAttr>("paired_nibble");
        if (paired && paired.getValue()) {
          Type key_elem = input.getElementType();
          if (!isa<Float4E2M1FNType>(key_elem) && !key_elem.isInteger(4))
            return emitOpError(
                "paired_nibble lookup requires a 4-bit key tensor (f4_e2 or i4)");
          Type tv;
          if (auto tv_attr = fields.getAs<TypeAttr>("table_value_type")) {
            tv = tv_attr.getValue();
          } else if (fields.get("typecast_to")) {
            return emitOpError(
                "paired_nibble with typecast_to requires table_value_type");
          } else {
            tv = getOutput().getType().getElementType();
          }
          unsigned tv_bits = 0;
          if (isa<Float8E4M3FNType, Float8E5M2Type>(tv) ||
              tv.isSignlessInteger(8) || tv.isUnsignedInteger(8))
            tv_bits = 8;
          else if (tv.isBF16() || tv.isF16() || tv.isSignlessInteger(16))
            tv_bits = 16;
          else
            return emitOpError(
                "paired_nibble value type must be 8-bit or 16-bit");
          Type tbl_elem = t.getElementType();
          bool ok_tbl = (tv_bits == 8 && tbl_elem.isSignlessInteger(16)) ||
                        (tv_bits == 16 && tbl_elem.isSignlessInteger(32));
          if (!ok_tbl)
            return emitOpError(
                "paired_nibble lookup table must be i16 (for 8-bit values) or "
                "i32 (for 16-bit values)");
          element = tv;
        } else {
          element = t.getElementType();
        }
      }
      if (auto cast = fields.getAs<TypeAttr>("typecast_to"))
        element = cast.getValue();
      if (auto pads = fields.getAs<DictionaryAttr>("pad"))
        for (auto pad : pads)
          if (!llvm::is_contained(axes,
                                  SymbolAttr::get(getContext(), pad.getName())))
            return emitOpError("padding axis missing from input");
      // A slide replaces its axis with the frame and window axes (matching
      // FuriosaCompiler `reads.zig` and `c_api_dfg.zig`).
      if (auto slides = fields.getAs<DictionaryAttr>("slide"))
        for (auto slide : slides) {
          auto it =
              llvm::find(axes, SymbolAttr::get(getContext(), slide.getName()));
          if (it == axes.end())
            return emitOpError("slide axis missing from input");
          auto spec = cast<DictionaryAttr>(slide.getValue());
          *it = spec.get("frame_axis");
          axes.insert(it + 1, spec.get("window_axis"));
        }
      if (auto broadcast = fields.getAs<ArrayAttr>("broadcast_to")) {
        for (auto axis : axes)
          if (!llvm::is_contained(broadcast, axis))
            return emitOpError("broadcast must retain all read axes");
        axes.assign(broadcast.begin(), broadcast.end());
      }
    }
    if (getOutput().getType().getAxes().getValue() !=
            ArrayRef<Attribute>(axes) ||
        getOutput().getType().getElementType() != element)
      return emitOpError("read result disagrees with its modifiers");
  }
  return success();
}
LogicalResult DpeOp::verify() {
  if (failed(InKernel(*this)))
    return failure();
  auto out = getOutput().getType();
  if (!out.getElementType().isF32() &&
      !out.getElementType().isSignlessInteger(32))
    return emitOpError("DPE accumulators require f32 or i32");
  if (auto mode = getReduceMode()) {
    if (*mode != "Add" && *mode != "Max")
      return emitOpError("DPE reduce_mode must be \"Add\" or \"Max\"");
  }
  for (auto axis : out.getAxes())
    if (!llvm::is_contained(getLhs().getType().getAxes(), axis) &&
        !llvm::is_contained(getRhs().getType().getAxes(), axis))
      return emitOpError("DPE result axis missing from both inputs");
  return success();
}
LogicalResult VeOp::verify() {
  if (failed(InKernel(*this)))
    return failure();
  unsigned arity = 1;
  for (auto spec : VeInstructions())
    if (spec.name == getOpcode().getValue())
      arity = spec.arity;
  if (getInputs().size() != arity)
    return emitOpError("incorrect VE operand count");
  llvm::SmallDenseSet<Attribute, 8> axes;
  for (Value v : getInputs()) {
    if (auto type = dyn_cast<LogicalType>(v.getType())) {
      for (auto a : type.getAxes())
        axes.insert(a);
    } else if (!isa<IntegerType, FloatType>(v.getType()) ||
               !matchPattern(v, m_Constant()))
      return emitOpError("VE scalar operands must be constants");
  }
  auto out = getOutput().getType();
  if (axes.size() != out.getAxes().size() ||
      !llvm::all_of(out.getAxes(),
                    [&](Attribute a) { return axes.contains(a); }))
    return emitOpError("VE output axes must be the union of operand axes");
  auto code = getOpcode().getValue();
  llvm::StringRef spelling = code;
  for (auto spec : VeInstructions())
    if (spec.name == code)
      spelling = spec.spelling;
  bool fp = spelling.starts_with("to_f") || spelling == "as_f" ||
            spelling.ends_with("_f") ||
            llvm::is_contained({"+", "-", "*", "/", "exp", "neg_exp", "sqrt",
                                "tanh", "sigmoid", "erf", "log", "sin", "cos"},
                               spelling);
  if (fp ? !out.getElementType().isF32()
         : !out.getElementType().isSignlessInteger(32))
    return emitOpError("VE registers produce f32 or i32 according to opcode");
  return success();
}
LogicalResult VeReduceOp::verify() {
  if (failed(InKernel(*this)) ||
      failed(VerifyAxes([&] { return emitOpError(); }, getAxes())))
    return failure();
  // A cumulative sum runs along its axes and keeps them (i32 or f32).
  if (getMode().getValue() == "Cumsum") {
    Type elem = getInput().getType().getElementType();
    if (getAxes().empty() ||
        getInput().getType().getAxes() != getOutput().getType().getAxes() ||
        !llvm::all_of(getAxes(),
                      [&](Attribute a) {
                        return llvm::is_contained(
                            getInput().getType().getAxes(), a);
                      }) ||
        (!elem.isInteger(32) && !elem.isF32()) ||
        getOutput().getType().getElementType() != elem)
      return emitOpError(
          "cumsum keeps the axes and type of an i32 or f32 value");
    return success();
  }
  llvm::SmallVector<Attribute> remaining;
  for (Attribute a : getInput().getType().getAxes())
    if (!llvm::is_contained(getAxes(), a))
      remaining.push_back(a);
  if (getAxes().empty() ||
      remaining.size() + getAxes().size() !=
          getInput().getType().getAxes().size() ||
      remaining != getOutput().getType().getAxes().getValue())
    return emitOpError("reduction result must remove exactly the reduced axes");
  return success();
}

LogicalResult VeSelectOp::verify() {
  if (failed(InKernel(*this)) || !IsNumber(getThreshold()))
    return emitOpError("requires kernel and numeric threshold");
  llvm::SmallDenseSet<Attribute, 8> axes;
  for (Value v :
       SmallVector<Value>{getCondition(), getTrueValue(), getFalseValue()}) {
    if (auto t = dyn_cast<LogicalType>(v.getType())) {
      for (auto a : t.getAxes())
        axes.insert(a);
    } else if (!matchPattern(v, m_Constant()))
      return emitOpError("scalar branches require constants");
  }
  auto output = getOutput().getType().getAxes();
  if (axes.size() != output.size() ||
      !llvm::all_of(output, [&](Attribute a) { return axes.contains(a); }))
    return emitOpError("select output axes must cover its operands");
  return success();
}

LogicalResult FilterCompactionOp::verify() {
  if (failed(InKernel(*this)) ||
      failed(VerifyAxes([&] { return emitOpError(); }, getAxes())))
    return failure();
  auto size = dyn_cast<IntegerAttr>(getMaxSize());
  if (!IsNumber(getThreshold()) ||
      (!IsAxis(getMaxSize()) && !(size && size.getInt() > 0)) ||
      getAxes().empty())
    return emitOpError(
        "requires numeric threshold, positive maximum size, and axes");
  if (getInput().getType().getAxes() != getCondition().getType().getAxes() ||
      getInput().getType().getElementType() !=
          getOutput().getType().getElementType() ||
      !llvm::all_of(getAxes(), [&](Attribute axis) {
        return llvm::is_contained(getInput().getType().getAxes(), axis);
      }))
    return emitOpError("incompatible compaction input, condition, or axes");
  if (!llvm::all_of(getOutput().getUsers(),
                    [](Operation *op) { return isa<WriteOp>(op); }))
    return emitOpError(
        "filter_compaction must be the final kernel instruction");
  return success();
}

LogicalResult WriteOp::verify() {
  auto kernel = dyn_cast<KernelOp>((*this)->getParentOp());
  if (!kernel)
    return emitOpError("requires a kernel parent");
  auto in = getInput().getType(), out = kernel.getOutput().getType();
  if (in.getAxes().size() != out.getAxes().size())
    return emitOpError("write must preserve the axis set");
  for (auto a : in.getAxes())
    if (!llvm::is_contained(out.getAxes(), a))
      return emitOpError("write must preserve the axis set");
  // TCL write.to implicitly consumes the preceding instruction.
  auto previous = (*this)->getPrevNode();
  while (previous && previous->getName().getStringRef() == "arith.constant")
    previous = previous->getPrevNode();
  if (getInput().getDefiningOp() != previous)
    return emitOpError(
        "write must consume the immediately preceding instruction");
  return success();
}

LogicalResult GraphGatherOp::verify() {
  return VerifyGraph(*this, getOptions());
}
LogicalResult GraphAllGatherOp::verify() {
  if (failed(VerifyGraph(*this, getOptions())))
    return failure();
  auto input = dyn_cast<LogicalType>(getInputs()[0].getType());
  auto output = dyn_cast<LogicalType>(getOutputs()[0].getType());
  const bool grouped = static_cast<bool>(getOptions().get("groups"));
  Attribute gather_axis = getOptions().get("gather_axis");
  if (!grouped) {
    if (gather_axis)
      return emitOpError("gather_axis is only valid when groups is specified");
    if (!input || !output || input != output)
      return emitOpError("all_gather requires matching logical tensor types");
    if (!llvm::is_contained(input.getAxes(), getOptions().get("axis")))
      return emitOpError("collective axis must be present in the input");
    return success();
  }
  if (!input || !output || input.getElementType() != output.getElementType() ||
      output.getAxes().size() != input.getAxes().size() + 1)
    return emitOpError(
        "subgroup all_gather requires matching logical element types and "
        "output rank = input rank + 1");
  Attribute chip = getOptions().get("axis");
  if (llvm::count(input.getAxes(), chip) != 1)
    return emitOpError("collective axis must appear once in the input");
  size_t c_pos = llvm::find(input.getAxes(), chip) - input.getAxes().begin();
  size_t g_pos = 0;
  if (gather_axis) {
    if (llvm::count(output.getAxes(), gather_axis) != 1)
      return emitOpError("gather_axis must appear once in the output");
    g_pos =
        llvm::find(output.getAxes(), gather_axis) - output.getAxes().begin();
  } else {
    std::optional<size_t> found;
    for (auto [idx, axis] : llvm::enumerate(output.getAxes())) {
      if (!llvm::is_contained(input.getAxes(), axis)) {
        if (found)
          return emitOpError(
              "subgroup all_gather requires gather_axis when multiple output "
              "axes are not in the input");
        found = idx;
      }
    }
    if (!found)
      return emitOpError(
          "subgroup all_gather could not infer gather_axis from output axes");
    g_pos = *found;
  }
  llvm::SmallVector<Attribute> stripped;
  for (auto [idx, axis] : llvm::enumerate(output.getAxes()))
    if (idx != g_pos)
      stripped.push_back(axis);
  for (size_t i = 0; i < input.getAxes().size(); ++i)
    if (i != c_pos && stripped[i] != input.getAxes()[i])
      return emitOpError(
          "subgroup all_gather may only insert gather_axis and rename its chip "
          "axis");
  return success();
}
LogicalResult GraphAllToAllOp::verify() {
  if (failed(VerifyGraph(*this, getOptions())))
    return failure();
  auto input = dyn_cast<LogicalType>(getInputs()[0].getType());
  auto output = dyn_cast<LogicalType>(getOutputs()[0].getType());
  Attribute source = getOptions().get("source_axis");
  Attribute destination = getOptions().get("destination_axis");
  if (!getOptions().get("groups")) {
    if (!input || !output || input != output)
      return emitOpError("all_to_all requires matching logical tensor types");
    if (source == destination || !llvm::is_contained(input.getAxes(), source) ||
        !llvm::is_contained(input.getAxes(), destination))
      return emitOpError(
          "all_to_all requires distinct source and destination axes "
          "present in the input");
    return success();
  }
  if (!input || !output || input.getElementType() != output.getElementType() ||
      output.getAxes().size() != input.getAxes().size())
    return emitOpError(
        "subgroup all_to_all requires matching logical element types and rank");
  if (llvm::count(input.getAxes(), source) != 1 ||
      llvm::count(output.getAxes(), destination) != 1)
    return emitOpError(
        "subgroup all_to_all requires source_axis in the input and "
        "destination_axis in the output");
  size_t from_pos =
      llvm::find(input.getAxes(), source) - input.getAxes().begin();
  size_t to_pos =
      llvm::find(output.getAxes(), destination) - output.getAxes().begin();
  if (from_pos == to_pos)
    return emitOpError(
        "subgroup all_to_all requires distinct source and destination axis "
        "positions");
  for (size_t i = 0; i < input.getAxes().size(); ++i)
    if (i != from_pos && i != to_pos &&
        output.getAxes()[i] != input.getAxes()[i])
      return emitOpError(
          "subgroup all_to_all may only rename its chip and peer axes");
  return success();
}
LogicalResult GraphChipShuffleOp::verify() {
  if (failed(VerifyGraph(*this, getOptions())))
    return failure();
  auto input = dyn_cast<LogicalType>(getInputs()[0].getType());
  auto output = dyn_cast<LogicalType>(getOutputs()[0].getType());
  if (!input || !output || input.getElementType() != output.getElementType() ||
      input.getAxes().size() != output.getAxes().size())
    return emitOpError(
        "chip_shuffle requires matching logical element type and rank");
  Attribute chip = getOptions().get("axis");
  auto it = llvm::find(input.getAxes(), chip);
  if (it == input.getAxes().end())
    return emitOpError("chip_shuffle axis must be present in the input");
  size_t pos = it - input.getAxes().begin();
  for (size_t i = 0; i < input.getAxes().size(); ++i)
    if (i != pos && input.getAxes()[i] != output.getAxes()[i])
      return emitOpError("chip_shuffle may only rename its chip axis");
  return success();
}
LogicalResult GraphAllReduceOp::verify() {
  return VerifyReduction(*this, getOptions());
}
LogicalResult GraphReduceScatterOp::verify() {
  return VerifyReduction(*this, getOptions());
}
LogicalResult GraphScatterOp::verify() {
  return VerifyGraph(*this, getOptions());
}
LogicalResult GraphReshapeOp::verify() {
  return VerifyGraph(*this, getOptions());
}
LogicalResult GraphTransmuteOp::verify() {
  if (failed(VerifyGraph(*this, getOptions())))
    return failure();
  auto input = dyn_cast<LogicalType>(getInputs()[0].getType());
  auto output = dyn_cast<LogicalType>(getOutputs()[0].getType());
  if (!input || !output)
    return success();
  auto storage_bits = [](Type t) -> unsigned {
    return t.isInteger(1) ? 8 : t.getIntOrFloatBitWidth();
  };
  unsigned in_bits = storage_bits(input.getElementType());
  unsigned out_bits = storage_bits(output.getElementType());
  if (in_bits == out_bits) {
    if (input.getAxes().size() != output.getAxes().size())
      return emitOpError(
          "same-width transmute requires matching input and output rank");
    return success();
  }
  auto width_changing_elem = [](Type t) {
    return t.getIntOrFloatBitWidth() >= 8 || isa<Float4E2M1FNType>(t);
  };
  unsigned wide = std::max(in_bits, out_bits);
  unsigned narrow = std::min(in_bits, out_bits);
  if (!width_changing_elem(input.getElementType()) ||
      !width_changing_elem(output.getElementType()) || wide % narrow != 0 ||
      input.getAxes().empty() ||
      input.getAxes().size() != output.getAxes().size() ||
      input.getAxes().getValue().drop_back() !=
          output.getAxes().getValue().drop_back())
    return emitOpError(
        "width-changing transmute requires byte-addressed or f4E2M1FN types "
        "with exact bit-width ratio and matching outer axes");
  return success();
}

LogicalResult GraphConcatOp::verify() {
  return VerifyGraph(*this, getOptions());
}

LogicalResult GraphSliceOp::verify() {
  return VerifyGraph(*this, getOptions());
}
LogicalResult GraphPadOp::verify() {
  if (failed(VerifyGraph(*this, getOptions())))
    return failure();
  auto input = dyn_cast<LogicalType>(getInputs()[0].getType());
  auto output = dyn_cast<LogicalType>(getOutputs()[0].getType());
  if (!input || !output ||
      input.getElementType() != output.getElementType() ||
      input.getAxes().empty() ||
      input.getAxes().size() != output.getAxes().size())
    return emitOpError(
        "pad requires matching nonempty logical rank and element type");
  size_t diff = 0;
  for (auto [in_axis, out_axis] :
       llvm::zip(input.getAxes(), output.getAxes()))
    if (in_axis != out_axis)
      ++diff;
  if (diff > 1)
    return emitOpError("pad may change at most one axis symbol");
  return success();
}
LogicalResult GraphArangeOp::verify() {
  return VerifyGraph(*this, getOptions());
}
LogicalResult GraphVectorOp::verify() {
  return VerifyGraph(*this, getOptions());
}

LogicalResult GraphAsLogicalOp::verify() {
  return VerifyGraph(*this, getOptions());
}
LogicalResult GraphAsDramOp::verify() {
  return VerifyGraph(*this, getOptions());
}
LogicalResult GraphCopyOp::verify() { return VerifyGraph(*this, getOptions()); }
LogicalResult GraphIndexReadOp::verify() {
  return VerifyGraph(*this, getOptions());
}
LogicalResult GraphIndexWriteOp::verify() {
  return VerifyGraph(*this, getOptions());
}
LogicalResult GraphScratchpadOp::verify() {
  return VerifyGraph(*this, getOptions());
}
LogicalResult GraphFullOp::verify() { return VerifyGraph(*this, getOptions()); }
LogicalResult GraphReduceMaxI32Op::verify() {
  return VerifyGraph(*this, getOptions());
}
LogicalResult GraphSymExprOp::verify() {
  return VerifyGraph(*this, getOptions());
}
LogicalResult GraphForOp::verify() {
  if (!getLimit() && !getBound())
    return emitOpError("requires a limit tensor, a bound, or both");
  if (getLimit() && !ScalarI32(getLimit().getType()))
    return emitOpError("limit must be a scalar i32 tensor");
  if (auto bound = getBoundAttr()) {
    auto n = dyn_cast<IntegerAttr>(bound);
    if (!IsAxis(bound) && !(n && IsNumber(n) && n.getInt() > 0))
      return emitOpError("bound must be a positive integer or an axis");
  }
  Block &body = getBody().front();
  if (body.getNumArguments() != getInits().size() + 1 ||
      !ScalarI32(body.getArgument(0).getType()))
    return emitOpError("requires a scalar i32 index and one accumulator each");
  auto yield = dyn_cast<GraphYieldOp>(body.getTerminator());
  if (!yield)
    return emitOpError("requires a tcl.graph.yield terminator");
  if (getOutputs().size() != getInits().size() ||
      yield.getValues().size() != getInits().size())
    return emitOpError("requires one result and one yield per accumulator");
  for (auto [i, init] : llvm::enumerate(getInits())) {
    Type t = init.getType();
    if (!Tensor(t) || body.getArgument(i + 1).getType() != t ||
        getOutputs()[i].getType() != t || yield.getValues()[i].getType() != t)
      return emitOpError("accumulator ") << i << " changes type";
  }
  return success();
}

} // namespace xla::furiosa::tcl
