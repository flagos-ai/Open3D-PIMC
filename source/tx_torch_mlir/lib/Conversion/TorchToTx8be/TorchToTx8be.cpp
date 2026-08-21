//===----------------------------------------------------------------------===//
// Copyright (c) 2026 TsingMicro Technologies Co., Ltd. 
// SPDX-License-Identifier: Apache-2.0
//===----------------------------------------------------------------------===//
#include "torch-mlir/Conversion/TorchToTx8be/TorchToTx8be.h"

#include <cmath>
#include <iostream>
#include <numeric>
#include <optional>
#include <random>

#include "../PassDetail.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Format.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectResourceBlobManager.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Transforms/DialectConversion.h"
#include "torch-mlir/Conversion/TorchToTx8be/BackendTypeConversion.h"
#include "torch-mlir/Dialect/Torch/IR/TorchDialect.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/IR/TorchTypes.h"
#include "torch-mlir/Dialect/Torch/Utils/Utils.h"
#include "torch-mlir/Dialect/TorchConversion/IR/TorchConversionOps.h"
#include "torch-mlir/Dialect/Tx8be/IR/Tx8beDialect.h"

using namespace mlir;
using namespace mlir::torch;
using namespace mlir::torch::Torch;

namespace {
static std::atomic<uint64_t> gDenseResourceBlobUniqId{0};
// This defines a template to construct ops whose legalizations are
// specialized.
template <typename AtenOpT>
class ConvertAtenOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override;
};

//
std::string getLayoutMode(RankedTensorType &rankedTy) { return rankedTy.getRank() > 2 ? "NTensor" : "Tensor"; }

// torch.vtensor.literal ops are converted to tx8be.Constant .
template <>
LogicalResult ConvertAtenOp<ValueTensorLiteralOp>::matchAndRewrite(ValueTensorLiteralOp op, OpAdaptor adaptor,
                                                                   ConversionPatternRewriter &rewriter) const {

  auto outputTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
  auto elements = dyn_cast<ElementsAttr>(op.getValueAttr());

  std::vector<NamedAttribute> attrs_2;
  attrs_2.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
  attrs_2.push_back(rewriter.getNamedAttr("values", elements));

  rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::ConstantOp>(op, outputTy, ValueRange{}, attrs_2);

  return success();
}

// torch.constant.int ops are converted to tx8be.Constant .
// template <>
// LogicalResult ConvertAtenOp<ConstantIntOp>::matchAndRewrite(
//     ConstantIntOp op, OpAdaptor adaptor,
//     ConversionPatternRewriter &rewriter) const {

//   std::vector<int64_t> shape = {1};
//   mlir::Type elemTy = rewriter.getIntegerType(64);
//   auto outputTy =
//       mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(shape), elemTy);

//   auto elements =
//       mlir::DenseElementsAttr::get(outputTy, llvm::ArrayRef(op.getValue()));

//   std::vector<NamedAttribute> attrs_2;
//   attrs_2.push_back(
//       rewriter.getNamedAttr("layout_str",
//       rewriter.getStringAttr("Unknown")));
//   attrs_2.push_back(rewriter.getNamedAttr("values", elements));

//   rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::ConstantOp>(
//       op, outputTy, ValueRange{}, attrs_2);

//   return success();
// }

// torch.constant.float ops are converted to tx8be.Constant .
// template <>
// LogicalResult ConvertAtenOp<ConstantFloatOp>::matchAndRewrite(
//     ConstantFloatOp op, OpAdaptor adaptor,
//     ConversionPatternRewriter &rewriter) const {

//   std::vector<int64_t> shape = {1};
//   mlir::Type elemTy = rewriter.getF32Type();
//   auto outputTy =
//       mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(shape), elemTy);

//   // a risk of accuracy loss
//   float cst = op.getValue().convertToFloat();

//   auto elements =
//       mlir::DenseElementsAttr::get(outputTy, llvm::ArrayRef<float>(cst));

//   std::vector<NamedAttribute> attrs_2;
//   attrs_2.push_back(
//       rewriter.getNamedAttr("layout_str",
//       rewriter.getStringAttr("Unknown")));
//   attrs_2.push_back(rewriter.getNamedAttr("values", elements));

//   rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::ConstantOp>(
//       op, outputTy, ValueRange{}, attrs_2);

//   return success();
// }

// torch.constant.bool ops are converted to tx8be.Constant .
// template <>
// LogicalResult ConvertAtenOp<ConstantBoolOp>::matchAndRewrite(
//     ConstantBoolOp op, OpAdaptor adaptor,
//     ConversionPatternRewriter &rewriter) const {

//   std::vector<int64_t> shape = {1};
//   auto outputTy = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(shape),
//                                               rewriter.getI1Type());

//   auto elements =
//       mlir::DenseElementsAttr::get(outputTy, llvm::ArrayRef(op.getValue()));

//   std::vector<NamedAttribute> attrs_2;
//   attrs_2.push_back(
//       rewriter.getNamedAttr("layout_str",
//       rewriter.getStringAttr("Unknown")));
//   attrs_2.push_back(rewriter.getNamedAttr("values", elements));

//   rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::ConstantOp>(
//       op, outputTy, ValueRange{}, attrs_2);

//   return success();
// }

// Torch ConstantNone are converted to tx8be.NoneOp .
// template <>
// LogicalResult ConvertAtenOp<ConstantNoneOp>::matchAndRewrite(
//     ConstantNoneOp op, OpAdaptor adaptor,
//     ConversionPatternRewriter &rewriter) const {

//   rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::NoneOp>(op);

//   return success();
// }

// Perform the basic n-dim matmul operation encompassing the handling of
// broadcasting and dynamic shape propagation.
// All PyTorch ops that leverage matrix multiplication will derive this and
// implement their specialized input processing (e.g transpose), and output
// processing, e.g. GEMM or fully connected bias handling.
template <typename AtenOpT>
class ConvertAtenMatmulBaseOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  // Each variant must implement corresponding parameter parsing options.
  // Maintain separate input read functions for each variant because it is not
  // necessarily true with all variants that the first two operands are the lhs
  // and rhs.
  virtual LogicalResult readMatMulInputs(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter, Value &lhs,
                                         Value &rhs) const {
    return rewriter.notifyMatchFailure(op, "Unimplemented matrix multiplication variant input parsing function");
  }
  LogicalResult performMatmul(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter, Value &lhs,
                              Value &rhs, Value &output) const {

    return success();
  }
  // The default version just reads two inputs, computes output and returns it.
  // Other versions may add a bias, apply GEMM-style alpha/beta scaling etc.
  virtual LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const {
    Value input, other;
    if (failed(readMatMulInputs(op, adaptor, rewriter, input, other)))
      return rewriter.notifyMatchFailure(op, "Failed to read matmul inputs");

    rewriter.setInsertionPoint(op);
    auto biasOp = rewriter.create<tx8be_mlir::tx8be::NoneOp>(op.getLoc());

    rewriter.setInsertionPoint(op);
    auto psumOp = rewriter.create<tx8be_mlir::tx8be::NoneOp>(op.getLoc());

    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));
    auto op_mode = tx8be_mlir::tx8be::GemmMode::Normal;
    llvm::SmallVector<mlir::NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    attrs.push_back(rewriter.getNamedAttr("transL", rewriter.getBoolAttr(false)));
    attrs.push_back(rewriter.getNamedAttr("transR", rewriter.getBoolAttr(false)));
    attrs.push_back(rewriter.getNamedAttr("sparse_en", rewriter.getBoolAttr(false)));
    attrs.push_back(
        rewriter.getNamedAttr("op_mode", tx8be_mlir::tx8be::GemmModeAttr::get(rewriter.getContext(), op_mode)));
    attrs.push_back(rewriter.getNamedAttr("scale_group_size", rewriter.getI64IntegerAttr(0)));

    auto lhsTy = cast<RankedTensorType>(input.getType());
    auto rhsTy = cast<RankedTensorType>(other.getType());
    auto lhsType = lhsTy.getElementType();
    auto rhsType = rhsTy.getElementType();
    if (lhsType.isF32() && rhsType.isF32()) {
      Operation *inputOp = input.getDefiningOp();
      Operation *weightOp = other.getDefiningOp();
      if (inputOp && weightOp) {
        if (isa<tx8be_mlir::tx8be::ConvertOp>(inputOp) && isa<tx8be_mlir::tx8be::ConvertOp>(weightOp)) {
          Value inputVal = inputOp->getOperand(0);
          Value weightVal = weightOp->getOperand(0);
          rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::GemmOp>(
              op, outputTy, mlir::ValueRange{inputVal, weightVal, psumOp.getResult(), biasOp}, attrs);
          rewriter.eraseOp(inputOp);
          rewriter.eraseOp(weightOp);
          return success();
        }
      }
    }
    auto tensorType = llvm::dyn_cast<mlir::ShapedType>(input.getType());
    if (tensorType.getShape()[0] == 1 && tensorType.getShape().size() == 2) {
      return rewriter.notifyMatchFailure(op, "Unimplemented GemvOp");
    } else {
      rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::GemmOp>(
          op, outputTy, mlir::ValueRange{input, other, psumOp.getResult(), biasOp.getResult()}, attrs);
    }

    return success();
  }
};

// Implements handling of aten.matmul op.
template <typename AtenOpT>
class ConvertAtenMatmulOp : public ConvertAtenMatmulBaseOp<AtenOpT> {
public:
  using ConvertAtenMatmulBaseOp<AtenOpT>::ConvertAtenMatmulBaseOp;
  using OpAdaptor = typename AtenOpT::Adaptor;

  LogicalResult readMatMulInputs(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter, Value &lhs,
                                 Value &rhs) const override {

    lhs = adaptor.getSelf();
    auto lhsTy = cast<RankedTensorType>(lhs.getType());

    rhs = adaptor.getOther();
    auto rhsTy = cast<RankedTensorType>(rhs.getType());

    if (!lhsTy || !rhsTy)
      return rewriter.notifyMatchFailure(op, "Only ranked tensor types supported in matmul");
    return success();
  }
};

// Implements handling of aten.mm op.
template <typename AtenOpT>
class ConvertAtenMmOp : public ConvertAtenMatmulBaseOp<AtenOpT> {
public:
  using ConvertAtenMatmulBaseOp<AtenOpT>::ConvertAtenMatmulBaseOp;
  using OpAdaptor = typename AtenOpT::Adaptor;

  LogicalResult readMatMulInputs(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter, Value &lhs,
                                 Value &rhs) const override {

    lhs = adaptor.getSelf();
    auto lhsTy = cast<RankedTensorType>(lhs.getType());

    rhs = adaptor.getMat2();
    auto rhsTy = cast<RankedTensorType>(rhs.getType());

    if (!lhsTy || !rhsTy)
      return rewriter.notifyMatchFailure(op, "Only ranked tensor types supported in matmul");
    return success();
  }
};

// Implements handling of aten.linear op.
template <typename AtenOpT>
class ConvertAtenLinearOp : public ConvertAtenMatmulBaseOp<AtenOpT> {
public:
  using ConvertAtenMatmulBaseOp<AtenOpT>::ConvertAtenMatmulBaseOp;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult readMatMulInputs(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter, Value &lhs,
                                 Value &rhs) const override {

    lhs = adaptor.getInput();
    auto lhsTy = cast<RankedTensorType>(lhs.getType());

    rhs = adaptor.getWeight();
    auto rhsTy = cast<RankedTensorType>(rhs.getType());

    if (!lhsTy || !rhsTy)
      return rewriter.notifyMatchFailure(op, "Only ranked tensor types supported in matmul");

    auto lhsRank = lhsTy.getRank();
    auto rhsRank = rhsTy.getRank();

    if (lhsRank != 2 && lhsRank != 3)
      return op.emitError("aten.Linear called but input rank not 2 or 3");
    if (rhsRank != 2 && rhsRank != 3)
      return op.emitError("aten.Linear called but weight rank not 2 or 3");

    if (!lhsTy.hasStaticShape() || !rhsTy.hasStaticShape())
      return rewriter.notifyMatchFailure(op, "aten.Linear needs statically shaped input");

    return success();
  }
  // Perform RHS transpose and bias addition as well.
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value lhs, rhs;

    if (failed(readMatMulInputs(op, adaptor, rewriter, lhs, rhs)))
      return rewriter.notifyMatchFailure(op, "Failed to read matmul inputs");

    // The aten.Linear op has a bias tensor that is added to the matmul output.
    Value biasOp = adaptor.getBias();
    auto biasTy = biasOp.getType();

    // insert NoneOP bias
    // isa<TensorType>(biasTy)
    // Value biasOp;
    if (isa<Torch::NoneType>(biasTy)) {
      rewriter.setInsertionPoint(op);
      biasOp = rewriter.create<tx8be_mlir::tx8be::NoneOp>(op.getLoc()).getResult();
    }

    // add psum None ops
    rewriter.setInsertionPoint(op);
    auto psumOp = rewriter.create<tx8be_mlir::tx8be::NoneOp>(op->getLoc());

    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));
    //
    auto op_mode = tx8be_mlir::tx8be::GemmMode::Normal;

    lhs = adaptor.getInput();
    rhs = adaptor.getWeight();
    auto lhsTy = cast<RankedTensorType>(lhs.getType());
    auto rhsTy = cast<RankedTensorType>(rhs.getType());
    auto lhsType = lhsTy.getElementType();
    auto rhsType = rhsTy.getElementType();

    llvm::SmallVector<mlir::NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    attrs.push_back(rewriter.getNamedAttr("transL", rewriter.getBoolAttr(false)));
    attrs.push_back(rewriter.getNamedAttr("transR", rewriter.getBoolAttr(true)));
    attrs.push_back(rewriter.getNamedAttr("sparse_en", rewriter.getBoolAttr(false)));
    attrs.push_back(
        rewriter.getNamedAttr("op_mode", tx8be_mlir::tx8be::GemmModeAttr::get(rewriter.getContext(), op_mode)));
    attrs.push_back(rewriter.getNamedAttr("scale_group_size", rewriter.getI64IntegerAttr(0)));
    if (lhsType.isF32() && rhsType.isF32()) {
      Operation *inputOp = lhs.getDefiningOp();  // convertOp // adapt get new graph
      Operation *weightOp = rhs.getDefiningOp(); // convertOp // adapt get new graph
      if (inputOp && weightOp) {
        // 如果input和是args的话，此处取的inputOp是none
        if (isa<tx8be_mlir::tx8be::ConvertOp>(inputOp) && isa<tx8be_mlir::tx8be::ConvertOp>(weightOp)) {
          Value inputVal = inputOp->getOperand(0);   // convert input0
          Value weightVal = weightOp->getOperand(0); // convert input0
          rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::GemmOp>(
              op, outputTy, mlir::ValueRange{inputVal, weightVal, psumOp.getResult(), biasOp}, attrs);
          rewriter.eraseOp(inputOp);
          rewriter.eraseOp(weightOp);
          return success();
        }
      }
    }

    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::GemmOp>(
        op, outputTy, mlir::ValueRange{lhs, rhs, psumOp.getResult(), biasOp}, attrs);
    return success();
  }
};

// Implements handling of rpu.rms_norm_op op.
template <typename AtenOpT>
class ConvertCustomRmsNormOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;

  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getInput();
    Value weight = adaptor.getWeight();
    auto &variance_epsilon = op.getVarianceEpsilonMutable();
    auto &weight_bias = op.getBiasMutable();

    if (!input) {
      return op.emitError("rpu.rms_norm called but get input failed.");
    }

    // Handle optional weight: when None, create NoneOp and skip bias merging
    bool weightIsNone = isa<Torch::NoneType>(weight.getType());
    if (weightIsNone) {
      rewriter.setInsertionPoint(op);
      auto noneOp = rewriter.create<tx8be_mlir::tx8be::NoneOp>(op.getLoc());
      weight = noneOp->getResult(0);
    } else {
      auto weight_bias_op = llvm::dyn_cast<mlir::torch::Torch::ConstantFloatOp>(weight_bias.get().getDefiningOp());
      if (weight_bias_op) {
        float weight_bias_f32 = weight_bias_op.getValue().convertToFloat();
        if (std::abs(weight_bias_f32) > 1e-6) {
          auto weight_op = llvm::dyn_cast<tx8be_mlir::tx8be::ConstantOp>(weight.getDefiningOp());
          if (!weight_op) {
            return op.emitError("weight must be constant");
          }
          APFloat weight_bias_apf32(weight_bias_f32);

          auto weight_attr = mlir::cast<DenseResourceElementsAttr>(weight_op->getAttr("values"));
          if (!weight_attr) {
            return op.emitError("weight_op get arrays failed");
          }

          auto *blob = weight_attr.getRawHandle().getBlob();
          if (!blob)
            return failure();
          ArrayRef<char> data = blob->getData();

          int64_t dataNum = weight_attr.getNumElements();
          auto elementType = weight_attr.getElementType();
          if (elementType.isF16() || elementType.isBF16()) {
            for (int64_t i = 0; i < dataNum; i++) {
              uint16_t u16 = ((uint16_t *)data.data())[i];
              APFloat f16(elementType.isF16() ? APFloat::IEEEhalf() : APFloat::BFloat(), APInt(16, u16));
              bool losesInfo = false;
              f16.convert(APFloat::IEEEsingle(), APFloat::rmNearestTiesToEven, &losesInfo);
              f16.add(weight_bias_apf32, APFloat::rmNearestTiesToEven);
              f16.convert(elementType.isF16() ? APFloat::IEEEhalf() : APFloat::BFloat(), APFloat::rmNearestTiesToEven,
                          &losesInfo);
              llvm::APInt bits = f16.bitcastToAPInt();
              memcpy((uint8_t *)data.data() + i * sizeof(uint16_t), bits.getRawData(), bits.getBitWidth() / 8);
            }
          } else if (elementType.isF32()) {
            for (int64_t i = 0; i < dataNum; i++) {
              APFloat f32(((const float *)data.data())[i]);
              f32.add(weight_bias_apf32, APFloat::rmNearestTiesToEven);
              llvm::APInt bits = f32.bitcastToAPInt();
              memcpy((uint8_t *)data.data() + i * sizeof(float), bits.getRawData(), bits.getBitWidth() / 8);
            }
          }
        }
      }
    }

    // add epsilon const ops
    std::vector<int64_t> epsilon_shape = {1};
    mlir::Type epsilon_elemTy = rewriter.getF32Type();
    auto epsilonTy = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(epsilon_shape), epsilon_elemTy);

    Value epsilon_val = variance_epsilon.get();
    if (!epsilon_val) {
      return op.emitError("rpu.rms_norm called but get epsilon_val failed.");
    }

    float epsilon;
    auto epsilon_op = llvm::dyn_cast<mlir::torch::Torch::ConstantFloatOp>(epsilon_val.getDefiningOp());
    if (!epsilon_op) {
      return op.emitError("rpu.rms_norm called but epsilon op convert failed.");
    } else {
      epsilon = epsilon_op.getValue().convertToFloat();
    }

    auto epsilon_elements = mlir::DenseElementsAttr::get(epsilonTy, llvm::ArrayRef<float>(epsilon));
    std::vector<NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    attrs.push_back(rewriter.getNamedAttr("values", epsilon_elements));

    rewriter.setInsertionPoint(op);
    auto epsilonOp =
        rewriter.create<tx8be_mlir::tx8be::ConstantOp>(op.getLoc(), epsilonTy, ValueRange{}, attrs).getResult();

    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));

    if (!outputTy) {
      return op.emitError("rpu.rms_norm called but get outputTy failed.");
    }

    attrs.clear();
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::RMSNormOp>(op, outputTy, mlir::ValueRange{input, weight, epsilonOp},
                                                              attrs);

    return success();
  }
};

template <typename AtenOpT>
class ConvertAtenEmbedOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value weight = adaptor.getWeight();
    Value indices = adaptor.getIndices();
    // Value padding_idx = adaptor.getPaddingIdx();
    // Value scale_grad_by_freq = adaptor.getScaleGradByFreq();
    // Value sparse = adaptor.getSparse();
    auto &padding_idx = op.getPaddingIdxMutable();
    auto &scale_grad_by_freq = op.getScaleGradByFreqMutable();
    auto &sparse = op.getSparseMutable();

    std::vector<int64_t> scale_shape = {1};
    std::vector<int64_t> sparse_shape = {1};
    std::vector<int64_t> pad_shape = {1};
    mlir::Type scale_type = rewriter.getI1Type();
    mlir::Type sparse_type = rewriter.getI1Type();
    mlir::Type pad_type = rewriter.getIntegerType(64);
    auto scaleTy = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(scale_shape), scale_type);
    auto sparseTy = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(sparse_shape), sparse_type);
    auto padTy = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(pad_shape), pad_type);

    // add scale const op
    Value scale_val = scale_grad_by_freq.get();
    if (!scale_val) {
      return op.emitError("atten.embedding called but get scale_val Failed.");
    }
    bool scale_value;
    auto scale_op = llvm::dyn_cast<mlir::torch::Torch::ConstantBoolOp>(scale_val.getDefiningOp());
    if (!scale_op) {
      return op.emitError("atten.embedding called but scale op convert Failed.");
    } else {
      scale_value = scale_op.getValue(); //.convertToBool();
    }
    auto scale_elements = mlir::DenseElementsAttr::get(scaleTy, llvm::ArrayRef<bool>(scale_value));
    std::vector<NamedAttribute> attrs_1;
    attrs_1.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    attrs_1.push_back(rewriter.getNamedAttr("values", scale_elements));

    rewriter.setInsertionPoint(op);
    auto scaleOp =
        rewriter.create<tx8be_mlir::tx8be::ConstantOp>(op.getLoc(), scaleTy, ValueRange{}, attrs_1).getResult();
    // add sparse const op
    Value sparse_val = sparse.get();
    if (!sparse_val) {
      return op.emitError("atten.embedding called but get sparse_val Failed.");
    }
    bool sparse_value;
    auto sparse_op = llvm::dyn_cast<mlir::torch::Torch::ConstantBoolOp>(sparse_val.getDefiningOp());
    auto sparseOp = scaleOp;
    if (sparse_op.getOperation() == scale_op.getOperation()) {
      // llvm::outs() << "sparse_op is the same as scale_op." << "\n";
      sparseOp = scaleOp;
    } else {
      if (!sparse_op) {
        return op.emitError("atten.embedding called but sparse op convert Failed.");
      } else {
        sparse_value = sparse_op.getValue(); //.convertToBool();
      }
      auto sparse_elements = mlir::DenseElementsAttr::get(sparseTy, llvm::ArrayRef<bool>(sparse_value));
      std::vector<NamedAttribute> attrs_2;
      attrs_2.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
      attrs_2.push_back(rewriter.getNamedAttr("values", sparse_elements));

      rewriter.setInsertionPoint(op);
      sparseOp =
          rewriter.create<tx8be_mlir::tx8be::ConstantOp>(op.getLoc(), sparseTy, ValueRange{}, attrs_2).getResult();
    }
    // add padIdx const op
    Value pad_val = padding_idx.get();
    if (!pad_val) {
      return op.emitError("atten.embedding called but get pad_val Failed.");
    }
    int64_t pad_value;
    auto pad_op = llvm::dyn_cast<mlir::torch::Torch::ConstantIntOp>(pad_val.getDefiningOp());
    if (!pad_op) {
      return op.emitError("atten.embedding called but pad op convert Failed.");
    } else {
      pad_value = pad_op.getValue(); //.convertToInt();
    }
    auto pad_elements = mlir::DenseElementsAttr::get(padTy, llvm::ArrayRef<int64_t>(pad_value));
    std::vector<NamedAttribute> attrs_3;
    attrs_3.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    attrs_3.push_back(rewriter.getNamedAttr("values", pad_elements));

    rewriter.setInsertionPoint(op);
    auto padOp = rewriter.create<tx8be_mlir::tx8be::ConstantOp>(op.getLoc(), padTy, ValueRange{}, attrs_3).getResult();

    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));
    llvm::SmallVector<mlir::NamedAttribute> emb_attrs;
    emb_attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::EmbeddingOp>(
        op, outputTy, mlir::ValueRange{weight, padOp, scaleOp, sparseOp, indices}, emb_attrs);
    return success();
  }
};

int32_t getValueDim(mlir::Value value) {
  // if (auto tensorType = value.getType().dyn_cast<mlir::RankedTensorType>()) {
  if (auto tensorType = llvm::dyn_cast<mlir::ShapedType>(value.getType())) {
    auto shape = tensorType.getShape();
    // llvm::outs() << "Shape: ";
    // for (auto dim : shape) {
    //     llvm::outs() << dim << " ";
    // }
    // llvm::outs() << "\n";
    return shape.size();
  } else {
    llvm::outs() << "Value is not a tensor.\n";
    return 0;
  }
}

template <typename AtenOpT>
class ConvertAtenGatherCacheOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getInput();
    Value indices = adaptor.getIndices();

    auto &axis = op.getAxisMutable();
    Value axis_val = axis.get();
    if (!axis_val) {
      return op.emitError("rpu.gather_cache called but get axis_val Failed.");
    }
    int64_t axis_value;
    auto axis_op = llvm::dyn_cast<mlir::torch::Torch::ConstantIntOp>(axis_val.getDefiningOp());
    if (!axis_op) {
      return op.emitError("rpu.gather_cache called but axis op convert Failed.");
    } else {
      axis_value = axis_op.getValue(); //.convertToInt();
    }
    // llvm::outs() << "axis_value: " << axis_value << "\n";
    if ((2 == getValueDim(input) && 0 == axis_value) || (3 == getValueDim(input) && 1 == axis_value)) {
      std::vector<NamedAttribute> attrs;
      int64_t gather_type = 0;
      rewriter.setInsertionPoint(op);
      auto strideOp = rewriter.create<tx8be_mlir::tx8be::NoneOp>(op.getLoc());
      // rewriter.setInsertionPoint(op);
      // auto endIndicesOp =
      // rewriter.create<tx8be_mlir::tx8be::NoneOp>(op.getLoc());
      llvm::ArrayRef<int64_t> inputShape;
      mlir::Type inputType = input.getType();
      getShapeOfType(inputType, inputShape);
      // llvm::outs() << "gather_cache indices[-1] = " <<
      // inputShape[inputShape.size() -1] << "\n";
      auto outputTy =
          cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));
      int64_t off_array[] = {1};
      llvm::ArrayRef<int64_t> offsetDims{off_array, 1};
      int64_t coll_array[] = {axis_value};
      llvm::ArrayRef<int64_t> collapsedSliceDims{coll_array, 1};
      int64_t map_array[] = {0};
      llvm::ArrayRef<int64_t> startIndexMap{map_array, 1};
      int64_t indexVectorDim = 1;

      auto gatherDimNumbersAttr = tx8be_mlir::tx8be::GatherDimensionNumbersAttr::get(
          rewriter.getContext(), offsetDims, collapsedSliceDims, startIndexMap, indexVectorDim);

      attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
      attrs.push_back(rewriter.getNamedAttr("dimension_numbers", gatherDimNumbersAttr));
      // std::vector<int64_t> sliceSizes = {1, 4096};
      // auto sliceSizesType = mlir::RankedTensorType::get(
      //     {static_cast<int64_t>(sliceSizes.size())}, rewriter.getI64Type());
      // auto sliceSizesAttr = mlir::DenseIntElementsAttr::get(
      //     sliceSizesType, llvm::ArrayRef<int64_t>(sliceSizes));
      // attrs.push_back(rewriter.getNamedAttr("slice_sizes", sliceSizesAttr));
      llvm::SmallVector<int64_t, 2> sliceSizes{1, inputShape[inputShape.size() - 1]};
      auto slice_sizes =
          DenseIntElementsAttr::get(RankedTensorType::get(sliceSizes.size(), rewriter.getIntegerType(64)), sliceSizes);
      attrs.push_back(rewriter.getNamedAttr("slice_sizes", slice_sizes));

      attrs.push_back(rewriter.getNamedAttr("indices_are_sorted", rewriter.getBoolAttr(false)));
      attrs.push_back(rewriter.getNamedAttr("gather_type", rewriter.getI32IntegerAttr(gather_type)));
      rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::GatherOp>(
          op, outputTy, ValueRange{input, strideOp.getResult(), indices, indices}, attrs);
      return success();
    } else {
      llvm::outs() << "Failed to convert to TX8BE-Mlir, Dim " << getValueDim(input) << " axis: " << axis_value << "\n";
      return failure();
    }
  }

private:
  void getEleTypeOfType(mlir::Type &type, mlir::Type &eType) const {
    eType = type;
    if (mlir::ShapedType shapedType = llvm::dyn_cast<mlir::ShapedType>(type)) {
      eType = shapedType.getElementType();
    }
  }
  void getShapeOfType(mlir::Type &type, llvm::ArrayRef<int64_t> &shape) const {
    if (mlir::ShapedType shapedType = llvm::dyn_cast<mlir::ShapedType>(type)) {
      shape = shapedType.getShape();
    }
  }
};

template <typename AtenOpT>
class ConvertQLinear2Op : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getX();
    Value weight = adaptor.getWPrepack();
    Value inputScale = adaptor.getXScaleI();
    Value outScale = adaptor.getYScaleI();
    Value zeroPoint = adaptor.getYZeroPointI();
    Value zpSum = adaptor.getZpSum();

    Value biasOp = adaptor.getBias();
    auto biasTy = biasOp.getType();
    if (isa<Torch::NoneType>(biasTy)) {
      rewriter.setInsertionPoint(op);
      biasOp = rewriter.create<tx8be_mlir::tx8be::NoneOp>(op.getLoc()).getResult();
    } else {
      llvm::outs() << "biasOp is not None! Please check it."
                   << "\n";
      return failure();
    }
    auto zeroPointTy = zeroPoint.getType();
    if (!isa<Torch::NoneType>(zeroPointTy)) {
      llvm::outs() << "zeroPoint is not None! Backend can not support."
                   << "\n";
      return failure();
    }
    auto zpSumTy = zpSum.getType();
    if (!isa<Torch::NoneType>(zpSumTy)) {
      llvm::outs() << "zpSum is not None! Backend can not support."
                   << "\n";
      return failure();
    }
    mlir::Type in_type = input.getType();
    auto tensorType = llvm::dyn_cast<mlir::ShapedType>(in_type);
    // llvm::outs() << "in_type shape.getShape() "<< tensorType << "\n";
    auto shape = tensorType.getShape();
    auto inType = tensorType.getElementType();
    auto inTy = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(shape), inType);
    // auto inTy =
    // cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(input.getType()));
    std::vector<NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    mlir::Operation *mulOp =
        rewriter.create<tx8be_mlir::tx8be::MulOp>(op.getLoc(), inTy, mlir::ValueRange{input, inputScale}, attrs);
    rewriter.setInsertionPointAfter(mulOp);

    attrs.clear();
    attrs.push_back(rewriter.getNamedAttr("rndMode", rewriter.getI64IntegerAttr(0)));
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    mlir::Type weight_ty = weight.getType();
    tensorType = llvm::dyn_cast<mlir::ShapedType>(weight_ty);
    auto wType = tensorType.getElementType();
    auto convertOutType = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(shape), wType);
    mlir::Operation *convertOp = rewriter.create<tx8be_mlir::tx8be::ConvertOp>(
        mulOp->getLoc(), mlir::TypeRange{convertOutType}, mlir::ValueRange{mulOp->getResult(0)}, attrs);
    // convertOp->getResult(0).setType(convertOutType);
    rewriter.setInsertionPointAfter(convertOp);

    attrs.clear();
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    attrs.push_back(rewriter.getNamedAttr(
        "act_zp", rewriter.getIntegerAttr(rewriter.getIntegerType(8, true), llvm::APInt(8, 0, true))));
    attrs.push_back(rewriter.getNamedAttr(
        "output_zp", rewriter.getIntegerAttr(rewriter.getIntegerType(8, true), llvm::APInt(8, 0, true))));
    attrs.push_back(rewriter.getNamedAttr(
        "q1", rewriter.getIntegerAttr(rewriter.getIntegerType(8, false), llvm::APInt(8, 0, false))));
    attrs.push_back(rewriter.getNamedAttr(
        "q2", rewriter.getIntegerAttr(rewriter.getIntegerType(8, false), llvm::APInt(8, 0, false))));
    attrs.push_back(rewriter.getNamedAttr("transL", rewriter.getBoolAttr(false)));
    attrs.push_back(rewriter.getNamedAttr("transR", rewriter.getBoolAttr(true)));
    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));
    tensorType = llvm::dyn_cast<mlir::ShapedType>(outputTy);
    shape = tensorType.getShape();
    auto qGemmTy = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(shape), rewriter.getBF16Type());
    auto scaleNoneOp = rewriter.create<tx8be_mlir::tx8be::NoneOp>(mlir::NameLoc::get(rewriter.getStringAttr("scale")));
    auto psumNoneOp = rewriter.create<tx8be_mlir::tx8be::NoneOp>(mlir::NameLoc::get(rewriter.getStringAttr("psum")));
    mlir::Operation *qGemmOp = rewriter.create<tx8be_mlir::tx8be::QuantGemmOp>(
        convertOp->getLoc(), mlir::TypeRange{qGemmTy},
        mlir::ValueRange{convertOp->getResult(0), weight, psumNoneOp, biasOp, scaleNoneOp}, attrs);
    rewriter.setInsertionPointAfter(qGemmOp);

    // attrs.clear();
    // attrs.push_back(
    //     rewriter.getNamedAttr("rndMode", rewriter.getI64IntegerAttr(0)));
    // attrs.push_back(
    //     rewriter.getNamedAttr("layout_str",
    //     rewriter.getStringAttr("Unknown")));
    // mlir::Type out_scale_type = outScale.getType();
    // tensorType = llvm::dyn_cast<mlir::ShapedType>(out_scale_type);
    // auto outScaleType = tensorType.getElementType();
    // // mlir::Type qgemm_type = qGemmOp->getResult(0).getType();
    // // tensorType = llvm::dyn_cast<mlir::ShapedType>(qgemm_type);
    // // shape = tensorType.getShape();
    // auto convertTy =
    // mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(shape),
    //                                              outScaleType);
    // mlir::Operation *convertOp2 =
    // rewriter.create<tx8be_mlir::tx8be::ConvertOp>(
    //     qGemmOp->getLoc(), mlir::TypeRange{convertTy},
    //     mlir::ValueRange{qGemmOp->getResult(0)}, attrs);
    // rewriter.setInsertionPointAfter(convertOp2);

    attrs.clear();
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::MulOp>(op, mlir::TypeRange{outputTy},
                                                          mlir::ValueRange{qGemmOp->getResult(0), outScale}, attrs);
    return success();
  }
};

template <typename AtenOpT>
class ConvertQLinear4Op : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getInput();
    Value weight = adaptor.getQweight();
    Value qzero = adaptor.getQzeros();
    Value scale = adaptor.getScales();
    Value biasOp = adaptor.getBias();
    auto &transpose = op.getTransposeMutable();
    auto biasTy = biasOp.getType();
    if (isa<Torch::NoneType>(biasTy)) {
      rewriter.setInsertionPoint(op);
      biasOp = rewriter.create<tx8be_mlir::tx8be::NoneOp>(op.getLoc()).getResult();
    } else {
      llvm::outs() << "QLinear4Op bias is not None! Please check it."
                   << "\n";
      return failure();
    }
    mlir::Type in_type = input.getType();
    auto tensorType = llvm::dyn_cast<mlir::ShapedType>(in_type);
    // llvm::outs() << "in_type shape.getShape() "<< tensorType << "\n";
    auto inType = tensorType.getElementType();
    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));
    auto weight_shape = llvm::dyn_cast<mlir::ShapedType>(weight.getType()).getShape();
    auto scale_shape = llvm::dyn_cast<mlir::ShapedType>(scale.getType()).getShape();
    // llvm::SmallVector<int64_t, 2> newShape{weight_shape[0], scale_shape[1]};
    llvm::SmallVector<int64_t> newShape;
    newShape.push_back(weight_shape[0]);
    newShape.push_back(scale_shape[1]);
    auto newType = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(newShape), inType);

    auto weight_rank = weight_shape.size();
    auto scale_rank = scale_shape.size();
    uint32_t group_size = weight_shape[weight_rank - 2] / scale_shape[scale_rank - 2];
    uint32_t compress_ratio = scale_shape[scale_rank - 1] / weight_shape[weight_rank - 1];
    // llvm::outs() << "newType " << newType <<"\n";
    std::vector<NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    attrs.push_back(rewriter.getNamedAttr("in_feature", rewriter.getI32IntegerAttr(weight_shape[weight_rank - 2])));
    attrs.push_back(rewriter.getNamedAttr("out_feature", rewriter.getI32IntegerAttr(scale_shape[scale_rank - 1])));
    attrs.push_back(rewriter.getNamedAttr("group_size", rewriter.getI32IntegerAttr(group_size)));
    attrs.push_back(rewriter.getNamedAttr("compress_ratio", rewriter.getI32IntegerAttr(compress_ratio)));
    mlir::Operation *unpackOp = rewriter.create<tx8be_mlir::tx8be::UnPackOp>(
        op->getLoc(), newType, mlir::ValueRange{weight, qzero, scale}, attrs);
    rewriter.setInsertionPointAfter(unpackOp);
    rewriter.setInsertionPoint(op);

    Value transposeValue = transpose.get();
    if (!transposeValue) {
      return op.emitError("rpu.linear_w8a16 called but get transposeValue Failed.");
    }
    bool transposeBool;
    auto transpose_op = llvm::dyn_cast<mlir::torch::Torch::ConstantBoolOp>(transposeValue.getDefiningOp());

    if (!transpose_op) {
      return op.emitError("rpu.linear_w8a16 called but transpose_op convert Failed.");
    } else {
      transposeBool = transpose_op.getValue(); //.convertToBool();
    }

    auto psumOp = rewriter.create<tx8be_mlir::tx8be::NoneOp>(op.getLoc());
    auto op_mode = tx8be_mlir::tx8be::GemmMode::Normal;
    llvm::SmallVector<mlir::NamedAttribute> gemm_attrs;
    gemm_attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    gemm_attrs.push_back(rewriter.getNamedAttr("transL", rewriter.getBoolAttr(false)));
    gemm_attrs.push_back(rewriter.getNamedAttr("transR", rewriter.getBoolAttr(transposeBool)));
    gemm_attrs.push_back(rewriter.getNamedAttr("sparse_en", rewriter.getBoolAttr(false)));
    gemm_attrs.push_back(
        rewriter.getNamedAttr("op_mode", tx8be_mlir::tx8be::GemmModeAttr::get(rewriter.getContext(), op_mode)));
    gemm_attrs.push_back(rewriter.getNamedAttr("scale_group_size", rewriter.getI64IntegerAttr(0)));
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::GemmOp>(
        op, outputTy, mlir::ValueRange{input, unpackOp->getResult(0), psumOp.getResult(), biasOp}, gemm_attrs);
    return success();
  }
};

// Implements handling of rpu.fp8_gemm_op: block-wise FP8 GEMM
// C[M,N] = A[M,K] @ B[N,K]^T. The two FP8 scale tensors (a_s, b_s) are carried
// on the tx8be::GemmOp variadic `scales` operand and group_size maps to the
// `scale_group_size` attribute; the weight B is transposed (transR = true).
template <typename AtenOpT>
class ConvertCustomFp8GemmOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value a = adaptor.getA();
    Value aScale = adaptor.getAS();
    Value b = adaptor.getB();
    Value bScale = adaptor.getBS();

    auto groupSizeOp = llvm::dyn_cast<mlir::torch::Torch::ConstantIntOp>(op.getGroupSize().getDefiningOp());
    if (!groupSizeOp) {
      return op.emitError("rpu.fp8_gemm_op called but group_size is not a constant int.");
    }
    int64_t scaleGroupSize = groupSizeOp.getValue();

    rewriter.setInsertionPoint(op);
    auto psumOp = rewriter.create<tx8be_mlir::tx8be::NoneOp>(op.getLoc());
    auto biasOp = rewriter.create<tx8be_mlir::tx8be::NoneOp>(op.getLoc());

    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));

    auto op_mode = tx8be_mlir::tx8be::GemmMode::Normal;

    llvm::SmallVector<mlir::NamedAttribute> gemm_attrs;
    gemm_attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    gemm_attrs.push_back(rewriter.getNamedAttr("transL", rewriter.getBoolAttr(false)));
    gemm_attrs.push_back(rewriter.getNamedAttr("transR", rewriter.getBoolAttr(true)));
    gemm_attrs.push_back(rewriter.getNamedAttr("sparse_en", rewriter.getBoolAttr(false)));
    gemm_attrs.push_back(
        rewriter.getNamedAttr("op_mode", tx8be_mlir::tx8be::GemmModeAttr::get(rewriter.getContext(), op_mode)));
    gemm_attrs.push_back(rewriter.getNamedAttr("scale_group_size", rewriter.getI64IntegerAttr(scaleGroupSize)));
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::GemmOp>(
        op, outputTy, mlir::ValueRange{a, b, psumOp.getResult(), biasOp.getResult(), aScale, bScale}, gemm_attrs);
    return success();
  }
};

// Implements handling of rpu.act_quant_op: block-wise FP8 activation quantization.
// Maps to tx8be::Quant3Op with quant_mode=3 (block-wise), scale_group_size=block_size,
// and scale_in=None (dynamic mode — backend computes scale from input).
template <typename AtenOpT>
class ConvertCustomActQuantOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getX();

    // block_size must be a compile-time constant (required by backend tiling).
    auto blockSizeOp = llvm::dyn_cast<mlir::torch::Torch::ConstantIntOp>(op.getBlockSize().getDefiningOp());
    if (!blockSizeOp) {
      return op.emitError("rpu.act_quant_op/a/b called but block_size is not a constant int.");
    }
    int64_t blockSize = blockSizeOp.getValue();

    rewriter.setInsertionPoint(op);
    auto noneOp = rewriter.create<tx8be_mlir::tx8be::NoneOp>(op.getLoc());

    // Quant3Op has 2 results (output, output_scale) matching ActQuantOp's (y, scale).
    auto outputTy = cast<RankedTensorType>(
        OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getResult(0).getType()));
    auto outputScaleTy = cast<RankedTensorType>(
        OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getResult(1).getType()));

    llvm::SmallVector<mlir::NamedAttribute> quant_attrs;
    quant_attrs.push_back(rewriter.getNamedAttr("quant_mode", rewriter.getI64IntegerAttr(3)));
    quant_attrs.push_back(rewriter.getNamedAttr("axis", rewriter.getI64IntegerAttr(-1)));
    quant_attrs.push_back(rewriter.getNamedAttr("scale_group_size", rewriter.getI64IntegerAttr(blockSize)));
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::Quant3Op>(
        op,
        mlir::TypeRange{outputTy,             // result 0: FP8 quantized output
                        outputScaleTy},       // result 1: per-block scale
        mlir::ValueRange{input,               // input tensor
                         noneOp.getResult()}, // scale_in = None (dynamic mode)
        quant_attrs);

    return success();
  }
};

template <typename AtenOpT>
class ConvertCustomRotaryPosOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getInput();
    Value cos = adaptor.getCos();
    Value sin = adaptor.getSin();
    auto cosDim = getValueDim(cos);
    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));
    auto op_mode = tx8be_mlir::tx8be::RoPEMode::Vector;

    if (cosDim != 4) {
      int64_t rope_head_dim = -1;  // 后端td修改，用默认值，使编译通过
      int64_t head_dim_offset = 0; // 后端td修改，用默认值，使编译通过
      llvm::SmallVector<mlir::NamedAttribute> rope_attrs;
      rope_attrs.push_back(
          rewriter.getNamedAttr("rope_mode", tx8be_mlir::tx8be::RoPEModeAttr::get(rewriter.getContext(), op_mode)));
      rope_attrs.push_back(rewriter.getNamedAttr("has_gather", rewriter.getI64IntegerAttr(1)));
      rope_attrs.push_back(rewriter.getNamedAttr("rope_head_dim", rewriter.getI64IntegerAttr(rope_head_dim)));
      rope_attrs.push_back(rewriter.getNamedAttr("head_dim_offset", rewriter.getI64IntegerAttr(head_dim_offset)));
      rope_attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
      rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::RoPEOp>(op, outputTy, mlir::ValueRange{input, cos, sin},
                                                             rope_attrs);
    } else {
      llvm::SmallVector<mlir::NamedAttribute> mrope_attrs;
      mrope_attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
      rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::MRopeOp>(op, outputTy, mlir::ValueRange{input, cos, sin},
                                                              mrope_attrs);
    }

    return success();
  }
};

// (torch.prim.ListConstruct + torch.aten.permute) ops are converted to
// tx8be.transpose.
template <>
LogicalResult ConvertAtenOp<AtenPermuteOp>::matchAndRewrite(AtenPermuteOp op, OpAdaptor adaptor,
                                                            ConversionPatternRewriter &rewriter) const {

  Value op_input = adaptor.getSelf();
  Value op_dims = op.getDims();

  auto outputTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));

  llvm::SmallVector<int64_t> permutation;
  matchPattern(op_dims, m_TorchListOfConstantInts(permutation));

  auto input_dims = getValueDim(op_input);
  bool nop_flag = true;
  for (size_t idx = 0; idx < permutation.size(); idx++) {
    permutation[idx] = toPositiveDim(permutation[idx], input_dims);
    if (!isValidDim(permutation[idx], input_dims)) {
      return op.emitError("aten.permute called but dims over range.");
    }

    if (nop_flag && (permutation[idx] != idx)) {
      nop_flag = false;
    }
  }

  if (nop_flag) {
    return op.emitError("aten.permute called but dims are not support in tx8be.");
  }

  llvm::SmallVector<mlir::NamedAttribute> attrs;
  attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));

  attrs.push_back(rewriter.getNamedAttr("permutation", rewriter.getI64TensorAttr(permutation)));

  rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::TransposeOp>(op, mlir::TypeRange{outputTy}, mlir::ValueRange{op_input},
                                                              attrs);

  auto DimsOp = llvm::dyn_cast<mlir::torch::Torch::PrimListConstructOp>(op.getDimsMutable().get().getDefiningOp());

  if (DimsOp.use_empty()) {
    rewriter.eraseOp(DimsOp);
  }

  return success();
}

// torch.ops.aten.transpose.int op is converted to tx8be.transpose.
template <>
LogicalResult ConvertAtenOp<AtenTransposeIntOp>::matchAndRewrite(AtenTransposeIntOp op, OpAdaptor adaptor,
                                                                 ConversionPatternRewriter &rewriter) const {

  Value op_input = adaptor.getSelf();
  Value op_dim0 = op.getDim0();
  Value op_dim1 = op.getDim1();

  auto outputTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));

  int64_t dim0 = -1, dim1 = -1;
  matchPattern(op_dim0, m_TorchConstantInt(&dim0));
  matchPattern(op_dim1, m_TorchConstantInt(&dim1));
  auto input_dims = getValueDim(op_input);

  dim0 = toPositiveDim(dim0, input_dims);
  if (!isValidDim(dim0, input_dims)) {
    return op.emitError("aten.transpose.int called but dim0 over range.");
  }

  dim1 = toPositiveDim(dim1, input_dims);
  if (!isValidDim(dim1, input_dims)) {
    return op.emitError("aten.transpose.int called but dim1 over range.");
  }

  if (dim0 == dim1) {
    return op.emitError("aten.transpose.int called but dim0 == dim1.");
  }

  std::vector<int64_t> permutation;
  for (int i = 0; i < input_dims; i++) {
    permutation.emplace_back(i);
  }

  permutation[dim0] = dim1;
  permutation[dim1] = dim0;

  auto permutationType = mlir::RankedTensorType::get({static_cast<int64_t>(permutation.size())}, rewriter.getI64Type());
  auto permutationAttr = mlir::DenseIntElementsAttr::get(permutationType, llvm::ArrayRef<int64_t>(permutation));

  llvm::SmallVector<mlir::NamedAttribute> attrs;
  attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
  attrs.push_back(rewriter.getNamedAttr("permutation", permutationAttr));
  rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::TransposeOp>(op, outputTy, op_input, attrs);

  return success();
}

// torch.rpu.transpose_head_op op is converted to tx8be.transpose +
// tx8be.reshape.
template <typename AtenOpT>
class ConvertCustomTransposeHeadOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;

  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value reshape_input = adaptor.getInput();

    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));

    // get head dim and add head_dim const ops
    std::vector<int64_t> head_dim_shape = {1};
    auto headDimTy = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(head_dim_shape), rewriter.getI64Type());

    auto &head_dim_operand = op.getHeadDimMutable();
    Value head_dim_val = head_dim_operand.get();
    if (!head_dim_val) {
      return op.emitError("rpu.transpose_head called but get head_dim_val failed.");
    }

    int64_t head_dim;
    auto head_dim_op = llvm::dyn_cast<mlir::torch::Torch::ConstantIntOp>(head_dim_val.getDefiningOp());
    if (!head_dim_op) {
      return op.emitError("rpu.transpose_head called but head_dim op convert failed.");
    } else {
      head_dim = head_dim_op.getValue();
    }

    auto head_dim_elements = mlir::DenseElementsAttr::get(headDimTy, llvm::ArrayRef<int64_t>(head_dim));
    std::vector<NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    attrs.push_back(rewriter.getNamedAttr("values", head_dim_elements));

    rewriter.setInsertionPoint(op);
    rewriter.create<tx8be_mlir::tx8be::ConstantOp>(op.getLoc(), headDimTy, ValueRange{}, attrs).getResult();

    // get input shape
    mlir::Type reshape_in_type = reshape_input.getType();
    std::vector<int64_t> reshape_in_shape;

    if (auto shapedType = llvm::dyn_cast<mlir::ShapedType>(reshape_in_type)) {
      if (shapedType.hasRank()) {
        auto in_shape = shapedType.getShape();

        for (auto shape : in_shape) {
          reshape_in_shape.emplace_back(shape);
        }
      } else {
        return op.emitError("rpu.transpose_head called but input is Unranked "
                            "type (no shape).\n");
      }
    } else {
      return op.emitError("rpu.transpose_head called but getInput is not a shaped type.\n");
    }

    // calc reshape target_shape
    int64_t hidden_size;
    std::vector<int64_t> target_shape = {1}; // [batch_num, seq_len, head_num, head_dim]

    if (reshape_in_shape.size() == 2) {
      target_shape.emplace_back(reshape_in_shape[0]);
      hidden_size = reshape_in_shape[1];
    } else if (reshape_in_shape.size() == 3) {
      target_shape[0] = reshape_in_shape[0];
      target_shape.emplace_back(reshape_in_shape[1]);
      hidden_size = reshape_in_shape[2];
    } else {
      return op.emitError("rpu.transpose_head called but input shape is not support yet.\n");
    }
    target_shape.emplace_back(hidden_size / head_dim);
    target_shape.emplace_back(head_dim);

    // add reshape op
    auto attr_target_shape = rewriter.getI64ArrayAttr(llvm::ArrayRef<int64_t>(target_shape));
    auto targetTy = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(target_shape), outputTy.getElementType());

    rewriter.setInsertionPoint(op);

    attrs.clear();
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    attrs.push_back(rewriter.getNamedAttr("target_shape", attr_target_shape));
    auto reshapeOp = rewriter.create<tx8be_mlir::tx8be::ReshapeOp>(op.getLoc(), mlir::TypeRange{targetTy},
                                                                   mlir::ValueRange{reshape_input}, attrs);

    if (!reshapeOp) {
      return op.emitError("rpu.transpose_head called but create reshapeOp failed.");
    }

    // add transpose op
    std::vector<int64_t> permutation = {0, 2, 1, 3};
    auto permutationType =
        mlir::RankedTensorType::get({static_cast<int64_t>(permutation.size())}, rewriter.getI64Type());
    auto permutationAttr = mlir::DenseIntElementsAttr::get(permutationType, llvm::ArrayRef<int64_t>(permutation));
    attrs.clear();
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    attrs.push_back(rewriter.getNamedAttr("permutation", permutationAttr));
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::TransposeOp>(op, mlir::TypeRange{outputTy},
                                                                mlir::ValueRange{reshapeOp}, attrs);

    return success();
  }
};

// torch.ops.aten.squeeze and torch.ops.aten.squeeze.dim op are converted to
// tx8be.reshape
template <typename AtenOpT>
class ConvertAtenSqueezeOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;

  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value reshape_input = adaptor.getSelf();

    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));

    // replace with reshape op
    auto attr_target_shape = rewriter.getI64ArrayAttr(outputTy.getShape());
    // rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::ReshapeOp>(
    //     op, outputTy, reshape_input, attr_target_shape,
    //     getLayoutMode(outputTy), chip_parallel, tile_parallel, dev_info,
    //     i_shape_idx, o_shape_idx);

    std::vector<NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    attrs.push_back(rewriter.getNamedAttr("target_shape", attr_target_shape));
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::ReshapeOp>(op, mlir::TypeRange{outputTy},
                                                              mlir::ValueRange{reshape_input}, attrs);

    return success();
  }
};

// torch.ops.aten.softmax.int ops is converted to tx8be.Softmax.
template <>
LogicalResult ConvertAtenOp<AtenSoftmaxIntOp>::matchAndRewrite(AtenSoftmaxIntOp op, OpAdaptor adaptor,
                                                               ConversionPatternRewriter &rewriter) const {

  auto outputTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));

  std::vector<NamedAttribute> attrs;
  attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
  int64_t axis = -1;
  mlir::Value dim_value = op.getDim();
  matchPattern(dim_value, m_TorchConstantInt(&axis));

  Value input = adaptor.getSelf();
  auto input_dims = getValueDim(input);
  if (axis < 0 && axis >= -input_dims) {
    axis = input_dims + axis;
  } else if (axis < -input_dims || axis > input_dims - 1) {
    llvm::outs() << "Failed to convert to TX8BE-Mlir for AtenSoftmaxIntOp, Dim " << input_dims << " VS axis: " << axis
                 << "\n";
    return failure();
  }

  attrs.push_back(rewriter.getNamedAttr("axis", rewriter.getI64IntegerAttr(axis)));

  auto oprand = adaptor.getSelf();
  rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::SoftmaxOp>(op, outputTy, ValueRange{oprand}, attrs);
  return success();
}

// Implements handling of rpu.softmax_f32_op op.
template <typename AtenOpT>
class ConvertCustomSoftmaxF32Op : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;

  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {

    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));

    std::vector<NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    int64_t axis = -1;
    mlir::Value dim_value = op.getDim();
    matchPattern(dim_value, m_TorchConstantInt(&axis));

    Value input = adaptor.getSelf();
    auto input_dims = getValueDim(input);
    if (axis < 0 && axis >= -input_dims) {
      axis = input_dims + axis;
    } else if (axis < -input_dims || axis > input_dims - 1) {
      llvm::outs() << "Failed to convert to TX8BE-Mlir for AtenSoftmaxIntOp, Dim " << input_dims << " VS axis: " << axis
                   << "\n";
      return failure();
    }

    attrs.push_back(rewriter.getNamedAttr("axis", rewriter.getI64IntegerAttr(axis)));

    attrs.push_back(rewriter.getNamedAttr("use_fp32", rewriter.getBoolAttr(true)));

    auto oprand = adaptor.getSelf();
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::SoftmaxOp>(op, outputTy, ValueRange{oprand}, attrs);
    return success();
  }
};

// Torch aten.silu are converted to tx8be.silu .
template <typename AtenOpT>
class ConverAtenSiluOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;

  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    // Value input = adaptor.getInput();
    Value input = adaptor.getSelf();

    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));

    llvm::SmallVector<mlir::NamedAttribute> silu_attrs;
    silu_attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::SiLUOp>(op, outputTy, input, silu_attrs);

    return success();
  }
};

// Implements handling of rpu.set_paged_kv op.
template <typename AtenOpT>
class ConvertCustomSetPagedKvOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;

  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    mlir::Value cacheVal = adaptor.getKvCache();
    mlir::Type cacheType = cacheVal.getType();
    mlir::Type eleType = cacheType;
    llvm::ArrayRef<int64_t> cacheShape;
    getEleTypeOfType(cacheType, eleType);
    getShapeOfType(cacheType, cacheShape);
    size_t cacheShapeSize = cacheShape.size();
    if (cacheShapeSize != 4 && cacheShapeSize != 3) {
      return op.emitError("rpu.set_paged_kv_op input is not 3/4 dim.");
    }
    mlir::Value qLenVal = adaptor.getQLens();
    mlir::Type qLenType = qLenVal.getType();
    llvm::ArrayRef<int64_t> qLenShape;
    getShapeOfType(qLenType, qLenShape);
    if (2 != qLenShape.size()) {
      return op.emitError("rpu.set_paged_kv_op qlens is not 2 dim.");
    }

    int64_t blockSizeDim = (cacheShapeSize == 4) ? 2 : 1;
    int64_t insertDim = (cacheShapeSize == 4) ? 2 : 1;

    llvm::SmallVector<mlir::NamedAttribute> attrs;

    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    attrs.push_back(rewriter.getNamedAttr("mode", rewriter.getI64IntegerAttr(2)));

    llvm::SmallVector<int64_t> insertDims({insertDim});
    attrs.push_back(rewriter.getNamedAttr("inserted_window_dims", rewriter.getI64ArrayAttr(insertDims)));
    rewriter.setInsertionPoint(op);
    mlir::Operation *none0Op = rewriter.create<tx8be_mlir::tx8be::NoneOp>(op.getLoc());
    rewriter.setInsertionPointAfter(none0Op);

    // Python ref 里 _set_paged_kv 在 cache dtype 与 kv_states.dtype 不一致时，
    // 会按 kv_states.dtype 把 cache 重解释 + reshape 后再返回，op 的声明输出
    // type 也因此可能与入参 cacheType 不同。这里直接把原 op 输出 type 填到
    // PageWOp 上，view-dtype + reshape 由 PageWOp 内部实现承担，避免下游 use
    // 看到的 type 与原 op 不一致而留下 unresolved materialization。
    mlir::Type pageWResultType = cacheType;
    llvm::ArrayRef<int64_t> blockSizeShape;
    if (auto opResultTy = mlir::dyn_cast<mlir::RankedTensorType>(
            OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()))) {
      if (opResultTy != mlir::cast<mlir::RankedTensorType>(cacheType)) {
        pageWResultType = opResultTy;
        getShapeOfType(pageWResultType, blockSizeShape);
        attrs.push_back(rewriter.getNamedAttr("block_size", rewriter.getI64IntegerAttr(blockSizeShape[blockSizeDim])));
      } else {
        attrs.push_back(rewriter.getNamedAttr("block_size", rewriter.getI64IntegerAttr(cacheShape[blockSizeDim])));
      }
    }

    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::PageWOp>(
        op, mlir::TypeRange{pageWResultType},
        mlir::ValueRange{cacheVal, adaptor.getCacheLoc(), adaptor.getKvStates(), none0Op->getResult(0)}, attrs);

    return success();
  }

private:
  void getEleTypeOfType(mlir::Type &type, mlir::Type &eType) const {
    eType = type;
    if (mlir::ShapedType shapedType = llvm::dyn_cast<mlir::ShapedType>(type)) {
      eType = shapedType.getElementType();
    }
  }
  void getShapeOfType(mlir::Type &type, llvm::ArrayRef<int64_t> &shape) const {
    if (mlir::ShapedType shapedType = llvm::dyn_cast<mlir::ShapedType>(type)) {
      shape = shapedType.getShape();
    }
  }
  void copyRef2Vec(llvm::ArrayRef<int64_t> &in, llvm::SmallVector<int64_t> &out) const {
    size_t size = in.size();
    out.clear();
    for (size_t i = 0; i < size; ++i) {
      out.push_back(in[i]);
    }
  }
};

// Implements handling of rpu.custom_paged_attention op.
template <typename AtenOpT>
class ConvertCustomPagedAttentionOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;

  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    mlir::Value qStateVal = adaptor.getQueryStates();
    mlir::Value kStateVal = adaptor.getKeyStates();
    mlir::Value vStateVal = adaptor.getValueStates();
    mlir::Type qStateType = qStateVal.getType();
    mlir::Type kStateType = kStateVal.getType();
    mlir::Type vStateType = vStateVal.getType();
    llvm::ArrayRef<int64_t> qStateShape, kStateShape, vStateShape;
    getShapeOfType(qStateType, qStateShape);
    getShapeOfType(kStateType, kStateShape);
    getShapeOfType(vStateType, vStateShape);
    if ((4 != qStateShape.size()) || (4 != kStateShape.size()) || (4 != vStateShape.size())) {
      return op.emitError("rpu.paged_attention q or k or v input is not 4 dim.");
    }
    int64_t qHead = qStateShape[1];
    int64_t kHead = kStateShape[1];
    int64_t vHead = vStateShape[1];
    if ((kHead != vHead) || (qHead % kHead != 0)) {
      return op.emitError("rpu.paged_attention q or k or v head is not statisfied.");
    }
    mlir::Type kEleType = kStateType;
    mlir::Type vEleType = vStateType;
    getEleTypeOfType(kStateType, kEleType);
    getEleTypeOfType(vStateType, vEleType);
    llvm::ArrayRef<int64_t> qLenShape;
    mlir::Value qLenVal = adaptor.getQLens();
    mlir::Type qLenType = qLenVal.getType();
    getShapeOfType(qLenType, qLenShape);
    if (2 != qLenShape.size()) {
      return op.emitError("rpu.paged_attention qlens is not 2 dim.");
    }
    int64_t batch = qLenShape[0];
    auto qLenSum = qStateShape[2];
    mlir::Operation *kGQAOp = nullptr, *vGQAOp = nullptr;
    mlir::Value contextVal = adaptor.getContextLens();
    llvm::SmallVector<mlir::Value> inVals({kStateVal, contextVal, adaptor.getBlockTables()});
    insertPageRAndGQAOps(rewriter, inVals, qStateShape, kStateShape, kEleType, op.getLoc(), batch, qHead, kGQAOp);
    inVals[0] = vStateVal;
    insertPageRAndGQAOps(rewriter, inVals, qStateShape, vStateShape, vEleType, kGQAOp->getLoc(), batch, qHead, vGQAOp);

    // add scale const ops
    llvm::SmallVector<int64_t> scaleShape({1});
    auto scalesType = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(scaleShape), rewriter.getF32Type());
    auto &scaleOperand = op.getScaleValueMutable();
    mlir::Value scaleVal = scaleOperand.get();
    if (!scaleVal) {
      return op.emitError("rpu.paged_attention called but get scale value failed.");
    }

    float scale;
    auto torchScaleOp = llvm::dyn_cast<mlir::torch::Torch::ConstantFloatOp>(scaleVal.getDefiningOp());
    if (!torchScaleOp) {
      return op.emitError("rpu.paged_attention called but scale value op convert failed.");
    } else {
      scale = torchScaleOp.getValue().convertToFloat();
    }
    llvm::SmallVector<float> scales({scale});
    auto scaleElems = mlir::DenseElementsAttr::get(scalesType, llvm::ArrayRef<float>(scales));
    llvm::SmallVector<mlir::NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    attrs.push_back(rewriter.getNamedAttr("values", scaleElems));

    rewriter.setInsertionPointAfter(vGQAOp);
    mlir::Operation *scaleOp =
        rewriter.create<tx8be_mlir::tx8be::ConstantOp>(vGQAOp->getLoc(), scalesType, ValueRange{}, attrs);
    rewriter.setInsertionPointAfter(scaleOp);
    llvm::SmallVector<int64_t> outOShape;
    copyRef2Vec(qStateShape, outOShape);
    outOShape.pop_back();
    auto outOType = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(outOShape), rewriter.getF32Type());
    attrs.pop_back();
    attrs.push_back(rewriter.getNamedAttr("inverted_scale", rewriter.getI8IntegerAttr((scale > 1.0f) ? 0 : 1)));
    attrs.push_back(rewriter.getNamedAttr("start_seq_mode", rewriter.getI32IntegerAttr(1)));
    // qShape[2] / batch > 1 使临时加的，使p/b32d图不加broadcast reshape，规避后端immsize过大问题，等后端p/b32d支持pager和attniner融合才放开
    // if (kHead == 1 || kHead == qHead) {
    if ((qLenSum * 1.0 / batch > 1 || batch > 16) && (kHead == 1 || kHead == qHead)) {
      attrs.push_back(rewriter.getNamedAttr("v_head_dim", rewriter.getI32IntegerAttr(vStateShape.back())));
    }

    int maskMode;
    auto torchMaskModeOp =
        llvm::dyn_cast<mlir::torch::Torch::ConstantIntOp>(op.getMaskModeMutable().get().getDefiningOp());
    if (!torchMaskModeOp) {
      return op.emitError("rpu.paged_attention called but mask mode value op convert failed.");
    } else {
      maskMode = torchMaskModeOp.getValue();
    }

    if ((maskMode & 0xff) == 0) {
      attrs.push_back(rewriter.getNamedAttr("mode", rewriter.getI8IntegerAttr(0)));
    } else if ((maskMode & 0xff) == 1) {
      attrs.push_back(rewriter.getNamedAttr("mode", rewriter.getI8IntegerAttr(1)));
    } else {
      rewriter.notifyMatchFailure(op, "only support mask_mode = 0 (default), or mask_mode = 1");
      return failure();
    }

    mlir::Operation *attnFwdOp = rewriter.create<tx8be_mlir::tx8be::AttnFwdOp>(
        scaleOp->getLoc(), mlir::TypeRange{qStateType, outOType},
        mlir::ValueRange{qStateVal, kGQAOp->getResult(0), vGQAOp->getResult(0), scaleOp->getResult(0), contextVal,
                         qLenVal},
        attrs);
    rewriter.setInsertionPointAfter(attnFwdOp);
    // attrs.pop_back_n(3);
    attrs.clear();
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    attrs.push_back(rewriter.getNamedAttr("select_idx", rewriter.getI64IntegerAttr(0)));
    mlir::Operation *tupleSelectOp = rewriter.create<tx8be_mlir::tx8be::TupleSelectOp>(
        attnFwdOp->getLoc(), mlir::TypeRange{qStateType},
        mlir::ValueRange{attnFwdOp->getResult(0), attnFwdOp->getResult(1)}, attrs);
    rewriter.setInsertionPointAfter(tupleSelectOp);
    llvm::SmallVector<int64_t> transedShape;
    copyRef2Vec(qStateShape, transedShape);
    int64_t temp = transedShape[1];
    transedShape[1] = transedShape[2];
    transedShape[2] = temp;
    attrs.pop_back();
    llvm::SmallVector<int64_t> perms({0, 2, 1, 3});
    attrs.push_back(rewriter.getNamedAttr("permutation", rewriter.getI64TensorAttr(perms)));
    mlir::Type qEleType = qStateType;
    getEleTypeOfType(qStateType, qEleType);
    mlir::Type transedType = mlir::RankedTensorType::get(transedShape, qEleType);
    mlir::Operation *transOp = rewriter.create<tx8be_mlir::tx8be::TransposeOp>(
        tupleSelectOp->getLoc(), mlir::TypeRange{transedType}, mlir::ValueRange{tupleSelectOp->getResult(0)}, attrs);
    rewriter.setInsertionPointAfter(transOp);
    llvm::SmallVector<int64_t> reOShape;
    reOShape.push_back(transedShape[0]);
    reOShape.push_back(transedShape[1]);
    reOShape.push_back(transedShape[2] * transedShape[3]);
    auto reOType = mlir::RankedTensorType::get(reOShape, qEleType);
    attrs.pop_back();
    attrs.push_back(rewriter.getNamedAttr("target_shape", rewriter.getI64ArrayAttr(reOShape)));
    mlir::Operation *frOp = rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::ReshapeOp>(
        op, mlir::TypeRange{reOType}, mlir::ValueRange{transOp->getResult(0)}, attrs);
    if (torchScaleOp.use_empty()) {
      rewriter.eraseOp(torchScaleOp);
    }
    return success();
  }

private:
  void insertPageRAndGQAOps(ConversionPatternRewriter &rewriter, llvm::SmallVector<mlir::Value> &inVals,
                            llvm::ArrayRef<int64_t> &qShape, llvm::ArrayRef<int64_t> &kvShape, mlir::Type &inEType,
                            mlir::Location loc, int64_t batch, int64_t head, mlir::Operation *&reOp) const {
    mlir::Value blockTableVal = inVals[2];
    mlir::Type blockTableType = blockTableVal.getType();
    llvm::ArrayRef<int64_t> blockShape;
    getShapeOfType(blockTableType, blockShape);

    llvm::SmallVector<int64_t> newInShape;
    copyRef2Vec(kvShape, newInShape);
    newInShape[2] *= blockShape[1];
    newInShape[0] = batch;
    auto newType = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(newInShape), inEType);
    llvm::SmallVector<mlir::NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    attrs.push_back(rewriter.getNamedAttr("mode", rewriter.getI64IntegerAttr(2)));
    attrs.push_back(rewriter.getNamedAttr("block_size", rewriter.getI64IntegerAttr(kvShape[2])));
    mlir::Operation *none0Op = rewriter.create<tx8be_mlir::tx8be::NoneOp>(loc);
    rewriter.setInsertionPointAfter(none0Op);
    mlir::Operation *none1Op = rewriter.create<tx8be_mlir::tx8be::NoneOp>(none0Op->getLoc());
    rewriter.setInsertionPointAfter(none1Op);
    mlir::Operation *pageROp = rewriter.create<tx8be_mlir::tx8be::PageROp>(
        none1Op->getLoc(), mlir::TypeRange{newType},
        mlir::ValueRange{inVals[0], none0Op->getResult(0), none1Op->getResult(0), inVals[1], inVals[2]}, attrs);
    rewriter.setInsertionPointAfter(pageROp);
    // attnfwd会被后端换成attinfer
    // qShape[2] / batch > 1 使临时加的，使p/b32d图不加broadcast reshape，规避后端immsize过大问题，等后端p/b32d支持pager和attniner融合才放开
    // if (kvShape[1] == 1 || kvShape[1] == head) {
    if ((qShape[2] * 1.0 / batch > 1 || batch > 16) && (kvShape[1] == 1 || kvShape[1] == head)) {
      reOp = pageROp;
    } else {
      llvm::SmallVector<int64_t> bdOShape = newInShape;
      auto it = bdOShape.begin() + 2;
      bdOShape.insert(it, head / newInShape[1]);
      attrs.pop_back();
      attrs.pop_back();
      llvm::SmallVector<int64_t> bdDims({0, 1, 3, 4});
      attrs.push_back(
          rewriter.getNamedAttr("broadcast_dimensions", rewriter.getI64TensorAttr(llvm::ArrayRef<int64_t>(bdDims))));
      auto bdOType = mlir::RankedTensorType::get(bdOShape, inEType);
      mlir::Operation *bdimOp = rewriter.create<tx8be_mlir::tx8be::BroadcastInDimOp>(
          pageROp->getLoc(), mlir::TypeRange{bdOType}, mlir::ValueRange{pageROp->getResult(0)}, attrs);
      rewriter.setInsertionPointAfter(bdimOp);
      llvm::SmallVector<int64_t> reOShape = newInShape;
      reOShape[1] = head;
      auto reOType = mlir::RankedTensorType::get(reOShape, inEType);
      attrs.pop_back();
      attrs.push_back(rewriter.getNamedAttr("target_shape", rewriter.getI64ArrayAttr(reOShape)));
      reOp = rewriter.create<tx8be_mlir::tx8be::ReshapeOp>(bdimOp->getLoc(), mlir::TypeRange{reOType},
                                                           mlir::ValueRange{bdimOp->getResult(0)}, attrs);
      rewriter.setInsertionPointAfter(reOp);
    }
  }
  void getEleTypeOfType(mlir::Type &type, mlir::Type &eType) const {
    eType = type;
    if (mlir::ShapedType shapedType = llvm::dyn_cast<mlir::ShapedType>(type)) {
      eType = shapedType.getElementType();
    }
  }
  void getShapeOfType(mlir::Type &type, llvm::ArrayRef<int64_t> &shape) const {
    if (mlir::ShapedType shapedType = llvm::dyn_cast<mlir::ShapedType>(type)) {
      shape = shapedType.getShape();
    }
  }
  void copyRef2Vec(llvm::ArrayRef<int64_t> &in, llvm::SmallVector<int64_t> &out) const {
    size_t size = in.size();
    out.clear();
    for (size_t i = 0; i < size; ++i) {
      out.push_back(in[i]);
    }
  }
};

// Implements handling of rpu.custom_paged_mla_attention op.
template <typename AtenOpT>
class ConvertCustomPagedMLAAttentionOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;

  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    mlir::Value qRopeVal = adaptor.getQropeStates();
    mlir::Value qNopeVal = adaptor.getQnopeStates();
    mlir::Value kRopeVal = adaptor.getKropeStates();
    mlir::Value kvStateVal = adaptor.getKvStates();
    mlir::Type qRopeType = qRopeVal.getType();
    mlir::Type qNopeType = qNopeVal.getType();
    mlir::Type kRopeType = kRopeVal.getType();
    mlir::Type kvStateType = kvStateVal.getType();
    llvm::ArrayRef<int64_t> qRopeShape, qNopeShape, kRopeShape, kvStateShape;
    getShapeOfType(qRopeType, qRopeShape);
    getShapeOfType(qNopeType, qNopeShape);
    getShapeOfType(kRopeType, kRopeShape);
    getShapeOfType(kvStateType, kvStateShape);
    if ((4 != qRopeShape.size()) || (4 != qNopeShape.size()) || (3 != kRopeShape.size()) ||
        (3 != kvStateShape.size())) {
      return op.emitError("rpu.paged_mla_attention state input is not 3 or 4 dim.");
    }
    int64_t qRopeHead = qRopeShape[1];
    int64_t qNopeHead = qNopeShape[1];
    if ((qRopeHead != qNopeHead)) {
      return op.emitError("rpu.paged_mla_attention num_attention_head is not statisfied.");
    }
    mlir::Type kRopeEleType = kRopeType;
    mlir::Type kvStateEleType = kvStateType;
    mlir::Type qRopeEleType = qRopeType;
    mlir::Type qNopeEleType = qNopeType;
    getEleTypeOfType(kRopeType, kRopeEleType);
    getEleTypeOfType(kvStateType, kvStateEleType);
    getEleTypeOfType(qRopeType, qRopeEleType);
    getEleTypeOfType(qNopeType, qNopeEleType);
    if ((qRopeEleType != qNopeEleType) || (kRopeEleType != kvStateEleType)) {
      return op.emitError("rpu.paged_mla_attention input type is not statisfied.");
    }
    llvm::ArrayRef<int64_t> qLenShape;
    mlir::Value qLenVal = adaptor.getQLens();
    mlir::Type qLenType = qLenVal.getType();
    getShapeOfType(qLenType, qLenShape);
    if (2 != qLenShape.size()) {
      return op.emitError("rpu.paged_attention qlens is not 2 dim.");
    }
    int64_t batch = qLenShape[0];
    mlir::Operation *kRopeReshapeOp = nullptr, *kvReshapeOp = nullptr;
    mlir::Value contextVal = adaptor.getContextLens();
    llvm::SmallVector<mlir::Value> inVals({kRopeVal, contextVal, adaptor.getBlockTables()});
    insertPageRAndReshapeOps(rewriter, inVals, kRopeShape, kRopeEleType, op.getLoc(), batch, kRopeReshapeOp);
    inVals[0] = kvStateVal;
    insertPageRAndReshapeOps(rewriter, inVals, kvStateShape, kvStateEleType, kRopeReshapeOp->getLoc(), batch,
                             kvReshapeOp);

    // add scale const ops
    llvm::SmallVector<int64_t> scaleShape({1});
    auto scalesType = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(scaleShape), rewriter.getF32Type());
    auto &scaleOperand = op.getScaleValueMutable();
    mlir::Value scaleVal = scaleOperand.get();
    if (!scaleVal) {
      return op.emitError("rpu.paged_mla_attention called but get scale value failed.");
    }

    float scale;
    auto torchScaleOp = llvm::dyn_cast<mlir::torch::Torch::ConstantFloatOp>(scaleVal.getDefiningOp());
    if (!torchScaleOp) {
      return op.emitError("rpu.paged_attention called but scale value op convert failed.");
    } else {
      scale = torchScaleOp.getValue().convertToFloat();
    }
    llvm::SmallVector<float> scales({scale});
    auto scaleElems = mlir::DenseElementsAttr::get(scalesType, llvm::ArrayRef<float>(scales));
    llvm::SmallVector<mlir::NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    attrs.push_back(rewriter.getNamedAttr("values", scaleElems));
    rewriter.setInsertionPointAfter(kvReshapeOp);
    mlir::Operation *scaleOp =
        rewriter.create<tx8be_mlir::tx8be::ConstantOp>(kvReshapeOp->getLoc(), scalesType, ValueRange{}, attrs);
    rewriter.setInsertionPointAfter(scaleOp);
    llvm::SmallVector<int64_t> concateQShape, concateKvShape;
    copyRef2Vec(qNopeShape, concateQShape);
    concateQShape[concateQShape.size() - 1] += qRopeShape[qRopeShape.size() - 1];
    llvm::ArrayRef<int64_t> kRopeReShape, kvStateReShape;
    mlir::Type kRopeReType = kRopeReshapeOp->getResult(0).getType();
    getShapeOfType(kRopeReType, kRopeReShape);
    mlir::Type kvReType = kvReshapeOp->getResult(0).getType();
    getShapeOfType(kvReType, kvStateReShape);
    copyRef2Vec(kRopeReShape, concateKvShape);
    concateKvShape[concateKvShape.size() - 1] += kvStateReShape[kvStateReShape.size() - 1];
    attrs.pop_back();
    mlir::Type concateQType = mlir::RankedTensorType::get(concateQShape, qNopeEleType);
    attrs.push_back(rewriter.getNamedAttr("dimension", rewriter.getI64IntegerAttr(concateQShape.size() - 1)));
    mlir::Operation *qConcateOp = rewriter.create<tx8be_mlir::tx8be::ConcatenateOp>(
        scaleOp->getLoc(), mlir::TypeRange{concateQType}, mlir::ValueRange{qNopeVal, qRopeVal}, attrs);
    rewriter.setInsertionPointAfter(qConcateOp);
    mlir::Type concateKvType = mlir::RankedTensorType::get(concateKvShape, kRopeEleType);
    mlir::Operation *kvConcateOp = rewriter.create<tx8be_mlir::tx8be::ConcatenateOp>(
        qConcateOp->getLoc(), mlir::TypeRange{concateKvType},
        mlir::ValueRange{kvReshapeOp->getResult(0), kRopeReshapeOp->getResult(0)}, attrs);
    rewriter.setInsertionPointAfter(kvConcateOp);
    llvm::SmallVector<int64_t> outOShape;
    copyRef2Vec(qNopeShape, outOShape);
    outOShape.pop_back();
    auto outOType = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(outOShape), rewriter.getF32Type());
    attrs.pop_back();
    attrs.push_back(rewriter.getNamedAttr("inverted_scale", rewriter.getI8IntegerAttr((scale > 1.0f) ? 0 : 1)));
    attrs.push_back(rewriter.getNamedAttr("start_seq_mode", rewriter.getI32IntegerAttr(1)));
    attrs.push_back(rewriter.getNamedAttr("v_head_dim", rewriter.getI32IntegerAttr(qNopeShape[qNopeShape.size() - 1])));
    mlir::Operation *attnFwdOp = rewriter.create<tx8be_mlir::tx8be::AttnFwdOp>(
        kvConcateOp->getLoc(), mlir::TypeRange{qNopeType, outOType},
        mlir::ValueRange{qConcateOp->getResult(0), kvConcateOp->getResult(0), kvConcateOp->getResult(0),
                         scaleOp->getResult(0), contextVal, qLenVal},
        attrs);
    rewriter.setInsertionPointAfter(attnFwdOp);
    attrs.pop_back_n(3);
    attrs.push_back(rewriter.getNamedAttr("select_idx", rewriter.getI64IntegerAttr(0)));

    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::TupleSelectOp>(
        op, mlir::TypeRange{qNopeType}, mlir::ValueRange{attnFwdOp->getResult(0), attnFwdOp->getResult(1)}, attrs);

    if (torchScaleOp.use_empty()) {
      rewriter.eraseOp(torchScaleOp);
    }
    return success();
  }

private:
  void insertPageRAndReshapeOps(ConversionPatternRewriter &rewriter, llvm::SmallVector<mlir::Value> &inVals,
                                llvm::ArrayRef<int64_t> &inShape, mlir::Type &inEType, mlir::Location loc,
                                int64_t batch, mlir::Operation *&reOp) const {
    mlir::Value blockTableVal = inVals[2];
    mlir::Type blockTableType = blockTableVal.getType();
    llvm::ArrayRef<int64_t> blockShape;
    getShapeOfType(blockTableType, blockShape);

    llvm::SmallVector<int64_t> newInShape;
    copyRef2Vec(inShape, newInShape);

    newInShape[1] *= blockShape[1];
    newInShape[0] = batch;

    auto newType = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(newInShape), inEType);

    llvm::SmallVector<mlir::NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    attrs.push_back(rewriter.getNamedAttr("block_size", rewriter.getI64IntegerAttr(inShape[1])));
    attrs.push_back(rewriter.getNamedAttr("mode", rewriter.getI64IntegerAttr(2)));

    mlir::Operation *none0Op = rewriter.create<tx8be_mlir::tx8be::NoneOp>(loc);
    rewriter.setInsertionPointAfter(none0Op);
    mlir::Operation *none1Op = rewriter.create<tx8be_mlir::tx8be::NoneOp>(none0Op->getLoc());
    rewriter.setInsertionPointAfter(none1Op);
    mlir::Operation *pageROp = rewriter.create<tx8be_mlir::tx8be::PageROp>(
        none1Op->getLoc(), mlir::TypeRange{newType},
        mlir::ValueRange{inVals[0], none0Op->getResult(0), none1Op->getResult(0), inVals[1], inVals[2]}, attrs);

    rewriter.setInsertionPointAfter(pageROp);
    llvm::SmallVector<int64_t> reOShape = newInShape;
    auto it = reOShape.begin() + 1;
    reOShape.insert(it, 1);
    auto reOType = mlir::RankedTensorType::get(reOShape, inEType);
    attrs.pop_back();
    attrs.pop_back();
    attrs.push_back(rewriter.getNamedAttr("target_shape", rewriter.getI64ArrayAttr(reOShape)));
    reOp = rewriter.create<tx8be_mlir::tx8be::ReshapeOp>(pageROp->getLoc(), mlir::TypeRange{reOType},
                                                         mlir::ValueRange{pageROp->getResult(0)}, attrs);
    rewriter.setInsertionPointAfter(reOp);
  }
  void getEleTypeOfType(mlir::Type &type, mlir::Type &eType) const {
    eType = type;
    if (mlir::ShapedType shapedType = llvm::dyn_cast<mlir::ShapedType>(type)) {
      eType = shapedType.getElementType();
    }
  }
  void getShapeOfType(mlir::Type &type, llvm::ArrayRef<int64_t> &shape) const {
    if (mlir::ShapedType shapedType = llvm::dyn_cast<mlir::ShapedType>(type)) {
      shape = shapedType.getShape();
    }
  }
  void copyRef2Vec(llvm::ArrayRef<int64_t> &in, llvm::SmallVector<int64_t> &out) const {
    size_t size = in.size();
    out.clear();
    for (size_t i = 0; i < size; ++i) {
      out.push_back(in[i]);
    }
  }
};

// Implements handling of rpu.custom_paged_mla_sparse_attention op.
template <typename AtenOpT>
class ConvertCustomPagedMLASparseAttentionOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;

  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    mlir::Value qRopeVal = adaptor.getQropeStates();
    mlir::Value qNopeVal = adaptor.getQnopeStates();
    mlir::Value kRopeVal = adaptor.getKropeStates();
    mlir::Value kvStateVal = adaptor.getKvStates();
    mlir::Type qRopeType = qRopeVal.getType();
    mlir::Type qNopeType = qNopeVal.getType();
    mlir::Type kRopeType = kRopeVal.getType();
    mlir::Type kvStateType = kvStateVal.getType();
    llvm::ArrayRef<int64_t> qRopeShape, qNopeShape, kRopeShape, kvStateShape;
    getShapeOfType(qRopeType, qRopeShape);
    getShapeOfType(qNopeType, qNopeShape);
    getShapeOfType(kRopeType, kRopeShape);
    getShapeOfType(kvStateType, kvStateShape);
    if ((4 != qRopeShape.size()) || (4 != qNopeShape.size()) || (3 != kRopeShape.size()) ||
        (3 != kvStateShape.size())) {
      return op.emitError("rpu.paged_mla_sparse_attention state input is not 3 or 4 dim.");
    }
    int64_t qRopeHead = qRopeShape[1];
    int64_t qNopeHead = qNopeShape[1];
    if ((qRopeHead != qNopeHead)) {
      return op.emitError("rpu.paged_mla_sparse_attention num_attention_head "
                          "is not statisfied.");
    }
    mlir::Type kRopeEleType = kRopeType;
    mlir::Type kvStateEleType = kvStateType;
    mlir::Type qRopeEleType = qRopeType;
    mlir::Type qNopeEleType = qNopeType;
    getEleTypeOfType(kRopeType, kRopeEleType);
    getEleTypeOfType(kvStateType, kvStateEleType);
    getEleTypeOfType(qRopeType, qRopeEleType);
    getEleTypeOfType(qNopeType, qNopeEleType);
    if ((qRopeEleType != qNopeEleType) || (kRopeEleType != kvStateEleType)) {
      return op.emitError("rpu.paged_mla_sparse_attention input type is not statisfied.");
    }
    llvm::ArrayRef<int64_t> qLenShape;
    mlir::Value qLenVal = adaptor.getQLens();
    mlir::Type qLenType = qLenVal.getType();
    getShapeOfType(qLenType, qLenShape);
    if (2 != qLenShape.size()) {
      return op.emitError("rpu.paged_mla_sparse_attention qlens is not 2 dim.");
    }
    int64_t batch = qLenShape[0];
    mlir::Operation *kRopeReshapeOp = nullptr, *kvReshapeOp = nullptr;
    mlir::Value contextVal = adaptor.getContextLens();
    llvm::SmallVector<mlir::Value> inVals(
        {kRopeVal, contextVal, adaptor.getBlockTables(), adaptor.getQLens(), adaptor.getTopkIndices()});
    insertSparsePageRAndReshapeOps(rewriter, inVals, kRopeShape, kRopeEleType, op.getLoc(), batch, kRopeReshapeOp);
    inVals[0] = kvStateVal;
    insertSparsePageRAndReshapeOps(rewriter, inVals, kvStateShape, kvStateEleType, kRopeReshapeOp->getLoc(), batch,
                                   kvReshapeOp);

    // add scale const ops
    llvm::SmallVector<int64_t> scaleShape({1});
    auto scalesType = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(scaleShape), rewriter.getF32Type());
    auto &scaleOperand = op.getScaleValueMutable();
    mlir::Value scaleVal = scaleOperand.get();
    if (!scaleVal) {
      return op.emitError("rpu.paged_mla_sparse_attention called but get scale value failed.");
    }

    float scale;
    auto torchScaleOp = llvm::dyn_cast<mlir::torch::Torch::ConstantFloatOp>(scaleVal.getDefiningOp());
    if (!torchScaleOp) {
      return op.emitError("rpu.paged_mla_sparse_attention called but scale "
                          "value op convert failed.");
    } else {
      scale = torchScaleOp.getValue().convertToFloat();
    }
    llvm::SmallVector<float> scales({scale});
    auto scaleElems = mlir::DenseElementsAttr::get(scalesType, llvm::ArrayRef<float>(scales));
    llvm::SmallVector<mlir::NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    attrs.push_back(rewriter.getNamedAttr("values", scaleElems));
    rewriter.setInsertionPointAfter(kvReshapeOp);
    mlir::Operation *scaleOp =
        rewriter.create<tx8be_mlir::tx8be::ConstantOp>(kvReshapeOp->getLoc(), scalesType, ValueRange{}, attrs);
    rewriter.setInsertionPointAfter(scaleOp);
    llvm::SmallVector<int64_t> concateQShape, concateKvShape;
    copyRef2Vec(qNopeShape, concateQShape);
    concateQShape[concateQShape.size() - 1] += qRopeShape[qRopeShape.size() - 1];
    llvm::ArrayRef<int64_t> kRopeReShape, kvStateReShape;
    mlir::Type kRopeReType = kRopeReshapeOp->getResult(0).getType();
    getShapeOfType(kRopeReType, kRopeReShape);
    mlir::Type kvReType = kvReshapeOp->getResult(0).getType();
    getShapeOfType(kvReType, kvStateReShape);
    copyRef2Vec(kRopeReShape, concateKvShape);
    concateKvShape[concateKvShape.size() - 1] += kvStateReShape[kvStateReShape.size() - 1];
    attrs.pop_back();
    mlir::Type concateQType = mlir::RankedTensorType::get(concateQShape, qNopeEleType);
    attrs.push_back(rewriter.getNamedAttr("dimension", rewriter.getI64IntegerAttr(concateQShape.size() - 1)));
    mlir::Operation *qConcateOp = rewriter.create<tx8be_mlir::tx8be::ConcatenateOp>(
        scaleOp->getLoc(), mlir::TypeRange{concateQType}, mlir::ValueRange{qNopeVal, qRopeVal}, attrs);
    rewriter.setInsertionPointAfter(qConcateOp);
    mlir::Type concateKvType = mlir::RankedTensorType::get(concateKvShape, kRopeEleType);
    mlir::Operation *kvConcateOp = rewriter.create<tx8be_mlir::tx8be::ConcatenateOp>(
        qConcateOp->getLoc(), mlir::TypeRange{concateKvType},
        mlir::ValueRange{kvReshapeOp->getResult(0), kRopeReshapeOp->getResult(0)}, attrs);
    rewriter.setInsertionPointAfter(kvConcateOp);
    llvm::SmallVector<int64_t> outOShape;
    copyRef2Vec(qNopeShape, outOShape);
    outOShape.pop_back();
    auto outOType = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(outOShape), rewriter.getF32Type());
    attrs.pop_back();
    attrs.push_back(rewriter.getNamedAttr("inverted_scale", rewriter.getI8IntegerAttr((scale > 1.0f) ? 0 : 1)));
    attrs.push_back(rewriter.getNamedAttr("start_seq_mode", rewriter.getI32IntegerAttr(1)));
    attrs.push_back(rewriter.getNamedAttr("v_head_dim", rewriter.getI32IntegerAttr(qNopeShape[qNopeShape.size() - 1])));
    mlir::Operation *attnFwdOp = rewriter.create<tx8be_mlir::tx8be::AttnFwdOp>(
        kvConcateOp->getLoc(), mlir::TypeRange{qNopeType, outOType},
        mlir::ValueRange{qConcateOp->getResult(0), kvConcateOp->getResult(0), kvConcateOp->getResult(0),
                         scaleOp->getResult(0), contextVal, qLenVal},
        attrs);
    rewriter.setInsertionPointAfter(attnFwdOp);
    attrs.pop_back_n(3);
    attrs.push_back(rewriter.getNamedAttr("select_idx", rewriter.getI64IntegerAttr(0)));

    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::TupleSelectOp>(
        op, mlir::TypeRange{qNopeType}, mlir::ValueRange{attnFwdOp->getResult(0), attnFwdOp->getResult(1)}, attrs);

    if (torchScaleOp.use_empty()) {
      rewriter.eraseOp(torchScaleOp);
    }
    return success();
  }

private:
  void insertSparsePageRAndReshapeOps(ConversionPatternRewriter &rewriter, llvm::SmallVector<mlir::Value> &inVals,
                                      llvm::ArrayRef<int64_t> &inShape, mlir::Type &inEType, mlir::Location loc,
                                      int64_t batch, mlir::Operation *&reOp) const {
    llvm::SmallVector<int64_t> newInShape;
    copyRef2Vec(inShape, newInShape);
    size_t shapeSize = newInShape.size();
    newInShape[shapeSize - 2] *= newInShape[0];
    newInShape[shapeSize - 2] /= batch;
    newInShape[0] = batch;
    auto newType = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(newInShape), inEType);
    llvm::SmallVector<mlir::NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    attrs.push_back(rewriter.getNamedAttr("target_shape", rewriter.getI64ArrayAttr(newInShape)));
    mlir::Operation *reshape0Op = rewriter.create<tx8be_mlir::tx8be::ReshapeOp>(loc, mlir::TypeRange{newType},
                                                                                mlir::ValueRange{inVals[0]}, attrs);
    rewriter.setInsertionPointAfter(reshape0Op);
    mlir::Value contextVal = inVals[1];
    mlir::Value qLensVal = inVals[2];
    attrs.pop_back();
    attrs.push_back(rewriter.getNamedAttr("block_size", rewriter.getI64IntegerAttr(inShape[shapeSize - 2])));
    mlir::Operation *sparsePageROp = rewriter.create<tx8be_mlir::tx8be::PagerSparseOp>(
        reshape0Op->getLoc(), mlir::TypeRange{newType},
        mlir::ValueRange{reshape0Op->getResult(0), inVals[1], inVals[4], inVals[3], inVals[2]}, attrs);

    rewriter.setInsertionPointAfter(sparsePageROp);
    llvm::SmallVector<int64_t> reOShape = newInShape;
    auto it = reOShape.begin() + 1;
    reOShape.insert(it, 1);
    auto reOType = mlir::RankedTensorType::get(reOShape, inEType);
    attrs.pop_back();
    attrs.push_back(rewriter.getNamedAttr("target_shape", rewriter.getI64ArrayAttr(reOShape)));
    reOp = rewriter.create<tx8be_mlir::tx8be::ReshapeOp>(sparsePageROp->getLoc(), mlir::TypeRange{reOType},
                                                         mlir::ValueRange{sparsePageROp->getResult(0)}, attrs);
    rewriter.setInsertionPointAfter(reOp);
  }
  void getEleTypeOfType(mlir::Type &type, mlir::Type &eType) const {
    eType = type;
    if (mlir::ShapedType shapedType = llvm::dyn_cast<mlir::ShapedType>(type)) {
      eType = shapedType.getElementType();
    }
  }
  void getShapeOfType(mlir::Type &type, llvm::ArrayRef<int64_t> &shape) const {
    if (mlir::ShapedType shapedType = llvm::dyn_cast<mlir::ShapedType>(type)) {
      shape = shapedType.getShape();
    }
  }
  void copyRef2Vec(llvm::ArrayRef<int64_t> &in, llvm::SmallVector<int64_t> &out) const {
    size_t size = in.size();
    out.clear();
    for (size_t i = 0; i < size; ++i) {
      out.push_back(in[i]);
    }
  }
};

// Torch rpu.kv_cpmpressor are converted to tx8be.FusedKvCompress .
template <typename AtenOpT>
class ConvertKvCompressorOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;

  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    // Value input = adaptor.getInput();
    Value kv_state_cache = adaptor.getKvStateCache();
    Value score_state_cache = adaptor.getScoreStateCache();
    Value state_block_tables = adaptor.getStateBlockTables();
    Value ape = adaptor.getApe();
    Value sparse_cache_loc = adaptor.getSparseCacheLoc();
    Value rms_norm_weight = adaptor.getRmsNormWeight();
    Value positions = adaptor.getPositions();
    Value cos_cache = adaptor.getCosCache();
    Value sin_cache = adaptor.getSinCache();
    Value qlens = adaptor.getQLens();
    Value kv_sparse_cache = adaptor.getKvSparseCache();

    Value rms_norm_eps_v = op.getRmsNormEps();
    Value rope_head_dim_v = op.getRopeHeadDim();
    Value compress_ratio_v = op.getCompressRatio();
    Value overlap_v = op.getOverlap();

    auto scoreStateCacheTy = score_state_cache.getType();

    if (isa<Torch::NoneType>(scoreStateCacheTy)) {
      rewriter.setInsertionPoint(op);
      score_state_cache = rewriter.create<tx8be_mlir::tx8be::NoneOp>(op.getLoc()).getResult();
    }

    double eps = 0.0;
    if (!matchPattern(rms_norm_eps_v, m_TorchConstantFloat(&eps))) {
      return op.emitError("rpu.kv_cpmpressor: convert rms_norm_eps failed.");
    }
    float eps_float = static_cast<float>(eps); // 再转换为 float

    int64_t rope_head_dim = 0;
    if (!matchPattern(rope_head_dim_v, m_TorchConstantInt(&rope_head_dim))) {
      return op.emitError("rpu.kv_cpmpressor: convert rope_head_dim failed.");
    }

    int64_t compress_ratio = 0;
    if (!matchPattern(compress_ratio_v, m_TorchConstantInt(&compress_ratio))) {
      return op.emitError("rpu.kv_cpmpressor: convert compress_ratio failed.");
    }

    int64_t overlap = 0;
    if (!matchPattern(overlap_v, m_TorchConstantInt(&overlap))) {
      return op.emitError("rpu.kv_cpmpressor: convert overlap failed.");
    }

    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));

    llvm::SmallVector<mlir::NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    attrs.push_back(rewriter.getNamedAttr("rope_head_dim", rewriter.getI64IntegerAttr(rope_head_dim)));
    attrs.push_back(rewriter.getNamedAttr("compress_ratio", rewriter.getI64IntegerAttr(compress_ratio)));
    attrs.push_back(rewriter.getNamedAttr("overlap", rewriter.getI64IntegerAttr(overlap)));
    attrs.push_back(rewriter.getNamedAttr("rms_norm_epsilon", rewriter.getF32FloatAttr(eps_float)));
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::FusedKvCompressOp>(
        op, outputTy,
        mlir::ValueRange{state_block_tables, ape, qlens, positions, rms_norm_weight, kv_state_cache, score_state_cache,
                         sparse_cache_loc, cos_cache, sin_cache, kv_sparse_cache},
        attrs);

    return success();
  }
};

template <typename AtenOpT>
class ConvertCustomPagedSparseAttentionInferOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;

  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    mlir::Value qVal = adaptor.getQStates();
    mlir::Value kvStateVal = adaptor.getKvStates();
    mlir::Type qType = qVal.getType();
    mlir::Type kvStateType = kvStateVal.getType();
    llvm::ArrayRef<int64_t> qShape, kvStateShape;
    getShapeOfType(qType, qShape);
    getShapeOfType(kvStateType, kvStateShape);
    if ((4 != qShape.size()) || (3 != kvStateShape.size())) {
      return op.emitError("rpu.paged_sparse_attention_infer state input is not 3 or 4 dim.");
    }
    int64_t qHead = qShape[1];
    mlir::Type kvStateEleType = kvStateType;
    mlir::Type qEleType = qType;
    getEleTypeOfType(kvStateType, kvStateEleType);
    getEleTypeOfType(qType, qEleType);

    mlir::Value attnSinkVal = adaptor.getAttnSink();
    llvm::ArrayRef<int64_t> qLenShape;
    mlir::Value qLenVal = adaptor.getQLens();
    mlir::Type qLenType = qLenVal.getType();
    getShapeOfType(qLenType, qLenShape);
    if (2 != qLenShape.size()) {
      return op.emitError("rpu.paged_sparse_attention_infer qlens is not 2 dim.");
    }
    mlir::Value windowSizeVal = op.getWindowSize();
    int64_t windowSize = windowSizeVal.getDefiningOp<mlir::torch::Torch::ConstantIntOp>().getValue();

    int64_t batch = qLenShape[0];
    mlir::Operation *kReshapeOp = nullptr, *kvReshapeOp = nullptr;
    mlir::Value contextVal = adaptor.getContextLens();
    llvm::SmallVector<mlir::Value> inVals({kvStateVal, contextVal, adaptor.getBlockTables()});
    insertPageRAndReshapeOps(rewriter, inVals, kvStateShape, kvStateEleType, op.getLoc(), batch, windowSize,
                             kvReshapeOp);

    mlir::Value kvSparseVal = adaptor.getKvSparseCache();
    mlir::Operation *kvSparseOp = nullptr;
    bool hasComPress = !isa<Torch::NoneType>(kvSparseVal.getType());
    if (hasComPress) {
      llvm::ArrayRef<int64_t> shape;
      mlir::Type type = kvSparseVal.getType();
      getShapeOfType(type, shape);
      mlir::Value sparseContextVal = adaptor.getSparseContextLens();
      llvm::SmallVector<mlir::Value> sparseIn({kvSparseVal, sparseContextVal, adaptor.getSparseBlockTables()});
      insertPageRAndReshapeOps(rewriter, sparseIn, shape, kvStateEleType, op.getLoc(), batch, 0, kvSparseOp);
    }

    // add scale const ops
    llvm::SmallVector<int64_t> scaleShape({1});
    auto scalesType = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(scaleShape), rewriter.getF32Type());
    auto &scaleOperand = op.getScaleValueMutable();
    mlir::Value scaleVal = scaleOperand.get();
    if (!scaleVal) {
      return op.emitError("rpu.paged_sparse_attention_infer called but get scale value failed.");
    }
    float scale;
    auto torchScaleOp = llvm::dyn_cast<mlir::torch::Torch::ConstantFloatOp>(scaleVal.getDefiningOp());
    if (!torchScaleOp) {
      return op.emitError("rpu.paged_sparse_attention_infer called but scale value op convert failed.");
    } else {
      scale = torchScaleOp.getValue().convertToFloat();
    }
    llvm::SmallVector<float> scales({scale});
    auto scaleElems = mlir::DenseElementsAttr::get(scalesType, llvm::ArrayRef<float>(scales));
    llvm::SmallVector<mlir::NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    attrs.push_back(rewriter.getNamedAttr("values", scaleElems));
    rewriter.setInsertionPointAfter(kvReshapeOp);
    mlir::Operation *scaleOp =
        rewriter.create<tx8be_mlir::tx8be::ConstantOp>(kvReshapeOp->getLoc(), scalesType, ValueRange{}, attrs);
    rewriter.setInsertionPointAfter(scaleOp);

    llvm::SmallVector<int64_t> outOShape;
    copyRef2Vec(qShape, outOShape);
    outOShape.pop_back();
    auto outOType = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(outOShape), rewriter.getF32Type());

    attrs.pop_back();
    attrs.push_back(rewriter.getNamedAttr("window_size", rewriter.getI32IntegerAttr(windowSize)));
    attrs.push_back(rewriter.getNamedAttr("mask_mode", rewriter.getI8IntegerAttr(2)));
    attrs.push_back(rewriter.getNamedAttr("inverted_scale", rewriter.getI8IntegerAttr((scale > 1.0f) ? 0 : 1)));
    attrs.push_back(rewriter.getNamedAttr("start_seq_mode", rewriter.getI32IntegerAttr(1)));
    attrs.push_back(rewriter.getNamedAttr("v_head_dim", rewriter.getI32IntegerAttr(qShape[qShape.size() - 1])));

    mlir::Type attnSinkType = attnSinkVal.getType();
    mlir::Type attnSinkEleType = attnSinkType;
    getEleTypeOfType(attnSinkType, attnSinkEleType);
    int32_t attn_dtype = 0;
    if (qEleType == attnSinkEleType) {
      attn_dtype = 0;
    } else if (attnSinkEleType.isF32()) {
      attn_dtype = 1;
    } else {
      return op.emitError("rpu.paged_sparse_attention_infer called but get attn_sink type error.");
    }
    attrs.push_back(rewriter.getNamedAttr("attn_dtype", rewriter.getI8IntegerAttr(attn_dtype)));

    mlir::Operation *attnFwdOp = nullptr;
    if (!hasComPress) {
      attrs.push_back(rewriter.getNamedAttr("compress_ratio", rewriter.getI32IntegerAttr(0)));
      rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::SparseAttnInferOp>(
          op, mlir::TypeRange{qType},
          mlir::ValueRange{qVal, kvReshapeOp->getResult(0), kvReshapeOp->getResult(0), scaleOp->getResult(0),
                           contextVal, qLenVal, attnSinkVal,
                           rewriter.create<tx8be_mlir::tx8be::NoneOp>(scaleOp->getLoc()),
                           rewriter.create<tx8be_mlir::tx8be::NoneOp>(scaleOp->getLoc())},
          attrs);
    } else {
      mlir::Value compressRatioVal = op.getCompressRatio();
      int64_t compressRatio = compressRatioVal.getDefiningOp<mlir::torch::Torch::ConstantIntOp>().getValue();
      attrs.push_back(rewriter.getNamedAttr("compress_ratio", rewriter.getI32IntegerAttr(compressRatio)));
      rewriter.setInsertionPointAfter(kvSparseOp);
      rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::SparseAttnInferOp>(
          op, mlir::TypeRange{qType},
          mlir::ValueRange{qVal, kvReshapeOp->getResult(0), kvReshapeOp->getResult(0), scaleOp->getResult(0),
                           contextVal, qLenVal, attnSinkVal, kvSparseOp->getResult(0), kvSparseOp->getResult(0)},
          attrs);
    }

    if (torchScaleOp.use_empty()) {
      rewriter.eraseOp(torchScaleOp);
    }
    return success();
  }

private:
  void insertPageRAndReshapeOps(ConversionPatternRewriter &rewriter, llvm::SmallVector<mlir::Value> &inVals,
                                llvm::ArrayRef<int64_t> &inShape, mlir::Type &inEType, mlir::Location loc,
                                int64_t batch, int64_t window, mlir::Operation *&reOp) const {
    mlir::Value blockTableVal = inVals[2];
    mlir::Type blockTableType = blockTableVal.getType();
    llvm::ArrayRef<int64_t> blockShape;
    getShapeOfType(blockTableType, blockShape);

    llvm::SmallVector<int64_t> newInShape;
    copyRef2Vec(inShape, newInShape);

    newInShape[1] *= blockShape[1];
    newInShape[0] = batch;

    auto newType = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(newInShape), inEType);

    llvm::SmallVector<mlir::NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    attrs.push_back(rewriter.getNamedAttr("block_size", rewriter.getI64IntegerAttr(inShape[1])));
    attrs.push_back(rewriter.getNamedAttr("mode", rewriter.getI64IntegerAttr(2)));
    attrs.push_back(rewriter.getNamedAttr("last_window_len", rewriter.getI64IntegerAttr(window)));

    mlir::Operation *none0Op = rewriter.create<tx8be_mlir::tx8be::NoneOp>(loc);
    rewriter.setInsertionPointAfter(none0Op);
    mlir::Operation *none1Op = rewriter.create<tx8be_mlir::tx8be::NoneOp>(none0Op->getLoc());
    rewriter.setInsertionPointAfter(none1Op);
    mlir::Operation *pageROp = rewriter.create<tx8be_mlir::tx8be::PageROp>(
        none1Op->getLoc(), mlir::TypeRange{newType},
        mlir::ValueRange{inVals[0], none0Op->getResult(0), none1Op->getResult(0), inVals[1], inVals[2]}, attrs);

    rewriter.setInsertionPointAfter(pageROp);
    llvm::SmallVector<int64_t> reOShape = newInShape;
    auto it = reOShape.begin() + 1;
    reOShape.insert(it, 1);
    auto reOType = mlir::RankedTensorType::get(reOShape, inEType);
    attrs.pop_back();
    attrs.pop_back();
    attrs.push_back(rewriter.getNamedAttr("target_shape", rewriter.getI64ArrayAttr(reOShape)));
    reOp = rewriter.create<tx8be_mlir::tx8be::ReshapeOp>(pageROp->getLoc(), mlir::TypeRange{reOType},
                                                         mlir::ValueRange{pageROp->getResult(0)}, attrs);
    rewriter.setInsertionPointAfter(reOp);
  }
  void getEleTypeOfType(mlir::Type &type, mlir::Type &eType) const {
    eType = type;
    if (mlir::ShapedType shapedType = llvm::dyn_cast<mlir::ShapedType>(type)) {
      eType = shapedType.getElementType();
    }
  }
  void getShapeOfType(mlir::Type &type, llvm::ArrayRef<int64_t> &shape) const {
    if (mlir::ShapedType shapedType = llvm::dyn_cast<mlir::ShapedType>(type)) {
      shape = shapedType.getShape();
    }
  }
  void copyRef2Vec(llvm::ArrayRef<int64_t> &in, llvm::SmallVector<int64_t> &out) const {
    size_t size = in.size();
    out.clear();
    for (size_t i = 0; i < size; ++i) {
      out.push_back(in[i]);
    }
  }
};

template <typename AtenOpT>
class ConvertCustomPagedSparseAttentionOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;

  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    mlir::Value qVal = adaptor.getQStates();
    mlir::Value kvStateVal = adaptor.getKvStates();
    mlir::Type qType = qVal.getType();
    mlir::Type kvStateType = kvStateVal.getType();
    llvm::ArrayRef<int64_t> qShape, kvStateShape;
    getShapeOfType(qType, qShape);
    getShapeOfType(kvStateType, kvStateShape);
    if ((4 != qShape.size()) || (3 != kvStateShape.size())) {
      return op.emitError("rpu.paged_sparse_attention state input is not 3 or 4 dim.");
    }
    int64_t qHead = qShape[1];
    mlir::Type kvStateEleType = kvStateType;
    mlir::Type qEleType = qType;
    getEleTypeOfType(kvStateType, kvStateEleType);
    getEleTypeOfType(qType, qEleType);

    mlir::Value attnSinkVal = adaptor.getAttnSink();
    llvm::ArrayRef<int64_t> qLenShape;
    mlir::Value qLenVal = adaptor.getQLens();
    mlir::Type qLenType = qLenVal.getType();
    getShapeOfType(qLenType, qLenShape);
    if (2 != qLenShape.size()) {
      return op.emitError("rpu.paged_sparse_attention qlens is not 2 dim.");
    }
    int64_t batch = qLenShape[0];
    mlir::Operation *kReshapeOp = nullptr, *kvReshapeOp = nullptr;
    mlir::Value contextVal = adaptor.getContextLens();
    llvm::SmallVector<mlir::Value> inVals({kvStateVal, contextVal, adaptor.getBlockTables()});
    insertPageRAndReshapeOps(rewriter, inVals, kvStateShape, kvStateEleType, op.getLoc(), batch, kvReshapeOp);

    mlir::Value kvSparseVal = adaptor.getKvSparseCache();
    mlir::Operation *kvSparseOp = nullptr;
    bool hasComPress = !isa<Torch::NoneType>(kvSparseVal.getType());
    if (hasComPress) {
      llvm::ArrayRef<int64_t> shape;
      mlir::Type type = kvSparseVal.getType();
      getShapeOfType(type, shape);
      mlir::Value sparseContextVal = adaptor.getSparseContextLens();
      llvm::SmallVector<mlir::Value> sparseIn({kvSparseVal, sparseContextVal, adaptor.getSparseBlockTables()});
      insertPageRAndReshapeOps(rewriter, sparseIn, shape, kvStateEleType, op.getLoc(), batch, kvSparseOp);
    }

    // add scale const ops
    llvm::SmallVector<int64_t> scaleShape({1});
    auto scalesType = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(scaleShape), rewriter.getF32Type());
    auto &scaleOperand = op.getScaleValueMutable();
    mlir::Value scaleVal = scaleOperand.get();
    if (!scaleVal) {
      return op.emitError("rpu.paged_sparse_attention called but get scale value failed.");
    }
    float scale;
    auto torchScaleOp = llvm::dyn_cast<mlir::torch::Torch::ConstantFloatOp>(scaleVal.getDefiningOp());
    if (!torchScaleOp) {
      return op.emitError("rpu.paged_sparse_attention called but scale value "
                          "op convert failed.");
    } else {
      scale = torchScaleOp.getValue().convertToFloat();
    }
    llvm::SmallVector<float> scales({scale});
    auto scaleElems = mlir::DenseElementsAttr::get(scalesType, llvm::ArrayRef<float>(scales));
    llvm::SmallVector<mlir::NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    attrs.push_back(rewriter.getNamedAttr("values", scaleElems));
    rewriter.setInsertionPointAfter(kvReshapeOp);
    mlir::Operation *scaleOp =
        rewriter.create<tx8be_mlir::tx8be::ConstantOp>(kvReshapeOp->getLoc(), scalesType, ValueRange{}, attrs);
    rewriter.setInsertionPointAfter(scaleOp);

    llvm::SmallVector<int64_t> outOShape;
    copyRef2Vec(qShape, outOShape);
    outOShape.pop_back();
    auto outOType = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(outOShape), rewriter.getF32Type());

    attrs.pop_back();
    mlir::Value windowSizeVal = op.getWindowSize();
    int64_t windowSize = windowSizeVal.getDefiningOp<mlir::torch::Torch::ConstantIntOp>().getValue();
    attrs.push_back(rewriter.getNamedAttr("window_size", rewriter.getI32IntegerAttr(windowSize)));
    attrs.push_back(rewriter.getNamedAttr("mode", rewriter.getI8IntegerAttr(2)));
    attrs.push_back(rewriter.getNamedAttr("inverted_scale", rewriter.getI8IntegerAttr((scale > 1.0f) ? 0 : 1)));
    attrs.push_back(rewriter.getNamedAttr("start_seq_mode", rewriter.getI32IntegerAttr(1)));
    attrs.push_back(rewriter.getNamedAttr("v_head_dim", rewriter.getI32IntegerAttr(qShape[qShape.size() - 1])));
    mlir::Operation *attnFwdOp = nullptr;
    if (!hasComPress) {
      attrs.push_back(rewriter.getNamedAttr("compress_ratio", rewriter.getI32IntegerAttr(0)));
      attnFwdOp = rewriter.create<tx8be_mlir::tx8be::SparseAttnFwdOp>(
          scaleOp->getLoc(), mlir::TypeRange{qType, outOType},
          mlir::ValueRange{qVal, kvReshapeOp->getResult(0), kvReshapeOp->getResult(0), scaleOp->getResult(0),
                           attnSinkVal, rewriter.create<tx8be_mlir::tx8be::NoneOp>(scaleOp->getLoc()),
                           rewriter.create<tx8be_mlir::tx8be::NoneOp>(scaleOp->getLoc()), contextVal, qLenVal},
          attrs);
    } else {
      mlir::Value compressRatioVal = op.getCompressRatio();
      int64_t compressRatio = compressRatioVal.getDefiningOp<mlir::torch::Torch::ConstantIntOp>().getValue();
      attrs.push_back(rewriter.getNamedAttr("compress_ratio", rewriter.getI32IntegerAttr(compressRatio)));
      rewriter.setInsertionPointAfter(kvSparseOp);
      attnFwdOp = rewriter.create<tx8be_mlir::tx8be::SparseAttnFwdOp>(
          kvSparseOp->getLoc(), mlir::TypeRange{qType, outOType},
          mlir::ValueRange{qVal, kvReshapeOp->getResult(0), kvReshapeOp->getResult(0), scaleOp->getResult(0),
                           attnSinkVal, kvSparseOp->getResult(0), kvSparseOp->getResult(0), contextVal, qLenVal},
          attrs);
    }
    rewriter.setInsertionPointAfter(attnFwdOp);
    attrs.pop_back_n(6);
    attrs.push_back(rewriter.getNamedAttr("select_idx", rewriter.getI64IntegerAttr(0)));

    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::TupleSelectOp>(
        op, mlir::TypeRange{qType}, mlir::ValueRange{attnFwdOp->getResult(0), attnFwdOp->getResult(1)}, attrs);

    if (torchScaleOp.use_empty()) {
      rewriter.eraseOp(torchScaleOp);
    }
    return success();
  }

private:
  void insertPageRAndReshapeOps(ConversionPatternRewriter &rewriter, llvm::SmallVector<mlir::Value> &inVals,
                                llvm::ArrayRef<int64_t> &inShape, mlir::Type &inEType, mlir::Location loc,
                                int64_t batch, mlir::Operation *&reOp) const {
    mlir::Value blockTableVal = inVals[2];
    mlir::Type blockTableType = blockTableVal.getType();
    llvm::ArrayRef<int64_t> blockShape;
    getShapeOfType(blockTableType, blockShape);

    llvm::SmallVector<int64_t> newInShape;
    copyRef2Vec(inShape, newInShape);

    newInShape[1] *= blockShape[1];
    newInShape[0] = batch;

    auto newType = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(newInShape), inEType);

    llvm::SmallVector<mlir::NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    attrs.push_back(rewriter.getNamedAttr("block_size", rewriter.getI64IntegerAttr(inShape[1])));
    attrs.push_back(rewriter.getNamedAttr("mode", rewriter.getI64IntegerAttr(2)));

    mlir::Operation *none0Op = rewriter.create<tx8be_mlir::tx8be::NoneOp>(loc);
    rewriter.setInsertionPointAfter(none0Op);
    mlir::Operation *none1Op = rewriter.create<tx8be_mlir::tx8be::NoneOp>(none0Op->getLoc());
    rewriter.setInsertionPointAfter(none1Op);
    mlir::Operation *pageROp = rewriter.create<tx8be_mlir::tx8be::PageROp>(
        none1Op->getLoc(), mlir::TypeRange{newType},
        mlir::ValueRange{inVals[0], none0Op->getResult(0), none1Op->getResult(0), inVals[1], inVals[2]}, attrs);

    rewriter.setInsertionPointAfter(pageROp);
    llvm::SmallVector<int64_t> reOShape = newInShape;
    auto it = reOShape.begin() + 1;
    reOShape.insert(it, 1);
    auto reOType = mlir::RankedTensorType::get(reOShape, inEType);
    attrs.pop_back();
    attrs.pop_back();
    attrs.push_back(rewriter.getNamedAttr("target_shape", rewriter.getI64ArrayAttr(reOShape)));
    reOp = rewriter.create<tx8be_mlir::tx8be::ReshapeOp>(pageROp->getLoc(), mlir::TypeRange{reOType},
                                                         mlir::ValueRange{pageROp->getResult(0)}, attrs);
    rewriter.setInsertionPointAfter(reOp);
  }
  void getEleTypeOfType(mlir::Type &type, mlir::Type &eType) const {
    eType = type;
    if (mlir::ShapedType shapedType = llvm::dyn_cast<mlir::ShapedType>(type)) {
      eType = shapedType.getElementType();
    }
  }
  void getShapeOfType(mlir::Type &type, llvm::ArrayRef<int64_t> &shape) const {
    if (mlir::ShapedType shapedType = llvm::dyn_cast<mlir::ShapedType>(type)) {
      shape = shapedType.getShape();
    }
  }
  void copyRef2Vec(llvm::ArrayRef<int64_t> &in, llvm::SmallVector<int64_t> &out) const {
    size_t size = in.size();
    out.clear();
    for (size_t i = 0; i < size; ++i) {
      out.push_back(in[i]);
    }
  }
};

template <typename AtenOpT>
class ConvertCustomFuseSparseAttentionOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;

  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    mlir::Value qVal = adaptor.getQStates();
    mlir::Value kvStateVal = adaptor.getKvStates();
    mlir::Type qType = qVal.getType();
    mlir::Type kvStateType = kvStateVal.getType();
    llvm::ArrayRef<int64_t> qShape, kvStateShape;
    getShapeOfType(qType, qShape);
    getShapeOfType(kvStateType, kvStateShape);
    if ((4 != qShape.size()) || (3 != kvStateShape.size())) {
      return op.emitError("rpu.paged_sparse_attention state input is not 3 or 4 dim.");
    }
    int64_t qHead = qShape[1];
    mlir::Type kvStateEleType = kvStateType;
    mlir::Type qEleType = qType;
    getEleTypeOfType(kvStateType, kvStateEleType);
    getEleTypeOfType(qType, qEleType);

    mlir::Value attnSinkVal = adaptor.getAttnSink();
    llvm::ArrayRef<int64_t> qLenShape;
    mlir::Value qLenVal = adaptor.getQLens();
    mlir::Type qLenType = qLenVal.getType();
    getShapeOfType(qLenType, qLenShape);
    if (2 != qLenShape.size()) {
      return op.emitError("rpu.paged_sparse_attention qlens is not 2 dim.");
    }

    mlir::Value contextVal = adaptor.getContextLens();
    mlir::Value kvSparseVal = adaptor.getKvSparseCache();
    mlir::Value sparseContextVal = adaptor.getSparseContextLens();
    mlir::Value sparseBlockTables = adaptor.getSparseBlockTables();
    bool hasComPress = !isa<Torch::NoneType>(kvSparseVal.getType());

    mlir::Operation *kvStrideOp = rewriter.create<tx8be_mlir::tx8be::NoneOp>(op.getLoc());
    rewriter.setInsertionPointAfter(kvStrideOp);
    mlir::Operation *kvStartIndicesOp = rewriter.create<tx8be_mlir::tx8be::NoneOp>(op.getLoc());
    rewriter.setInsertionPointAfter(kvStartIndicesOp);
    mlir::Operation *sparseKVStrideOp = rewriter.create<tx8be_mlir::tx8be::NoneOp>(op.getLoc());
    rewriter.setInsertionPointAfter(sparseKVStrideOp);
    mlir::Operation *sparseKVStartIndicesOp = rewriter.create<tx8be_mlir::tx8be::NoneOp>(op.getLoc());
    rewriter.setInsertionPointAfter(sparseKVStartIndicesOp);

    if (!hasComPress) {
      kvSparseVal = rewriter.create<tx8be_mlir::tx8be::NoneOp>(op.getLoc())->getResult(0);
      sparseBlockTables = rewriter.create<tx8be_mlir::tx8be::NoneOp>(op.getLoc())->getResult(0);
      sparseContextVal = rewriter.create<tx8be_mlir::tx8be::NoneOp>(op.getLoc())->getResult(0);
    }

    // add scale const ops
    llvm::SmallVector<int64_t> scaleShape({1});
    auto scalesType = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(scaleShape), rewriter.getF32Type());
    auto &scaleOperand = op.getScaleValueMutable();
    mlir::Value scaleVal = scaleOperand.get();
    if (!scaleVal) {
      return op.emitError("rpu.paged_sparse_attention called but get scale value failed.");
    }
    float scale;
    auto torchScaleOp = llvm::dyn_cast<mlir::torch::Torch::ConstantFloatOp>(scaleVal.getDefiningOp());
    if (!torchScaleOp) {
      return op.emitError("rpu.paged_sparse_attention called but scale value "
                          "op convert failed.");
    } else {
      scale = torchScaleOp.getValue().convertToFloat();
    }
    llvm::SmallVector<float> scales({scale});
    auto scaleElems = mlir::DenseElementsAttr::get(scalesType, llvm::ArrayRef<float>(scales));
    llvm::SmallVector<mlir::NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    attrs.push_back(rewriter.getNamedAttr("values", scaleElems));
    mlir::Operation *scaleOp = rewriter.create<tx8be_mlir::tx8be::ConstantOp>(sparseKVStartIndicesOp->getLoc(),
                                                                              scalesType, ValueRange{}, attrs);
    rewriter.setInsertionPointAfter(scaleOp);

    llvm::SmallVector<int64_t> outOShape;
    copyRef2Vec(qShape, outOShape);
    outOShape.pop_back();
    auto outOType = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(outOShape), rewriter.getF32Type());

    attrs.pop_back();
    mlir::Value windowSizeVal = op.getWindowSize();
    int64_t windowSize = windowSizeVal.getDefiningOp<mlir::torch::Torch::ConstantIntOp>().getValue();
    attrs.push_back(rewriter.getNamedAttr("window_size", rewriter.getI32IntegerAttr(windowSize)));
    attrs.push_back(rewriter.getNamedAttr("mode", rewriter.getI8IntegerAttr(2)));
    attrs.push_back(rewriter.getNamedAttr("inverted_scale", rewriter.getI8IntegerAttr((scale > 1.0f) ? 0 : 1)));
    attrs.push_back(rewriter.getNamedAttr("start_seq_mode", rewriter.getI32IntegerAttr(1)));
    attrs.push_back(rewriter.getNamedAttr("v_head_dim", rewriter.getI32IntegerAttr(qShape[qShape.size() - 1])));
    attrs.push_back(rewriter.getNamedAttr("k_block_size", rewriter.getI64IntegerAttr(kvStateShape[1])));

    int64_t compressRatio = 0;
    int64_t sparseKBlockSize = 0;
    if (hasComPress) {
      mlir::Value compressRatioVal = op.getCompressRatio();
      compressRatio = compressRatioVal.getDefiningOp<mlir::torch::Torch::ConstantIntOp>().getValue();

      llvm::ArrayRef<int64_t> kvSparseShape;
      mlir::Type type = kvSparseVal.getType();
      getShapeOfType(type, kvSparseShape);
      sparseKBlockSize = kvSparseShape[1];
    }
    attrs.push_back(rewriter.getNamedAttr("sparse_k_block_size", rewriter.getI64IntegerAttr(sparseKBlockSize)));
    attrs.push_back(rewriter.getNamedAttr("page_r_mode", rewriter.getI64IntegerAttr(2)));
    attrs.push_back(rewriter.getNamedAttr("compress_ratio", rewriter.getI32IntegerAttr(compressRatio)));

    mlir::Operation *attnFwdOp = rewriter.create<tx8be_mlir::tx8be::FuseSparseAttnFwdOp>(
        scaleOp->getLoc(), mlir::TypeRange{qType, outOType},
        mlir::ValueRange{qVal, scaleOp->getResult(0), attnSinkVal, contextVal, qLenVal, // SparseAttnFwd inputs
                         kvStateVal, kvStrideOp->getResult(0), kvStartIndicesOp->getResult(0),
                         contextVal, // dense KV cache PageR operands
                         kvSparseVal, sparseKVStrideOp->getResult(0), sparseKVStartIndicesOp->getResult(0),
                         sparseContextVal,                             // sparse KV cache PageR operands
                         adaptor.getBlockTables(), sparseBlockTables}, // page info
        attrs);

    rewriter.setInsertionPointAfter(attnFwdOp);
    attrs.pop_back_n(9);
    attrs.push_back(rewriter.getNamedAttr("select_idx", rewriter.getI64IntegerAttr(0)));

    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::TupleSelectOp>(
        op, mlir::TypeRange{qType}, mlir::ValueRange{attnFwdOp->getResult(0), attnFwdOp->getResult(1)}, attrs);

    if (torchScaleOp.use_empty()) {
      rewriter.eraseOp(torchScaleOp);
    }
    return success();
  }

private:
  void getEleTypeOfType(mlir::Type &type, mlir::Type &eType) const {
    eType = type;
    if (mlir::ShapedType shapedType = llvm::dyn_cast<mlir::ShapedType>(type)) {
      eType = shapedType.getElementType();
    }
  }

  void getShapeOfType(mlir::Type &type, llvm::ArrayRef<int64_t> &shape) const {
    if (mlir::ShapedType shapedType = llvm::dyn_cast<mlir::ShapedType>(type)) {
      shape = shapedType.getShape();
    }
  }

  void copyRef2Vec(llvm::ArrayRef<int64_t> &in, llvm::SmallVector<int64_t> &out) const {
    size_t size = in.size();
    out.clear();
    for (size_t i = 0; i < size; ++i) {
      out.push_back(in[i]);
    }
  }
};

// torch.ops.aten.mul.Tensor ops are converted to tx8be.mul .
template <>
LogicalResult ConvertAtenOp<AtenMulTensorOp>::matchAndRewrite(AtenMulTensorOp op, OpAdaptor adaptor,
                                                              ConversionPatternRewriter &rewriter) const {
  Value input1 = adaptor.getSelf(), input2 = adaptor.getOther();
  auto outputTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));

  auto input1_Ty = llvm::dyn_cast<mlir::RankedTensorType>(input1.getType());
  auto input2_Ty = llvm::dyn_cast<mlir::RankedTensorType>(input2.getType());
  auto ele1_Ty = input1_Ty.getElementType();
  auto ele2_Ty = input2_Ty.getElementType();
  auto input1_rank = input1_Ty.getRank();
  auto input2_rank = input2_Ty.getRank();

  llvm::SmallVector<mlir::NamedAttribute> attrs;
  attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
  // TODO
  // 判断是否左右输入都需要广播，如果是的话，手动调用tx8be::BroadCastInShape把左输入广播成需要的形状
  auto leftTy = cast<RankedTensorType>(input1.getType());
  auto rightTy = cast<RankedTensorType>(input2.getType());
  auto left_shape = leftTy.getShape();
  auto right_shape = rightTy.getShape();
  if (left_shape.size() == right_shape.size()) {
    int32_t left_bd = -1;
    int32_t right_bd = -1;
    for (size_t i = 0; i < left_shape.size(); ++i) {
      if (left_shape[i] == 1 && right_shape[i] != 1) {
        left_bd = i;
      } else if (left_shape[i] != 1 && right_shape[i] == 1) {
        right_bd = i;
      }
    }
    if (left_bd != -1 && right_bd != -1) {
      llvm::SmallVector<int64_t> bd_shape(left_shape.begin(), left_shape.end());
      bd_shape[left_bd] = right_shape[left_bd];
      auto broadcastOutputType = mlir::RankedTensorType::get(bd_shape, leftTy.getElementType());
      llvm::SmallVector<int64_t> ascendDimensions;
      ascendDimensions.push_back(left_bd);
      attrs.push_back(rewriter.getNamedAttr("ascend_dimensions", rewriter.getI64ArrayAttr(ascendDimensions)));
      auto broadcastInShapeOp =
          rewriter.create<tx8be_mlir::tx8be::BroadcastInShapeOp>(op.getLoc(), broadcastOutputType, input1, attrs);
      rewriter.setInsertionPointAfter(broadcastInShapeOp);
      input1 = broadcastInShapeOp.getResult();
    }
  }

  // 左右输入类型相同时
  if (ele1_Ty.isF32() == ele2_Ty.isF32() && ele1_Ty.isF16() == ele2_Ty.isF16() &&
      ele1_Ty.isBF16() == ele2_Ty.isBF16()) {
    attrs.clear();
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::MulOp>(
        op, outputTy,
        mlir::ValueRange{input1_rank < input2_rank ? input2 : input1, input1_rank < input2_rank ? input1 : input2},
        attrs);
    return success();
  }

  if (((ele1_Ty.isF16() || ele1_Ty.isBF16()) && ele2_Ty.isF32()) ||
      ((ele2_Ty.isF16() || ele2_Ty.isBF16()) && ele1_Ty.isF32())) {
    attrs.clear();
    attrs.push_back(rewriter.getNamedAttr("rndMode", rewriter.getI64IntegerAttr(0)));
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    auto tensorType = llvm::dyn_cast<mlir::RankedTensorType>(input1_Ty);
    if (!tensorType) {
      op.emitError("Expected tensor type but got ") << input1_Ty;
      return failure();
    }
    auto shape = tensorType.getShape();
    auto convertOutType = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(shape), rewriter.getF32Type());
    mlir::Operation *convertOp = rewriter.create<tx8be_mlir::tx8be::ConvertOp>(
        op.getLoc(), mlir::TypeRange{convertOutType}, mlir::ValueRange{ele2_Ty.isF32() ? input1 : input2}, attrs);
    if (!convertOp) {
      op.emitError("Failed to create ConvertOp");
      return failure();
    }
    rewriter.setInsertionPointAfter(convertOp);

    // MulOp->FP32
    auto left = ele2_Ty.isF32() ? convertOp->getResult(0) : input1;
    auto right = ele2_Ty.isF32() ? input2 : convertOp->getResult(0);
    attrs.clear();
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(convertOutType))));
    mlir::Operation *mulOp = rewriter.create<tx8be_mlir::tx8be::MulOp>(
        op.getLoc(), convertOutType,
        mlir::ValueRange{input1_rank < input2_rank ? right : left, input1_rank < input2_rank ? left : right}, attrs);
    if (!mulOp) {
      op.emitError("Failed to create mulOp");
      return failure();
    }
    rewriter.replaceOp(op, mulOp->getResult(0));
    return success();
  }
}

// torch.ops.aten.mul.Scalar ops are converted to tx8be.mul .
template <>
LogicalResult ConvertAtenOp<AtenMulScalarOp>::matchAndRewrite(AtenMulScalarOp op, OpAdaptor adaptor,
                                                              ConversionPatternRewriter &rewriter) const {
  Value input1 = adaptor.getSelf();
  auto &input2 = op.getOtherMutable();
  Value in2_val = input2.get();
  auto in2_op = llvm::dyn_cast<mlir::torch::Torch::ConstantFloatOp>(in2_val.getDefiningOp());
  float scalar = in2_op.getValue().convertToFloat();
  std::vector<int64_t> scalar_shape = {1};
  mlir::Type scalar_eleTy = rewriter.getF32Type();
  auto scalarTy = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(scalar_shape), scalar_eleTy);
  auto scalar_elements = mlir::DenseElementsAttr::get(scalarTy, llvm::ArrayRef<float>(scalar));
  std::vector<NamedAttribute> attrs;
  attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
  attrs.push_back(rewriter.getNamedAttr("values", scalar_elements));
  rewriter.setInsertionPoint(op);
  auto scalarOp =
      rewriter.create<tx8be_mlir::tx8be::ConstantOp>(op.getLoc(), scalarTy, ValueRange{}, attrs).getResult();
  auto outputTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));

  attrs.clear();
  attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
  rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::MulOp>(op, outputTy, ValueRange{input1, scalarOp}, attrs);
  return success();
}

// torch.ops.aten.div.Scalar op convert to tx8be.div .
template <>
LogicalResult ConvertAtenOp<AtenDivScalarOp>::matchAndRewrite(AtenDivScalarOp op, OpAdaptor adaptor,
                                                              ConversionPatternRewriter &rewriter) const {
  Value input1 = adaptor.getSelf();

  if (!input1) {
    return op.emitError("AtenDivScalarOp called but get input1 failed.");
  }

  std::vector<int64_t> scalar_shape = {1};
  std::vector<NamedAttribute> attrs;
  mlir::DenseElementsAttr scalar_elements;
  mlir::RankedTensorType scalarTy;

  auto &input2 = op.getOtherMutable();
  Value in2_val = input2.get();
  if (!in2_val) {
    return op.emitError("AtenDivScalarOp called but get in2_val failed.");
  }
  auto in2_op = llvm::dyn_cast<mlir::torch::Torch::ConstantFloatOp>(in2_val.getDefiningOp());
  if (in2_op) {
    float scalar = in2_op.getValue().convertToFloat();
    mlir::Type scalar_eleTy = rewriter.getF32Type();
    scalarTy = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(scalar_shape), scalar_eleTy);
    scalar_elements = mlir::DenseElementsAttr::get(scalarTy, llvm::ArrayRef<float>(scalar));
  } else {
    auto in2_op = llvm::dyn_cast<mlir::torch::Torch::ConstantIntOp>(in2_val.getDefiningOp());
    if (in2_op) {
      int64_t scalar = in2_op.getValue();
      mlir::Type scalar_eleTy = rewriter.getI64Type();
      scalarTy = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(scalar_shape), scalar_eleTy);
      scalar_elements = mlir::DenseElementsAttr::get(scalarTy, llvm::ArrayRef<int64_t>(scalar));
    } else {
      return op.emitError("AtenDivScalarOp called but in2_op type is not int or float failed.");
    }
  }

  attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
  attrs.push_back(rewriter.getNamedAttr("values", scalar_elements));
  rewriter.setInsertionPoint(op);
  auto scalarOp =
      rewriter.create<tx8be_mlir::tx8be::ConstantOp>(op.getLoc(), scalarTy, ValueRange{}, attrs).getResult();
  auto outputTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));

  attrs.clear();
  attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
  rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::DivOp>(op, outputTy, ValueRange{input1, scalarOp}, attrs);
  return success();
}

// Torch aten.sub are converted to tx8be.sub .
template <typename AtenOpT>
class ConverAtenSubOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;

  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value self = adaptor.getSelf();
    Value other = adaptor.getOther();
    int64_t alpha_value;
    auto alpha_op = llvm::dyn_cast<mlir::torch::Torch::ConstantIntOp>(op.getAlphaMutable().get().getDefiningOp());
    if (!alpha_op) {
      return op.emitError("atten.sub called but alpha value convert Failed.");
    } else {
      alpha_value = alpha_op.getValue();
    }
    // llvm::outs() << "alpha_value: " << alpha_value << "\n";
    if (alpha_value != 1) {
      rewriter.notifyMatchFailure(op, "only support alpha = 1 (default), but "
                                      "found alpha != 1 or non-constant alpha");
      return failure();
    }

    // 判断是否左右输入都需要广播，如果是的话，手动调用tx8be::BroadCastInShape把左输入广播成需要的形状
    auto leftTy = cast<RankedTensorType>(self.getType());
    auto rightTy = cast<RankedTensorType>(other.getType());
    auto left_shape = leftTy.getShape();
    auto right_shape = rightTy.getShape();
    llvm::SmallVector<mlir::NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    if (left_shape.size() == right_shape.size()) {
      int32_t left_bd = -1;
      int32_t right_bd = -1;
      for (size_t i = 0; i < left_shape.size(); ++i) {
        if (left_shape[i] == 1 && right_shape[i] != 1) {
          left_bd = i;
        } else if (left_shape[i] != 1 && right_shape[i] == 1) {
          right_bd = i;
        }
      }

      if (left_bd != -1) {
        llvm::SmallVector<int64_t> bd_shape(left_shape.begin(), left_shape.end());
        bd_shape[left_bd] = right_shape[left_bd];
        auto broadcastOutputType = mlir::RankedTensorType::get(bd_shape, leftTy.getElementType());

        llvm::SmallVector<int64_t> ascendDimensions;
        ascendDimensions.push_back(left_bd);

        attrs.push_back(rewriter.getNamedAttr("ascend_dimensions", rewriter.getI64ArrayAttr(ascendDimensions)));
        auto broadcastInShapeOp =
            rewriter.create<tx8be_mlir::tx8be::BroadcastInShapeOp>(op.getLoc(), broadcastOutputType, self, attrs);
        rewriter.setInsertionPointAfter(broadcastInShapeOp);
        self = broadcastInShapeOp.getResult();
      }
    }

    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));

    attrs.clear();
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::SubOp>(op, outputTy, mlir::ValueRange{self, other}, attrs);

    return success();
  }
};

// Torch aten.add are converted to tx8be.add .
template <typename AtenOpT>
class ConverAtenAddOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;

  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    // Value input = adaptor.getInput();
    Value self = adaptor.getSelf();
    Value other = adaptor.getOther();
    // Value alphaVal = adaptor.getAlpha();

    int64_t alpha_value;
    auto alpha_op = llvm::dyn_cast<mlir::torch::Torch::ConstantIntOp>(op.getAlphaMutable().get().getDefiningOp());
    if (!alpha_op) {
      return op.emitError("atten.add called but alpha value convert Failed.");
    } else {
      alpha_value = alpha_op.getValue();
    }
    // llvm::outs() << "alpha_value: " << alpha_value << "\n";
    if (alpha_value != 1) {
      rewriter.notifyMatchFailure(op, "only support alpha = 1 (default), but "
                                      "found alpha != 1 or non-constant alpha");
      return failure();
    }

    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));
    llvm::SmallVector<mlir::NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));

    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::AddOp>(
        // op, outputTy, self, mulOp, getLayoutMode(outputTy),
        op, outputTy, mlir::ValueRange{self, other}, attrs);

    return success();
  }
};

// (torch.vtensor.literal + torch.rpu.distributed_slice_op) ops are converted to
// tx8be.Constant .
template <>
LogicalResult ConvertAtenOp<TorchCustomDistributedSliceOp>::matchAndRewrite(TorchCustomDistributedSliceOp op,
                                                                            OpAdaptor adaptor,
                                                                            ConversionPatternRewriter &rewriter) const {

  auto outputTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
  if (!outputTy)
    return failure();

  Operation *vtensor = op.getOperands()[0].getDefiningOp();
  if (!vtensor || !isa<ValueTensorLiteralOp>(vtensor))
    return failure();

  auto elements = dyn_cast<ElementsAttr>(dyn_cast<ValueTensorLiteralOp>(vtensor).getValueAttr());
  if (!elements)
    return failure();

  std::vector<NamedAttribute> attrs_2;
  attrs_2.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
  attrs_2.push_back(rewriter.getNamedAttr("values", elements));

  rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::ConstantOp>(op, outputTy, ValueRange{}, attrs_2);

  // op->erase();

  return success();
}

// (torch.prim.ListConstruct + torch.rpu.reduce_sum_op) ops are converted to
// tx8be.AllReduce .
template <typename AtenOpT>
class ConvertListReduceOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;

  ConvertListReduceOp(const TypeConverter &typeConverter, MLIRContext *context, PatternBenefit benefit = 1,
                      int32_t chip_x = 1, int32_t chip_y = 1)
      : OpConversionPattern<AtenOpT>(typeConverter, context, benefit) {
    this->chip_x_ = chip_x;
    this->chip_y_ = chip_y;
  }

  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override;

private:
  int32_t chip_x_;
  int32_t chip_y_;
};

template <>
LogicalResult ConvertListReduceOp<PrimListConstructOp>::matchAndRewrite(PrimListConstructOp op, OpAdaptor adaptor,
                                                                        ConversionPatternRewriter &rewriter) const {

  Value input = adaptor.getOperands()[0];

  if (mlir::isa<mlir::IntegerType, mlir::IndexType>(input.getType()))
    return success();
  auto outputTy = cast<RankedTensorType>(this->getTypeConverter()->convertType(input.getType()));

  for (mlir::Operation *useOp : op.getResult().getUsers()) {
    if (isa<TorchCustomReduceSumOp>(useOp)) {

      std::vector<NamedAttribute> attrs;
      attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
      attrs.push_back(rewriter.getNamedAttr("comm_rank", tx8be_mlir::tx8be::RankScopeModeAttr::get(
                                                             getContext(), tx8be_mlir::tx8be::RankScopeMode::CHIP)));
      attrs.push_back(rewriter.getNamedAttr("comm_region_x", rewriter.getI32IntegerAttr(this->chip_x_)));
      attrs.push_back(rewriter.getNamedAttr("comm_region_y", rewriter.getI32IntegerAttr(this->chip_y_)));
      attrs.push_back(rewriter.getNamedAttr("comm_region_num", rewriter.getI32IntegerAttr(1)));

      llvm::SmallVector<int64_t, 4> chip_id;
      for (int32_t i = 0; i < this->chip_x_; i++) {
        for (int32_t j = 0; j < this->chip_y_; j++) {
          chip_id.emplace_back(((i << 16) | j));
        }
      }

      llvm::ArrayRef<std::int64_t> chipRef = chip_id;
      int32_t H = 1;
      int32_t W = chip_id.size();
      RankedTensorType shape = RankedTensorType::get({H, W}, rewriter.getIntegerType(64));
      auto regionID = mlir::DenseElementsAttr::get(shape, chipRef);
      attrs.push_back(rewriter.getNamedAttr("comm_region_id", regionID));

      rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::AllReduceOp>(useOp, outputTy, input, attrs);

      rewriter.eraseOp(op);
    } else if (isa<TorchCustomAllGatherOp>(useOp)) {

      auto outputTy = cast<RankedTensorType>(this->getTypeConverter()->convertType(useOp->getResult(0).getType()));
      std::vector<NamedAttribute> attrs;
      attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
      attrs.push_back(rewriter.getNamedAttr("comm_rank", tx8be_mlir::tx8be::RankScopeModeAttr::get(
                                                             getContext(), tx8be_mlir::tx8be::RankScopeMode::CHIP)));
      attrs.push_back(rewriter.getNamedAttr("comm_region_x", rewriter.getI32IntegerAttr(this->chip_x_)));
      attrs.push_back(rewriter.getNamedAttr("comm_region_y", rewriter.getI32IntegerAttr(this->chip_y_)));
      attrs.push_back(rewriter.getNamedAttr("comm_region_num", rewriter.getI32IntegerAttr(1)));

      llvm::SmallVector<int64_t, 4> chip_id;
      for (int32_t i = 0; i < this->chip_x_; i++) {
        for (int32_t j = 0; j < this->chip_y_; j++) {
          chip_id.emplace_back(((i << 16) | j));
        }
      }

      llvm::ArrayRef<std::int64_t> chipRef = chip_id;
      int32_t H = 1;
      int32_t W = chip_id.size();
      RankedTensorType shape = RankedTensorType::get({H, W}, rewriter.getIntegerType(64));
      auto regionID = mlir::DenseElementsAttr::get(shape, chipRef);
      attrs.push_back(rewriter.getNamedAttr("comm_region_id", regionID));
      int64_t gatherDim = -1;
      auto allgatherOp = llvm::dyn_cast<TorchCustomAllGatherOp>(useOp);
      mlir::Value dim_value = allgatherOp.getDim();
      matchPattern(dim_value, m_TorchConstantInt(&gatherDim));
      // llvm::outs() << "gatherDim = " << gatherDim << "\n";
      attrs.push_back(rewriter.getNamedAttr("all_gather_dim", rewriter.getI32IntegerAttr(gatherDim)));
      rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::AllGatherOp>(useOp, outputTy, input, attrs);
      rewriter.eraseOp(op);
    }
  }

  return success();
}

// torch.ops.aten.argmax op is converted to tx8be.argmax
template <>
LogicalResult ConvertAtenOp<AtenArgmaxOp>::matchAndRewrite(AtenArgmaxOp op, OpAdaptor adaptor,
                                                           ConversionPatternRewriter &rewriter) const {
  Value aten_input = adaptor.getSelf();
  Value aten_dim = op.getDim();
  Value aten_keepdim = op.getKeepdim();

  auto outputTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));

  int64_t dim = -1;
  if (!matchPattern(aten_dim, m_TorchConstantInt(&dim))) {
    return op.emitError("aten.argmax called but convert dim failed.");
  }

  auto input_dims = getValueDim(aten_input);
  if (dim < 0 && dim >= -input_dims) {
    dim = input_dims + dim;
  } else if (dim < -input_dims || dim > input_dims - 1) {
    llvm::outs() << "Failed to convert to TX8BE-Mlir for AtenArgmaxIntOp, InputDim " << input_dims << " VS dim: " << dim
                 << "\n";
    return failure();
  }

  bool is_keepdim = false;
  if (!matchPattern(aten_keepdim, m_TorchConstantBool(&is_keepdim))) {
    return op.emitError("aten.argmax called but convert keep_dim failed.");
  }

  auto inputTy = cast<RankedTensorType>(aten_input.getType());
  int64_t inRank = inputTy.getRank();
  llvm::SmallVector<mlir::NamedAttribute> attrs;

  // 当 reduce dim 不是最后一维时，预插入 TransposeOp 将 reduce dim 移至最后一维，
  // 使后端 InsertTransposeReshape canonicalization 模式（其访问 layout_str 时未对
  // getDefiningOp() 做空检查）看到 dim == inRank - 1 后直接返回，从而避免 block arg
  //（无定义 op 的函数参数）作为输入时产生空指针崩溃。
  if (inRank > 1 && dim != inRank - 1) {
    llvm::SmallVector<int64_t> perm;
    for (int64_t i = 0; i < inRank; ++i)
      if (i != dim)
        perm.push_back(i);
    perm.push_back(dim);

    auto inputShape = inputTy.getShape();
    llvm::SmallVector<int64_t> transposedShape(inRank);
    for (int64_t i = 0; i < inRank; ++i)
      transposedShape[i] = inputShape[perm[i]];
    auto transposedTy = RankedTensorType::get(transposedShape, inputTy.getElementType());

    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(inputTy))));
    attrs.push_back(rewriter.getNamedAttr("permutation", rewriter.getI64TensorAttr(perm)));
    auto transposeOp = rewriter.create<tx8be_mlir::tx8be::TransposeOp>(op.getLoc(), transposedTy, aten_input, attrs);

    if (is_keepdim) {
      llvm::SmallVector<int64_t> intermediateShape;
      for (int64_t i = 0; i < inRank; ++i)
        if (i != dim)
          intermediateShape.push_back(inputShape[i]);
      intermediateShape.push_back(1);
      auto intermediateTy = RankedTensorType::get(intermediateShape, outputTy.getElementType());

      attrs.clear();
      attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(intermediateTy))));
      attrs.push_back(rewriter.getNamedAttr("dim", rewriter.getI64IntegerAttr(inRank - 1)));
      attrs.push_back(rewriter.getNamedAttr("keep_dim", rewriter.getBoolAttr(true)));
      auto argmaxOp =
          rewriter.create<tx8be_mlir::tx8be::ArgMaxOp>(op.getLoc(), intermediateTy, transposeOp.getResult(), attrs);

      // Move the reduced dim (1) from last position back to original dim pos.
      llvm::SmallVector<int64_t> outPerm(inRank);
      for (int64_t i = 0; i < inRank; ++i) {
        if (i < dim)
          outPerm[i] = i;
        else if (i == dim)
          outPerm[i] = inRank - 1;
        else
          outPerm[i] = i - 1;
      }

      attrs.clear();
      attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
      attrs.push_back(rewriter.getNamedAttr("permutation", rewriter.getI64TensorAttr(outPerm)));
      rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::TransposeOp>(op, outputTy, argmaxOp.getResult(), attrs);
    } else {
      attrs.clear();
      attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
      attrs.push_back(rewriter.getNamedAttr("dim", rewriter.getI64IntegerAttr(inRank - 1)));
      attrs.push_back(rewriter.getNamedAttr("keep_dim", rewriter.getBoolAttr(false)));
      rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::ArgMaxOp>(op, outputTy, transposeOp.getResult(), attrs);
    }
  } else {
    attrs.clear();
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    attrs.push_back(rewriter.getNamedAttr("dim", rewriter.getI64IntegerAttr(dim)));
    attrs.push_back(rewriter.getNamedAttr("keep_dim", rewriter.getBoolAttr(is_keepdim)));
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::ArgMaxOp>(op, outputTy, aten_input, attrs);
  }

  return success();
}

// torch.ops.aten.gelu op is converted to tx8be.gelu
template <>
LogicalResult ConvertAtenOp<AtenGeluOp>::matchAndRewrite(AtenGeluOp op, OpAdaptor adaptor,
                                                         ConversionPatternRewriter &rewriter) const {
  Value aten_input = adaptor.getSelf();

  auto outputTy = cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
  llvm::SmallVector<mlir::NamedAttribute> attrs;
  attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));

  rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::GeluOp>(op, outputTy, aten_input, attrs);

  return success();
}

// Implements handling of rpu.expert_mlp_op
template <typename AtenOpT>
class ConvertCustomExpertMLPOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;

  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    Value input = adaptor.getInput();
    Value expert_id = adaptor.getExpertId();
    Value up_gemm_weights = adaptor.getUpGemmWeights();
    Value gate_gemm_weights = adaptor.getGateGemmWeights();
    Value down_gemm_weights = adaptor.getDownGemmWeights();

    Value expert_total_num_val = op.getExpertTotalNum();
    Value expert_select_num_val = op.getExpertSelectNum();
    Value swiglu_limit_val = op.getSwigluLimit();
    Value high_precision_val = op.getHighPrecision();

    if (!input || !expert_id || !up_gemm_weights || !gate_gemm_weights || !down_gemm_weights) {
      return op.emitError("rpu.expert_mlp_op called but required inputs are missing.");
    }

    int64_t expert_total_num = 0;
    if (!matchPattern(expert_total_num_val, m_TorchConstantInt(&expert_total_num))) {
      return op.emitError("rpu.expert_mlp_op: convert expert_total_num failed.");
    }

    int64_t expert_select_num = 0;
    if (!matchPattern(expert_select_num_val, m_TorchConstantInt(&expert_select_num))) {
      return op.emitError("rpu.expert_mlp_op: convert expert_select_num failed.");
    }

    double swiglu_limit = 0.0;
    if (!matchPattern(swiglu_limit_val, m_TorchConstantFloat(&swiglu_limit))) {
      return op.emitError("rpu.expert_mlp_op: convert swiglu_limit failed.");
    }
    float swiglu_limit_float = static_cast<float>(swiglu_limit); // 再转换为 float

    int64_t high_precision = 0;
    if (!matchPattern(high_precision_val, m_TorchConstantInt(&high_precision))) {
      return op.emitError("rpu.expert_mlp_op: convert high_precision failed.");
    }
    int32_t high_precision_i32 = static_cast<int32_t>(high_precision);

    auto *typeConverter = this->getTypeConverter();
    if (!typeConverter) {
      return op.emitError("rpu.expert_mlp_op: TypeConverter is null.");
    }

    SmallVector<Value> gemm_weights;
    gemm_weights.push_back(up_gemm_weights);
    gemm_weights.push_back(gate_gemm_weights);
    gemm_weights.push_back(down_gemm_weights);

    Type convertedOutTy = typeConverter->convertType(op.getType());
    auto outputTy = llvm::dyn_cast_or_null<RankedTensorType>(convertedOutTy);
    if (!outputTy) {
      return op.emitError("rpu.expert_mlp_op: get outputTy failed. Converted type is: ")
             << (convertedOutTy ? convertedOutTy : Type());
    }
    llvm::SmallVector<mlir::NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    attrs.push_back(rewriter.getNamedAttr("expert_total_num", rewriter.getI64IntegerAttr(expert_total_num)));
    attrs.push_back(rewriter.getNamedAttr("expert_select_num", rewriter.getI64IntegerAttr(expert_select_num)));
    attrs.push_back(rewriter.getNamedAttr("swiglu_limit", rewriter.getF32FloatAttr(swiglu_limit_float)));
    attrs.push_back(rewriter.getNamedAttr("up_w_trans", rewriter.getBoolAttr(true)));
    attrs.push_back(rewriter.getNamedAttr("down_w_trans", rewriter.getBoolAttr(true)));
    attrs.push_back(rewriter.getNamedAttr("high_precision", rewriter.getI32IntegerAttr(high_precision_i32)));
    attrs.push_back(rewriter.getNamedAttr("ver_str", rewriter.getStringAttr("Version2")));
    attrs.push_back(rewriter.getNamedAttr("group_size", rewriter.getI32IntegerAttr(0)));
    llvm::SmallVector<mlir::Value> ek_operands = {input, expert_id};
    ek_operands.append(gemm_weights.begin(), gemm_weights.end());
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::ExpertKernelOp>(op, outputTy, ek_operands, attrs);

    return success();
  }
};

// Implements handling of rpu.expert_mlp_w8a8_fp8_op: FP8 MoE expert MLP.
// Maps to tx8be::ExpertKernelOp with gemm_weights variadic containing
// [up_gemm_weights, gate_gemm_weights, down_gemm_weights,
//  up_scales, gate_scales, down_scales].
template <typename AtenOpT>
class ConvertCustomExpertMLPW8A8FP8Op : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;

  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    Value input = adaptor.getInput();
    Value expert_id = adaptor.getExpertId();
    Value up_gemm_weights = adaptor.getUpGemmWeights();
    Value up_scales = adaptor.getUpScales();
    Value gate_gemm_weights = adaptor.getGateGemmWeights();
    Value gate_scales = adaptor.getGateScales();
    Value down_gemm_weights = adaptor.getDownGemmWeights();
    Value down_scales = adaptor.getDownScales();

    Value expert_total_num_val = op.getExpertTotalNum();
    Value expert_select_num_val = op.getExpertSelectNum();
    Value swiglu_limit_val = op.getSwigluLimit();
    Value high_precision_val = op.getHighPrecision();
    Value group_size_val = op.getGroupSize();

    if (!input || !expert_id || !up_gemm_weights || !gate_gemm_weights || !down_gemm_weights) {
      return op.emitError("rpu.expert_mlp_w8a8_fp8_op called but required inputs are missing.");
    }

    int64_t expert_total_num = 0;
    if (!matchPattern(expert_total_num_val, m_TorchConstantInt(&expert_total_num))) {
      return op.emitError("rpu.expert_mlp_w8a8_fp8_op: convert expert_total_num failed.");
    }

    int64_t expert_select_num = 0;
    if (!matchPattern(expert_select_num_val, m_TorchConstantInt(&expert_select_num))) {
      return op.emitError("rpu.expert_mlp_w8a8_fp8_op: convert expert_select_num failed.");
    }

    double swiglu_limit = 0.0;
    if (!matchPattern(swiglu_limit_val, m_TorchConstantFloat(&swiglu_limit))) {
      return op.emitError("rpu.expert_mlp_w8a8_fp8_op: convert swiglu_limit failed.");
    }
    float swiglu_limit_float = static_cast<float>(swiglu_limit);

    int64_t high_precision = 0;
    if (!matchPattern(high_precision_val, m_TorchConstantInt(&high_precision))) {
      return op.emitError("rpu.expert_mlp_w8a8_fp8_op: convert high_precision failed.");
    }
    int32_t high_precision_i32 = static_cast<int32_t>(high_precision);

    int64_t group_size = 0;
    if (!matchPattern(group_size_val, m_TorchConstantInt(&group_size))) {
      return op.emitError("rpu.expert_mlp_w8a8_fp8_op: convert group_size failed.");
    }

    auto *typeConverter = this->getTypeConverter();
    if (!typeConverter) {
      return op.emitError("rpu.expert_mlp_w8a8_fp8_op: TypeConverter is null.");
    }

    // gemm_weights variadic order: up_weights, gate_weights, down_weights, up_scales, gate_scales, down_scales
    SmallVector<Value> gemm_weights;
    gemm_weights.push_back(up_gemm_weights);
    gemm_weights.push_back(gate_gemm_weights);
    gemm_weights.push_back(down_gemm_weights);
    gemm_weights.push_back(up_scales);
    gemm_weights.push_back(gate_scales);
    gemm_weights.push_back(down_scales);

    Type convertedOutTy = typeConverter->convertType(op.getType());
    auto outputTy = llvm::dyn_cast_or_null<RankedTensorType>(convertedOutTy);
    if (!outputTy) {
      return op.emitError("rpu.expert_mlp_w8a8_fp8_op: get outputTy failed. Converted type is: ")
             << (convertedOutTy ? convertedOutTy : Type());
    }

    llvm::SmallVector<mlir::NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    attrs.push_back(rewriter.getNamedAttr("expert_total_num", rewriter.getI64IntegerAttr(expert_total_num)));
    attrs.push_back(rewriter.getNamedAttr("expert_select_num", rewriter.getI64IntegerAttr(expert_select_num)));
    attrs.push_back(rewriter.getNamedAttr("swiglu_limit", rewriter.getF32FloatAttr(swiglu_limit_float)));
    attrs.push_back(rewriter.getNamedAttr("up_w_trans", rewriter.getBoolAttr(false)));
    attrs.push_back(rewriter.getNamedAttr("down_w_trans", rewriter.getBoolAttr(false)));
    attrs.push_back(rewriter.getNamedAttr("high_precision", rewriter.getI32IntegerAttr(high_precision_i32)));
    attrs.push_back(rewriter.getNamedAttr("ver_str", rewriter.getStringAttr("Version0")));
    attrs.push_back(rewriter.getNamedAttr("group_size", rewriter.getI32IntegerAttr(static_cast<int32_t>(group_size))));

    llvm::SmallVector<mlir::Value> ek_operands = {input, expert_id};
    ek_operands.append(gemm_weights.begin(), gemm_weights.end());
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::ExpertKernelOp>(op, outputTy, ek_operands, attrs);

    return success();
  }
};

// Implements handling of rpu.expert_mlp_w4a8_fp8_fp4_op: FP4+FP8 MoE expert MLP.
// Maps to tx8be::ExpertKernelOp with gemm_weights variadic containing
// [up_gemm_weights, gate_gemm_weights, down_gemm_weights,
//  up_scales, gate_scales, down_scales].
template <typename AtenOpT>
class ConvertCustomExpertMLPW4A8FP8FP4Op : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;

  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    Value input = adaptor.getInput();
    Value expert_id = adaptor.getExpertId();
    Value up_gemm_weights = adaptor.getUpGemmWeights();
    Value up_scales = adaptor.getUpScales();
    Value gate_gemm_weights = adaptor.getGateGemmWeights();
    Value gate_scales = adaptor.getGateScales();
    Value down_gemm_weights = adaptor.getDownGemmWeights();
    Value down_scales = adaptor.getDownScales();

    Value expert_total_num_val = op.getExpertTotalNum();
    Value expert_select_num_val = op.getExpertSelectNum();
    Value swiglu_limit_val = op.getSwigluLimit();
    Value high_precision_val = op.getHighPrecision();
    Value group_size_val = op.getGroupSize();

    if (!input || !expert_id || !up_gemm_weights || !gate_gemm_weights || !down_gemm_weights) {
      return op.emitError("rpu.expert_mlp_w4a8_fp8_fp4_op called but required inputs are missing.");
    }

    int64_t expert_total_num = 0;
    if (!matchPattern(expert_total_num_val, m_TorchConstantInt(&expert_total_num))) {
      return op.emitError("rpu.expert_mlp_w4a8_fp8_fp4_op: convert expert_total_num failed.");
    }

    int64_t expert_select_num = 0;
    if (!matchPattern(expert_select_num_val, m_TorchConstantInt(&expert_select_num))) {
      return op.emitError("rpu.expert_mlp_w4a8_fp8_fp4_op: convert expert_select_num failed.");
    }

    double swiglu_limit = 0.0;
    if (!matchPattern(swiglu_limit_val, m_TorchConstantFloat(&swiglu_limit))) {
      return op.emitError("rpu.expert_mlp_w4a8_fp8_fp4_op: convert swiglu_limit failed.");
    }
    float swiglu_limit_float = static_cast<float>(swiglu_limit);

    int64_t high_precision = 0;
    if (!matchPattern(high_precision_val, m_TorchConstantInt(&high_precision))) {
      return op.emitError("rpu.expert_mlp_w4a8_fp8_fp4_op: convert high_precision failed.");
    }
    int32_t high_precision_i32 = static_cast<int32_t>(high_precision);

    int64_t group_size = 0;
    if (!matchPattern(group_size_val, m_TorchConstantInt(&group_size))) {
      return op.emitError("rpu.expert_mlp_w4a8_fp8_fp4_op: convert group_size failed.");
    }

    auto *typeConverter = this->getTypeConverter();
    if (!typeConverter) {
      return op.emitError("rpu.expert_mlp_w4a8_fp8_fp4_op: TypeConverter is null.");
    }

    // gemm_weights variadic order: up_weights, gate_weights, down_weights, up_scales, gate_scales, down_scales
    SmallVector<Value> gemm_weights;
    gemm_weights.push_back(up_gemm_weights);
    gemm_weights.push_back(gate_gemm_weights);
    gemm_weights.push_back(down_gemm_weights);
    gemm_weights.push_back(up_scales);
    gemm_weights.push_back(gate_scales);
    gemm_weights.push_back(down_scales);

    Type convertedOutTy = typeConverter->convertType(op.getType());
    auto outputTy = llvm::dyn_cast_or_null<RankedTensorType>(convertedOutTy);
    if (!outputTy) {
      return op.emitError("rpu.expert_mlp_w4a8_fp8_fp4_op: get outputTy failed. Converted type is: ")
             << (convertedOutTy ? convertedOutTy : Type());
    }

    llvm::SmallVector<mlir::NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    attrs.push_back(rewriter.getNamedAttr("expert_total_num", rewriter.getI64IntegerAttr(expert_total_num)));
    attrs.push_back(rewriter.getNamedAttr("expert_select_num", rewriter.getI64IntegerAttr(expert_select_num)));
    attrs.push_back(rewriter.getNamedAttr("swiglu_limit", rewriter.getF32FloatAttr(swiglu_limit_float)));
    attrs.push_back(rewriter.getNamedAttr("up_w_trans", rewriter.getBoolAttr(false)));
    attrs.push_back(rewriter.getNamedAttr("down_w_trans", rewriter.getBoolAttr(false)));
    attrs.push_back(rewriter.getNamedAttr("high_precision", rewriter.getI32IntegerAttr(high_precision_i32)));
    attrs.push_back(rewriter.getNamedAttr("ver_str", rewriter.getStringAttr("Version0")));
    attrs.push_back(rewriter.getNamedAttr("group_size", rewriter.getI32IntegerAttr(static_cast<int32_t>(group_size))));

    llvm::SmallVector<mlir::Value> ek_operands = {input, expert_id};
    ek_operands.append(gemm_weights.begin(), gemm_weights.end());
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::ExpertKernelOp>(op, outputTy, ek_operands, attrs);

    return success();
  }
};

// Implements handling of aten.unsqueeze op
template <typename AtenOpT>
class ConvertAtenUnsqueezeOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;

  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value aten_input = adaptor.getSelf();
    Value aten_dim = op.getDim();

    ::mlir::ArrayAttr i_shape_idx, o_shape_idx;

    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));

    int64_t dim = -1;
    if (!matchPattern(aten_dim, m_TorchConstantInt(&dim))) {
      return op.emitError("aten.unsqueeze called but convert dim failed.");
    }

    auto input_dims = getValueDim(aten_input);
    if (dim < (-input_dims - 1) || dim >= (input_dims + 1)) {
      llvm::outs() << "Failed to convert to TX8BE-Mlir for AtenUnsqueezeOp, InputDim " << input_dims
                   << " VS dim: " << dim << "\n";
      return failure();
    }

    // replace with reshape op
    auto attr_target_shape = rewriter.getI64ArrayAttr(outputTy.getShape());
    // rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::ReshapeOp>(
    //     op, outputTy, aten_input, attr_target_shape, getLayoutMode(outputTy),
    //     chip_parallel, tile_parallel, dev_info, i_shape_idx, o_shape_idx);

    llvm::SmallVector<mlir::NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    attrs.push_back(rewriter.getNamedAttr("target_shape", attr_target_shape));
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::ReshapeOp>(op, mlir::TypeRange{outputTy},
                                                              mlir::ValueRange{aten_input}, attrs);

    return success();
  }
};

template <typename AtenOpT>
class ConvertAtenViewOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value aten_input = adaptor.getSelf();

    auto size_op = llvm::dyn_cast<mlir::torch::Torch::PrimListConstructOp>(op.getSizeMutable().get().getDefiningOp());

    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));
    auto attr_target_shape = rewriter.getI64ArrayAttr(outputTy.getShape());

    // replace with reshape op
    // rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::ReshapeOp>(
    //     op, outputTy, aten_input, attr_target_shape, getLayoutMode(outputTy),
    //     chip_parallel, tile_parallel, dev_info, i_shape_idx, o_shape_idx);

    llvm::SmallVector<mlir::NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    attrs.push_back(rewriter.getNamedAttr("target_shape", attr_target_shape));
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::ReshapeOp>(op, mlir::TypeRange{outputTy},
                                                              mlir::ValueRange{aten_input}, attrs);

    if (size_op.use_empty()) {
      rewriter.eraseOp(size_op);
    }
    return success();
  }
};

template <typename AtenOpT>
class ConvertAtenViewDtypeOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value aten_input = adaptor.getSelf();

    llvm::SmallVector<mlir::NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    ::mlir::ArrayAttr i_shape_idx, o_shape_idx;

    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::ViewDtypeOp>(op, mlir::TypeRange{outputTy}, aten_input, attrs);
    return success();
  }
};

template <typename AtenOpT>
class ConvertCustomReshapeOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value aten_input = adaptor.getSelf();
    auto shape_op = llvm::dyn_cast<mlir::torch::Torch::PrimListConstructOp>(op.getShapeMutable().get().getDefiningOp());
    Value dyn_axis_val = op.getDynAxis();

    int64_t dyn_axis_front = -1;
    if (!matchPattern(dyn_axis_val, m_TorchConstantInt(&dyn_axis_front))) {
      return op.emitError("rpu.reshape called but convert dyn_axis failed.");
    }

    auto shape_elements = shape_op.getElements();
    uint64_t dyn_axis_back = 6; // 后端默认值是6
    if (dyn_axis_front == 6) {
      for (size_t i = 0; i < shape_elements.size(); i++) {
        int64_t num = 0;
        if (matchPattern(shape_elements[i], m_TorchConstantInt(&num))) {
          if (num == -1) {
            if (dyn_axis_back == 6) {
              dyn_axis_back = i;
            } else {
              return op.emitError("torch.rpu.reshape_op only support one dim equal -1.");
            }
          }
        }
      }
    } else {
      if (dyn_axis_front < shape_elements.size()) {
        dyn_axis_back = dyn_axis_front;
      } else {
        return op.emitError("torch.rpu.reshape_op dyn_axis greater than dst_shape dims.");
      }
    }

    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));
    auto targetShape = outputTy.getShape();
    SmallVector<int64_t> targetShapeVec(targetShape.begin(), targetShape.end());
    if (dyn_axis_back != 6) {
      targetShapeVec[dyn_axis_back] = -1;
    }
    auto attr_target_shape = rewriter.getI64ArrayAttr(targetShapeVec);

    llvm::SmallVector<mlir::NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    attrs.push_back(rewriter.getNamedAttr("target_shape", attr_target_shape));
    attrs.push_back(rewriter.getNamedAttr("dyn_axis", rewriter.getI64IntegerAttr(dyn_axis_back)));

    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::ReshapeOp>(op, mlir::TypeRange{outputTy},
                                                              mlir::ValueRange{aten_input}, attrs);

    if (shape_op.use_empty()) {
      rewriter.eraseOp(shape_op);
    }
    return success();
  }
};

template <typename AtenOpT>
class ConvertAtenSliceOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value aten_input = adaptor.getSelf();
    auto inputType = cast<RankedTensorType>(aten_input.getType());
    int64_t inputRank = inputType.getRank();

    int64_t dim;
    if (!matchPattern(op.getDim(), m_TorchConstantInt(&dim)))
      return rewriter.notifyMatchFailure(op, "unimplemented: only constant dim value is supported");
    dim = toPositiveDim(dim, inputRank);
    if (!isValidDim(dim, inputRank)) {
      return rewriter.notifyMatchFailure(op, "dim is statically invalid");
    }

    int64_t start, end, step, realStart;
    bool isDynamicSlice = false;
    if (!matchPattern(op.getStart(), m_TorchConstantInt(&start)))
      return rewriter.notifyMatchFailure(op, "unimplemented: only constant start value is supported");
    if (!matchPattern(op.getEnd(), m_TorchConstantInt(&end)))
      return rewriter.notifyMatchFailure(op, "unimplemented: only constant end value is supported");
    if (!matchPattern(op.getStep(), m_TorchConstantInt(&step)))
      return rewriter.notifyMatchFailure(op, "unimplemented: only constant step value is supported");

    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));

    std::vector<int64_t> startIndices(inputRank, 0);
    std::vector<int64_t> sliceSizes(inputType.getShape().begin(),
                                    inputType.getShape().end()); // dynamic slice use;
    std::vector<int64_t> limitIndices(inputType.getShape().begin(), inputType.getShape().end());
    std::vector<int64_t> strides(inputRank, 1);
    int64_t dimSize = inputType.getShape()[dim];

    realStart = start;
    if (end > dimSize)
      end = dimSize;

    startIndices[dim] = start;

    if (start < 0) {
      // 走dynamic slice 算子
      isDynamicSlice = true;
      sliceSizes[dim] = -start;
      startIndices[dim] = -1; // 表示动态
      realStart = -start;
    }

    end = toPositiveDim(end, dimSize);
    if (realStart >= end)
      return rewriter.notifyMatchFailure(op, "start >= end");

    limitIndices[dim] = end;
    strides[dim] = step;

    if (isDynamicSlice) {
      llvm::SmallVector<mlir::Value> startValue;

      std::vector<NamedAttribute> attrs;
      std::vector<int64_t> start_shape = {1};
      mlir::Type start_elemTy = rewriter.getI64Type();
      auto startTy = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(start_shape), start_elemTy);

      for (int i = 0; i < startIndices.size(); i++) {
        std::vector<int64_t> tmpStartIndices(inputRank, 0);
        if (startIndices[i] == -1) {
          std::fill(tmpStartIndices.begin(), tmpStartIndices.end(), -1);
        }
        auto start_elements = mlir::DenseElementsAttr::get(startTy, llvm::ArrayRef<int64_t>(tmpStartIndices));

        attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
        attrs.push_back(rewriter.getNamedAttr("values", start_elements));
        auto constantOp = rewriter.create<tx8be_mlir::tx8be::ConstantOp>(op.getLoc(), startTy, ValueRange{}, attrs);
        startValue.push_back(constantOp);
        attrs.clear();
      }
      auto sliceSizesAttr = rewriter.getI64ArrayAttr(sliceSizes);
      llvm::SmallVector<mlir::NamedAttribute> ds_attrs;
      ds_attrs.push_back(rewriter.getNamedAttr("slice_sizes", sliceSizesAttr));
      ds_attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
      llvm::SmallVector<mlir::Value> ds_operands = {aten_input};
      ds_operands.append(startValue.begin(), startValue.end());
      rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::DynamicSliceOp>(op, outputTy, mlir::ValueRange{ds_operands},
                                                                     ds_attrs);
    } else {
      auto startIndicesAttr = rewriter.getI64ArrayAttr(startIndices);
      auto limitIndicesAttr = rewriter.getI64ArrayAttr(limitIndices);
      auto stridesAttr = rewriter.getI64ArrayAttr(strides);
      mlir::OperationState state(op.getLoc(), tx8be_mlir::tx8be::SliceOp::getOperationName());
      state.addOperands(aten_input);
      state.addAttribute("start_indices", startIndicesAttr);
      state.addAttribute("limit_indices", limitIndicesAttr);
      state.addAttribute("strides", stridesAttr);
      state.addTypes(outputTy);
      auto *sliceOp = rewriter.create(state);
      rewriter.replaceOp(op, sliceOp->getResult(0));
    }

    return success();
  }
};

// Implements handling of aten.sort op
template <typename AtenOpT>
class ConvertAtenSortOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;

  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {

    Location loc = op.getLoc();

    // Step 1. Fetch Input to sort.
    Value inputTensor = adaptor.getSelf();
    auto inputType = cast<RankedTensorType>(inputTensor.getType());
    unsigned inputRank = inputType.getRank();

    // Step 2. Fetch dimension to perform sort in.
    int64_t dim;
    if (!matchPattern(op.getDim(), m_TorchConstantInt(&dim)))
      return rewriter.notifyMatchFailure(op, "unimplemented: only constant dim value is supported");
    dim = toPositiveDim(dim, inputRank);
    if (!isValidDim(dim, inputRank)) {
      return rewriter.notifyMatchFailure(op, "dim is statically invalid");
    }
    if (dim != inputRank - 1) {
      return rewriter.notifyMatchFailure(op, "Only the last dim of the input is supported");
    }

    // Step 3. Fetch the order of sorting.
    bool descending;
    if (!matchPattern(op.getDescending(), m_TorchConstantBool(&descending)))
      return rewriter.notifyMatchFailure(op, "unimplemented: only constant descending value is supported");

    // Step 4. Form a RankedTensorType with same shape as that of the input's
    //         but with elemental type si64.
    // auto si64Type = IntegerType::get(rewriter.getContext(), 64,
    // IntegerType::Signed); RankedTensorType indicesType =
    //     RankedTensorType::get(inputType.getShape(), si64Type);

    // Step 5. Fetch the type of outputs.
    RankedTensorType valResultType = cast<RankedTensorType>(
        OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getResult(0).getType()));
    RankedTensorType idxResultType = cast<RankedTensorType>(
        OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getResult(1).getType()));
    auto target_shape = rewriter.getI64ArrayAttr(idxResultType.getShape()).getValue();
    int64_t k = mlir::cast<mlir::IntegerAttr>(target_shape[dim]).getInt();

    // Step 6. Create TopK.
    llvm::SmallVector<mlir::NamedAttribute> topk_attrs;
    topk_attrs.push_back(rewriter.getNamedAttr("k", rewriter.getIntegerAttr(rewriter.getI64Type(), k)));
    topk_attrs.push_back(rewriter.getNamedAttr("largest", rewriter.getBoolAttr(descending)));
    topk_attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));

    mlir::Operation *topk_op = rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::TopKOp>(
        op, TypeRange{valResultType, idxResultType}, inputTensor, topk_attrs);

    return success();
  }
};

// Implements handling of rpu.combine_reduce_op op.
template <typename AtenOpT>
class ConvertCustomCombineExpertOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;

  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getInput();
    Value exp_weight = adaptor.getExpertWeight();
    Value exp_num_value = op.getExpertSelectNum();

    if (!input) {
      return op.emitError("rpu.combine_reduce_op called but get input failed.");
    }
    if (!exp_weight) {
      return op.emitError("rpu.combine_reduce_op called but get exp_weight failed.");
    }
    int64_t exp_select_num = -1;
    if (!matchPattern(exp_num_value, m_TorchConstantInt(&exp_select_num))) {
      return op.emitError("rpu.combine_reduce_op called but convert exp_select_num failed.");
    }
    auto input_shape = llvm::dyn_cast<mlir::ShapedType>(input.getType()).getShape();
    auto exp_weight_shape = llvm::dyn_cast<mlir::ShapedType>(exp_weight.getType()).getShape();
    if ((input_shape[1] / exp_weight_shape[1] != exp_select_num) || (exp_weight_shape[2] != exp_select_num)) {
      return op.emitError("rpu.combine_reduce_op called but check exp_select_num failed.");
    }

    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));

    if (!outputTy) {
      return op.emitError("rpu.combine_reduce_op called but get outputTy failed.");
    }

    llvm::SmallVector<mlir::NamedAttribute> cr_attrs;
    cr_attrs.push_back(rewriter.getNamedAttr("expert_select_num", rewriter.getI64IntegerAttr(exp_select_num)));
    cr_attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::CombineReduceOp>(op, outputTy, mlir::ValueRange{input, exp_weight},
                                                                    cr_attrs);
    return success();
  }
};

template <typename AtenOpT>
class ConvertAtenSigmoidOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getSelf();
    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));
    llvm::SmallVector<mlir::NamedAttribute> sigmoid_attrs;
    sigmoid_attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::SigmoidOp>(op, outputTy, input, sigmoid_attrs);
    return success();
  }
};

template <typename AtenOpT>
class ConvertCustomGatherSliceLenOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value self = adaptor.getSelf();
    Value start = adaptor.getStart();
    Value length = adaptor.getLength();
    Value strideValue = adaptor.getStride();

    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));

    std::vector<NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));

    // 获取rpu.narrow_op中的Tensor类型的dim的值
    int64_t CollapsedSliceDim;
    auto dim_op = llvm::dyn_cast<mlir::torch::Torch::ConstantIntOp>(op.getDim().getDefiningOp());
    if (!dim_op) {
      return op.emitError("rpu.narrow called but dim value convert Failed.");
    } else {
      CollapsedSliceDim = dim_op.getValue();
    }

    int64_t off_array[] = {1};
    llvm::ArrayRef<int64_t> offsetDims{off_array, 1};
    int64_t coll_array[] = {CollapsedSliceDim};
    llvm::ArrayRef<int64_t> collapsedSliceDims{coll_array, 1};
    int64_t map_array[] = {0};
    llvm::ArrayRef<int64_t> startIndexMap{map_array, 1};
    int64_t indexVectorDim = 1;

    auto gatherDimNumbersAttr = tx8be_mlir::tx8be::GatherDimensionNumbersAttr::get(
        rewriter.getContext(), offsetDims, collapsedSliceDims, startIndexMap, indexVectorDim);
    attrs.push_back(rewriter.getNamedAttr("dimension_numbers", gatherDimNumbersAttr));

    llvm::SmallVector<int64_t, 1> sliceSizes{1};
    auto slice_sizes =
        DenseIntElementsAttr::get(RankedTensorType::get(sliceSizes.size(), rewriter.getIntegerType(64)), sliceSizes);
    attrs.push_back(rewriter.getNamedAttr("slice_sizes", slice_sizes));

    int32_t gather_type = 1;
    attrs.push_back(rewriter.getNamedAttr("gather_type", rewriter.getI32IntegerAttr(gather_type)));

    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::GatherSliceLenOp>(
        op, mlir::TypeRange{outputTy}, mlir::ValueRange{self, strideValue, start, length}, attrs);

    return success();
  }
};

template <typename AtenOpT>
class ConvertCustomGateTopKOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;

  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value scores = adaptor.getScores();
    Value bias = adaptor.getBias();

    if (!bias) {
      return op.emitError("rpu.gate_topk_op called but get weight failed.");
    }

    if (!scores) {
      return op.emitError("rpu.gate_topk_op called but get scores failed.");
    }

    int64_t nGroupsValue;
    auto n_group_op = llvm::dyn_cast<mlir::torch::Torch::ConstantIntOp>(op.getNGroups().getDefiningOp());
    if (!n_group_op) {
      return op.emitError("rpu.gate_topk_op called but n_groups op convert failed.");
    } else {
      nGroupsValue = n_group_op.getValue();
    }

    int64_t topkValue;
    auto top_k_op = llvm::dyn_cast<mlir::torch::Torch::ConstantIntOp>(op.getTopk().getDefiningOp());
    if (!top_k_op) {
      return op.emitError("rpu.gate_topk_op called but top_k op convert failed.");
    } else {
      topkValue = top_k_op.getValue();
    }

    int64_t topkGroupsValue;
    auto topk_groups_op = llvm::dyn_cast<mlir::torch::Torch::ConstantIntOp>(op.getTopkGroups().getDefiningOp());
    if (!topk_groups_op) {
      return op.emitError("rpu.gate_topk_op called but topk_groups op convert failed.");
    } else {
      topkGroupsValue = topk_groups_op.getValue();
    }

    float routeScaleValue;
    auto route_scale_op = llvm::dyn_cast<mlir::torch::Torch::ConstantFloatOp>(op.getRouteScale().getDefiningOp());
    if (!route_scale_op) {
      return op.emitError("rpu.gate_topk_op called but route_scale op convert failed.");
    } else {
      routeScaleValue = route_scale_op.getValue().convertToFloat();
    }

    std::vector<NamedAttribute> attrs;
    attrs.clear();
    attrs.push_back(rewriter.getNamedAttr("n_groups", rewriter.getI64IntegerAttr(nGroupsValue)));
    attrs.push_back(rewriter.getNamedAttr("topk_groups", rewriter.getI64IntegerAttr(topkGroupsValue)));
    attrs.push_back(rewriter.getNamedAttr("topk", rewriter.getI64IntegerAttr(topkValue)));
    attrs.push_back(rewriter.getNamedAttr("route_scale", rewriter.getF32FloatAttr(routeScaleValue)));
    attrs.push_back(rewriter.getNamedAttr("score_func",
                                          rewriter.getI64IntegerAttr(0))); // 默认为0，代表sigmoid方法
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(std::string("Unknown"))));

    auto typeConverter = OpConversionPattern<AtenOpT>::getTypeConverter();
    auto outputTy0 = cast<RankedTensorType>(typeConverter->convertType(op.getResult(0).getType()));
    auto outputTy1 = cast<RankedTensorType>(typeConverter->convertType(op.getResult(1).getType()));

    if (!outputTy0 || !outputTy1) {
      return op.emitError("rpu.gate_topk_op called but get outputTy failed.");
    }

    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::GateTopKOp>(op, TypeRange{outputTy0, outputTy1},
                                                               ValueRange{scores, bias}, attrs);

    return success();
  }
};

template <typename AtenOpT>
class ConvertCustomFusedTopKOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;

  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value scores = adaptor.getScores();
    Value biasOp = adaptor.getBias();
    Value tid2eidOp = adaptor.getTid2eid();
    Value inputidsOp = adaptor.getInputIds();
    auto biasTy = biasOp.getType();
    auto tid2eidTy = tid2eidOp.getType();
    auto inputidsTy = inputidsOp.getType();

    if (isa<Torch::NoneType>(biasTy)) {
      rewriter.setInsertionPoint(op);
      biasOp = rewriter.create<tx8be_mlir::tx8be::NoneOp>(op.getLoc()).getResult();
    }

    bool tid2eidIsNone = isa<Torch::NoneType>(tid2eidTy);
    bool inputidsIsNone = isa<Torch::NoneType>(inputidsTy);
    if (tid2eidIsNone != inputidsIsNone) {
      return rewriter.notifyMatchFailure(op, "tid2eid and inputids must be both NoneType or both non-NoneType");
    }
    if (tid2eidIsNone) {
      rewriter.setInsertionPoint(op);
      tid2eidOp = rewriter.create<tx8be_mlir::tx8be::NoneOp>(op.getLoc()).getResult();
    }

    if (inputidsIsNone) {
      rewriter.setInsertionPoint(op);
      inputidsOp = rewriter.create<tx8be_mlir::tx8be::NoneOp>(op.getLoc()).getResult();
    }

    float mulWeightsValue;
    auto mulWeightsOp = llvm::dyn_cast<mlir::torch::Torch::ConstantFloatOp>(op.getMulWeights().getDefiningOp());
    if (!mulWeightsOp) {
      return op.emitError("rpu.fused_topk_op called but mul_weights op convert failed.");
    }
    mulWeightsValue = mulWeightsOp.getValue().convertToFloat();

    // Create const tensor for mul_weights
    std::vector<int64_t> mulWeightsShape = {1};
    auto mulWeightsTy = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(mulWeightsShape), rewriter.getF32Type());
    auto mulWeightsElements = mlir::DenseElementsAttr::get(mulWeightsTy, llvm::ArrayRef<float>(mulWeightsValue));
    std::vector<NamedAttribute> mulWeightsAttrs;
    mulWeightsAttrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    mulWeightsAttrs.push_back(rewriter.getNamedAttr("values", mulWeightsElements));
    rewriter.setInsertionPoint(op);
    Value mulWeightsConst =
        rewriter.create<tx8be_mlir::tx8be::ConstantOp>(op.getLoc(), mulWeightsTy, ValueRange{}, mulWeightsAttrs)
            .getResult();

    if (!scores) {
      return op.emitError("rpu.fused_topk_op called but get weight failed.");
    }

    int64_t topkValue;
    auto top_k_op = llvm::dyn_cast<mlir::torch::Torch::ConstantIntOp>(op.getTopk().getDefiningOp());
    if (!top_k_op) {
      return op.emitError("rpu.fused_topk_op called but top_k op convert failed.");
    } else {
      topkValue = top_k_op.getValue();
    }

    std::vector<NamedAttribute> attrs;
    attrs.clear();
    attrs.push_back(rewriter.getNamedAttr("topk", rewriter.getI64IntegerAttr(topkValue)));
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(std::string("Unknown"))));

    auto typeConverter = OpConversionPattern<AtenOpT>::getTypeConverter();
    auto outputTy0 = cast<RankedTensorType>(typeConverter->convertType(op.getResult(0).getType()));
    auto outputTy1 = cast<RankedTensorType>(typeConverter->convertType(op.getResult(1).getType()));

    if (!outputTy0 || !outputTy1) {
      return op.emitError("rpu.fused_topk_op called but get outputTy failed.");
    }

    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::FusedTopKOp>(
        op, TypeRange{outputTy0, outputTy1}, ValueRange{scores, biasOp, tid2eidOp, inputidsOp, mulWeightsConst}, attrs);

    return success();
  }
};

// Implements handling of aten.cat op
template <typename AtenOpT>
class ConvertAtenCatOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;

  static SmallVector<Value> getTypeConvertedValues(OpBuilder &b, Location loc, const TypeConverter *converter,
                                                   SmallVectorImpl<Value> &vs) {
    return llvm::to_vector<4>(llvm::map_range(vs, [&](Value v) {
      return converter->materializeTargetConversion(b, loc, converter->convertType(v.getType()), v);
    }));
  }

  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value atenDim = op.getDim();
    Location loc = op.getLoc();

    auto *typeConverter = this->getTypeConverter();
    if (!typeConverter) {
      return op.emitError("aten.cat: TypeConverter is null.");
    }

    auto tensorList = op.getTensors();
    SmallVector<Value> tensorsTorchType;

    if (!getListConstructElements(tensorList, tensorsTorchType)) {
      return rewriter.notifyMatchFailure(op, "unimplemented: the tensor list is not from list construct");
    }

    auto buildinTensors = getTypeConvertedValues(rewriter, loc, typeConverter, tensorsTorchType);

    int64_t dim = -1;
    if (!matchPattern(atenDim, m_TorchConstantInt(&dim))) {
      return op.emitError("aten.cat called but convert dim failed.");
    }
    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));

    auto outputRank = outputTy.getRank();
    dim = toPositiveDim(dim, outputRank);
    if (!isValidDim(dim, outputRank)) {
      return rewriter.notifyMatchFailure(op, "aten.cat called but dim is statically invalid");
    }

    // replace with Concatenate op
    llvm::SmallVector<mlir::NamedAttribute> cat_attrs;
    cat_attrs.push_back(rewriter.getNamedAttr("dimension", rewriter.getI64IntegerAttr(dim)));
    cat_attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::ConcatenateOp>(op, outputTy, buildinTensors, cat_attrs);

    return success();
  }
};

// Implements handling of custom mrope_section op
template <typename AtenOpT>
class ConvertCustomMropeSectionOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getInput();

    auto mrope_op =
        llvm::dyn_cast<mlir::torch::Torch::PrimListConstructOp>(op.getMropeSectionMutable().get().getDefiningOp());
    auto section_elements = mrope_op.getElements();
    SmallVector<int64_t> mrope_section;
    for (auto elem : section_elements) {
      int64_t num;
      if (matchPattern(elem, m_TorchConstantInt(&num))) {
        mrope_section.push_back(num);
      }
    }

    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));
    // replace with mrope_section rope op
    llvm::SmallVector<mlir::NamedAttribute> mrope_attrs;
    mrope_attrs.push_back(rewriter.getNamedAttr("mrope_section", rewriter.getI64ArrayAttr(mrope_section)));
    mrope_attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::MropeSectionOp>(op, outputTy, input, mrope_attrs);

    return success();
  }
};

// Implements handling of aten.sin op
template <typename AtenOpT>
class ConvertAtenSinOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value aten_input = adaptor.getSelf();
    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));
    // replace with sine op
    llvm::SmallVector<mlir::NamedAttribute> sin_attrs;
    sin_attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::SineOp>(op, outputTy, aten_input, sin_attrs);
    return success();
  }
};

// Implements handling of aten.cos op
template <typename AtenOpT>
class ConvertAtenCosOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value aten_input = adaptor.getSelf();
    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));
    // replace with cos op
    llvm::SmallVector<mlir::NamedAttribute> cos_attrs;
    cos_attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::CosineOp>(op, outputTy, aten_input, cos_attrs);
    return success();
  }
};

// Implements handling of aten.conv3d op
template <typename AtenOpT>
class ConvertAtenConv3dOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {

    std::vector<NamedAttribute> attrs;

    Value input = adaptor.getInput();
    Value weight = adaptor.getWeight();
    Value biasOp = adaptor.getBias();
    auto biasTy = biasOp.getType();

    if (isa<Torch::NoneType>(biasTy)) {
      rewriter.setInsertionPoint(op);
      biasOp = rewriter.create<tx8be_mlir::tx8be::NoneOp>(op.getLoc()).getResult();
    }
    auto stride_op =
        llvm::dyn_cast<mlir::torch::Torch::PrimListConstructOp>(op.getStrideMutable().get().getDefiningOp());
    auto stride_elements = stride_op.getElements();
    SmallVector<int64_t> kernel_spatial_shape;
    for (auto elem : stride_elements) {
      int64_t num;
      if (matchPattern(elem, m_TorchConstantInt(&num))) {
        kernel_spatial_shape.push_back(num);
      }
    }
    auto dilation_op =
        llvm::dyn_cast<mlir::torch::Torch::PrimListConstructOp>(op.getDilationMutable().get().getDefiningOp());
    auto diliaton_elements = dilation_op.getElements();
    SmallVector<int64_t> feature_dilation_vec;
    for (auto elem : diliaton_elements) {
      int64_t num;
      if (matchPattern(elem, m_TorchConstantInt(&num))) {
        feature_dilation_vec.push_back(num);
      }
    }
    auto padding_op =
        llvm::dyn_cast<mlir::torch::Torch::PrimListConstructOp>(op.getPaddingMutable().get().getDefiningOp());
    auto padding_elements = padding_op.getElements();
    SmallVector<int64_t> feature_pad_vec;
    for (auto elem : padding_elements) {
      int64_t num;
      if (matchPattern(elem, m_TorchConstantInt(&num))) {
        feature_pad_vec.push_back(num);
        feature_pad_vec.push_back(num);
      }
    }
    // Value dilation_value = adaptor.getDilation();
    Value padding = adaptor.getPadding();

    // Create Conv3dForward Op
    // auto biasOp = rewriter.create<tx8be_mlir::tx8be::NoneOp>(op.getLoc());
    auto scaleOp = rewriter.create<tx8be_mlir::tx8be::NoneOp>(op.getLoc());

    ::mlir::ArrayAttr kernel_shape = rewriter.getI64ArrayAttr(kernel_spatial_shape);
    auto strides = rewriter.getI64ArrayAttr(kernel_spatial_shape);
    ::mlir::ArrayAttr dilation = rewriter.getI64ArrayAttr(feature_dilation_vec);
    ::mlir::ArrayAttr pads = rewriter.getI64ArrayAttr(feature_pad_vec);
    // auto pads = rewriter.getI64ArrayAttr({0, 0, 0, 0, 0, 0});
    std::string conv3dType = "forward";
    std::string output_layout_str = "NCTHW-OITHW-NCTHW";
    uint64_t group = 0;
    bool relu_en = false;
    bool sparse_en = false;
    ::mlir::ArrayAttr insert = rewriter.getI64ArrayAttr({0, 0, 0});

    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));
    // replace with conv3d op
    llvm::SmallVector<mlir::NamedAttribute> conv3d_attrs;
    conv3d_attrs.push_back(rewriter.getNamedAttr("dilation", dilation));
    conv3d_attrs.push_back(rewriter.getNamedAttr("kernel_shape", kernel_shape));
    conv3d_attrs.push_back(rewriter.getNamedAttr("strides", strides));
    conv3d_attrs.push_back(rewriter.getNamedAttr("pads", pads));
    conv3d_attrs.push_back(rewriter.getNamedAttr("insert", insert));
    conv3d_attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(output_layout_str)));
    conv3d_attrs.push_back(rewriter.getNamedAttr("group", rewriter.getI64IntegerAttr(group)));
    conv3d_attrs.push_back(rewriter.getNamedAttr("relu_en", rewriter.getBoolAttr(relu_en)));
    conv3d_attrs.push_back(rewriter.getNamedAttr("sparse_en", rewriter.getBoolAttr(sparse_en)));
    auto tx8Conv3d = rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::Conv3dForwardOp>(
        op, outputTy, mlir::ValueRange{input, weight, biasOp, scaleOp}, conv3d_attrs);
    // tx8Conv3d->setAttr("conv3dType",rewriter.getStringAttr(convStrType));
    return success();
  }
};

// Implements handling of aten.conv1d op
template <typename AtenOpT>
class ConvertAtenConv1dOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getInput();
    Value weight = adaptor.getWeight();

    // kernel size
    auto weightType = weight.getType();
    llvm::ArrayRef<int64_t> weightShape;
    getShapeOfType(weightType, weightShape);
    SmallVector<int64_t> kernel_spatial_shape;
    kernel_spatial_shape.push_back(weightShape[weightShape.size() - 1]);
    kernel_spatial_shape.push_back(1);

    // stride
    auto stride_op =
        llvm::dyn_cast<mlir::torch::Torch::PrimListConstructOp>(op.getStrideMutable().get().getDefiningOp());
    auto stride_elements = stride_op.getElements();
    SmallVector<int64_t> stride_shape;
    for (auto elem : stride_elements) {
      int64_t num;
      if (matchPattern(elem, m_TorchConstantInt(&num))) {
        stride_shape.push_back(num);
      }
    }
    stride_shape.push_back(1);

    // dilation
    auto dilation_op =
        llvm::dyn_cast<mlir::torch::Torch::PrimListConstructOp>(op.getDilationMutable().get().getDefiningOp());
    auto diliaton_elements = dilation_op.getElements();
    SmallVector<int64_t> feature_dilation_vec;
    for (auto elem : diliaton_elements) {
      int64_t num;
      if (matchPattern(elem, m_TorchConstantInt(&num))) {
        feature_dilation_vec.push_back(num);
      }
    }
    feature_dilation_vec.push_back(1);

    // padding
    auto padding_op =
        llvm::dyn_cast<mlir::torch::Torch::PrimListConstructOp>(op.getPaddingMutable().get().getDefiningOp());
    auto padding_elements = padding_op.getElements();
    SmallVector<int64_t> feature_pad_vec;
    for (auto elem : padding_elements) {
      int64_t num;
      if (matchPattern(elem, m_TorchConstantInt(&num))) {
        feature_pad_vec.push_back(num);
        feature_pad_vec.push_back(num);
      }
    }
    feature_pad_vec.push_back(0);
    feature_pad_vec.push_back(0);

    // weight
    // auto weight_op = llvm::dyn_cast<mlir::torch::Torch::PrimListConstructOp>(
    //     op.getWeightMutable().get().getDefiningOp());
    // auto weight_elements = weight_op.getElements();
    // SmallVector<float> weight_values;
    // for (auto elem : weight_elements) {
    //   double value;
    //   if (matchPattern(elem, m_TorchConstantFloat(&value))) {
    //     weight_values.push_back((float)value);
    //   }
    // }

    // groups
    auto group_op = llvm::dyn_cast<mlir::torch::Torch::ConstantIntOp>(op.getGroupsMutable().get().getDefiningOp());
    uint64_t group = group_op.getValue();

    ::mlir::ArrayAttr kernel_shape = rewriter.getI64ArrayAttr(kernel_spatial_shape);
    ::mlir::ArrayAttr strides = rewriter.getI64ArrayAttr(stride_shape);
    ::mlir::ArrayAttr dilation = rewriter.getI64ArrayAttr(feature_dilation_vec);
    ::mlir::ArrayAttr pads = rewriter.getI64ArrayAttr(feature_pad_vec);

    auto inputType = input.getType();
    llvm::ArrayRef<int64_t> inShape;
    getShapeOfType(inputType, inShape);

    // insert input reshape op
    llvm::SmallVector<int64_t> newInShape;
    copyRef2Vec(inShape, newInShape);
    newInShape.push_back(1);
    mlir::Type input_element_type;
    getEleTypeOfType(inputType, input_element_type);
    auto newInType = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(newInShape), input_element_type);
    ::mlir::ArrayAttr i_shape_idx, o_shape_idx;
    rewriter.setInsertionPoint(op);
    // auto inReshapeOp = rewriter.create<tx8be_mlir::tx8be::ReshapeOp>(
    //     op.getLoc(), newInType, input, rewriter.getI64ArrayAttr(newInShape),
    //     getLayoutMode(newInType), chip_parallel, tile_parallel, dev_info,
    //     i_shape_idx, o_shape_idx);

    llvm::SmallVector<mlir::NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(newInType))));
    attrs.push_back(rewriter.getNamedAttr("target_shape", rewriter.getI64ArrayAttr(newInShape)));
    auto inReshapeOp = rewriter.create<tx8be_mlir::tx8be::ReshapeOp>(op.getLoc(), mlir::TypeRange{newInType},
                                                                     mlir::ValueRange{input}, attrs);

    // insert weight reshape op
    llvm::SmallVector<int64_t> newWeightShape;
    copyRef2Vec(weightShape, newWeightShape);
    newWeightShape.push_back(1);
    mlir::Type weight_element_type;
    getEleTypeOfType(weightType, weight_element_type);
    auto newWeightType = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(newWeightShape), weight_element_type);

    if (auto cst = weight.getDefiningOp<tx8be_mlir::tx8be::ConstantOp>()) {
      auto attr = cst->getAttr("values");
      auto elementsAttr = llvm::dyn_cast<mlir::ElementsAttr>(attr);

      // llvm::ArrayRef<char> srcData;
      if (auto denseResAttr = llvm::dyn_cast<mlir::DenseResourceElementsAttr>(elementsAttr)) {
        // auto srcData = denseResAttr.getData();
        // auto newAttr = mlir::DenseElementsAttr::getFromRawBuffer(
        //     newWeightType,srcData);
        // cst->setAttr("values", newAttr);
        auto weight_attr_type = denseResAttr.getType();
        llvm::ArrayRef<int64_t> weight_attr_Shape;
        llvm::SmallVector<int64_t> weight_attr_Shape_new;
        getShapeOfType(weight_attr_type, weight_attr_Shape);
        copyRef2Vec(weight_attr_Shape, weight_attr_Shape_new);
        if (weight_attr_Shape_new.size() == 3) {
          weight_attr_Shape_new.push_back(1);
        }

        auto weight_attr_Shape_new_type =
            mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(weight_attr_Shape_new), weight_element_type);
        auto handle = denseResAttr.getRawHandle();
        auto newAttr = DenseResourceElementsAttr::get(weight_attr_Shape_new_type, handle);
        cst->setAttr("values", newAttr);
      } else if (auto denseAttr = llvm::dyn_cast<mlir::DenseElementsAttr>(elementsAttr)) {
        auto srcData = denseAttr.getRawData();
        auto newAttr = mlir::DenseElementsAttr::getFromRawBuffer(newWeightType, srcData);
        cst->setAttr("values", newAttr);
      }

      // auto newAttr = mlir::DenseElementsAttr::getFromRawBuffer(
      //     newWeightType,
      //     llvm::ArrayRef<char>(srcData.data(), srcData.size()));
      // cst->setAttr("values", newAttr);

    } else if (auto lit = weight.getDefiningOp<mlir::torch::Torch::ValueTensorLiteralOp>()) {
      auto attr = lit.getValueAttr();
    } else if (auto lit = weight.getDefiningOp<mlir::torch::Torch::NonValueTensorLiteralOp>()) {
      auto attr = lit.getValueAttr();
    }
    weight.setType(newWeightType);

    // std::vector<NamedAttribute> attrs;
    // attrs.push_back(
    //     rewriter.getNamedAttr("layout_str",
    //     rewriter.getStringAttr("Unknown")));
    // attrs.push_back(rewriter.getNamedAttr("values", denseAttr));
    // auto weightConstantOp = rewriter
    //                   .create<tx8be_mlir::tx8be::ConstantOp>(
    //                       op.getLoc(), newWeightType, ValueRange{}, attrs);
    // rewriter.replaceOp(weight.getDefiningOp(), weightConstantOp);
    // weight.setType(newWeightType);
    // weight.getDefiningOp()->getOpOperand(0).get().setType(newWeightType);
    // rewriter.setInsertionPointAfter(inReshapeOp);
    // auto weightReshapeOp = rewriter.create<tx8be_mlir::tx8be::ReshapeOp>(
    //     op.getLoc(), newWeightType, weight,
    //     rewriter.getI64ArrayAttr(newWeightShape),
    //     getLayoutMode(newWeightType), chip_parallel, tile_parallel, dev_info,
    //     i_shape_idx, o_shape_idx);

    // Create Conv2dForward Op
    Location loc = op.getLoc();
    rewriter.setInsertionPointAfter(inReshapeOp);
    auto biasOp = rewriter.create<tx8be_mlir::tx8be::NoneOp>(loc);
    auto scaleOp = rewriter.create<tx8be_mlir::tx8be::NoneOp>(loc);
    auto sparseOp = rewriter.create<tx8be_mlir::tx8be::NoneOp>(loc);
    std::string conv2dType = "forward";
    std::string output_layout_str = "NCHW-OIHW-NCHW";
    bool relu_en = false;
    bool sparse_en = false;
    ::mlir::ArrayAttr insert = rewriter.getI64ArrayAttr({0, 0});

    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));
    llvm::ArrayRef<int64_t> outShape;
    getShapeOfType(outputTy, outShape);
    // insert conv2d op
    llvm::SmallVector<int64_t> newOutShape;
    copyRef2Vec(outShape, newOutShape);
    newOutShape.push_back(1);
    mlir::Type output_element_type;
    getEleTypeOfType(outputTy, output_element_type);
    auto newOutType = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(newOutShape), output_element_type);

    rewriter.setInsertionPointAfter(scaleOp);
    mlir::Value reshape_input;
    llvm::SmallVector<mlir::NamedAttribute> conv2d_attrs;
    conv2d_attrs.push_back(rewriter.getNamedAttr("dilation", dilation));
    conv2d_attrs.push_back(rewriter.getNamedAttr("kernel_shape", kernel_shape));
    conv2d_attrs.push_back(rewriter.getNamedAttr("strides", strides));
    conv2d_attrs.push_back(rewriter.getNamedAttr("pads", pads));
    conv2d_attrs.push_back(rewriter.getNamedAttr("insert", insert));
    conv2d_attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(output_layout_str)));
    conv2d_attrs.push_back(rewriter.getNamedAttr("group", rewriter.getI64IntegerAttr(group)));
    conv2d_attrs.push_back(rewriter.getNamedAttr("relu_en", rewriter.getBoolAttr(relu_en)));
    conv2d_attrs.push_back(rewriter.getNamedAttr("sparse_en", rewriter.getBoolAttr(sparse_en)));
    if (newWeightShape[1] == 1 && newWeightShape[0] == group && newInShape[1] == group) {
      auto Conv2dOp = rewriter.create<tx8be_mlir::tx8be::DpConv2dForwardOp>(
          loc, newOutType, mlir::ValueRange{inReshapeOp, weight, biasOp, scaleOp}, conv2d_attrs);
      reshape_input = Conv2dOp.getResult();
      rewriter.setInsertionPointAfter(Conv2dOp);
    } else {
      auto Conv2dOp = rewriter.create<tx8be_mlir::tx8be::Conv2dForwardOp>(
          loc, newOutType, mlir::ValueRange{inReshapeOp, weight, biasOp, scaleOp, sparseOp}, conv2d_attrs);
      reshape_input = Conv2dOp.getResult();
      rewriter.setInsertionPointAfter(Conv2dOp);
    }

    // insert reshape1 op
    // rewriter.setInsertionPointAfter(Conv2dOp);
    // auto outReshapeOp = rewriter.create<tx8be_mlir::tx8be::ReshapeOp>(
    //     op.getLoc(), outputTy, reshape_input,
    //     rewriter.getI64ArrayAttr(newOutShape), getLayoutMode(outputTy),
    //     chip_parallel, tile_parallel, dev_info, i_shape_idx, o_shape_idx);

    attrs.clear();
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    attrs.push_back(rewriter.getNamedAttr("target_shape", rewriter.getI64ArrayAttr(newOutShape)));
    auto outReshapeOp = rewriter.create<tx8be_mlir::tx8be::ReshapeOp>(op.getLoc(), mlir::TypeRange{outputTy},
                                                                      mlir::ValueRange{reshape_input}, attrs);

    rewriter.replaceOp(op, outReshapeOp);
    return success();
  }

private:
  void getEleTypeOfType(mlir::Type &type, mlir::Type &eType) const {
    eType = type;
    if (mlir::ShapedType shapedType = llvm::dyn_cast<mlir::ShapedType>(type)) {
      eType = shapedType.getElementType();
    }
  }
  void getShapeOfType(mlir::Type &type, llvm::ArrayRef<int64_t> &shape) const {
    if (mlir::ShapedType shapedType = llvm::dyn_cast<mlir::ShapedType>(type)) {
      shape = shapedType.getShape();
    }
  }
  void copyRef2Vec(llvm::ArrayRef<int64_t> &in, llvm::SmallVector<int64_t> &out) const {
    size_t size = in.size();
    out.clear();
    for (size_t i = 0; i < size; ++i) {
      out.push_back(in[i]);
    }
  }
};

// Implements handling of aten.index op
template <typename AtenOpT>
class ConvertAtenIndexTensorOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  static SmallVector<Value> getTypeConvertedValues(OpBuilder &b, Location loc, const TypeConverter *converter,
                                                   SmallVectorImpl<Value> &vs) {
    return llvm::to_vector<4>(llvm::map_range(vs, [&](Value v) {
      return converter->materializeTargetConversion(b, loc, converter->convertType(v.getType()), v);
    }));
  }
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {

    std::vector<NamedAttribute> attrs;

    // 获取新图的输入
    Value input = adaptor.getSelf();
    Value indices = adaptor.getIndices();
    Location loc = op.getLoc();
    auto *typeConverter = this->getTypeConverter();
    if (!typeConverter) {
      return op.emitError("aten.index: TypeConverter is null.");
    }

    // 通过原始输入找到indices op
    auto indices_op =
        llvm::dyn_cast<mlir::torch::Torch::PrimListConstructOp>(op.getIndicesMutable().get().getDefiningOp());

    if (indices_op.getOperands().size() != 1) {
      llvm::outs() << "Failed to convert to TX8BE-Mlir for AtenIndexTensor IndexDim " << indices_op.getOperands().size()
                   << " not equal 1 "
                   << "\n";
      return failure();
    }
    llvm::ArrayRef<int64_t> inputShape;
    mlir::Type inputType = input.getType();
    getShapeOfType(inputType, inputShape);

    SmallVector<Value> tensorsTorchType;

    if (!getListConstructElements(indices, tensorsTorchType)) {
      return rewriter.notifyMatchFailure(op, "unimplemented: the tensor list is not from list construct");
    }

    auto buildinTensors = getTypeConvertedValues(rewriter, loc, typeConverter, tensorsTorchType);

    mlir::Type in_type = buildinTensors[0].getType();
    auto tensorType = llvm::dyn_cast<mlir::ShapedType>(in_type);
    auto startIndices = buildinTensors[0];
    auto endIndices = buildinTensors[0];
    if (!isShapedTypeI32(tensorType)) {
      attrs.push_back(rewriter.getNamedAttr("rndMode", rewriter.getI64IntegerAttr(0)));
      attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
      llvm::ArrayRef<int64_t> indicesShape = tensorType.getShape();
      auto i32Type = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(indicesShape), rewriter.getI32Type());
      mlir::Operation *convertOp = rewriter.create<tx8be_mlir::tx8be::ConvertOp>(
          loc, mlir::TypeRange{i32Type}, mlir::ValueRange{buildinTensors[0]}, attrs);
      attrs.clear();
      startIndices = convertOp->getResult(0);
      endIndices = convertOp->getResult(0);
    }

    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));
    int64_t off_array[] = {1};
    llvm::ArrayRef<int64_t> offsetDims{off_array, 1};
    int64_t coll_array[] = {0};
    llvm::ArrayRef<int64_t> collapsedSliceDims{coll_array, 1};
    int64_t map_array[] = {0};
    llvm::ArrayRef<int64_t> startIndexMap{map_array, 1};
    int64_t indexVectorDim = 1;

    auto gatherDimNumbersAttr = tx8be_mlir::tx8be::GatherDimensionNumbersAttr::get(
        rewriter.getContext(), offsetDims, collapsedSliceDims, startIndexMap, indexVectorDim);

    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    attrs.push_back(rewriter.getNamedAttr("dimension_numbers", gatherDimNumbersAttr));

    llvm::SmallVector<int64_t, 2> sliceSizes{1, inputShape[inputShape.size() - 1]};
    auto slice_sizes =
        DenseIntElementsAttr::get(RankedTensorType::get(sliceSizes.size(), rewriter.getIntegerType(64)), sliceSizes);
    attrs.push_back(rewriter.getNamedAttr("slice_sizes", slice_sizes));

    attrs.push_back(rewriter.getNamedAttr("indices_are_sorted", rewriter.getBoolAttr(false)));
    int64_t gather_type = 0;
    attrs.push_back(rewriter.getNamedAttr("gather_type", rewriter.getI32IntegerAttr(gather_type)));
    // create strider None OP
    auto strideOp = rewriter.create<tx8be_mlir::tx8be::NoneOp>(loc);
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::GatherOp>(
        op, mlir::TypeRange{outputTy}, ValueRange{input, strideOp.getResult(), startIndices, endIndices}, attrs);

    if (indices_op.use_empty()) {
      rewriter.eraseOp(indices_op);
    }
    return success();
  }

private:
  void getShapeOfType(mlir::Type &type, llvm::ArrayRef<int64_t> &shape) const {
    if (mlir::ShapedType shapedType = llvm::dyn_cast<mlir::ShapedType>(type)) {
      shape = shapedType.getShape();
    }
  }

  bool isShapedTypeI32(mlir::ShapedType shapedTy) const {
    if (!shapedTy)
      return false;

    mlir::Type elemTy = shapedTy.getElementType();
    if (auto intTy = llvm::dyn_cast<mlir::IntegerType>(elemTy)) {
      return intTy.getWidth() == 32;
    }
    return false;
  }
};

// Implements handling of aten.layernorm op
template <typename AtenOpT>
class ConvertAtenLayerNormOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getInput();
    Value weight = adaptor.getWeight();
    Value bias = adaptor.getBias();
    auto &eps = op.getEpsMutable();

    if (!weight) {
      return op.emitError("aten layer_norm called but get weight failed.");
    }

    if (!bias) {
      return op.emitError("aten layer_norm called but get bias failed.");
    }

    if (!input) {
      return op.emitError("aten layer_norm called but get input failed.");
    }

    // add epsilon const ops
    std::vector<int64_t> epsilon_shape = {1};
    mlir::Type epsilon_elemTy = rewriter.getF32Type();
    auto epsilonTy = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(epsilon_shape), epsilon_elemTy);

    Value epsilon_val = eps.get();
    if (!epsilon_val) {
      return op.emitError("aten layer_norm called but get epsilon_val failed.");
    }

    float epsilon;
    auto epsilon_op = llvm::dyn_cast<mlir::torch::Torch::ConstantFloatOp>(epsilon_val.getDefiningOp());
    if (!epsilon_op) {
      return op.emitError("aten layer_norm called but epsilon op convert failed.");
    } else {
      epsilon = epsilon_op.getValue().convertToFloat();
    }

    auto epsilon_elements = mlir::DenseElementsAttr::get(epsilonTy, llvm::ArrayRef<float>(epsilon));
    std::vector<NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    attrs.push_back(rewriter.getNamedAttr("values", epsilon_elements));

    rewriter.setInsertionPoint(op);
    auto epsilonOp =
        rewriter.create<tx8be_mlir::tx8be::ConstantOp>(op.getLoc(), epsilonTy, ValueRange{}, attrs).getResult();

    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));

    if (!outputTy) {
      return op.emitError("aten layer_norm called but get outputTy failed.");
    }

    llvm::SmallVector<mlir::NamedAttribute> ln_attrs;
    ln_attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));

    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::LayerNormOp>(
        op, outputTy, mlir::ValueRange{input, weight, epsilonOp, bias}, ln_attrs);

    return success();
  }
};

// Implements handling of aten.sum op
template <typename AtenOpT>
class ConvertAtenSumOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value aten_input = adaptor.getSelf();
    llvm::ArrayRef<int64_t> inputShape;
    mlir::Type inputType = aten_input.getType();
    getShape(inputType, inputShape);
    if (inputShape.size() != 1) {
      llvm::outs() << "Failed to convert to TX8BE-Mlir, Dim must be 1. Current Dim is " << inputShape.size() << "\n";
      return failure();
    }

    std::vector<int64_t> inputDims;
    for (size_t i = 0; i < inputShape.size(); i++) {
      inputDims.push_back(i);
    }
    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));

    // replace with sum op
    llvm::SmallVector<mlir::NamedAttribute> sum_attrs;
    sum_attrs.push_back(rewriter.getNamedAttr(
        "reduce_type",
        tx8be_mlir::tx8be::ReduceTypeAttr::get(rewriter.getContext(), tx8be_mlir::tx8be::ReduceType::SUM)));
    sum_attrs.push_back(rewriter.getNamedAttr("dimensions", rewriter.getI64ArrayAttr(inputDims)));
    sum_attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::ReduceOp>(op, outputTy, aten_input, sum_attrs);

    return success();
  }

private:
  void getShape(mlir::Type &type, llvm::ArrayRef<int64_t> &shape) const {
    if (mlir::ShapedType shapedType = llvm::dyn_cast<mlir::ShapedType>(type)) {
      shape = shapedType.getShape();
    }
  }
};

// Implements handling of aten.mean op
template <typename AtenOpT>
class ConvertCustomReduceAvgOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value aten_input = adaptor.getSelf();
    auto dim = llvm::dyn_cast<mlir::torch::Torch::ConstantIntOp>(op.getDim().getDefiningOp()).getValue();
    std::vector<int64_t> dims;
    dims.push_back(dim);
    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));

    llvm::SmallVector<mlir::NamedAttribute> avg_attrs;
    avg_attrs.push_back(rewriter.getNamedAttr(
        "reduce_type",
        tx8be_mlir::tx8be::ReduceTypeAttr::get(rewriter.getContext(), tx8be_mlir::tx8be::ReduceType::AVG)));
    avg_attrs.push_back(rewriter.getNamedAttr("dimensions", rewriter.getI64ArrayAttr(dims)));
    avg_attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::ReduceOp>(op, outputTy, aten_input, avg_attrs);
    return success();
  }
};

// Implements handling of aten.clamp op
template <typename AtenOpT>
class ConvertAtenClampOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value aten_input = adaptor.getSelf();
    mlir::Type inputType = aten_input.getType();
    auto inputTensorType = llvm::dyn_cast<mlir::RankedTensorType>(inputType);
    auto elementType = inputTensorType.getElementType();
    if (!elementType.isInteger(32)) {
      return op.emitError("only support dtype is INT32 for Qwen3.5VIT temporarily.");
    }

    llvm::ArrayRef<int64_t> inputShape;
    getShape(inputType, inputShape);
    auto scalarTensorType = mlir::RankedTensorType::get(inputShape, elementType);

    // llvm::outs() << "elementType: " << elementType << "\n"; // i32
    auto createScalarTensor = [&](bool isMin = true) -> Value {
      int value = 0;
      if (isMin) {
        value = INT32_MIN;
        auto minOp = llvm::dyn_cast<mlir::torch::Torch::ConstantIntOp>(op.getMinMutable().get().getDefiningOp());
        if (minOp) {
          value = minOp.getValue();
        }
      } else {
        value = INT32_MAX;
        auto maxOp = llvm::dyn_cast<mlir::torch::Torch::ConstantIntOp>(op.getMaxMutable().get().getDefiningOp());
        if (maxOp) {
          value = maxOp.getValue();
        }
      }
      std::vector<NamedAttribute> attrs;
      auto elements = mlir::DenseElementsAttr::get(scalarTensorType, rewriter.getIntegerAttr(elementType, value));
      attrs.push_back(rewriter.getNamedAttr("values", elements));
      auto constantOp =
          rewriter.create<tx8be_mlir::tx8be::ConstantOp>(op.getLoc(), scalarTensorType, ValueRange{}, attrs);
      return constantOp.getResult();
    };

    Value minTensor = createScalarTensor();
    Value maxTensor = createScalarTensor(false);

    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));

    llvm::SmallVector<mlir::NamedAttribute> clamp_attrs;
    clamp_attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    auto clampOp = rewriter.create<tx8be_mlir::tx8be::ClampOp>(
        op.getLoc(), inputType, mlir::ValueRange{minTensor, aten_input, maxTensor}, clamp_attrs);
    rewriter.replaceOp(op, clampOp.getResult());
    return success();
  }

private:
  void getShape(mlir::Type &type, llvm::ArrayRef<int64_t> &shape) const {
    if (mlir::ShapedType shapedType = llvm::dyn_cast<mlir::ShapedType>(type)) {
      shape = shapedType.getShape();
    }
  }
};

// Implements handling of aten.sumdimintlist op
template <typename AtenOpT>
class ConvertAtenSumDimIntListOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value aten_input = adaptor.getSelf();

    auto dim_op = llvm::dyn_cast<mlir::torch::Torch::PrimListConstructOp>(op.getDimMutable().get().getDefiningOp());
    auto dim_elements = dim_op.getElements();
    SmallVector<int64_t> inputDims;
    for (auto elem : dim_elements) {
      int64_t num;
      if (matchPattern(elem, m_TorchConstantInt(&num))) {
        inputDims.push_back(num);
      }
    }

    bool keep_dim = false;
    auto keep_dim_op = llvm::dyn_cast<mlir::torch::Torch::ConstantBoolOp>(op.getKeepdimMutable().get().getDefiningOp());
    if (keep_dim_op) {
      keep_dim = keep_dim_op.getValue();
    }

    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));
    if (!keep_dim) {
      auto inputTy = llvm::dyn_cast<mlir::ShapedType>(aten_input.getType());
      auto inputShape = inputTy.getShape();

      SmallVector<int64_t> outputShape;
      for (int64_t i = 0; i < inputShape.size(); ++i) {
        bool isReducedDim = false;
        for (auto dim : inputDims) {
          int64_t actualDim = dim < 0 ? dim + inputShape.size() : dim;
          if (i == actualDim) {
            isReducedDim = true;
            break;
          }
        }
        if (isReducedDim) {
          outputShape.push_back(1);
        } else {
          outputShape.push_back(inputShape[i]);
        }
      }
      auto elementType = llvm::dyn_cast<mlir::torch::Torch::ValueTensorType>(op.getType()).getDtype();
      auto newRetType = mlir::torch::Torch::ValueTensorType::get(rewriter.getContext(), outputShape, elementType);
      auto rankedNewRetType =
          cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(newRetType));

      llvm::SmallVector<mlir::NamedAttribute> reduce_attrs;
      reduce_attrs.push_back(rewriter.getNamedAttr(
          "reduce_type",
          tx8be_mlir::tx8be::ReduceTypeAttr::get(rewriter.getContext(), tx8be_mlir::tx8be::ReduceType::SUM)));
      reduce_attrs.push_back(rewriter.getNamedAttr("dimensions", rewriter.getI64ArrayAttr(inputDims)));
      reduce_attrs.push_back(
          rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(rankedNewRetType))));
      mlir::Operation *reduceOp =
          rewriter.create<tx8be_mlir::tx8be::ReduceOp>(op.getLoc(), rankedNewRetType, aten_input, reduce_attrs);

      auto attr_target_shape = rewriter.getI64ArrayAttr(outputTy.getShape());
      std::vector<NamedAttribute> attrs;
      attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
      attrs.push_back(rewriter.getNamedAttr("target_shape", attr_target_shape));
      rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::ReshapeOp>(op, mlir::TypeRange{outputTy},
                                                                mlir::ValueRange{reduceOp->getResult(0)}, attrs);
    } else {
      // replace with sum op
      llvm::SmallVector<mlir::NamedAttribute> reduce_attrs2;
      reduce_attrs2.push_back(rewriter.getNamedAttr(
          "reduce_type",
          tx8be_mlir::tx8be::ReduceTypeAttr::get(rewriter.getContext(), tx8be_mlir::tx8be::ReduceType::SUM)));
      reduce_attrs2.push_back(rewriter.getNamedAttr("dimensions", rewriter.getI64ArrayAttr(inputDims)));
      reduce_attrs2.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
      rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::ReduceOp>(op, outputTy, aten_input, reduce_attrs2);
    }

    return success();
  }
};

// Implements handling of aten.softplus op
template <typename AtenOpT>
class ConvertAtenSoftplusOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getSelf();
    // Value beta = adaptor.getBeta();
    // Value threshold = adaptor.getThreshold();

    uint64_t beta;
    auto beta_op = llvm::dyn_cast<mlir::torch::Torch::ConstantIntOp>(op.getBetaMutable().get().getDefiningOp());
    if (beta_op) {
      beta = beta_op.getValue();
    } else {
      auto beta_op = llvm::dyn_cast<mlir::torch::Torch::ConstantFloatOp>(op.getBetaMutable().get().getDefiningOp());
      if (beta_op) {
        auto value = beta_op.getValue().convertToFloat();
        beta = (uint64_t)value;
      } else {
        llvm::errs() << "ConvertAtenSoftplusOp beta not is int or float.\n";
      }
    }

    uint64_t threshold;
    auto threshold_op =
        llvm::dyn_cast<mlir::torch::Torch::ConstantIntOp>(op.getThresholdMutable().get().getDefiningOp());
    if (threshold_op) {
      threshold = threshold_op.getValue();
    } else {
      auto threshold_op =
          llvm::dyn_cast<mlir::torch::Torch::ConstantFloatOp>(op.getThresholdMutable().get().getDefiningOp());
      if (threshold_op) {
        auto value = threshold_op.getValue().convertToFloat();
        threshold = (uint64_t)value;
      } else {
        llvm::errs() << "ConvertAtenSoftplusOp threshold not is int or float.\n";
      }
    }

    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));

    // replace with sum op
    llvm::SmallVector<mlir::NamedAttribute> sp_attrs;
    sp_attrs.push_back(rewriter.getNamedAttr("beta", rewriter.getI64IntegerAttr((uint64_t)beta)));
    sp_attrs.push_back(rewriter.getNamedAttr("threshold", rewriter.getI64IntegerAttr((uint64_t)threshold)));
    sp_attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::SoftplusOp>(op, outputTy, input, sp_attrs);

    return success();
  }
};

// Implements handling of rpu.get_window_index_and_mask2D_op.
template <typename AtenOpT>
class ConvertCustomWindowAttentionIndexAndMask2DOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;

  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    // Fetch the inputs.
    Value inputTensor = adaptor.getGridThw();
    int64_t vit_merger_window_size;
    if (!matchPattern(op.getVitMergerWindowSize(), m_TorchConstantInt(&vit_merger_window_size)))
      return rewriter.notifyMatchFailure(op, "unimplemented: only constant vit_merger_window_size value is "
                                             "supported");

    int64_t spatial_merge_size;
    if (!matchPattern(op.getSpatialMergeSize(), m_TorchConstantInt(&spatial_merge_size)))
      return rewriter.notifyMatchFailure(op, "unimplemented: only constant spatial_merge_size value is supported");

    int64_t spatial_merge_unit;
    if (!matchPattern(op.getSpatialMergeUnit(), m_TorchConstantInt(&spatial_merge_unit)))
      return rewriter.notifyMatchFailure(op, "unimplemented: only constant spatial_merge_unit value is supported");

    int64_t seq_len;
    if (!matchPattern(op.getSeqLength(), m_TorchConstantInt(&seq_len)))
      return rewriter.notifyMatchFailure(op, "unimplemented: only constant spatial_merge_unit value is supported");

    int64_t window_index_size;
    if (!matchPattern(op.getWindowIndexSize(), m_TorchConstantInt(&window_index_size)))
      return rewriter.notifyMatchFailure(op, "unimplemented: only constant window_index_size value is supported");

    // Fetch the type of outputs.
    RankedTensorType windowIndexType = cast<RankedTensorType>(
        OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getResult(0).getType()));
    RankedTensorType attentionMaskType = cast<RankedTensorType>(
        OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getResult(1).getType()));
    RankedTensorType fullWindowMaskType = cast<RankedTensorType>(
        OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getResult(2).getType()));

    // Create WindowAttentionIndexAndMask2D Op
    llvm::SmallVector<mlir::NamedAttribute> wam_attrs;
    wam_attrs.push_back(
        rewriter.getNamedAttr("vit_merger_window_size", rewriter.getI64IntegerAttr(vit_merger_window_size)));
    wam_attrs.push_back(rewriter.getNamedAttr("spatial_merge_size", rewriter.getI64IntegerAttr(spatial_merge_size)));
    wam_attrs.push_back(rewriter.getNamedAttr("spatial_merge_unit", rewriter.getI64IntegerAttr(spatial_merge_unit)));
    wam_attrs.push_back(rewriter.getNamedAttr("seq_len", rewriter.getI64IntegerAttr(seq_len)));
    wam_attrs.push_back(rewriter.getNamedAttr("window_index_size", rewriter.getI64IntegerAttr(window_index_size)));
    wam_attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));

    mlir::Operation *windowAtten_op = rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::WindowAttentionIndexAndMask2DOp>(
        op, TypeRange{windowIndexType, attentionMaskType, fullWindowMaskType}, inputTensor, wam_attrs);

    return success();
  }
};

// Implements handling of aten.sqrt op
template <typename AtenOpT>
class ConvertAtenSqrtOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value aten_input = adaptor.getSelf();
    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));
    // replace with sqrt op
    llvm::SmallVector<mlir::NamedAttribute> sqrt_attrs;
    sqrt_attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::SqrtOp>(op, outputTy, aten_input, sqrt_attrs);
    return success();
  }
};

// Implements handling of aten.rsqrt op
template <typename AtenOpT>
class ConvertAtenRsqrtOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value aten_input = adaptor.getSelf();
    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));
    // replace with rsqrt op
    llvm::SmallVector<mlir::NamedAttribute> rsqrt_attrs;
    rsqrt_attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::RsqrtOp>(op, outputTy, aten_input, rsqrt_attrs);
    return success();
  }
};

// Implements handling of aten.square op
template <typename AtenOpT>
class ConvertAtenSquareOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value aten_input = adaptor.getSelf();
    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));
    // replace with rsqrt op
    llvm::SmallVector<mlir::NamedAttribute> square_attrs;
    square_attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::SquareOp>(op, outputTy, aten_input, square_attrs);
    return success();
  }
};

// Implements handling of aten.exp op
template <typename AtenOpT>
class ConvertAtenExpOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value aten_input = adaptor.getSelf();
    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));
    // replace with exp op
    llvm::SmallVector<mlir::NamedAttribute> exp_attrs;
    exp_attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::ExpOp>(op, outputTy, aten_input, exp_attrs);
    return success();
  }
};

// Implements handling of aten.todtype op
template <typename AtenOpT>
class ConvertAtenToDtypeOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getSelf();
    auto dt_op = llvm::dyn_cast<mlir::torch::Torch::ConstantIntOp>(op.getDtypeMutable().get().getDefiningOp());
    if (!dt_op) {
      op.emitError("Failed to convert ConstantIntOp");
      return failure();
    }
    auto dtValue = dt_op.getValue();
    // llvm::outs() << "dt value "<< dtValue << "\n";

    std::vector<NamedAttribute> attrs;
    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));

    attrs.push_back(rewriter.getNamedAttr("rndMode", rewriter.getI64IntegerAttr(0)));
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    mlir::Type in_type = input.getType();
    auto tensorType = llvm::dyn_cast<mlir::ShapedType>(in_type);
    auto shape = tensorType.getShape();
    auto dType = getMlirTypeFromDtypeCode(dt_op.getContext(), dtValue);
    auto convertOutType = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(shape), dType);
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::ConvertOp>(op, mlir::TypeRange{convertOutType},
                                                              mlir::ValueRange{input}, attrs);
    return success();
  }

private:
  mlir::Type getMlirTypeFromDtypeCode(mlir::MLIRContext *ctx, int64_t dtypeCode) const {
    switch (dtypeCode) {
    // 浮点类型
    case 5:
      return mlir::Float16Type::get(ctx);
    case 6:
      return mlir::Float32Type::get(ctx);
    case 7:
      return mlir::Float64Type::get(ctx);
    case 15:
      return mlir::BFloat16Type::get(ctx);

    // 整数类型（PyTorch 默认宽度）
    case 0: // torch.uint8
      return mlir::IntegerType::get(ctx, 8, mlir::IntegerType::Unsigned);
    case 1: // torch.int8
      return mlir::IntegerType::get(ctx, 8, mlir::IntegerType::Signed);
    case 2: // torch.int16
      return mlir::IntegerType::get(ctx, 16);
    case 3: // torch.int32
      return mlir::IntegerType::get(ctx, 32);
    case 4: // torch.int64
      return mlir::IntegerType::get(ctx, 64);
    case 11: // torch.bool
      return mlir::IntegerType::get(ctx, 1);

    default:
      llvm::errs() << "Unsupported dtype code: " << dtypeCode << "\n";
      return nullptr;
    }
  }
};

// Implements handling of custom interleaved rope op
template <typename AtenOpT>
class ConvertCustomInterleavedRopeOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getInput();

    auto mrope_op =
        llvm::dyn_cast<mlir::torch::Torch::PrimListConstructOp>(op.getMropeSectionMutable().get().getDefiningOp());
    auto section_elements = mrope_op.getElements();
    SmallVector<int64_t> mrope_section;
    for (auto elem : section_elements) {
      int64_t num;
      if (matchPattern(elem, m_TorchConstantInt(&num))) {
        mrope_section.push_back(num);
      }
    }

    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));
    // replace with interleaved rope op
    llvm::SmallVector<mlir::NamedAttribute> ilr_attrs;
    ilr_attrs.push_back(rewriter.getNamedAttr("sections", rewriter.getI64ArrayAttr(mrope_section)));
    ilr_attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::InterLeavedRopeOp>(op, outputTy, input, ilr_attrs);

    return success();
  }
};

// Implements handling of rpu.matrix_inv_op
template <typename AtenOpT>
class ConvertCustomMatrixInvOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getInput();

    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));

    llvm::SmallVector<mlir::NamedAttribute> mi_attrs;
    mi_attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::MatrixInvOp>(op, outputTy, input, mi_attrs);

    return success();
  }
};

// Implements handling of rpu.gated_delta_rule
template <typename AtenOpT>
class ConvertCustomGatedDeltaRuleOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value query = adaptor.getQuery();
    Value key = adaptor.getKey();
    Value value = adaptor.getValue();
    Value g = adaptor.getG();
    Value beta = adaptor.getBeta();
    Value recurrent_states = adaptor.getRecurrentStates();
    Value q_lens = adaptor.getQLens();
    Value pre_state_indices = adaptor.getPreStateIndices();
    Value cur_state_indices = adaptor.getCurStateIndices();
    Value mask_g = adaptor.getMaskG();
    Value mask_chunk = adaptor.getMaskChunk();
    Value eye = adaptor.getEye();
    auto &scale = op.getScaleMutable();

    if (!query) {
      return op.emitError("CustomGatedDeltaRule called but get query failed.");
    }

    if (!key) {
      return op.emitError("CustomGatedDeltaRule called but get key failed.");
    }

    if (!value) {
      return op.emitError("CustomGatedDeltaRule called but get value failed.");
    }

    if (!g) {
      return op.emitError("CustomGatedDeltaRule called but get g failed.");
    }

    if (!beta) {
      return op.emitError("CustomGatedDeltaRule called but get beta failed.");
    }

    if (!recurrent_states) {
      return op.emitError("CustomGatedDeltaRule called but get recurrent_states failed.");
    }

    if (!q_lens) {
      return op.emitError("CustomGatedDeltaRule called but get q_lens failed.");
    }

    if (!pre_state_indices) {
      return op.emitError("CustomGatedDeltaRule called but get pre_state_indices failed.");
    }

    if (!cur_state_indices) {
      return op.emitError("CustomGatedDeltaRule called but get cur_state_indices failed.");
    }

    if (!mask_g) {
      return op.emitError("CustomGatedDeltaRule called but get mask_g failed.");
    }

    if (!mask_chunk) {
      return op.emitError("CustomGatedDeltaRule called but get mask_chunk failed.");
    }

    if (!eye) {
      return op.emitError("CustomGatedDeltaRule called but get eye failed.");
    }

    // add scale const ops
    std::vector<int64_t> scale_shape = {1};
    mlir::Type scale_elemTy = rewriter.getF32Type();
    auto scaleTy = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(scale_shape), scale_elemTy);

    Value scale_val = scale.get();
    if (!scale_val) {
      return op.emitError("CustomGatedDeltaRule called but get scale_val failed.");
    }

    float fp32_scale;
    auto scale_op = llvm::dyn_cast<mlir::torch::Torch::ConstantFloatOp>(scale_val.getDefiningOp());
    if (!scale_op) {
      return op.emitError("CustomGatedDeltaRule called but scale op convert failed.");
    } else {
      fp32_scale = scale_op.getValue().convertToFloat();
    }

    auto scale_elements = mlir::DenseElementsAttr::get(scaleTy, llvm::ArrayRef<float>(fp32_scale));
    std::vector<NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    attrs.push_back(rewriter.getNamedAttr("values", scale_elements));

    rewriter.setInsertionPoint(op);
    auto scaleOp =
        rewriter.create<tx8be_mlir::tx8be::ConstantOp>(op.getLoc(), scaleTy, ValueRange{}, attrs).getResult();

    // auto typeConverter = OpConversionPattern<AtenOpT>::getTypeConverter();
    // auto outputTy0 = cast<RankedTensorType>(
    //     typeConverter->convertType(op.getResult(0).getType()));
    // auto outputTy1 = cast<RankedTensorType>(
    //     typeConverter->convertType(op.getResult(1).getType()));

    // if (!outputTy0 || !outputTy1) {
    //   return op.emitError(
    //       "CustomGatedDeltaRule called but get outputTy failed.");
    // }
    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));
    int64_t head_dim = outputTy.getShape().back();

    llvm::SmallVector<mlir::NamedAttribute> la_attrs;
    la_attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    la_attrs.push_back(rewriter.getNamedAttr("linear_attn_dtype", rewriter.getI8IntegerAttr(0)));
    la_attrs.push_back(rewriter.getNamedAttr("head_dim", rewriter.getI32IntegerAttr(head_dim)));

    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::LinearAttnInferOp>(
        op, TypeRange{outputTy},
        mlir::ValueRange{query, key, value, g, beta, recurrent_states, scaleOp, q_lens, pre_state_indices,
                         cur_state_indices, mask_g, mask_chunk, eye},
        la_attrs);

    return success();
  }
};

// Implements handling of rpu.hc_split_sinkhorn
template <typename AtenOpT>
class ConvertCustomHcSplitSinkhornOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value mixes = adaptor.getMixes();
    Value hc_scale = adaptor.getHcScale();
    Value hc_base = adaptor.getHcBase();

    if (!mixes) {
      return op.emitError("CustomHcSplitSinkhorn called but get mixes failed.");
    }

    if (!hc_scale) {
      return op.emitError("CustomHcSplitSinkhorn called but get hc_scale failed.");
    }

    if (!hc_base) {
      return op.emitError("CustomHcSplitSinkhorn called but get hc_base failed.");
    }

    int64_t hc_mult_value;
    auto hc_mult_op = llvm::dyn_cast<mlir::torch::Torch::ConstantIntOp>(op.getHcMult().getDefiningOp());
    if (!hc_mult_op) {
      return op.emitError("CustomHcSplitSinkhorn called but hc_mult op convert failed.");
    } else {
      hc_mult_value = hc_mult_op.getValue();
    }

    int64_t sinkhorn_iters_value;
    auto sinkhorn_iters_op = llvm::dyn_cast<mlir::torch::Torch::ConstantIntOp>(op.getSinkhornIters().getDefiningOp());
    if (!sinkhorn_iters_op) {
      return op.emitError("CustomHcSplitSinkhorn called but sinkhorn_iters op convert failed.");
    } else {
      sinkhorn_iters_value = sinkhorn_iters_op.getValue();
    }

    float eps_value;
    auto eps_op = llvm::dyn_cast<mlir::torch::Torch::ConstantFloatOp>(op.getEps().getDefiningOp());
    if (!eps_op) {
      return op.emitError("CustomHcSplitSinkhorn called but eps op convert failed.");
    } else {
      eps_value = eps_op.getValue().convertToFloat();
    }

    std::vector<NamedAttribute> attrs;
    attrs.clear();

    attrs.push_back(rewriter.getNamedAttr("hc_mult", rewriter.getI64IntegerAttr(hc_mult_value)));
    attrs.push_back(rewriter.getNamedAttr("iters", rewriter.getI64IntegerAttr(sinkhorn_iters_value)));
    attrs.push_back(rewriter.getNamedAttr("epsilon", rewriter.getF32FloatAttr(eps_value)));
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(std::string("Unknown"))));

    auto typeConverter = OpConversionPattern<AtenOpT>::getTypeConverter();
    auto outputTy0 = cast<RankedTensorType>(typeConverter->convertType(op.getResult(0).getType()));
    auto outputTy1 = cast<RankedTensorType>(typeConverter->convertType(op.getResult(1).getType()));
    auto outputTy2 = cast<RankedTensorType>(typeConverter->convertType(op.getResult(2).getType()));

    if (!outputTy0 || !outputTy1 || !outputTy2) {
      return op.emitError("CustomGatedDeltaRule called but get outputTy failed.");
    }

    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::SinkHornOp>(op, TypeRange{outputTy0, outputTy1, outputTy2},
                                                               ValueRange{mixes, hc_scale, hc_base}, attrs);

    return success();
  }
};

// Implements handling of rpu.hc_post_op
template <typename AtenOpT>
class ConvertCustomHcPostOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getX();
    Value residual = adaptor.getResidual();
    Value post = adaptor.getPost();
    Value comb = adaptor.getComb();

    if (!input || !residual || !post || !comb) {
      return op.emitError("rpu.hc_post_op called but get operand failed.");
    }

    auto typeConverter = OpConversionPattern<AtenOpT>::getTypeConverter();
    auto outputTy = cast<RankedTensorType>(typeConverter->convertType(op.getType()));
    if (!outputTy) {
      return op.emitError("rpu.hc_post_op called but get outputTy failed.");
    }

    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::HcPostOp>(op, outputTy,
                                                             mlir::ValueRange{input, residual, post, comb});

    return success();
  }
};
// Implements handling of rpu.hc_pre_op
template <typename AtenOpT>
class ConvertCustomHcPreOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getX();
    Value hc_fn = adaptor.getHcFn();
    Value hc_scale = adaptor.getHcScale();
    Value hc_base = adaptor.getHcBase();
    Value weight = adaptor.getWeight();

    if (!input || !hc_fn || !hc_scale || !hc_base) {
      return op.emitError("rpu.hc_pre_op called but get operand failed.");
    }

    // Handle optional weight: convert Torch NoneType to tx8be.NoneOp
    if (isa<Torch::NoneType>(weight.getType())) {
      weight = rewriter.create<tx8be_mlir::tx8be::NoneOp>(op.getLoc()).getResult();
    }

    int64_t hc_mult_value;
    auto hc_mult_op = llvm::dyn_cast<mlir::torch::Torch::ConstantIntOp>(op.getHcMult().getDefiningOp());
    if (!hc_mult_op) {
      return op.emitError("CustomHcPreOp called but hc_mult op convert failed.");
    } else {
      hc_mult_value = hc_mult_op.getValue();
    }

    int64_t sinkhorn_iters_value;
    auto sinkhorn_iters_op = llvm::dyn_cast<mlir::torch::Torch::ConstantIntOp>(op.getSinkhornIters().getDefiningOp());
    if (!sinkhorn_iters_op) {
      return op.emitError("CustomHcPreOp called but sinkhorn_iters op convert failed.");
    } else {
      sinkhorn_iters_value = sinkhorn_iters_op.getValue();
    }

    float eps_value;
    auto eps_op = llvm::dyn_cast<mlir::torch::Torch::ConstantFloatOp>(op.getEpsilon().getDefiningOp());
    if (!eps_op) {
      return op.emitError("CustomHcPreOp called but epsilon op convert failed.");
    } else {
      eps_value = eps_op.getValue().convertToFloat();
    }

    // norm_eps 在 Torch 层是 float 标量，在后端作为 F32Attr 属性传入
    float norm_eps_value;
    auto norm_eps_op = llvm::dyn_cast<mlir::torch::Torch::ConstantFloatOp>(op.getNormEps().getDefiningOp());
    if (!norm_eps_op) {
      return op.emitError("CustomHcPreOp called but norm_eps op convert failed.");
    } else {
      norm_eps_value = norm_eps_op.getValue().convertToFloat();
    }

    std::vector<int64_t> rms_eps_shape = {1};
    mlir::Type rms_eps_elemTy = rewriter.getF32Type();
    auto rms_epsTy = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(rms_eps_shape), rms_eps_elemTy);
    auto rms_eps_elements = mlir::DenseElementsAttr::get(rms_epsTy, llvm::ArrayRef<float>(norm_eps_value));
    std::vector<NamedAttribute> rms_eps_attrs;
    rms_eps_attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    rms_eps_attrs.push_back(rewriter.getNamedAttr("values", rms_eps_elements));
    rewriter.setInsertionPoint(op);
    Value rms_eps =
        rewriter.create<tx8be_mlir::tx8be::ConstantOp>(op.getLoc(), rms_epsTy, ValueRange{}, rms_eps_attrs).getResult();

    std::vector<NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("norm_eps", rewriter.getF32FloatAttr(norm_eps_value)));
    attrs.push_back(rewriter.getNamedAttr("hc_mult", rewriter.getI64IntegerAttr(hc_mult_value)));
    attrs.push_back(rewriter.getNamedAttr("iters", rewriter.getI64IntegerAttr(sinkhorn_iters_value)));
    attrs.push_back(rewriter.getNamedAttr("epsilon", rewriter.getF32FloatAttr(eps_value)));
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(std::string("Unknown"))));

    auto typeConverter = OpConversionPattern<AtenOpT>::getTypeConverter();
    auto outputTy0 = cast<RankedTensorType>(typeConverter->convertType(op.getResult(0).getType()));
    auto outputTy1 = cast<RankedTensorType>(typeConverter->convertType(op.getResult(1).getType()));
    auto outputTy2 = cast<RankedTensorType>(typeConverter->convertType(op.getResult(2).getType()));

    if (!outputTy0 || !outputTy1 || !outputTy2) {
      return op.emitError("CustomHcPreOp called but get outputTy failed.");
    }

    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::HcPreOp>(
        op, TypeRange{outputTy0, outputTy1, outputTy2}, ValueRange{input, hc_fn, hc_scale, hc_base, weight, rms_eps},
        attrs);

    return success();
  }
};

// Implements handling of aten.neg op
template <typename AtenOpT>
class ConvertAtenNegOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value aten_input = adaptor.getSelf();
    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));
    // replace with neg op
    llvm::SmallVector<mlir::NamedAttribute> neg_attrs;
    neg_attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::NegateOp>(op, outputTy, aten_input, neg_attrs);
    return success();
  }
};

// ConvertCustomScatterUpdateOp
template <typename AtenOpT>
class ConvertCustomScatterUpdateOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {

    Value input = adaptor.getInput();
    Value indices = adaptor.getIndices();
    Value update = adaptor.getUpdates();
    Value axis = adaptor.getAxis();

    auto tensorType = llvm::dyn_cast<mlir::ShapedType>(input.getType());

    auto input_dim = tensorType.getShape().size();

    auto indicesType = llvm::dyn_cast<mlir::ShapedType>(indices.getType());

    auto indices_dim = indicesType.getShape().size();

    auto axis_op = llvm::dyn_cast<mlir::torch::Torch::ConstantIntOp>(op.getAxisMutable().get().getDefiningOp());
    if (!axis_op) {
      op.emitError("Failed to convert ConstantIntOp");
      return failure();
    }

    auto axis_value = axis_op.getValue();

    llvm::SmallVector<int64_t> update_window_dims;
    for (int32_t i = 0; i < input_dim; i++) {
      if (i == axis_value) {
        continue;
      }
      update_window_dims.emplace_back(i);
    }

    auto update_Window_dims = rewriter.getI64ArrayAttr(llvm::ArrayRef<int64_t>(update_window_dims));
    auto inserted_Window_dims = rewriter.getI64ArrayAttr(llvm::ArrayRef<int64_t>(axis_value));
    auto scatter_dims_to_operand_dims = rewriter.getI64ArrayAttr(llvm::ArrayRef<int64_t>(axis_value));
    auto index_vector_dim = rewriter.getI64IntegerAttr(indices_dim);
    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));

    std::vector<NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("update_window_dims", update_Window_dims));
    attrs.push_back(rewriter.getNamedAttr("inserted_Window_dims", inserted_Window_dims));
    attrs.push_back(rewriter.getNamedAttr("scatter_dims_to_operand_dims", scatter_dims_to_operand_dims));
    attrs.push_back(rewriter.getNamedAttr("index_vector_dim", index_vector_dim));
    attrs.push_back(rewriter.getNamedAttr("indices_are_sorted", rewriter.getBoolAttr(false)));
    attrs.push_back(rewriter.getNamedAttr("unique_indices", rewriter.getBoolAttr(false)));
    attrs.push_back(rewriter.getNamedAttr("computute_type", rewriter.getI64IntegerAttr(1))); // 1 is replaced
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));

    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::ScatterOp>(op, mlir::TypeRange{outputTy},
                                                              mlir::ValueRange{input, indices, update}, attrs);
    return success();
  }
};

// Implements handling of aten.cumsum op
template <typename AtenOpT>
class ConvertAtenCumsumOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value atenInput = adaptor.getSelf();

    int64_t axis = -1;
    mlir::Value dimValue = op.getDim();
    matchPattern(dimValue, m_TorchConstantInt(&axis));

    auto input_dims = getValueDim(atenInput);
    if (axis < 0 && axis >= -input_dims) {
      axis = input_dims + axis;
    } else if (axis < -input_dims || axis > input_dims - 1) {
      llvm::outs() << "Failed to convert to TX8BE-Mlir for AtenCumsumOp, Dim " << input_dims << " VS axis: " << axis
                   << "\n";
      return failure();
    }

    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));
    std::vector<NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    attrs.push_back(rewriter.getNamedAttr("axis", rewriter.getI64IntegerAttr(axis)));

    // replace with cumsum op
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::CumSumOp>(op, outputTy, mlir::ValueRange{atenInput}, attrs);
    return success();
  }
};

// Implements handling of aten.add.Scalar op
template <typename AtenOpT>
class ConvertAtenAddScalarOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value atenInput = adaptor.getSelf();
    Value otherVal = op.getOther();

    // Constant
    auto otherOp = llvm::dyn_cast<mlir::torch::Torch::ConstantFloatOp>(otherVal.getDefiningOp());
    float scalar = otherOp.getValue().convertToFloat();
    std::vector<int64_t> scalarShape = {1};
    mlir::Type scalarEleTy = rewriter.getF32Type();
    auto scalarTy = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(scalarShape), scalarEleTy);
    auto scalarElements = mlir::DenseElementsAttr::get(scalarTy, llvm::ArrayRef<float>(scalar));
    std::vector<NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    attrs.push_back(rewriter.getNamedAttr("values", scalarElements));
    rewriter.setInsertionPoint(op);
    auto scalarOp =
        rewriter.create<tx8be_mlir::tx8be::ConstantOp>(op.getLoc(), scalarTy, ValueRange{}, attrs).getResult();

    // FP32->FP32
    mlir::Type inputTy = atenInput.getType();
    auto inputTensorTy = llvm::dyn_cast<mlir::RankedTensorType>(inputTy);
    if (inputTensorTy.getElementType().isF32()) {
      attrs.clear();
      attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(inputTensorTy))));

      rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::AddOp>(op, inputTy, mlir::ValueRange{atenInput, scalarOp}, attrs);
      return success();
    }

    // FP16/BF16->FP32
    attrs.clear();
    attrs.push_back(rewriter.getNamedAttr("rndMode", rewriter.getI64IntegerAttr(0)));
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    auto tensorType = llvm::dyn_cast<mlir::ShapedType>(inputTy);
    if (!tensorType) {
      op.emitError("Expected tensor type but got ") << inputTy;
      return failure();
    }
    auto shape = tensorType.getShape();
    auto convertOutType = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(shape), rewriter.getF32Type());
    mlir::Operation *convertOp = rewriter.create<tx8be_mlir::tx8be::ConvertOp>(
        op.getLoc(), mlir::TypeRange{convertOutType}, mlir::ValueRange{atenInput}, attrs);
    if (!convertOp) {
      op.emitError("Failed to create ConvertOp");
      return failure();
    }
    rewriter.setInsertionPointAfter(convertOp);

    // AddOp->FP32
    attrs.clear();
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(convertOutType))));
    mlir::Operation *addOp = rewriter.create<tx8be_mlir::tx8be::AddOp>(
        op.getLoc(), convertOutType, mlir::ValueRange{convertOp->getResult(0), scalarOp}, attrs);
    if (!addOp) {
      op.emitError("Failed to create addOp");
      return failure();
    }

    // FP32->FP16/BF16
    attrs.clear();
    attrs.push_back(rewriter.getNamedAttr("rndMode", rewriter.getI64IntegerAttr(0)));
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    auto finalOutputType = mlir::RankedTensorType::get(shape, inputTensorTy.getElementType());
    mlir::Operation *finalConvertOp = rewriter.create<tx8be_mlir::tx8be::ConvertOp>(
        op.getLoc(), finalOutputType, mlir::ValueRange{addOp->getResult(0)}, attrs);
    if (!finalConvertOp) {
      op.emitError("Failed to create finalConvertOp");
      return failure();
    }
    rewriter.replaceOp(op, finalConvertOp->getResult(0));

    return success();
  }
};

// Implements handling of aten.constant_pad_nd op
template <typename AtenOpT>
class ConvertConstantPadNdOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value atenInput = adaptor.getSelf();

    auto pad_op = llvm::dyn_cast<mlir::torch::Torch::PrimListConstructOp>(op.getPadMutable().get().getDefiningOp());
    auto pad_elements = pad_op.getElements();

    if (pad_elements.size() != 2 && pad_elements.size() != 4) {
      op.emitError("ConstantPadNdOp only support 2 or 4 pad elements");
      return failure();
    }
    int32_t pad_len = 0;
    auto input_dims = getValueDim(atenInput);
    // (0, 0, 0, 0) 全是0的话，无法判断在哪个轴做pad，qwen3.5
    // 恰好在第二个轴pad，这里axis暂时先默认2
    int32_t axis = input_dims > 2 ? 2 : input_dims - 1;
    int32_t flag = 0;
    for (int32_t i = 0; i < pad_elements.size(); i++) {
      int64_t num;
      if (matchPattern(pad_elements[i], m_TorchConstantInt(&num))) {
        if (num > 0) {
          flag++;
          if (flag > 1) {
            op.emitError("ConstantPadNdOp only support one dim pad");
            return failure();
          }
          if (i != 1 && i != 3) {
            op.emitError("ConstantPadNdOp only support pad right or bottom");
            return failure();
          }
          pad_len = num;
          axis = input_dims - 1 - i / 2;
        }
      }
    }

    auto input_shape = llvm::dyn_cast<mlir::ShapedType>(atenInput.getType()).getShape();
    std::vector<int64_t> output_shape;
    for (size_t i = 0; i < input_shape.size(); i++) {
      if (i == axis) {
        output_shape.push_back(input_shape[i] + pad_len);
      } else {
        output_shape.push_back(input_shape[i]);
      }
    }
    mlir::Type elemTy = llvm::dyn_cast<mlir::ShapedType>(atenInput.getType()).getElementType();
    auto outputTy = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(output_shape), elemTy);

    auto length = output_shape[axis];

    std::vector<NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("length", rewriter.getI32IntegerAttr(length)));
    attrs.push_back(rewriter.getNamedAttr("axis", rewriter.getI32IntegerAttr(axis)));
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    mlir::Operation *constPadOp = rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::ConstantPadOp>(
        op, mlir::TypeRange{outputTy}, mlir::ValueRange{atenInput}, attrs);
    return success();
  }
};

template <typename AtenOpT>
class ConvertCustomQuantExpertMLPOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;

  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    Value input = adaptor.getInput();
    Value expert_id = adaptor.getExpertId();
    Value up_qweights = adaptor.getUpQweights();
    Value up_zeros = adaptor.getUpZeros();
    Value up_scales = adaptor.getUpScales();
    Value gate_qweights = adaptor.getGateQweights();
    Value gate_zeros = adaptor.getGateZeros();
    Value gate_scales = adaptor.getGateScales();
    Value down_qweights = adaptor.getDownQweights();
    Value down_zeros = adaptor.getDownZeros();
    Value down_scales = adaptor.getDownScales();
    Value in_zeros = adaptor.getInZeros();
    Value in_scales = adaptor.getInScales();

    Value swiglu_limit_val = op.getSwigluLimit();
    Value expert_total_num_val = op.getExpertTotalNum();
    Value expert_select_num_val = op.getExpertSelectNum();

    auto isNoneLike = [&](Value v) -> bool {
      if (!v)
        return true;
      if (llvm::isa<mlir::NoneType>(v.getType()))
        return true;
      Operation *def = v.getDefiningOp();
      if (!def)
        return false;
      return llvm::isa<mlir::torch::Torch::ConstantNoneOp>(def) || llvm::isa<tx8be_mlir::tx8be::NoneOp>(def);
    };

    if (!input || !expert_id || !up_qweights || !up_scales || !gate_qweights || !gate_scales || !down_qweights ||
        !down_zeros || !down_scales) {
      return op.emitError("rpu.expert_mlp_quant_op called but required inputs are missing.");
    }

    int64_t expert_total_num = 0;
    if (!matchPattern(expert_total_num_val, m_TorchConstantInt(&expert_total_num))) {
      return op.emitError("rpu.expert_mlp_quant_op: convert expert_total_num failed.");
    }

    int64_t expert_select_num = 0;
    if (!matchPattern(expert_select_num_val, m_TorchConstantInt(&expert_select_num))) {
      return op.emitError("rpu.expert_mlp_quant_op: convert expert_select_num failed.");
    }

    double swiglu_limit = 0.0;
    if (!matchPattern(swiglu_limit_val, m_TorchConstantFloat(&swiglu_limit))) {
      return op.emitError("rpu.expert_mlp_op: convert swiglu_limit failed.");
    }
    float swiglu_limit_float = static_cast<float>(swiglu_limit); // 再转换为 float

    auto *typeConverter = this->getTypeConverter();
    if (!typeConverter) {
      return op.emitError("rpu.expert_mlp_quant_op: TypeConverter is null.");
    }

    auto getElementByteWidth = [&](Type elemTy) -> std::optional<size_t> {
      if (!elemTy)
        return std::nullopt;
      if (!elemTy.isIntOrFloat())
        return std::nullopt;

      unsigned bitWidth = elemTy.getIntOrFloatBitWidth();
      if (bitWidth == 0 || (bitWidth % 8) != 0)
        return std::nullopt;

      return static_cast<size_t>(bitWidth / 8);
    };

    auto toDenseResourceElementsAttr = [&](ShapedType shapedTy, Attribute valueAttr,
                                           StringRef blobNamePrefix) -> Attribute {
      if (!shapedTy || !valueAttr)
        return Attribute();

      if (auto resAttr = llvm::dyn_cast<mlir::DenseResourceElementsAttr>(valueAttr)) {
        return resAttr;
      }

      auto elementsAttr = llvm::dyn_cast<mlir::ElementsAttr>(valueAttr);
      if (!elementsAttr)
        return Attribute();

      llvm::ArrayRef<char> rawData;
      if (auto denseResAttr = llvm::dyn_cast<mlir::DenseResourceElementsAttr>(elementsAttr)) {
        rawData = denseResAttr.getData();
      } else if (auto denseAttr = llvm::dyn_cast<mlir::DenseElementsAttr>(elementsAttr)) {
        rawData = denseAttr.getRawData();
      } else {
        return Attribute();
      }

      if (rawData.empty())
        return Attribute();

      auto byteWidth = getElementByteWidth(shapedTy.getElementType());
      if (!byteWidth)
        return Attribute();

      auto blob = mlir::HeapAsmResourceBlob::allocateAndCopyWithAlign(rawData, *byteWidth, /*dataIsMutable=*/false);

      uint64_t uniqId = gDenseResourceBlobUniqId.fetch_add(1, std::memory_order_relaxed);

      std::string blobName = (llvm::Twine(blobNamePrefix) + "_" +
                              llvm::Twine(reinterpret_cast<uintptr_t>(op.getOperation())) + "_" + llvm::Twine(uniqId))
                                 .str();

      return mlir::DenseResourceElementsAttr::get(shapedTy, blobName, std::move(blob));
    };

    auto createTxConstantFromLiteral = [&](Type srcTy, Attribute valueAttr) -> Value {
      Type dstTy = typeConverter->convertType(srcTy);
      auto rankedTy = llvm::dyn_cast<RankedTensorType>(dstTy);
      if (!rankedTy)
        return Value();

      Attribute storedAttr = toDenseResourceElementsAttr(rankedTy, valueAttr, "expert_literal");
      if (!storedAttr)
        return Value();

      NamedAttrList attrs;
      attrs.set("values", storedAttr);
      attrs.set("layout_str", rewriter.getStringAttr("Unknown"));

      return rewriter.create<tx8be_mlir::tx8be::ConstantOp>(loc, rankedTy, ValueRange{}, attrs).getResult();
    };

    auto ensure_ranked_tensor = [&](Value v) -> Value {
      if (isNoneLike(v))
        return Value();

      Type t = v.getType();
      if (llvm::isa<RankedTensorType>(t))
        return v;

      if (auto lit = v.getDefiningOp<mlir::torch::Torch::ValueTensorLiteralOp>()) {
        return createTxConstantFromLiteral(lit.getType(), lit.getValueAttr());
      }

      if (auto lit = v.getDefiningOp<mlir::torch::Torch::NonValueTensorLiteralOp>()) {
        return createTxConstantFromLiteral(lit.getType(), lit.getValueAttr());
      }

      Type dstTy = typeConverter->convertType(t);
      if (!dstTy)
        return Value();

      if (Value mat = typeConverter->materializeTargetConversion(rewriter, loc, dstTy, v)) {
        return mat;
      }

      return rewriter.create<UnrealizedConversionCastOp>(loc, dstTy, v).getResult(0);
    };

    auto makeNone = [&]() -> Value { return rewriter.create<tx8be_mlir::tx8be::NoneOp>(loc).getResult(); };

    auto ensure_ranked_tensor_or_none = [&](Value v) -> Value {
      if (isNoneLike(v))
        return makeNone();
      Value out = ensure_ranked_tensor(v);
      if (!out)
        return Value();
      return out;
    };

    if (isNoneLike(in_scales)) {
      return op.emitError("rpu.expert_mlp_quant_op: lowering path requires non-None "
                          "in_scales.");
    }

    Value shared_up_zeros = ensure_ranked_tensor_or_none(up_zeros);
    if (!shared_up_zeros) {
      return op.emitError("rpu.expert_mlp_quant_op: failed to lower up_zeros.");
    }

    Value shared_gate_zeros = ensure_ranked_tensor_or_none(gate_zeros);
    if (!shared_gate_zeros) {
      return op.emitError("rpu.expert_mlp_quant_op: failed to lower gate_zeros.");
    }

    SmallVector<Value> all_weights;
    all_weights.reserve(expert_total_num * 9);
    all_weights.push_back(up_qweights);
    all_weights.push_back(gate_qweights);
    all_weights.push_back(down_qweights);
    all_weights.push_back(rewriter.create<tx8be_mlir::tx8be::NoneOp>(loc).getResult());
    all_weights.push_back(rewriter.create<tx8be_mlir::tx8be::NoneOp>(loc).getResult());
    all_weights.push_back(up_scales);
    all_weights.push_back(gate_scales);
    all_weights.push_back(down_zeros);
    all_weights.push_back(down_scales);
    Value in_scales_ranked = ensure_ranked_tensor(in_scales);
    if (!in_scales_ranked) {
      return op.emitError("rpu.expert_mlp_quant_op: failed to lower in_scales.");
    }

    mlir::Type in_type = input.getType();
    auto tensorType = llvm::dyn_cast<mlir::ShapedType>(in_type);
    if (!tensorType || !tensorType.hasRank()) {
      return op.emitError("rpu.expert_mlp_quant_op: input must be ranked shaped type.");
    }

    auto shape = tensorType.getShape();
    auto inElemType = tensorType.getElementType();
    auto inTy = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(shape), inElemType);

    std::vector<NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));

    mlir::Operation *mulOp =
        rewriter.create<tx8be_mlir::tx8be::MulOp>(op.getLoc(), inTy, mlir::ValueRange{input, in_scales_ranked}, attrs);
    rewriter.setInsertionPointAfter(mulOp);

    attrs.clear();
    attrs.push_back(rewriter.getNamedAttr("rndMode", rewriter.getI64IntegerAttr(0)));
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));

    auto qInputTy = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(shape), rewriter.getI8Type());

    mlir::OperationState convertState(mulOp->getLoc(), "tx8be.Convert");
    convertState.addOperands(mulOp->getResult(0));
    convertState.addTypes(qInputTy);
    convertState.addAttributes(attrs);

    mlir::Operation *convertOp = rewriter.create(convertState);
    rewriter.setInsertionPointAfter(convertOp);
    llvm::errs() << "[debug] convertOp result type = " << convertOp->getResult(0).getType() << "\n";

    auto scaleNoneOp = rewriter.create<tx8be_mlir::tx8be::NoneOp>(mlir::NameLoc::get(rewriter.getStringAttr("scales")));
    auto zeroNoneOp = rewriter.create<tx8be_mlir::tx8be::NoneOp>(mlir::NameLoc::get(rewriter.getStringAttr("qzeros")));

    Type convertedOutTy = typeConverter->convertType(op.getType());
    auto outputTy = llvm::dyn_cast_or_null<RankedTensorType>(convertedOutTy);
    if (!outputTy) {
      return op.emitError("rpu.expert_mlp_quant_op: get outputTy failed. Converted type "
                          "is: ")
             << (convertedOutTy ? convertedOutTy : Type());
    }

    llvm::SmallVector<mlir::NamedAttribute> ek_attrs;
    ek_attrs.push_back(rewriter.getNamedAttr("expert_total_num", rewriter.getI64IntegerAttr(expert_total_num)));
    ek_attrs.push_back(rewriter.getNamedAttr("expert_select_num", rewriter.getI64IntegerAttr(expert_select_num)));
    ek_attrs.push_back(rewriter.getNamedAttr("up_w_trans", rewriter.getBoolAttr(true)));
    ek_attrs.push_back(rewriter.getNamedAttr("down_w_trans", rewriter.getBoolAttr(false)));
    ek_attrs.push_back(rewriter.getNamedAttr("ver_str", rewriter.getStringAttr("Version2")));
    ek_attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    llvm::SmallVector<mlir::Value> ek_operands = {convertOp->getResult(0), expert_id, zeroNoneOp, scaleNoneOp};
    ek_operands.append(all_weights.begin(), all_weights.end());
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::QuantExpertKernelOp>(op, outputTy, ek_operands, ek_attrs);

    return success();
  }
};

// Implements handling of rpu.custom_paged_attention op.
template <typename AtenOpT>
class ConvertCustomPagedAttnScoreTopKOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;

  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    mlir::Value qStateVal = adaptor.getQStates();              // [B, S, H, D]
    mlir::Value kStateVal = adaptor.getKCachedStates();        // [block_num, block_size, D]
    mlir::Value scoresWeightsVal = adaptor.getScoresWeights(); // [B, S, H, D]

    mlir::Type qStateType = qStateVal.getType();
    mlir::Type kStateType = kStateVal.getType();

    llvm::ArrayRef<int64_t> qStateShape, kStateShape;
    getShapeOfType(qStateType, qStateShape);
    getShapeOfType(kStateType, kStateShape);
    if ((4 != qStateShape.size()) || (3 != kStateShape.size())) {
      return op.emitError("rpu.paged_attn_score_topk_op q or k or v input is not 4 dim.");
    }
    // insert ScoreTopKOp
    mlir::Type kEleType = kStateType;
    getEleTypeOfType(kStateType, kEleType);
    llvm::ArrayRef<int64_t> qLenShape;
    mlir::Value qLenVal = adaptor.getQLens();
    mlir::Type qLenType = qLenVal.getType();
    getShapeOfType(qLenType, qLenShape);
    if (2 != qLenShape.size()) {
      return op.emitError("rpu.paged_attn_score_topk_op qlens is not 2 dim.");
    }
    int64_t batch = qLenShape[0];
    mlir::Operation *kGQAOp = nullptr;
    mlir::Value contextVal = adaptor.getContextLens();
    llvm::SmallVector<mlir::Value> inVals({kStateVal, contextVal, adaptor.getBlockTables()});
    insertPageRAndReshapeOps(rewriter, inVals, kStateShape, kEleType, op.getLoc(), batch, kGQAOp);
    rewriter.setInsertionPointAfter(kGQAOp);

    // insert AttnIndexer
    std::vector<NamedAttribute> attrs;
    attrs.clear();
    float softmax_scale;
    auto torchSoftmaxScaleOp =
        llvm::dyn_cast<mlir::torch::Torch::ConstantFloatOp>(op.getSoftmaxScale().getDefiningOp());
    if (!torchSoftmaxScaleOp) {
      return op.emitError("rpu.paged_attn_score_topk_op called but route_scale "
                          "op convert failed.");
    } else {
      softmax_scale = torchSoftmaxScaleOp.getValue().convertToFloat();
    }
    attrs.push_back(rewriter.getNamedAttr("softmax_scale", rewriter.getF32FloatAttr(softmax_scale)));

    // AnyTensor:$in_q,
    // AnyTensorOrNone:$in_k,
    // AnyTensorOrNone:$in_weights,
    // AnyTensorOrNone:$start_pos,
    // AnyTensorOrNone:$seq_len,
    // DefaultValuedAttr<F32Attr>:$softmax_scale,
    auto outputTy = cast<RankedTensorType>(this->getTypeConverter()->convertType(kGQAOp->getResult(0).getType()));

    llvm::ArrayRef<int64_t> outShape;
    getShapeOfType(outputTy, outShape);
    // insert conv2d op
    llvm::SmallVector<int64_t> newOutShape;
    copyRef2Vec(outShape, newOutShape); // 1 4096 64
    int64_t max_T_shape = newOutShape[1];
    newOutShape[0] = qStateShape[0];
    newOutShape[1] = qStateShape[1];
    newOutShape[2] = max_T_shape;
    // newOutShape.push_back(1);
    mlir::Type output_element_type;
    getEleTypeOfType(outputTy, output_element_type);
    auto newOutType = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(newOutShape), output_element_type);

    mlir::Operation *attnIndexerOp = rewriter.create<tx8be_mlir::tx8be::AttnIndexerOp>(
        kGQAOp->getLoc(), newOutType,
        mlir::ValueRange{qStateVal, kGQAOp->getResult(0), scoresWeightsVal, contextVal, qLenVal}, attrs);
    rewriter.setInsertionPointAfter(attnIndexerOp);

    // insert ScoreTopKOp
    int64_t indexTopkValue;
    auto index_topk_op = llvm::dyn_cast<mlir::torch::Torch::ConstantIntOp>(op.getIndexTopk().getDefiningOp());
    if (!index_topk_op) {
      return op.emitError("rpu.paged_attn_score_topk_op called but top_k op convert failed.");
    } else {
      indexTopkValue = index_topk_op.getValue();
    }
    attrs.clear();
    attrs.push_back(rewriter.getNamedAttr("index_topk", rewriter.getI64IntegerAttr(indexTopkValue)));

    // AnyTensor:$operand,
    // AnyTensorOrNone:$start_pos,
    // AnyTensorOrNone:$q_len,
    // DefaultValuedAttr<I64Attr, "2048">:$index_topk,
    auto typeConverter = OpConversionPattern<AtenOpT>::getTypeConverter();
    auto outputTy0 = dyn_cast<RankedTensorType>(typeConverter->convertType(op.getType()));
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::ScoreTopKOp>(
        op, outputTy0, mlir::ValueRange{attnIndexerOp->getResult(0), contextVal, qLenVal}, attrs);
    // rewriter.setInsertionPointAfter(scoreTopKOp);
    if (torchSoftmaxScaleOp.use_empty()) {
      rewriter.eraseOp(torchSoftmaxScaleOp);
    }
    return success();
  }

private:
  void insertPageRAndReshapeOps(ConversionPatternRewriter &rewriter, llvm::SmallVector<mlir::Value> &inVals,
                                llvm::ArrayRef<int64_t> &inShape, mlir::Type &inEType, mlir::Location loc,
                                int64_t batch, mlir::Operation *&reOp) const {
    mlir::Value blockTableVal = inVals[2];
    mlir::Type blockTableType = blockTableVal.getType();
    llvm::ArrayRef<int64_t> blockShape;
    getShapeOfType(blockTableType, blockShape);

    llvm::SmallVector<int64_t> newInShape;
    copyRef2Vec(inShape, newInShape);
    size_t shapeSize = newInShape.size();
    // newInShape[shapeSize - 2] *= newInShape[0];  // [num_blocks, block_size,
    // head_dim_1] newInShape[shapeSize - 2] /= batch;
    newInShape[shapeSize - 2] *= blockShape[1];
    newInShape[0] = batch;
    auto newType = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(newInShape), inEType);
    llvm::SmallVector<mlir::NamedAttribute> attrs;
    mlir::Value contextVal = inVals[1];
    mlir::Value qLensVal = inVals[2];
    attrs.push_back(rewriter.getNamedAttr("block_size", rewriter.getI64IntegerAttr(inShape[shapeSize - 2])));
    attrs.push_back(rewriter.getNamedAttr("mode", rewriter.getI64IntegerAttr(2)));

    mlir::Operation *none0Op = rewriter.create<tx8be_mlir::tx8be::NoneOp>(loc);
    rewriter.setInsertionPointAfter(none0Op);
    mlir::Operation *none1Op = rewriter.create<tx8be_mlir::tx8be::NoneOp>(none0Op->getLoc());
    rewriter.setInsertionPointAfter(none1Op);
    reOp = rewriter.create<tx8be_mlir::tx8be::PageROp>(
        none1Op->getLoc(), mlir::TypeRange{newType},
        mlir::ValueRange{inVals[0], none0Op->getResult(0), none1Op->getResult(0), inVals[1], inVals[2]}, attrs);
    // rewriter.setInsertionPointAfter(pageROp);

    // llvm::SmallVector<int64_t> reOShape = newInShape;
    // auto it = reOShape.begin() + 1;
    // reOShape.insert(it, 1);
    // auto reOType = mlir::RankedTensorType::get(reOShape, inEType);
    // attrs.pop_back();
    // attrs.push_back(rewriter.getNamedAttr("target_shape",
    //                                       rewriter.getI64ArrayAttr(reOShape)));
    // reOp = rewriter.create<tx8be_mlir::tx8be::ReshapeOp>(
    //     pageROp->getLoc(), mlir::TypeRange{reOType},
    //     mlir::ValueRange{pageROp->getResult(0)}, attrs);
    rewriter.setInsertionPointAfter(reOp);
  }
  void getEleTypeOfType(mlir::Type &type, mlir::Type &eType) const {
    eType = type;
    if (mlir::ShapedType shapedType = llvm::dyn_cast<mlir::ShapedType>(type)) {
      eType = shapedType.getElementType();
    }
  }
  void getShapeOfType(mlir::Type &type, llvm::ArrayRef<int64_t> &shape) const {
    if (mlir::ShapedType shapedType = llvm::dyn_cast<mlir::ShapedType>(type)) {
      shape = shapedType.getShape();
    }
  }
  void copyRef2Vec(llvm::ArrayRef<int64_t> &in, llvm::SmallVector<int64_t> &out) const {
    size_t size = in.size();
    out.clear();
    for (size_t i = 0; i < size; ++i) {
      out.push_back(in[i]);
    }
  }
};
// ConvertTorchCustomPagewOp
template <typename AtenOpT>
class ConvertTorchCustomPagewOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getInput();
    Value indices = adaptor.getIndices();
    Value updates = adaptor.getUpdates();

    llvm::ArrayRef<int64_t> inputShape;
    mlir::Type inputType = input.getType();
    getShapeOfType(inputType, inputShape);
    auto block_size = inputShape[2];

    std::vector<NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    attrs.push_back(rewriter.getNamedAttr("block_size", rewriter.getI64IntegerAttr(block_size)));
    attrs.push_back(rewriter.getNamedAttr("mode", rewriter.getI64IntegerAttr(1)));
    llvm::SmallVector<int64_t> insertDims({0});
    attrs.push_back(rewriter.getNamedAttr("inserted_window_dims", rewriter.getI64ArrayAttr(insertDims)));
    attrs.push_back(rewriter.getNamedAttr("indices_are_sorted", rewriter.getBoolAttr(false)));
    attrs.push_back(rewriter.getNamedAttr("unique_indices", rewriter.getBoolAttr(false)));

    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));

    auto pageInfoOp = rewriter.create<tx8be_mlir::tx8be::NoneOp>(op.getLoc());
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::PageWOp>(
        op, mlir::TypeRange{outputTy}, mlir::ValueRange{input, indices, updates, pageInfoOp->getResult(0)}, attrs);
    return success();
  }

private:
  void getShapeOfType(mlir::Type &type, llvm::ArrayRef<int64_t> &shape) const {
    if (mlir::ShapedType shapedType = llvm::dyn_cast<mlir::ShapedType>(type)) {
      shape = shapedType.getShape();
    }
  }
};

template <typename AtenOpT>
class ConvertTorchCustomPagerOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getInput();
    Value page_info = adaptor.getPageInfo();
    Value end_indices = adaptor.getEndIndices();

    llvm::ArrayRef<int64_t> inputShape;
    mlir::Type inputType = input.getType();
    getShapeOfType(inputType, inputShape);

    llvm::ArrayRef<int64_t> pageShape;
    mlir::Type pageType = page_info.getType();
    getShapeOfType(pageType, pageShape);

    auto block_size = inputShape[2];
    auto batch = pageShape[0];

    auto indicesTy = end_indices.getType();
    if (isa<Torch::NoneType>(indicesTy)) {
      rewriter.setInsertionPoint(op);
      auto indicesNoneOp = rewriter.create<tx8be_mlir::tx8be::NoneOp>(op.getLoc());
      end_indices = indicesNoneOp->getResult(0);
    }
    std::vector<NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    attrs.push_back(rewriter.getNamedAttr("block_size", rewriter.getI64IntegerAttr(block_size)));
    attrs.push_back(rewriter.getNamedAttr("mode", rewriter.getI64IntegerAttr(2)));

    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));

    auto strideOp = rewriter.create<tx8be_mlir::tx8be::NoneOp>(op.getLoc());
    auto startIndicesOp = rewriter.create<tx8be_mlir::tx8be::NoneOp>(op.getLoc());
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::PageROp>(
        op, mlir::TypeRange{outputTy},
        mlir::ValueRange{input, strideOp->getResult(0), startIndicesOp->getResult(0), end_indices, page_info}, attrs);

    if (isa<Torch::NoneType>(indicesTy)) {
      auto end_indices_op =
          llvm::dyn_cast<mlir::torch::Torch::ConstantNoneOp>(op.getEndIndicesMutable().get().getDefiningOp());
      if (end_indices_op.use_empty()) {
        rewriter.eraseOp(end_indices_op);
      }
    }
    return success();
  }

private:
  void getShapeOfType(mlir::Type &type, llvm::ArrayRef<int64_t> &shape) const {
    if (mlir::ShapedType shapedType = llvm::dyn_cast<mlir::ShapedType>(type)) {
      shape = shapedType.getShape();
    }
  }
};

template <typename AtenOpT>
class ConvertCustomVisionAttnFwdOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value query = adaptor.getQuery();
    Value key = adaptor.getKey();
    Value value = adaptor.getValue();
    Value lengths = adaptor.getLengths();
    Value lengthsNum = adaptor.getLengthsNum();

    mlir::Type queryType = query.getType();
    llvm::ArrayRef<int64_t> queryShape;
    getShapeOfType(queryType, queryShape);

    // add scale const ops
    llvm::SmallVector<int64_t> scaleShape({1});
    auto scalesType = mlir::RankedTensorType::get(llvm::ArrayRef<int64_t>(scaleShape), rewriter.getF32Type());
    auto &scaleOperand = op.getScaleMutable();
    mlir::Value scaleVal = scaleOperand.get();
    if (!scaleVal) {
      return op.emitError("rpu.vision_attn_fwd_op called but get scale value failed.");
    }
    float scale;
    auto torchScaleOp = llvm::dyn_cast<mlir::torch::Torch::ConstantFloatOp>(scaleVal.getDefiningOp());
    if (!torchScaleOp) {
      return op.emitError("rpu.vision_attn_fwd_op called but scale value op convert failed.");
    } else {
      scale = torchScaleOp.getValue().convertToFloat();
    }
    llvm::SmallVector<float> scales({scale});
    auto scaleElems = mlir::DenseElementsAttr::get(scalesType, llvm::ArrayRef<float>(scales));
    llvm::SmallVector<mlir::NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));
    attrs.push_back(rewriter.getNamedAttr("values", scaleElems));
    mlir::Operation *scaleOp =
        rewriter.create<tx8be_mlir::tx8be::ConstantOp>(op->getLoc(), scalesType, ValueRange{}, attrs);
    rewriter.setInsertionPointAfter(scaleOp);

    attrs.pop_back();
    attrs.push_back(rewriter.getNamedAttr("inverted_scale", rewriter.getI8IntegerAttr((scale > 1.0f) ? 0 : 1)));

    mlir::Operation *visionAttnFwdOp = rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::VisionAttnFwdOp>(
        op, mlir::TypeRange{queryType}, mlir::ValueRange{query, key, value, scaleOp->getResult(0), lengths, lengthsNum},
        attrs);
    rewriter.setInsertionPointAfter(visionAttnFwdOp);

    if (torchScaleOp.use_empty()) {
      rewriter.eraseOp(torchScaleOp);
    }
    return success();
  }

private:
  void getShapeOfType(mlir::Type &type, llvm::ArrayRef<int64_t> &shape) const {
    if (mlir::ShapedType shapedType = llvm::dyn_cast<mlir::ShapedType>(type)) {
      shape = shapedType.getShape();
    }
  }
};

template <typename AtenOpT>
class ConvertCustomTPSharedSliceOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getSelf();
    auto ndim = llvm::dyn_cast<mlir::ShapedType>(input.getType()).getShape().size();
    auto start = llvm::dyn_cast<mlir::torch::Torch::PrimListConstructOp>(op.getStartMutable().get().getDefiningOp())
                     .getElements();
    auto end =
        llvm::dyn_cast<mlir::torch::Torch::PrimListConstructOp>(op.getEndMutable().get().getDefiningOp()).getElements();
    int64_t step_value = llvm::dyn_cast<mlir::torch::Torch::ConstantIntOp>(op.getStep().getDefiningOp()).getValue();
    int64_t megatron_value =
        llvm::dyn_cast<mlir::torch::Torch::ConstantIntOp>(op.getMegatron().getDefiningOp()).getValue();
    SmallVector<int64_t> startIndices;
    SmallVector<int64_t> limitIndices;
    SmallVector<int64_t> strides(ndim, step_value);
    for (auto elem : start) {
      int64_t num;
      if (matchPattern(elem, m_TorchConstantInt(&num))) {
        startIndices.push_back(num);
      }
    }
    for (auto elem : end) {
      int64_t num;
      if (matchPattern(elem, m_TorchConstantInt(&num))) {
        limitIndices.push_back(num);
      }
    }
    auto startIndicesAttr = rewriter.getI64ArrayAttr(startIndices);
    auto limitIndicesAttr = rewriter.getI64ArrayAttr(limitIndices);
    auto stridesAttr = rewriter.getI64ArrayAttr(strides);
    auto megatronAttr = rewriter.getI64IntegerAttr(megatron_value);
    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));
    mlir::OperationState state(op.getLoc(), tx8be_mlir::tx8be::SliceOp::getOperationName());
    state.addOperands(input);
    state.addAttribute("start_indices", startIndicesAttr);
    state.addAttribute("limit_indices", limitIndicesAttr);
    state.addAttribute("strides", stridesAttr);
    state.addTypes(outputTy);
    auto *sliceOp = rewriter.create(state);
    rewriter.replaceOp(op, sliceOp->getResult(0));
    return success();
  }
};

template <typename AtenOpT>
class ConvertCustomCausalConv1dUpdateOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value hidden_states = adaptor.getHiddenStates();
    Value conv_states = adaptor.getConvStates();
    Value weight = adaptor.getWeight();
    Value q_lens = adaptor.getQLens();
    Value current_indices = adaptor.getCurrentIndices();
    Value pre_indices = adaptor.getPreIndices();

    Value bias = adaptor.getBias();
    auto biasTy = bias.getType();

    if (isa<Torch::NoneType>(biasTy)) {
      rewriter.setInsertionPoint(op);
      bias = rewriter.create<tx8be_mlir::tx8be::NoneOp>(op.getLoc()).getResult();
    }

    // auto typeConverter = OpConversionPattern<AtenOpT>::getTypeConverter();
    // auto outputTy0 = dyn_cast_or_null<RankedTensorType>(
    //     typeConverter->convertType(op.getResult(0).getType()));
    // auto outputTy1 = dyn_cast_or_null<RankedTensorType>(
    //     typeConverter->convertType(op.getResult(1).getType()));

    // if (!outputTy0 || !outputTy1) {
    //   return op.emitError(
    //       "rpu.causal_conv1d_update called but get outputTy failed.");
    // }

    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));

    // Derive conv_kernel_size from weight.shape[2] and conv_dim from
    // hidden_states.shape[2]
    auto weight_shape = llvm::dyn_cast<mlir::ShapedType>(weight.getType());
    auto hidden_states_shape = llvm::dyn_cast<mlir::ShapedType>(hidden_states.getType());
    if (!weight_shape || !hidden_states_shape) {
      return op.emitError("rpu.causal_conv1d_update: weight or hidden_states "
                          "is not ShapedType");
    }
    if (!weight_shape.hasStaticShape() || !hidden_states_shape.hasStaticShape()) {
      return op.emitError("rpu.causal_conv1d_update: weight or hidden_states "
                          "must have static shape");
    }
    int64_t conv_kernel_size_val = weight_shape.getShape()[2];
    int64_t conv_dim_val = hidden_states_shape.getShape()[2];

    std::vector<NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("conv_kernel_size", rewriter.getI64IntegerAttr(conv_kernel_size_val)));
    attrs.push_back(rewriter.getNamedAttr("conv_dim", rewriter.getI64IntegerAttr(conv_dim_val)));
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Unknown")));

    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::CasualConv1dUpdateOp>(
        op, TypeRange{outputTy},
        ValueRange{hidden_states, conv_states, weight, q_lens, current_indices, pre_indices, bias}, attrs);

    if (isa<Torch::NoneType>(biasTy)) {
      auto bias_op = llvm::dyn_cast<mlir::torch::Torch::ConstantNoneOp>(op.getBiasMutable().get().getDefiningOp());
      if (bias_op.use_empty()) {
        rewriter.eraseOp(bias_op);
      }
    }

    return success();
  }
};
template <typename AtenOpT>
class ConvertCustomRepeatInterleaveOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value aten_input = adaptor.getSelf();
    auto dim = llvm::dyn_cast<mlir::torch::Torch::ConstantIntOp>(op.getDim().getDefiningOp()).getValue();
    llvm::SmallVector<int64_t> ascendDimensions;
    ascendDimensions.push_back(dim);
    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));
    llvm::SmallVector<mlir::NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("ascend_dimensions", rewriter.getI64ArrayAttr(ascendDimensions)));
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::BroadcastInShapeOp>(op, outputTy, aten_input, attrs);
    return success();
  }
};

// Implements handling of custom dsv4 interleaved rope op
template <typename AtenOpT>
class ConvertCustomDsv4InterleavedRopeOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult matchAndRewrite(AtenOpT op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getInput();
    Value cos = adaptor.getCos();
    Value sin = adaptor.getSin();
    Value rope_head_dim = op.getRopeHeadDim();
    Value none_interleaved_en_val = op.getNoneInterleavedEn();

    int64_t rope_dim = -1;
    if (!matchPattern(rope_head_dim, m_TorchConstantInt(&rope_dim))) {
      return op.emitError("rpu.dsv4_interleaved_rope_op called but convert "
                          "rope head dim failed.");
    }

    bool none_interleaved_en = false;
    if (!matchPattern(none_interleaved_en_val, m_TorchConstantBool(&none_interleaved_en))) {
      return op.emitError("rpu.dsv4_interleaved_rope_op called but convert "
                          "none_interleaved_en failed.");
    }

    auto outputTy = cast<RankedTensorType>(OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(op.getType()));
    // replace with dsv4 interleaved rope op
    llvm::SmallVector<mlir::NamedAttribute> attrs;
    attrs.push_back(rewriter.getNamedAttr("none_interleaved_en", rewriter.getBoolAttr(none_interleaved_en)));
    attrs.push_back(rewriter.getNamedAttr("rope_head_dim", rewriter.getI64IntegerAttr(rope_dim)));
    attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
    rewriter.replaceOpWithNewOp<tx8be_mlir::tx8be::Dsv4InterleavedRopeOp>(op, outputTy,
                                                                          mlir::ValueRange{input, cos, sin}, attrs);

    return success();
  }
};

class ConvertTorchToTx8be : public ConvertTorchToTx8beBase<ConvertTorchToTx8be> {
public:
  ConvertTorchToTx8be(int32_t chip_x = 1, int32_t chip_y = 1) {
    this->chip_x_ = chip_x;
    this->chip_y_ = chip_y;
  }

  void getDependentDialects(::mlir::DialectRegistry &registry) const override {
    registry.insert<tx8be_mlir::tx8be::Tx8beDialect>();
    TorchConversion::getBackendTypeConversionDependentDialects(registry);
  }

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ConversionTarget target(*context);
    target.addLegalDialect<tx8be_mlir::tx8be::Tx8beDialect>();

    TypeConverter typeConverter;
    typeConverter.addConversion([](Type type) { return type; });
    TorchConversion::setupBackendTypeConversion(target, typeConverter);

    populateTorchToTx8beConversionLegalOps(target);

    RewritePatternSet patterns(context);

    auto illegalOps = populateTorchToTx8beConversionPatternsAndIllegalOps(typeConverter, patterns, chip_x_, chip_y_);

    for (auto op : illegalOps) {
      target.addIllegalOp(OperationName(op, context));
    }

    if (failed(applyPartialConversion(getOperation(), target, std::move(patterns)))) {
      return signalPassFailure();
    }
  }

private:
  int32_t chip_x_;
  int32_t chip_y_;
};

} // namespace

void torch::populateTorchToTx8beConversionLegalOps(ConversionTarget &target) {
  // The following ops are never the primary reason why lowering fails.
  // The backend contract only allows functions to return tensors thus there
  // is always another op using them.
  // When we have a chain of torch.constant.int followed by a unsupported
  // torch op, we want the pass to mention the unsupported torch op
  // in the error message.
  target.addLegalOp<ConstantNoneOp>();
  target.addLegalOp<ConstantBoolOp>();
  target.addLegalOp<ConstantIntOp>();
  target.addLegalOp<ConstantFloatOp>();
  target.addLegalOp<ConstantStrOp>();
  target.addLegalOp<ConstantDeviceOp>();
  target.addLegalOp<PrimListConstructOp>();
  target.addLegalOp<PrimTupleConstructOp>();
}

std::set<StringRef> torch::populateTorchToTx8beConversionPatternsAndIllegalOps(TypeConverter &typeConverter,
                                                                               RewritePatternSet &patterns,
                                                                               int32_t chip_x, int32_t chip_y) {

  MLIRContext *context = patterns.getContext();
  std::set<StringRef> illegalOps;

#define INSERT_ATENOP_PATTERN_HIGH_LEVEL(AtenOp, Converter)                                                            \
  illegalOps.insert(AtenOp::getOperationName());                                                                       \
  patterns.add<Converter<AtenOp>>(typeConverter, context, 3);
  INSERT_ATENOP_PATTERN_HIGH_LEVEL(TorchCustomDistributedSliceOp, ConvertAtenOp)
  INSERT_ATENOP_PATTERN_HIGH_LEVEL(AtenLinearOp, ConvertAtenLinearOp)
#undef INSERT_ATENOP_PATTERN_HIGH_LEVEL

#define INSERT_ATENOP_PATTERN(AtenOp, Converter)                                                                       \
  illegalOps.insert(AtenOp::getOperationName());                                                                       \
  patterns.add<Converter<AtenOp>>(typeConverter, context, 1);
  INSERT_ATENOP_PATTERN(AtenTransposeIntOp, ConvertAtenOp)
  INSERT_ATENOP_PATTERN(AtenPermuteOp, ConvertAtenOp)
  // INSERT_ATENOP_PATTERN(AtenLinearOp, ConvertAtenLinearOp)
  INSERT_ATENOP_PATTERN(TorchCustomQuantizedLinear2Op, ConvertQLinear2Op)
  INSERT_ATENOP_PATTERN(TorchCustomQuantizedLinear4Op, ConvertQLinear4Op)
  INSERT_ATENOP_PATTERN(Fp8GemmOp, ConvertCustomFp8GemmOp)
  INSERT_ATENOP_PATTERN(ActQuantOp, ConvertCustomActQuantOp)
  INSERT_ATENOP_PATTERN(ActQuantAOp, ConvertCustomActQuantOp)
  INSERT_ATENOP_PATTERN(ActQuantBOp, ConvertCustomActQuantOp)
  INSERT_ATENOP_PATTERN(AtenEmbeddingOp, ConvertAtenEmbedOp)
  INSERT_ATENOP_PATTERN(TorchCustomGatherCacheOp, ConvertAtenGatherCacheOp)
  INSERT_ATENOP_PATTERN(TorchCustomApplyRotaryPosOp, ConvertCustomRotaryPosOp)
  INSERT_ATENOP_PATTERN(ValueTensorLiteralOp, ConvertAtenOp)
  INSERT_ATENOP_PATTERN(AtenSoftmaxIntOp, ConvertAtenOp)
  INSERT_ATENOP_PATTERN(TorchCustomSoftmaxF32Op, ConvertCustomSoftmaxF32Op)
  INSERT_ATENOP_PATTERN(AtenSiluOp, ConverAtenSiluOp)
  INSERT_ATENOP_PATTERN(AtenGeluOp, ConvertAtenOp)
  INSERT_ATENOP_PATTERN(AtenMulTensorOp, ConvertAtenOp)
  INSERT_ATENOP_PATTERN(AtenMulScalarOp, ConvertAtenOp)
  INSERT_ATENOP_PATTERN(AtenDivScalarOp, ConvertAtenOp)
  INSERT_ATENOP_PATTERN(AtenAddTensorOp, ConverAtenAddOp)
  INSERT_ATENOP_PATTERN(AtenSubTensorOp, ConverAtenSubOp)
  INSERT_ATENOP_PATTERN(TorchCustomRmsNormOp, ConvertCustomRmsNormOp)
  INSERT_ATENOP_PATTERN(TorchCustomKvCompressorOp, ConvertKvCompressorOp)
  INSERT_ATENOP_PATTERN(TorchCustomTransposeHeadOp, ConvertCustomTransposeHeadOp)
  INSERT_ATENOP_PATTERN(TorchCustomSetPagedKvOp, ConvertCustomSetPagedKvOp)
  INSERT_ATENOP_PATTERN(TorchCustomPagedAttentionOp, ConvertCustomPagedAttentionOp)
  INSERT_ATENOP_PATTERN(AtenSqueezeOp, ConvertAtenSqueezeOp)
  INSERT_ATENOP_PATTERN(AtenSqueezeDimOp, ConvertAtenSqueezeOp)
  INSERT_ATENOP_PATTERN(AtenArgmaxOp, ConvertAtenOp)
  INSERT_ATENOP_PATTERN(AtenUnsqueezeOp, ConvertAtenUnsqueezeOp)
  INSERT_ATENOP_PATTERN(TorchCustomGateTopKOp, ConvertCustomGateTopKOp)
  INSERT_ATENOP_PATTERN(TorchCustomFusedTopKOp, ConvertCustomFusedTopKOp)
  INSERT_ATENOP_PATTERN(AtenMatmulOp, ConvertAtenMatmulOp)
  INSERT_ATENOP_PATTERN(AtenMmOp, ConvertAtenMmOp)
  INSERT_ATENOP_PATTERN(AtenSigmoidOp, ConvertAtenSigmoidOp)
  INSERT_ATENOP_PATTERN(AtenViewOp, ConvertAtenViewOp)
  INSERT_ATENOP_PATTERN(AtenViewDtypeOp, ConvertAtenViewDtypeOp)
  INSERT_ATENOP_PATTERN(TorchCustomReshapeOp, ConvertCustomReshapeOp)
  INSERT_ATENOP_PATTERN(AtenSliceTensorOp, ConvertAtenSliceOp)
  INSERT_ATENOP_PATTERN(TorchCustomExpertMLPOp, ConvertCustomExpertMLPOp)
  INSERT_ATENOP_PATTERN(TorchCustomExpertMLPW8A8FP8Op, ConvertCustomExpertMLPW8A8FP8Op)
  INSERT_ATENOP_PATTERN(TorchCustomExpertMLPW4A8FP8FP4Op, ConvertCustomExpertMLPW4A8FP8FP4Op)
  INSERT_ATENOP_PATTERN(AtenSortOp, ConvertAtenSortOp)
  INSERT_ATENOP_PATTERN(TorchCustomPagedMLAAttentionOp, ConvertCustomPagedMLAAttentionOp)
  INSERT_ATENOP_PATTERN(TorchCustomPagedMLASparseAttentionOp, ConvertCustomPagedMLASparseAttentionOp)
  INSERT_ATENOP_PATTERN(TorchCustomCombineExpertOp, ConvertCustomCombineExpertOp)
  INSERT_ATENOP_PATTERN(AtenCatOp, ConvertAtenCatOp)
  INSERT_ATENOP_PATTERN(AtenSinOp, ConvertAtenSinOp)
  INSERT_ATENOP_PATTERN(AtenCosOp, ConvertAtenCosOp)
  INSERT_ATENOP_PATTERN(AtenConv3dOp, ConvertAtenConv3dOp)
  INSERT_ATENOP_PATTERN(AtenConv1dOp, ConvertAtenConv1dOp)
  INSERT_ATENOP_PATTERN(AtenIndexTensorOp, ConvertAtenIndexTensorOp)
  INSERT_ATENOP_PATTERN(AtenSumOp, ConvertAtenSumOp)
  INSERT_ATENOP_PATTERN(AtenSumDimIntListOp, ConvertAtenSumDimIntListOp)
  INSERT_ATENOP_PATTERN(AtenSoftplusOp, ConvertAtenSoftplusOp)
  INSERT_ATENOP_PATTERN(TorchCustomReduceAvgOp, ConvertCustomReduceAvgOp)
  INSERT_ATENOP_PATTERN(AtenSquareOp, ConvertAtenSquareOp)
  INSERT_ATENOP_PATTERN(TorchCustomGetWindowIndexAndMask2DOp, ConvertCustomWindowAttentionIndexAndMask2DOp)
  INSERT_ATENOP_PATTERN(AtenSqrtOp, ConvertAtenSqrtOp)
  INSERT_ATENOP_PATTERN(AtenRsqrtOp, ConvertAtenRsqrtOp)
  INSERT_ATENOP_PATTERN(AtenExpOp, ConvertAtenExpOp)
  INSERT_ATENOP_PATTERN(AtenNegOp, ConvertAtenNegOp)
  INSERT_ATENOP_PATTERN(AtenCumsumOp, ConvertAtenCumsumOp)
  INSERT_ATENOP_PATTERN(TorchCustomPagedAttnScoreTopKOp, ConvertCustomPagedAttnScoreTopKOp)
  INSERT_ATENOP_PATTERN(AtenAddScalarOp, ConvertAtenAddScalarOp);
  INSERT_ATENOP_PATTERN(AtenToDtypeOp, ConvertAtenToDtypeOp);
  INSERT_ATENOP_PATTERN(TorchCustomMatrixInvOp, ConvertCustomMatrixInvOp);
  INSERT_ATENOP_PATTERN(AtenLayerNormOp, ConvertAtenLayerNormOp);
  INSERT_ATENOP_PATTERN(TorchCustomInterleavedRopeOp, ConvertCustomInterleavedRopeOp);
  INSERT_ATENOP_PATTERN(TorchCustomScatterUpdateOp, ConvertCustomScatterUpdateOp);
  INSERT_ATENOP_PATTERN(AtenClampOp, ConvertAtenClampOp);
  INSERT_ATENOP_PATTERN(AtenConstantPadNdOp, ConvertConstantPadNdOp);
  INSERT_ATENOP_PATTERN(TorchCustomQuantExpertMLPOp, ConvertCustomQuantExpertMLPOp);
  INSERT_ATENOP_PATTERN(TorchCustomNarrowTensorOp, ConvertCustomGatherSliceLenOp);
  INSERT_ATENOP_PATTERN(TorchCustomGatedDeltaRuleOp, ConvertCustomGatedDeltaRuleOp)
  INSERT_ATENOP_PATTERN(TorchCustomHcPreOp, ConvertCustomHcPreOp)
  INSERT_ATENOP_PATTERN(TorchCustomHcSplitSinkhornOp, ConvertCustomHcSplitSinkhornOp)
  INSERT_ATENOP_PATTERN(TorchCustomHcPostOp, ConvertCustomHcPostOp)
  INSERT_ATENOP_PATTERN(TorchCustomMropeSectionOp, ConvertCustomMropeSectionOp);
  INSERT_ATENOP_PATTERN(TorchCustomPagerOp, ConvertTorchCustomPagerOp);
  INSERT_ATENOP_PATTERN(TorchCustomPagewOp, ConvertTorchCustomPagewOp);
  INSERT_ATENOP_PATTERN(TorchCustomVisionAttnFwdOp, ConvertCustomVisionAttnFwdOp);
  INSERT_ATENOP_PATTERN(TorchCustomTPSharedSliceOp, ConvertCustomTPSharedSliceOp);
  INSERT_ATENOP_PATTERN(TorchCustomCausalConv1dUpdateOp, ConvertCustomCausalConv1dUpdateOp);
  INSERT_ATENOP_PATTERN(TorchCustomPagedSparseAttentionOp, ConvertCustomFuseSparseAttentionOp);
  INSERT_ATENOP_PATTERN(TorchCustomPagedSparseAttentionInferOp, ConvertCustomPagedSparseAttentionInferOp);
  INSERT_ATENOP_PATTERN(TorchCustomRepeatInterleaveOp, ConvertCustomRepeatInterleaveOp);
  INSERT_ATENOP_PATTERN(TorchCustomDsv4InterleavedRopeOp, ConvertCustomDsv4InterleavedRopeOp);
#undef INSERT_ATENOP_PATTERN

  illegalOps.insert(PrimListConstructOp::getOperationName());
  patterns.add<ConvertListReduceOp<PrimListConstructOp>>(typeConverter, context, 1, chip_x, chip_y);

  return illegalOps;
}

std::unique_ptr<OperationPass<func::FuncOp>> mlir::torch::createConvertTorchToTx8bePass(int tpSize, int32_t chipX,
                                                                                        int32_t chipY) {
  return std::make_unique<ConvertTorchToTx8be>(chipX, chipY);
}

namespace {

class InsertTx8bePlaceholder : public InsertTx8bePlaceholderBase<InsertTx8bePlaceholder> {
public:
  InsertTx8bePlaceholder() = default;

  void runOnOperation() override {
    mlir::func::FuncOp func = getOperation();
    Block &block = func.getBody().front();
    MLIRContext *context = &getContext();
    ConversionTarget target(*context);
    target.addLegalDialect<tx8be_mlir::tx8be::Tx8beDialect>();

    PatternRewriter rewriter(context);

    // Eliminate dead and passthrough block arguments.
    // Controlled by TORCH_MLIR_ELIMINATE_DEAD_ARGS=1.
    // - dead:   no uses at all (placeholder tensors never consumed)
    // - passthrough: used ONLY by ReturnOp (flow through unchanged)
    {
      const char *eliminateEnv = getenv("TORCH_MLIR_ELIMINATE_DEAD_ARGS");
      if (!eliminateEnv || strcmp(eliminateEnv, "1") == 0) {
        auto retOp = dyn_cast<func::ReturnOp>(block.getTerminator());
        if (!retOp)
          return signalPassFailure();

        // Classify arguments: dead, passthrough, or live.
        llvm::SmallDenseSet<unsigned> deadArgIdx;        // zero uses
        llvm::SmallDenseSet<unsigned> passthroughArgIdx; // only used by ReturnOp
        for (auto [idx, blockArg] : llvm::enumerate(block.getArguments())) {
          if (blockArg.use_empty()) {
            deadArgIdx.insert(idx);
            continue;
          }
          bool allUsesAreReturn = true;
          for (OpOperand &use : blockArg.getUses()) {
            if (use.getOwner() != retOp) {
              allUsesAreReturn = false;
              break;
            }
          }
          if (allUsesAreReturn)
            passthroughArgIdx.insert(idx);
        }

        llvm::SmallDenseSet<unsigned> toErase = deadArgIdx;
        toErase.insert(passthroughArgIdx.begin(), passthroughArgIdx.end());

        if (!toErase.empty()) {
          // Build new return operands: keep everything except
          // passthrough block args (dead args are not in ReturnOp
          // at all so they are automatically excluded).
          SmallVector<Value> keptRetOperands;
          for (Value operand : retOp->getOperands()) {
            bool drop = false;
            if (auto blockArg = dyn_cast<BlockArgument>(operand)) {
              if (blockArg.getOwner() == &block && passthroughArgIdx.count(blockArg.getArgNumber()))
                drop = true;
            }
            if (!drop)
              keptRetOperands.push_back(operand);
          }

          // Remove passthrough operands from ReturnOp FIRST so those
          // block args have no uses.
          if (!passthroughArgIdx.empty()) {
            rewriter.modifyOpInPlace(retOp, [&]() { retOp.getOperandsMutable().assign(keptRetOperands); });
          }

          // Build new argument types BEFORE erasing block arguments.
          auto origArgTypes = func.getArgumentTypes();
          SmallVector<Type> newArgTypesVec;
          for (unsigned i = 0; i < origArgTypes.size(); ++i) {
            if (!toErase.count(i))
              newArgTypesVec.push_back(origArgTypes[i]);
          }

          // Erase block arguments (reverse order to preserve indices).
          SmallVector<unsigned> sortedErase(toErase.begin(), toErase.end());
          llvm::sort(sortedErase);
          for (unsigned idx : llvm::reverse(sortedErase))
            block.eraseArgument(idx);

          // Update function type with new argument and result types.
          FunctionType newFuncType;
          if (keptRetOperands.size() > 1) {
            SmallVector<Type> resultTypes;
            for (Value v : keptRetOperands)
              resultTypes.push_back(v.getType());
            newFuncType = rewriter.getFunctionType(newArgTypesVec, mlir::TupleType::get(context, resultTypes));
          } else if (keptRetOperands.size() == 1) {
            newFuncType = rewriter.getFunctionType(newArgTypesVec, keptRetOperands[0].getType());
          } else {
            newFuncType = rewriter.getFunctionType(newArgTypesVec, {});
          }
          func.setType(newFuncType);
        }
      } // TORCH_MLIR_ELIMINATE_DEAD_ARGS
    }

    rewriter.setInsertionPointToStart(&block);

    for (mlir::BlockArgument blockArg : block.getArguments()) {
      auto inputTy = cast<RankedTensorType>(blockArg.getType());

      std::vector<NamedAttribute> attrs;
      attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(inputTy))));
      // create inputOp
      Value pl = rewriter.create<tx8be_mlir::tx8be::InputOp>(func.getLoc(), inputTy, ValueRange{blockArg}, attrs);

      // blockArg.replaceAllUsesWith(pl);
      SmallVector<Operation *, 4> oldUsers;
      for (OpOperand &use : blockArg.getUses()) {
        oldUsers.push_back(use.getOwner());
      }

      // llvm::outs() << "user size: " << oldUsers.size() << "\n";
      for (Operation *user : oldUsers) {
        if (user == pl.getDefiningOp())
          continue;
        user->replaceUsesOfWith(blockArg, pl);
      }
    }

    for (mlir::Operation &op : block) {
      if (auto topk_op = llvm::dyn_cast<tx8be_mlir::tx8be::TopKOp>(&op)) {
        if (topk_op.getResult(0).use_empty()) {
          llvm::SmallVector<mlir::OpOperand *, 8> idx_users;
          for (mlir::OpOperand &use : topk_op.getResult(1).getUses())
            idx_users.push_back(&use);
          // Step 7. Create TupleSelect.
          rewriter.setInsertionPointAfter(topk_op);
          RankedTensorType idxResultType = cast<RankedTensorType>(topk_op.getResult(1).getType());
          std::vector<NamedAttribute> attrs;
          attrs.push_back(rewriter.getNamedAttr("select_idx", rewriter.getI64IntegerAttr(1)));
          mlir::Value tupleSelectOp = rewriter.create<tx8be_mlir::tx8be::TupleSelectOp>(
              topk_op->getLoc(), mlir::TypeRange{idxResultType},
              mlir::ValueRange{topk_op->getResult(0), topk_op->getResult(1)}, attrs);
          // Step 8. replace indices.
          for (mlir::OpOperand *use : idx_users)
            use->set(tupleSelectOp);
        }
      }
    }

    auto retOp = dyn_cast<func::ReturnOp>(block.getTerminator());
    if (!retOp)
      return signalPassFailure();

    rewriter.setInsertionPoint(retOp);

    SmallVector<Value> newRetVals;
    if (retOp.getOperands().size() > 1) {
      llvm::SmallVector<Type, 8> output_tuple_Type;
      std::vector<NamedAttribute> attrs;
      attrs.clear();
      attrs.push_back(rewriter.getNamedAttr("input_nums", rewriter.getI64IntegerAttr(retOp.getOperands().size())));
      attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Tuple")));

      mlir::ValueRange operands = retOp.getOperands();
      Value last = operands[operands.size() - 1];

      auto tuple_type = mlir::TupleType::get(context, retOp.getOperands().getTypes());
      auto tupleOp = rewriter.create<tx8be_mlir::tx8be::TupleOp>(last.getLoc(), tuple_type, retOp.getOperands(), attrs);
      auto layout_attr = rewriter.getNamedAttr("layout_str", rewriter.getStringAttr("Tuple"));
      auto output = rewriter.create<tx8be_mlir::tx8be::OutputOp>(tupleOp->getLoc(), tuple_type,
                                                                 mlir::ValueRange(tupleOp.getOutput()), layout_attr);
      newRetVals.push_back(output);

      auto argument_types = func.getArgumentTypes();
      mlir::FunctionType func_type = rewriter.getFunctionType(argument_types, tuple_type);
      func.setType(func_type);
    }

    if (retOp.getOperands().size() == 1) {
      Value orig = retOp.getOperands()[0];
      auto outputTy = cast<RankedTensorType>(orig.getType());

      std::vector<NamedAttribute> attrs;
      attrs.push_back(rewriter.getNamedAttr("layout_str", rewriter.getStringAttr(getLayoutMode(outputTy))));
      // create outputOp
      Value output = rewriter.create<tx8be_mlir::tx8be::OutputOp>(orig.getLoc(), outputTy, ValueRange{orig}, attrs);
      newRetVals.push_back(output);
    }

    rewriter.modifyOpInPlace(retOp, [&]() { retOp.getOperandsMutable().assign(newRetVals); });
  }
};

} // namespace

std::unique_ptr<OperationPass<func::FuncOp>> mlir::torch::createInsertTx8bePlaceholderPass() {
  return std::make_unique<InsertTx8bePlaceholder>();
}
