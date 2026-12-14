#include "aether/Transforms/Passes.h"
#include "mlir/IR/BuiltinOps.h"
#include "aether/Dialect/Aether/AetherDialect.h"

namespace aether {
#define GEN_PASS_DEF_VALIDATEDEVICES
#include "aether/Transforms/Passes.h.inc"
} // namespace aether

using namespace mlir;
using namespace aether;

namespace {

static std::optional<DeviceRefAttr> getDeviceOfType(Type ty) {
  if (auto t = dyn_cast<aether::TensorType>(ty))
    return t.getDevice();
  if (auto b = dyn_cast<aether::BufferType>(ty))
    return b.getDevice();
  if (auto o = dyn_cast<aether::OpaqueType>(ty))
    return o.getDevice();
  return std::nullopt;
}

struct ValidateDevicesPass
    : public aether::impl::ValidateDevicesBase<ValidateDevicesPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    bool hasError = false;

    module.walk([&](Operation *op) {
      // 跳过容器/终结符以及显式跨设备边界算子（aether.transfer & aether.collective.*）
      if (isa<ModuleOp, GraphOp, OutputOp, TransferOp, ChainCreateOp,
              AllReduceOp, AllGatherOp, AllToAllOp, CallOp,
              CondOp, WhileOp, YieldOp, AssumeOp>(op))
        return;

      std::optional<DeviceRefAttr> expectedDevice;
      auto checkType = [&](Type ty, StringRef role) {
        auto dev = getDeviceOfType(ty);
        if (!dev) return;
        if (!expectedDevice) {
          expectedDevice = *dev;
          return;
        }
        if (*dev != *expectedDevice) {
          op->emitOpError("cross-device ") << role << " detected: expected "
                                           << *expectedDevice << ", got " << *dev
                                           << "; insert explicit aether.transfer";
          hasError = true;
        }
      };

      for (Type ty : op->getOperandTypes()) checkType(ty, "operand");
      for (Type ty : op->getResultTypes()) checkType(ty, "result");
    });

    if (hasError)
      signalPassFailure();
  }
};

} // namespace
