//===----------------------------------------------------------------------===//
// Layer 1: Aether Core Dialect Types & Attributes
// Stable hardware-agnostic frontend-to-backend contract.
//===----------------------------------------------------------------------===//

#ifndef AETHER_DIALECT_AETHER_AETHERTYPES_TD
#define AETHER_DIALECT_AETHER_AETHERTYPES_TD

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/DialectBase.td"

def Aether_Dialect : Dialect {
  let name = "aether";
  let summary = "Aether strongly-typed hardware-agnostic AI graph IR (Layer 1)";
  let cppNamespace = "::aether";
  let dependentDialects = ["::aether::sh::AetherSHDialect"];
  let useDefaultTypePrinterParser = 1;
  let useDefaultAttributePrinterParser = 1;
}

// 逻辑设备标识: #aether.device<"npu", 0>
def Aether_DeviceRefAttr : AttrDef<Aether_Dialect, "DeviceRef"> {
  let mnemonic = "device";
  let summary = "Logical target device reference (hardware-agnostic)";
  let parameters = (ins StringRefParameter<"device kind">:$kind, "int32_t":$id);
  let assemblyFormat = "`<` $kind `,` $id `>`";
}

// 1. 强类型不可变张量: !aether.tensor<#aether_sh.shape<...>, bf16, #aether.device<"npu", 0>>
def Aether_TensorType : TypeDef<Aether_Dialect, "Tensor"> {
  let mnemonic = "tensor";
  let summary = "Statically-ranked immutable symbolic tensor with logical device";
  let parameters = (ins
    "aether::sh::ShapeAttr":$shape,
    "mlir::Type":$elementType,
    "aether::DeviceRefAttr":$device,
    DefaultValuedParameter<"mlir::DictionaryAttr", "mlir::DictionaryAttr::get($_ctxt)">:$metadata
  );
  let builders = [
    TypeBuilder<(ins
      "aether::sh::ShapeAttr":$shape,
      "mlir::Type":$elementType,
      "aether::DeviceRefAttr":$device
    ), [{
      return $_get($_ctxt, shape, elementType, device,
                   mlir::DictionaryAttr::get($_ctxt));
    }]>
  ];
  let assemblyFormat = "`<` $shape `,` $elementType `,` $device (`,` $metadata^)? `>`";
}

// 2. 可变内存缓冲区（KV Cache / 外部输出）: !aether.buffer<...>
def Aether_BufferType : TypeDef<Aether_Dialect, "Buffer"> {
  let mnemonic = "buffer";
  let summary = "Mutable device buffer for in-place state such as KV Cache";
  let parameters = (ins
    "aether::sh::ShapeAttr":$shape,
    "mlir::Type":$elementType,
    "aether::DeviceRefAttr":$device,
    DefaultValuedParameter<"mlir::DictionaryAttr", "mlir::DictionaryAttr::get($_ctxt)">:$metadata
  );
  let builders = [
    TypeBuilder<(ins
      "aether::sh::ShapeAttr":$shape,
      "mlir::Type":$elementType,
      "aether::DeviceRefAttr":$device
    ), [{
      return $_get($_ctxt, shape, elementType, device,
                   mlir::DictionaryAttr::get($_ctxt));
    }]>
  ];
  let assemblyFormat = "`<` $shape `,` $elementType `,` $device (`,` $metadata^)? `>`";
}

// 3. 显式副作用序令牌: !aether.chain
def Aether_ChainType : TypeDef<Aether_Dialect, "Chain"> {
  let mnemonic = "chain";
  let summary = "Explicit effect-ordering token protecting mutable/side-effecting ops";
}

// 4. 不透明运行时状态: !aether.opaque<"paged_kv", #aether.device<"npu", 0>>
def Aether_OpaqueType : TypeDef<Aether_Dialect, "Opaque"> {
  let mnemonic = "opaque";
  let summary = "Opaque runtime handle for extensible state objects";
  let parameters = (ins StringRefParameter<"opaque name">:$name, "aether::DeviceRefAttr":$device);
  let assemblyFormat = "`<` $name `,` $device `>`";
}

// 5. OCP Microscaling / Blackwell 2026 前沿微缩尺度纯指数类型: !aether.fp8_e8m0fnu
//    8-bit 无符号纯指数缩放因子 2^(e - 127)（DeepSeek-V4/V4.1, Kimi-K3.1, SafeTensors F8_E8M0 原生格式）
def Aether_Float8E8M0FNUType : TypeDef<Aether_Dialect, "Float8E8M0FNU"> {
  let mnemonic = "fp8_e8m0fnu";
  let summary = "OCP MX 8-bit unsigned pure-exponent scale type (UE8M0, 2^(e-127))";
}

// 6. OCP MXFP4 / NVFP4 4-bit 浮点元素类型: !aether.fp4_e2m1fn
//    1 sign + 2 exp + 1 mantissa，精确表示 ±{0, 0.5, 1, 1.5, 2, 3, 4, 6}（DeepSeek-V4 / Kimi-K3.1 专家权重）
def Aether_Float4E2M1FNType : TypeDef<Aether_Dialect, "Float4E2M1FN"> {
  let mnemonic = "fp4_e2m1fn";
  let summary = "OCP MXFP4/NVFP4 4-bit floating-point element type (E2M1FN)";
}

#endif // AETHER_DIALECT_AETHER_AETHERTYPES_TD
