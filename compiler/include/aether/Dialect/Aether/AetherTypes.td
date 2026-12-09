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

#endif // AETHER_DIALECT_AETHER_AETHERTYPES_TD
