# 3.2 节：`aether.graph` 与 `aether.nn`（符号维、隐式 Chain 与 `Module.compile` 完整代码 + 难点拆解）

## 1. 这节课做什么

构建 Modular (MAX) 风格的模块化 Python SDK（Layer 5 & Layer 6），让算法与模型工程师能用极简、直观的 Python 写出强类型符号计算图，并自动获得 **源码行号追踪、外部权重去内联、隐式 `!aether.chain` 副作用串联** 三大商业级能力：

```text
用户写:  x = x + self.o_proj(ops.custom("aether.rope_and_gqa_attention", ..., has_side_effect=True)[0])
          │
          ▼ Graph 上下文自动完成 4 件脏活：
          1) 抓取用户源码行号 loc("run_mini_llama.py":131:0)
          2) Linear 权重发射 aether.constant.external（零内存加载）
          3) custom 自动接入 %in_chain 并输出新 %ch1 刷新 self._current_chain
          4) + 发射 aether_r.add，交由前端流水线自动展开广播并校验严格契约
```

---

## 2. 核心代码实现（附逐行注释）

| 文件 | 职责 |
| :--- | :--- |
| `python/aether/graph/graph.py` | `Graph`（`ContextVar`）、`capture_user_loc()`、`add_weight()`、`emit_op()`（隐式 Chain）。 |
| `python/aether/graph/ops.py` | 高层构图算子（发射 `aether_r` / `aether` Op）。 |
| `python/aether/nn/module.py` | `Module`、`CompiledModel`、`Embedding`、`RMSNorm`、`Linear`。 |

### A. 构图核心与隐式 Chain 串联：`python/aether/graph/graph.py`

```python
from contextvars import ContextVar
import inspect

# 【工程关键】使用标准库 ContextVar 而不是模块级全局变量！
# 这样即使在多线程/异步协程（asyncio）中同时编译多张图，每条执行流也拥有完全隔离的当前图指针。
CURRENT_GRAPH: ContextVar["Graph"] = ContextVar("CURRENT_GRAPH")


def capture_user_loc() -> tuple[str, int]:
    """回溯调用栈，跳过 aether 框架内部文件，捕获第一帧真正属于用户的源码行号。"""
    for frame in inspect.stack()[2:]:
        # 统一把 Windows 反斜杠转成正斜杠，保证跨平台路径过滤一致。
        norm = frame.filename.replace("\\", "/")
        if "/python/aether/" not in norm and not norm.endswith("/aether/graph/ops.py"):
            return frame.filename, frame.lineno
    return "<unknown>", 0


class Graph:
    """Modular 风格显式构图上下文：自动维护 SSA 编号、外部权重表与隐式副作用 Chain。"""

    def __init__(self, name: str, input_types):
        self.name = name
        self._val_counter = 0
        self._token = None
        self._ops = []
        self._external_weights = {}

        # 【确定性关键】用 sorted(sym_set) 固定符号参数顺序！
        # Python 的 set 迭代顺序受 PYTHONHASHSEED 随机化影响；不排序会导致同一模型
        # 两次编译产出的 IR 签名顺序漂移，直接击穿编译缓存（ContentDigest 失效）！
        sym_set: set[str] = set()
        for t in input_types:
            sym_set |= t.free_symbols()
        self.sym_params = sorted(sym_set)

        self.arg_names, self.arg_types, self.inputs = [], [], []
        for idx, ty in enumerate(input_types):
            arg_name = f"%arg{idx}"
            self.arg_names.append(arg_name)
            self.arg_types.append(ty)
            self.inputs.append(TensorValue(arg_name, ty, self) if isinstance(ty, TensorType)
                               else BufferValue(arg_name, ty, self))

        # 入口隐式注入唯一一条初始 !aether.chain，贯穿全图所有有副作用的算子。
        self.arg_names.append("%in_chain")
        self.arg_types.append(ChainType())
        self._current_chain = ChainValue("%in_chain", ChainType(), self)
        self._outputs = []

    def __enter__(self) -> "Graph":
        # 保存旧 token，保证嵌套 Graph 或异常退出时 __exit__ 能无损恢复外层上下文。
        self._token = CURRENT_GRAPH.set(self)
        return self

    def __exit__(self, *exc) -> None:
        if self._token is not None:
            CURRENT_GRAPH.reset(self._token)
            self._token = None

    def add_weight(self, weight: Weight) -> TensorValue:
        """仅在 IR 中发射 aether.constant.external，绝不把权重字节拷贝进计算图。"""
        ty = weight.tensor_type()
        self._external_weights[weight.name] = ty
        res_name = self._next_ssa("w")
        self._ops.append(OpRecord(
            name="aether.constant.external", operands=[], operand_types=[],
            results=[res_name], result_types=[ty],
            attrs={"weight_name": weight.name}, loc=capture_user_loc(),
        ))
        return TensorValue(res_name, ty, self)

    def emit_op(self, name, operands, result_types, attrs=None, has_side_effect=False):
        """统一算子发射器：当 has_side_effect=True 时自动串联并刷新 !aether.chain。"""
        op_operands = list(operands)
        op_res_types = list(result_types)
        if has_side_effect:
            # 1) 把当前活跃的 chain 作为最后一个操作数喂给算子
            op_operands.append(self._current_chain)
            # 2) 在返回类型末尾追加一个新的 !aether.chain
            op_res_types.append(ChainType())

        res_names = [
            self._next_ssa("ch" if isinstance(rt, ChainType) else "v")
            for rt in op_res_types
        ]
        self._ops.append(OpRecord(
            name=name,
            operands=[v.name for v in op_operands],
            operand_types=[v.type for v in op_operands],
            results=res_names,
            result_types=op_res_types,
            attrs=dict(attrs) if attrs else {},
            loc=capture_user_loc(),
        ))

        wrapped = [
            TensorValue(rn, rt, self) if isinstance(rt, TensorType)
            else BufferValue(rn, rt, self) if isinstance(rt, BufferType)
            else ChainValue(rn, rt, self)
            for rn, rt in zip(res_names, op_res_types)
        ]
        if has_side_effect:
            # 3) 用算子产出的新 chain 覆盖 self._current_chain，隐藏链传递细节！
            self._current_chain = wrapped[-1]
            return wrapped[:-1]
        return wrapped
```

### B. 模块基类与一键编译：`python/aether/nn/module.py`

```python
class Module:
    """对齐 Modular max.nn.Module：一份 forward() 即可追踪编译为符号化 Layer 1 IR。"""

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def compile(self, *input_types, name=None) -> CompiledModel:
        graph_name = name or self.__class__.__name__.lower()
        # 打开 Graph 上下文 -> 把符号化的 g.inputs 喂给 forward -> 收集输出 -> 跑前端流水线
        with Graph(graph_name, list(input_types)) as g:
            out = self.forward(*g.inputs)
            if isinstance(out, (tuple, list)):
                g.output(*out)
            else:
                g.output(out)
        # run_pipeline=True 保证 CompiledModel 内部永远只持有已合法化且校验通过的 Layer 1 IR！
        return CompiledModel(g.build_ir(run_pipeline=True))
```

---

## 3. 难点与工程注意事项

1. **为什么 `Graph.__init__` 必须对 `sym_params` 做 `sorted(sym_set)`？**
   - 这是极隐蔽的商业坑：Python 每次启动进程都会随机化字符串哈希种子（`PYTHONHASHSEED`）。如果不排序，昨天编的图签名是 `<["batch", "seq_len"]>`，今天重启服务可能变成 `<["seq_len", "batch"]>`，导致 SHA-256 缓存键失效甚至重编大模型！我们在第 4.3 节用 `test_compilation_determinism_ten_runs` 专门锁死了这条不变量。
2. **隐式 Chain 串联的设计哲学**：
   - 如果要求模型开发者每写一层 Transformer 都手动传递 `out, ch = attention(..., ch)`，代码会极其丑陋且极易传错旧的 `ch` 造成数据竞争；
   - 反过来，如果 IR 里根本不画 `!aether.chain`，未来中端优化器（CSE / 调度器）又可能乱排 KV Cache 读写顺序。
   - **最佳折中**：Python 构图层用 `self._current_chain` **隐式自动串联**，对用户 100% 透明；但落到 MLIR IR 层则是 100% 显式精确的 SSA 依赖边（`%in_chain → %ch1 → %ch2 → ...`）！
3. **`Linear` 权重形状约定（`[in_features, out_features]`）的注意事项**：
   - HuggingFace PyTorch `nn.Linear` 磁盘权重默认存储为 `[out_features, in_features]`（即 $x W^T$）。在接入真实 HuggingFace SafeTensors 权重时，只需在加载器（`WeightRegistry`）阶段做一次离线转置或在 `Linear.forward` 中插入 `ops.transpose(w, [1, 0])` 即可无缝对齐。

---

## 4. 验证步骤（本机可直接运行）

```bash
PYTHONPATH=python python3 -m pytest -v tests/python/test_verification_invariants.py \
  -k "determinism or source_location or side_effect_chain"
```
