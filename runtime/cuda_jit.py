"""
Runtime: Real NVIDIA CUDA GPU JIT Compiler & Persistent VRAM Session (`CudaJitExecutor`).

Compiles `.cu` source emitted by `CudaGpuCodegen` directly with host `nvcc` into a native
CUDA shared library (`.so`) and executes real GPU kernels on NVIDIA GPUs via `ctypes`:
  - Auto-detects `nvcc` and GPU Compute Capability (e.g. `sm_120` on RTX 5060 Blackwell).
  - Allocates persistent byte-addressed GPU VRAM (`cudaMalloc`) for multi-dtype tensors
    (FP32, BF16, FP16, FP8 E4M3, INT8, INT4 nibbles).
  - Supports true hardware GPU timing via `cudaEventRecord` / `cudaEventElapsedTime`.
  - Provides `PersistentCudaSession` (drop-in GPU equivalent of `PersistentNativeSession`)
    so LLM weights and Paged KV-Cache remain 100% resident in GPU VRAM across decode steps!
"""

import ctypes
import os
import shutil
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Tuple

from compiler.frontend.numeric_types import pack_values_to_bytes, unpack_bytes_to_values
from runtime.native_jit import _dtype_elem_bytes


def find_nvcc() -> Optional[str]:
    found = shutil.which("nvcc")
    if found:
        return found
    for cand in (
        "/usr/local/cuda/bin/nvcc",
        "/usr/local/cuda-12.8/bin/nvcc",
        "/usr/local/cuda-12/bin/nvcc",
    ):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def detect_gpu_info() -> Optional[Dict[str, str]]:
    """Queries live NVIDIA GPU name, VRAM, and compute capability via `nvidia-smi`."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, check=True, timeout=5,
        )
        line = res.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            cc_clean = parts[2].replace(".", "")
            return {
                "name": parts[0],
                "memory_total": parts[1],
                "compute_cap": parts[2],
                "arch": f"sm_{cc_clean}",
                "driver": parts[3] if len(parts) > 3 else "",
            }
    except Exception:
        return None
    return None


def is_cuda_gpu_available() -> bool:
    return find_nvcc() is not None and detect_gpu_info() is not None


class CudaJitExecutor:
    """Compiles generated `.cu` CUDA C++ code with `nvcc` and runs natively on NVIDIA GPU."""

    def __init__(
        self,
        cuda_source: str,
        planned_bytes: int,
        arch: Optional[str] = None,
        extra_nvcc_flags: Optional[List[str]] = None,
    ):
        self.cuda_source = cuda_source
        self.planned_bytes = planned_bytes
        self.gpu_info = detect_gpu_info()
        self.arch = arch or (self.gpu_info["arch"] if self.gpu_info else "sm_75")
        self.extra_nvcc_flags = list(extra_nvcc_flags) if extra_nvcc_flags else ["--use_fast_math"]

        self.temp_dir = tempfile.mkdtemp(prefix="aether_cuda_jit_")
        self.cu_path = os.path.join(self.temp_dir, "model_gpu.cu")
        self.so_path = os.path.join(self.temp_dir, "model_gpu.so")
        self.lib = None
        self._compiled = False
        self.compile_error = ""
        self.nvcc_path = find_nvcc() or ""

        self._compile()

    def _compile(self):
        with open(self.cu_path, "w", encoding="utf-8") as f:
            f.write(self.cuda_source)

        if not self.nvcc_path:
            self._compiled = False
            self.compile_error = "nvcc not found on host."
            return

        cmd = [
            self.nvcc_path,
            "-O3",
            f"-arch={self.arch}",
            *self.extra_nvcc_flags,
            "--shared",
            "-Xcompiler", "-fPIC",
            self.cu_path,
            "-o", self.so_path,
        ]
        try:
            subprocess.run(cmd, capture_output=True, text=True, check=True)
            self.lib = ctypes.CDLL(self.so_path)
            self._bind_c_abi()
            self._compiled = True
        except subprocess.CalledProcessError as e:
            self._compiled = False
            self.compile_error = f"{e}\nstderr: {e.stderr}"
        except Exception as e:
            self._compiled = False
            self.compile_error = str(e)

    def _bind_c_abi(self):
        self.lib.aether_gpu_alloc.argtypes = [ctypes.c_size_t]
        self.lib.aether_gpu_alloc.restype = ctypes.c_void_p

        self.lib.aether_gpu_free.argtypes = [ctypes.c_void_p]
        self.lib.aether_gpu_free.restype = None

        self.lib.aether_gpu_h2d.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
        self.lib.aether_gpu_h2d.restype = ctypes.c_int

        self.lib.aether_gpu_d2h.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
        self.lib.aether_gpu_d2h.restype = ctypes.c_int

        self.lib.aether_gpu_d2d.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
        self.lib.aether_gpu_d2d.restype = ctypes.c_int

        self.lib.aether_gpu_zero.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
        self.lib.aether_gpu_zero.restype = ctypes.c_int

        self.lib.aether_gpu_run.argtypes = [ctypes.c_void_p]
        self.lib.aether_gpu_run.restype = ctypes.c_int

        self.lib.aether_gpu_benchmark.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        self.lib.aether_gpu_benchmark.restype = ctypes.c_float

        self.lib.aether_gpu_sync.argtypes = []
        self.lib.aether_gpu_sync.restype = ctypes.c_int

        # CUDA Graphs & Async Stream C-ABI
        self.lib.aether_gpu_graph_capture.argtypes = [ctypes.c_void_p]
        self.lib.aether_gpu_graph_capture.restype = ctypes.c_void_p

        self.lib.aether_gpu_graph_replay.argtypes = [ctypes.c_void_p]
        self.lib.aether_gpu_graph_replay.restype = ctypes.c_int

        self.lib.aether_gpu_graph_replay_sync.argtypes = [ctypes.c_void_p]
        self.lib.aether_gpu_graph_replay_sync.restype = ctypes.c_int

        self.lib.aether_gpu_graph_benchmark.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        self.lib.aether_gpu_graph_benchmark.restype = ctypes.c_float

        self.lib.aether_gpu_graph_destroy.argtypes = [ctypes.c_void_p]
        self.lib.aether_gpu_graph_destroy.restype = None

        self.lib.aether_gpu_h2d_async.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
        self.lib.aether_gpu_h2d_async.restype = ctypes.c_int

        self.lib.aether_gpu_d2h_async.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
        self.lib.aether_gpu_d2h_async.restype = ctypes.c_int

        self.lib.aether_gpu_stream_sync.argtypes = [ctypes.c_void_p]
        self.lib.aether_gpu_stream_sync.restype = ctypes.c_int

    @property
    def is_available(self) -> bool:
        return self._compiled and self.lib is not None and self.gpu_info is not None

    def create_session(
        self,
        tensor_offsets: Dict[str, int],
        tensor_dtypes: Optional[Dict[str, str]] = None,
        static_inputs: Optional[Dict[str, Any]] = None,
    ) -> "PersistentCudaSession":
        if not self.is_available:
            raise RuntimeError(f"CUDA GPU JIT unavailable: {self.compile_error}")
        return PersistentCudaSession(
            jit=self,
            tensor_offsets=tensor_offsets,
            tensor_dtypes=tensor_dtypes or {},
            static_inputs=static_inputs or {},
        )

    def execute(
        self,
        inputs: Dict[str, Any],
        tensor_offsets: Dict[str, int],
        output_names: List[str],
        output_shapes: Dict[str, Tuple[int, ...]],
        tensor_dtypes: Optional[Dict[str, str]] = None,
    ) -> Dict[str, List[float]]:
        sess = self.create_session(tensor_offsets, tensor_dtypes=tensor_dtypes, static_inputs=inputs)
        try:
            sess.run()
            results: Dict[str, List[float]] = {}
            for name in output_names:
                shape = output_shapes.get(name, (1,))
                total = 1
                for d in shape:
                    if isinstance(d, int):
                        total *= d
                results[name] = sess.read_tensor(name, total)
            return results
        finally:
            sess.close()

    def benchmark(
        self,
        inputs: Dict[str, Any],
        tensor_offsets: Dict[str, int],
        output_names: List[str],
        output_shapes: Dict[str, Tuple[int, ...]],
        warmup: int = 5,
        repeat: int = 20,
        tensor_dtypes: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Measures TRUE GPU hardware kernel execution time via `cudaEventElapsedTime`."""
        sess = self.create_session(tensor_offsets, tensor_dtypes=tensor_dtypes, static_inputs=inputs)
        try:
            avg_gpu_ms = sess.benchmark_gpu(warmup=warmup, repeat=repeat)
            results: Dict[str, List[float]] = {}
            for name in output_names:
                shape = output_shapes.get(name, (1,))
                total = 1
                for d in shape:
                    if isinstance(d, int):
                        total *= d
                results[name] = sess.read_tensor(name, total)
            return {
                "gpu_ms": avg_gpu_ms,
                "outputs": results,
                "gpu_name": self.gpu_info["name"] if self.gpu_info else "unknown",
                "arch": self.arch,
            }
        finally:
            sess.close()

    def __del__(self):
        try:
            if hasattr(self, "so_path") and os.path.exists(self.so_path):
                os.remove(self.so_path)
            if hasattr(self, "cu_path") and os.path.exists(self.cu_path):
                os.remove(self.cu_path)
            if hasattr(self, "temp_dir") and os.path.exists(self.temp_dir):
                os.rmdir(self.temp_dir)
        except Exception:
            pass


class PersistentCudaSession:
    """
    Resident-VRAM NVIDIA GPU Execution Session (drop-in GPU mirror of `PersistentNativeSession`).
    Keeps all model weights & Paged KV-Cache resident in GDDR/HBM VRAM across forward calls!
    """

    def __init__(
        self,
        jit: CudaJitExecutor,
        tensor_offsets: Dict[str, int],
        tensor_dtypes: Dict[str, str],
        static_inputs: Dict[str, Any],
    ):
        self.jit = jit
        self.lib = jit.lib
        self.tensor_offsets = dict(tensor_offsets)
        self.tensor_dtypes = dict(tensor_dtypes)
        self.alloc_bytes = max(4096, ((jit.planned_bytes + 255) // 256) * 256 + 256)
        self.d_ptr = self.lib.aether_gpu_alloc(self.alloc_bytes)
        if not self.d_ptr:
            raise MemoryError(f"cudaMalloc failed for {self.alloc_bytes} bytes on GPU")
        self._graph_handle = None
        self._pending_h2d_bufs: List[Any] = []

        for name, data in static_inputs.items():
            self.write_tensor(name, data)

    @property
    def cuda_graph_enabled(self) -> bool:
        return bool(self._graph_handle)

    def enable_cuda_graph(self) -> bool:
        """
        Captures the entire GPU forward pass on `self.d_ptr` into a single static CUDA Graph
        (`cudaStreamBeginCapture` -> `cudaStreamEndCapture` -> `cudaGraphInstantiate`).
        Subsequent `run()` calls replay all kernels with a single `cudaGraphLaunch`!
        """
        if self._graph_handle:
            return True
        self.lib.aether_gpu_sync()
        handle = self.lib.aether_gpu_graph_capture(self.d_ptr)
        if not handle:
            raise RuntimeError("CUDA Graph capture failed (aether_gpu_graph_capture returned NULL)")
        self._graph_handle = handle
        return True

    def write_tensor(self, name: str, data: Any) -> None:
        if name not in self.tensor_offsets:
            return
        offset_bytes = int(self.tensor_offsets[name])
        if isinstance(data, (bytes, bytearray)):
            raw = bytes(data)
        else:
            dt = self.tensor_dtypes.get(name, "float32")
            raw = pack_values_to_bytes(list(data), dt)
        nbytes = min(len(raw), self.alloc_bytes - offset_bytes)
        if nbytes > 0:
            buf = ctypes.create_string_buffer(raw, nbytes)
            if self._graph_handle:
                self._pending_h2d_bufs.append(buf)
                err = self.lib.aether_gpu_h2d_async(self._graph_handle, offset_bytes, buf, nbytes)
            else:
                err = self.lib.aether_gpu_h2d(self.d_ptr, offset_bytes, buf, nbytes)
            if err != 0:
                raise RuntimeError(f"cudaMemcpy H2D failed for '{name}' (cudaError={err})")

    def read_raw_bytes(self, name: str, nbytes: int) -> bytes:
        offset_bytes = int(self.tensor_offsets[name])
        buf = ctypes.create_string_buffer(nbytes)
        if self._graph_handle:
            err = self.lib.aether_gpu_d2h_async(self._graph_handle, buf, offset_bytes, nbytes)
            if err != 0:
                raise RuntimeError(f"cudaMemcpyAsync D2H failed for '{name}' (cudaError={err})")
            err_s = self.lib.aether_gpu_stream_sync(self._graph_handle)
            self._pending_h2d_bufs.clear()
            if err_s != 0:
                raise RuntimeError(f"cudaStreamSynchronize failed for '{name}' (cudaError={err_s})")
        else:
            err = self.lib.aether_gpu_d2h(buf, self.d_ptr, offset_bytes, nbytes)
            if err != 0:
                raise RuntimeError(f"cudaMemcpy D2H failed for '{name}' (cudaError={err})")
        return buf.raw

    def write_raw_bytes(self, name: str, raw: bytes) -> None:
        offset_bytes = int(self.tensor_offsets[name])
        buf = ctypes.create_string_buffer(raw, len(raw))
        err = self.lib.aether_gpu_h2d(self.d_ptr, offset_bytes, buf, len(raw))
        if err != 0:
            raise RuntimeError(f"cudaMemcpy H2D failed for '{name}' (cudaError={err})")

    def copy_from_gpu_session(self, dst_name: str, src_session: "PersistentCudaSession", src_name: str, nbytes: int) -> None:
        """Direct GPU-to-GPU VRAM copy (`cudaMemcpyDeviceToDevice`) without touching host RAM!"""
        dst_off = int(self.tensor_offsets[dst_name])
        src_off = int(src_session.tensor_offsets[src_name])
        err = self.lib.aether_gpu_d2d(self.d_ptr, dst_off, src_session.d_ptr, src_off, nbytes)
        if err != 0:
            raise RuntimeError(f"cudaMemcpy D2D failed (cudaError={err})")

    def sync_device(self) -> None:
        err = self.lib.aether_gpu_sync()
        if err != 0:
            raise RuntimeError(f"cudaDeviceSynchronize failed (cudaError={err})")

    def zero_tensor(self, name: str, nbytes: int) -> None:
        if name in self.tensor_offsets:
            offset_bytes = int(self.tensor_offsets[name])
            self.lib.aether_gpu_zero(self.d_ptr, offset_bytes, nbytes)

    def run(self, num_cores: int = 1) -> None:
        if self._graph_handle:
            # Single cudaGraphLaunch on the dedicated non-blocking stream!
            # Ordering with subsequent read_tensor() is guaranteed by same-stream D2H + sync.
            err = self.lib.aether_gpu_graph_replay(self._graph_handle)
            if err != 0:
                raise RuntimeError(f"cudaGraphLaunch failed (cudaError={err})")
        else:
            err = self.lib.aether_gpu_run(self.d_ptr)
            if err != 0:
                raise RuntimeError(f"CUDA kernel launch failed (cudaError={err})")
            err_s = self.lib.aether_gpu_sync()
            if err_s != 0:
                raise RuntimeError(f"cudaDeviceSynchronize failed (cudaError={err_s})")

    def benchmark_gpu(self, warmup: int = 5, repeat: int = 20) -> float:
        if self._graph_handle:
            return float(self.lib.aether_gpu_graph_benchmark(self._graph_handle, warmup, repeat))
        return float(self.lib.aether_gpu_benchmark(self.d_ptr, warmup, repeat))

    def read_tensor(self, name: str, num_elements: int) -> List[float]:
        dt = self.tensor_dtypes.get(name, "float32")
        nbytes = num_elements * _dtype_elem_bytes(dt)
        raw = self.read_raw_bytes(name, nbytes)
        return unpack_bytes_to_values(raw, dt, num_elements)

    def close(self):
        if getattr(self, "_graph_handle", None):
            try:
                self.lib.aether_gpu_graph_destroy(self._graph_handle)
            except Exception:
                pass
            self._graph_handle = None
        if getattr(self, "d_ptr", None):
            try:
                self.lib.aether_gpu_free(self.d_ptr)
            except Exception:
                pass
            self.d_ptr = None

    def __del__(self):
        self.close()
