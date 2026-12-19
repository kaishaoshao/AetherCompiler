#!/usr/bin/env python3
"""Zero-dependency OpenAI-Compatible HTTP/1.1 & SSE Streaming Server powered by pure-C99 `libaether_rt_shared.so`.

Exposes standard OpenAI endpoints over any Route J dynamic `.so` + optional `.aetherw` bundle:
  - GET  /health
  - GET  /v1/models
  - POST /v1/completions       (JSON & `stream: true` SSE `data: {...}\n\n` + `data: [DONE]\n\n`)
  - POST /v1/chat/completions  (JSON & `stream: true` SSE)
"""

from __future__ import annotations

import argparse
import ctypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RT_SO = REPO_ROOT / "build" / "src" / "runtime" / "libaether_rt_shared.so"


class _AetherLLMConfig(ctypes.Structure):
    _fields_ = [
        ("package_path", ctypes.c_char_p),
        ("weights_path", ctypes.c_char_p),
        ("max_batch_tokens", ctypes.c_int32),
        ("max_active_seqs", ctypes.c_int32),
        ("eos_token_id", ctypes.c_int32),
    ]


class _AetherLLMStepReport(ctypes.Structure):
    _fields_ = [
        ("step_id", ctypes.c_int32),
        ("num_seqs_scheduled", ctypes.c_int32),
        ("num_prefill_seqs", ctypes.c_int32),
        ("num_decode_seqs", ctypes.c_int32),
        ("total_tokens", ctypes.c_int32),
        ("newly_finished", ctypes.c_int32),
        ("kv_blocks_used", ctypes.c_int32),
        ("kv_blocks_total", ctypes.c_int32),
        ("step_ms", ctypes.c_double),
    ]


class C99ContinuousBatchingBackend:
    """Thread-safe ctypes bridge to pure-C99 `aether_llm_*` Continuous Batching engine."""

    def __init__(
        self,
        package_path: str | Path,
        weights_path: str | Path | None = None,
        *,
        model_id: str = "aether-qwen3-dynamic",
        vocab_size: int = 256,
        max_batch_tokens: int = 64,
        max_active_seqs: int = 16,
        eos_token_id: int = -1,
        rt_so_path: str | Path = DEFAULT_RT_SO,
    ) -> None:
        self.model_id = model_id
        self.vocab_size = vocab_size
        self._lock = threading.Lock()
        self._lib = ctypes.CDLL(str(rt_so_path))
        self._bind_signatures()

        cfg = _AetherLLMConfig(
            str(package_path).encode("utf-8"),
            str(weights_path).encode("utf-8") if weights_path else None,
            max_batch_tokens,
            max_active_seqs,
            eos_token_id,
        )
        self._eng = ctypes.c_void_p()
        rc = self._lib.aether_llm_engine_create(ctypes.byref(cfg), ctypes.byref(self._eng))
        if rc != 0:
            raise RuntimeError(f"aether_llm_engine_create failed rc={rc}")

    def _bind_signatures(self) -> None:
        self._lib.aether_llm_engine_create.argtypes = [ctypes.POINTER(_AetherLLMConfig), ctypes.POINTER(ctypes.c_void_p)]
        self._lib.aether_llm_engine_create.restype = ctypes.c_int32
        self._lib.aether_llm_engine_destroy.argtypes = [ctypes.c_void_p]
        self._lib.aether_llm_submit.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(ctypes.c_int32)]
        self._lib.aether_llm_submit.restype = ctypes.c_int32
        self._lib.aether_llm_step.argtypes = [ctypes.c_void_p, ctypes.POINTER(_AetherLLMStepReport)]
        self._lib.aether_llm_step.restype = ctypes.c_int32
        self._lib.aether_llm_get_output.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32)]
        self._lib.aether_llm_get_output.restype = ctypes.c_int32

    def encode(self, text: str) -> list[int]:
        bs = text.encode("utf-8") or b" "
        return [b % self.vocab_size for b in bs[:64]]

    def decode_token(self, tok_id: int) -> str:
        return f"<tok:{tok_id}>"

    def generate_stream(self, prompt: str, max_tokens: int = 8):
        """Yield `(token_id, text_piece)` step-by-step directly from C99 Continuous Batching."""
        prompt_ids = self.encode(prompt)
        arr = (ctypes.c_int32 * len(prompt_ids))(*prompt_ids)
        req_id = ctypes.c_int32(0)
        with self._lock:
            rc = self._lib.aether_llm_submit(self._eng, arr, len(prompt_ids), max_tokens, ctypes.byref(req_id))
            if rc != 0:
                raise RuntimeError(f"aether_llm_submit failed rc={rc}")

        emitted = 0
        out_buf = (ctypes.c_int32 * max_tokens)()
        out_len = ctypes.c_int32(0)
        finished = ctypes.c_int32(0)
        rep = _AetherLLMStepReport()
        while True:
            with self._lock:
                rc = self._lib.aether_llm_step(self._eng, ctypes.byref(rep))
                if rc != 0:
                    raise RuntimeError(f"aether_llm_step failed rc={rc}")
                self._lib.aether_llm_get_output(
                    self._eng, req_id, out_buf, max_tokens, ctypes.byref(out_len), ctypes.byref(finished)
                )
                cur_len = out_len.value
                is_fin = finished.value != 0
                new_toks = [out_buf[i] for i in range(emitted, cur_len)]
            for tid in new_toks:
                emitted += 1
                yield tid, self.decode_token(tid)
            if is_fin or emitted >= max_tokens:
                break

    def close(self) -> None:
        if self._eng:
            self._lib.aether_llm_engine_destroy(self._eng)
            self._eng = ctypes.c_void_p()


def make_openai_server(backend: C99ContinuousBatchingBackend, host: str = "127.0.0.1", port: int = 0) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "engine": "aether-c99-continuous-batching"})
            elif self.path == "/v1/models":
                self._send_json(200, {"object": "list", "data": [{"id": backend.model_id, "object": "model"}]})
            else:
                self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            is_chat = self.path == "/v1/chat/completions"
            if self.path not in ("/v1/completions", "/v1/chat/completions"):
                self._send_json(404, {"error": "not_found"})
                return

            if is_chat:
                msgs = body.get("messages", [])
                prompt = "\n".join(str(m.get("content", "")) for m in msgs) or "hello"
            else:
                prompt = str(body.get("prompt", "hello"))
            max_tokens = max(1, min(128, int(body.get("max_tokens", 8))))
            stream = bool(body.get("stream", False))
            cid = f"cmpl-aether-{int(time.time() * 1e6)}"

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                for tid, piece in backend.generate_stream(prompt, max_tokens=max_tokens):
                    choice = {"index": 0, "delta": {"content": piece}, "finish_reason": None} if is_chat else {"index": 0, "text": piece, "token_id": tid, "finish_reason": None}
                    chunk = {"id": cid, "object": "chat.completion.chunk" if is_chat else "text_completion", "model": backend.model_id, "choices": [choice]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            toks = list(backend.generate_stream(prompt, max_tokens=max_tokens))
            text = "".join(p for _, p in toks)
            if is_chat:
                resp = {
                    "id": cid, "object": "chat.completion", "model": backend.model_id,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "length"}],
                    "usage": {"completion_tokens": len(toks)},
                }
            else:
                resp = {
                    "id": cid, "object": "text_completion", "model": backend.model_id,
                    "choices": [{"index": 0, "text": text, "token_ids": [t for t, _ in toks], "finish_reason": "length"}],
                    "usage": {"completion_tokens": len(toks)},
                }
            self._send_json(200, resp)

    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    ap = argparse.ArgumentParser(description="AetherCompiler OpenAI-Compatible HTTP/SSE Server")
    ap.add_argument("--package", required=True)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--vocab-size", type=int, default=151936)
    args = ap.parse_args()
    be = C99ContinuousBatchingBackend(args.package, args.weights, vocab_size=args.vocab_size)
    srv = make_openai_server(be, args.host, args.port)
    print(f"Aether OpenAI Server listening on http://{args.host}:{srv.server_address[1]}", flush=True)
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
        be.close()


if __name__ == "__main__":
    main()
