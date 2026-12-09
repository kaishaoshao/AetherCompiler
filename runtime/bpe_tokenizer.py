"""
Runtime: Zero-Dependency HuggingFace Byte-Level BPE Tokenizer (Qwen2 / GPT-2 Compatible).

Faithfully parses HuggingFace `tokenizer.json` without requiring `transformers` or `tokenizers`:
  - Full GPT-2 / Qwen2 bijective 256-byte <-> Unicode mapping (`bytes_to_unicode()`)
    so arbitrary UTF-8 (English, Chinese CJK, Emoji, code, punctuation) round-trips losslessly.
  - Supports both legacy string merges (`"a b"`) and HF tokenizers >=0.20 list merges (`["a", "b"]`).
  - Handles `added_tokens` (e.g. `<|im_start|>`, `<|im_end|>`, `<|endoftext|>`) prior to BPE splitting.
  - Greedy lowest-rank BPE merge algorithm with word-level cache.
  - Qwen2.5 ChatML prompt formatting helper.
"""

from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple


def bytes_to_unicode() -> Dict[int, str]:
    """
    Canonical GPT-2 / Qwen2 bijective mapping from byte value [0..255] to printable Unicode chars.
    Space (0x20) -> 'Ġ' (U+0120), Newline (0x0A) -> 'Ċ' (U+010A), etc.
    """
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


_BYTE_ENCODER: Dict[int, str] = bytes_to_unicode()
_BYTE_DECODER: Dict[str, int] = {v: k for k, v in _BYTE_ENCODER.items()}

# Qwen2/GPT-2-inspired pre-tokenization pattern (pure Python stdlib `re`, zero `regex` dep):
# Separates contractions, space-prefixed words, digits, punctuation, and whitespace runs.
_PRETOKEN_RE = re.compile(
    r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
)


class ByteLevelBPETokenizer:
    """
    Production zero-dependency Byte-Level BPE Tokenizer compatible with Qwen2.5 `tokenizer.json`.
    """

    def __init__(
        self,
        vocab: Dict[str, int],
        merges: Optional[Sequence[Tuple[str, str]]] = None,
        special_tokens: Optional[Dict[str, int]] = None,
        added_tokens: Optional[Dict[str, int]] = None,
        eos_token: str = "<|endoftext|>",
        bos_token: str = "<|im_start|>",
    ):
        self.vocab: Dict[str, int] = dict(vocab)
        self.special_tokens: Dict[str, int] = dict(special_tokens or {})
        self.added_tokens: Dict[str, int] = dict(added_tokens or {})
        # All special tokens are also atomic added tokens during encode()
        for tok, tid in self.special_tokens.items():
            self.added_tokens[tok] = int(tid)
        for tok, tid in self.added_tokens.items():
            self.vocab[tok] = int(tid)
        self.id_to_token: Dict[int, str] = {int(v): k for k, v in self.vocab.items()}
        self.special_token_ids: Set[int] = {int(tid) for tid in self.special_tokens.values()}

        self.bpe_ranks: Dict[Tuple[str, str], int] = {}
        if merges:
            for rank, pair in enumerate(merges):
                self.bpe_ranks[(pair[0], pair[1])] = rank

        self._bpe_cache: Dict[str, Tuple[str, ...]] = {}

        self.eos_id: int = int(
            self.vocab.get(
                eos_token,
                self.vocab.get("<|im_end|>", self.vocab.get("</s>", self.vocab.get("<eos>", 151643))),
            )
        )
        self.bos_id: int = int(
            self.vocab.get(
                bos_token,
                self.vocab.get("<s>", self.vocab.get("<bos>", 151644)),
            )
        )
        self.unk_id: int = int(self.vocab.get("<unk>", 0))

        # Precompile regex matching longest added tokens (both special=True and special=False,
        # e.g. Qwen3 `<think>` / `</think>` / `<tool_call>`) atomically before BPE splitting!
        if self.added_tokens:
            ordered = sorted(self.added_tokens.keys(), key=len, reverse=True)
            self._special_re: Optional[re.Pattern] = re.compile(
                "(" + "|".join(re.escape(t) for t in ordered) + ")"
            )
        else:
            self._special_re = None

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @classmethod
    def from_tokenizer_json(cls, path: str) -> "ByteLevelBPETokenizer":
        """Loads a HuggingFace `tokenizer.json` directly."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        model = data.get("model", {})
        vocab: Dict[str, int] = {k: int(v) for k, v in model.get("vocab", {}).items()}

        raw_merges = model.get("merges", [])
        merges: List[Tuple[str, str]] = []
        for item in raw_merges:
            if isinstance(item, str):
                parts = item.split(" ")
                if len(parts) == 2:
                    merges.append((parts[0], parts[1]))
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                merges.append((str(item[0]), str(item[1])))

        special_tokens: Dict[str, int] = {}
        added_tokens: Dict[str, int] = {}
        for entry in data.get("added_tokens", []):
            content = entry.get("content")
            tid = entry.get("id")
            if content is not None and tid is not None:
                vocab[content] = int(tid)
                added_tokens[content] = int(tid)
                if entry.get("special", False):
                    special_tokens[content] = int(tid)

        return cls(vocab=vocab, merges=merges, special_tokens=special_tokens, added_tokens=added_tokens)

    @classmethod
    def from_pretrained(cls, model_dir: str, fallback_vocab_size: int = 151936) -> "ByteLevelBPETokenizer":
        tok_path = os.path.join(model_dir, "tokenizer.json")
        if os.path.exists(tok_path):
            return cls.from_tokenizer_json(tok_path)
        return cls.create_byte_fallback(vocab_size=fallback_vocab_size)

    @classmethod
    def create_byte_fallback(cls, vocab_size: int = 512) -> "ByteLevelBPETokenizer":
        """
        Creates a clean self-contained Byte-Level BPE tokenizer covering all 256 raw bytes
        plus common Qwen2 special tokens (useful for synthetic checkpoints & offline tests).
        """
        vocab: Dict[str, int] = {}
        for b in range(256):
            vocab[_BYTE_ENCODER[b]] = b
        special = {
            "<|endoftext|>": max(256, min(vocab_size - 3, 256)),
            "<|im_start|>": max(257, min(vocab_size - 2, 257)),
            "<|im_end|>": max(258, min(vocab_size - 1, 258)),
        }
        for tok, tid in special.items():
            vocab[tok] = tid
        return cls(vocab=vocab, merges=[], special_tokens=special)

    def _bpe(self, token: str) -> Tuple[str, ...]:
        cached = self._bpe_cache.get(token)
        if cached is not None:
            return cached
        if len(token) <= 1 or not self.bpe_ranks:
            res = tuple(token)
            self._bpe_cache[token] = res
            return res

        word = list(token)
        while len(word) > 1:
            best_pair: Optional[Tuple[str, str]] = None
            best_rank = 1 << 60
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                rank = self.bpe_ranks.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            first, second = best_pair
            new_word: List[str] = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word

        res = tuple(word)
        self._bpe_cache[token] = res
        return res

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        if not text:
            return []
        ids: List[int] = []
        if add_special_tokens and "<|im_start|>" in self.vocab:
            ids.append(self.bos_id)

        segments = self._special_re.split(text) if self._special_re is not None else [text]
        for seg in segments:
            if not seg:
                continue
            if seg in self.added_tokens:
                ids.append(self.added_tokens[seg])
                continue
            for piece in _PRETOKEN_RE.findall(seg):
                raw_bytes = piece.encode("utf-8")
                bpe_str = "".join(_BYTE_ENCODER[b] for b in raw_bytes)
                for subtok in self._bpe(bpe_str):
                    tid = self.vocab.get(subtok)
                    if tid is not None:
                        ids.append(tid)
                    else:
                        # Fallback to individual byte tokens if subtok not in vocab
                        for ch in subtok:
                            ids.append(self.vocab.get(ch, self.unk_id))
        return ids

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        byte_buf = bytearray()
        chunks: List[str] = []

        def _flush_bytes() -> None:
            if byte_buf:
                chunks.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for tid in token_ids:
            itid = int(tid)
            if skip_special_tokens and itid in self.special_token_ids:
                continue
            tok = self.id_to_token.get(itid)
            if tok is None:
                continue
            if itid in self.special_token_ids:
                _flush_bytes()
                chunks.append(tok)
                continue
            for ch in tok:
                b = _BYTE_DECODER.get(ch)
                if b is not None:
                    byte_buf.append(b)
                else:
                    _flush_bytes()
                    chunks.append(ch)
        _flush_bytes()
        return "".join(chunks)

    def format_chat_prompt(
        self,
        user_message: str,
        system_message: str = "You are a helpful AI assistant running on Aether Cloud NPU.",
        enable_thinking: Optional[bool] = None,
    ) -> str:
        """
        Formats a prompt using the tokenizer's native chat template:
          - Granite 3.1 (`<|start_of_role|>`): `<|start_of_role|>system<|end_of_role|>...<|end_of_text|>`
          - Qwen2.5 / Qwen3 (`<|im_start|>`): ChatML (+ optional `<think>\\n\\n</think>\\n\\n`)
        """
        if "<|start_of_role|>" in self.vocab and "<|end_of_role|>" in self.vocab:
            eos = "<|end_of_text|>" if "<|end_of_text|>" in self.vocab else ""
            return (
                f"<|start_of_role|>system<|end_of_role|>{system_message}{eos}\n"
                f"<|start_of_role|>user<|end_of_role|>{user_message}{eos}\n"
                f"<|start_of_role|>assistant<|end_of_role|>"
            )
        prompt = (
            f"<|im_start|>system\n{system_message}<|im_end|>\n"
            f"<|im_start|>user\n{user_message}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        if enable_thinking is False:
            prompt += "<think>\n\n</think>\n\n"
        return prompt

    def save_tokenizer_json(self, path: str) -> None:
        """Serializes this tokenizer in standard HuggingFace `tokenizer.json` format."""
        merges_list = [
            f"{a} {b}"
            for (a, b), _ in sorted(self.bpe_ranks.items(), key=lambda kv: kv[1])
        ]
        added = [
            {"id": int(tid), "content": tok, "special": True}
            for tok, tid in sorted(self.special_tokens.items(), key=lambda kv: kv[1])
        ]
        payload = {
            "version": "1.0",
            "added_tokens": added,
            "model": {
                "type": "BPE",
                "vocab": {k: int(v) for k, v in self.vocab.items() if k not in self.special_tokens},
                "merges": merges_list,
            },
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
