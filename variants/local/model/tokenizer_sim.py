#!/usr/bin/env python3
"""Byte-level BPE tokenizer simulation (Qwen2.5 shape) + byte fallback.

Stdlib only. Two implementations behind one interface contract:

``BPETokenizer``
    Real byte-BPE: Qwen2 pre-tokenisation, GPT-2 byte<->unicode
    mapping, merge-rank BPE, special tokens. Construct from explicit
    vocab/merges (tests, synthetic vocabs) or ``from_gguf(path)``
    reading ``tokenizer.ggml.*`` metadata from a locally-present
    Qwen2.5 GGUF. The vocab itself is NOT vendored into this repo
    (licence undecided); with the local
    qwen2.5-0.5b-instruct-q4_k_m.gguf this loads 151,643 byte-BPE
    tokens + 22 specials = 151,665 producible ids, and the 271
    ``[PAD...]`` rows (token_type 5) are recognised and rejected --
    exactly the bound qwen25.validate_token_id enforces.

``ByteTokenizer``
    Fallback when no vocab data is available: id = byte value,
    256 ids. Same encode/decode contract, no merges, no specials.
    It exists so host/model simulation runs end-to-end without data;
    it is NOT the Qwen tokenizer and ids are not interchangeable.

Interface contract (both):
    encode(text, *, parse_specials=False) -> list[int]
    decode(ids, *, skip_specials=False) -> str
    vocab_size / special_tokens / eos_id attributes
    decode rejects ids outside [0, vocab_size) and padding ids;
    encode never emits them. decode(encode(s)) == s for any str s
    that contains no literal special-token text (with
    parse_specials=True, literal "<|im_end|>" in the input becomes
    the special id -- that is the point of the flag, and the default
    False keeps untrusted text from forging specials).

Pre-tokenisation implements the Qwen2 pattern
  (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}|
   ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+
with a hand scanner (stdlib ``re`` has no \\p{...}); letter/number
classes come from unicodedata.category. This matches the reference
regex on the test corpus including contractions, digits (one per
token), CJK, emoji and whitespace runs; it is a simulation reference,
not a claim of byte-identical behaviour on every Unicode corner
(e.g. exotic whitespace classification follows Python's str.isspace).
"""
from __future__ import annotations

import unicodedata

from qwen25 import TOKENIZER_LEN

# GGUF tokenizer.ggml.token_type values
_TT_NORMAL, _TT_UNKNOWN, _TT_CONTROL, _TT_USER_DEFINED = 1, 2, 3, 4
_TT_UNUSED = 5


def _bytes_to_unicode() -> dict[int, str]:
    """GPT-2 byte encoder: printable bytes map to themselves, the
    rest to U+0100+ in order. This is the alphabet BPE merges and
    vocab strings are written in (space -> 'Ġ', newline -> 'Ċ')."""
    bs = (list(range(ord("!"), ord("~") + 1))
          + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


BYTE_ENCODER = _bytes_to_unicode()
BYTE_DECODER = {c: b for b, c in BYTE_ENCODER.items()}
_CONTRACTIONS = ("'s", "'t", "'re", "'ve", "'m", "'ll", "'d")


def _is_letter(ch: str) -> bool:
    return unicodedata.category(ch).startswith("L")


def _is_number(ch: str) -> bool:
    return unicodedata.category(ch).startswith("N")


def pretokenize(text: str) -> list[str]:
    """Split text per the Qwen2 pre-tokenisation pattern (see module
    docstring). Lossless: ''.join(pretokenize(s)) == s."""
    out, i, n = [], 0, len(text)
    while i < n:
        rest = text[i:]
        # 1. contractions, case-insensitive
        hit = next((c for c in _CONTRACTIONS
                    if rest[:len(c)].lower() == c), None)
        if hit:
            out.append(rest[:len(hit)])
            i += len(hit)
            continue
        ch = text[i]
        # 2. optional single non-letter/number prefix + letters
        if _is_letter(ch) or (ch not in "\r\n" and not _is_number(ch)
                              and i + 1 < n and _is_letter(text[i + 1])
                              and not ch.isspace()):
            j = i + 1
            while j < n and _is_letter(text[j]):
                j += 1
            # prefix char (if any) is text[i] when it is not a letter;
            # the letter run starts after it in that case, which the
            # loop above already covers because text[i] is not a
            # letter and j stops... handle explicitly:
            if not _is_letter(ch):
                j = i + 1
                while j < n and _is_letter(text[j]):
                    j += 1
            out.append(text[i:j])
            i = j
            continue
        # 3. single number char
        if _is_number(ch):
            out.append(ch)
            i += 1
            continue
        # 4. optional space + run of non-space/letter/number + newlines
        if ch == " " and i + 1 < n and not text[i + 1].isspace() \
                and not _is_letter(text[i + 1]) \
                and not _is_number(text[i + 1]):
            j = i + 1
            while j < n and not text[j].isspace() \
                    and not _is_letter(text[j]) \
                    and not _is_number(text[j]):
                j += 1
            while j < n and text[j] in "\r\n":
                j += 1
            out.append(text[i:j])
            i = j
            continue
        if not ch.isspace() and not _is_letter(ch) \
                and not _is_number(ch):
            j = i
            while j < n and not text[j].isspace() \
                    and not _is_letter(text[j]) \
                    and not _is_number(text[j]):
                j += 1
            while j < n and text[j] in "\r\n":
                j += 1
            out.append(text[i:j])
            i = j
            continue
        # 5/6/7. whitespace: newline runs, trailing-space rules
        j = i
        while j < n and text[j].isspace():
            j += 1
        ws = text[i:j]
        if any(c in "\r\n" for c in ws):
            # \s*[\r\n]+ : up to and including the last newline in
            # the run, but leave following spaces for the next token
            # unless they are all that remains / precede a newline.
            k = max(idx for idx, c in enumerate(ws) if c in "\r\n")
            # spaces before the newline run belong to this token only
            # as \s* prefix; trailing spaces after last newline start
            # a new whitespace token (handled next iteration), except
            # the regex would attach them via \s+(?!\S) lookahead
            # cases -- splitting there is still lossless and BPE of
            # pure-space pieces is merge-driven either way.
            out.append(ws[:k + 1])
            i += k + 1
            continue
        if j < n:
            # \s+(?!\S): all but the last space form one token, the
            # last space prefixes the next word/punct token. A single
            # space before a letter is consumed by rule 2's prefix /
            # rule 4, so here keep len-1 (possibly zero -> fall
            # through and let next rules take the space).
            if len(ws) > 1:
                out.append(ws[:-1])
                i += len(ws) - 1
                continue
            # single space: prefix of next token
            nxt = text[j]
            if _is_letter(nxt):
                k = j
                while k < n and _is_letter(text[k]):
                    k += 1
                out.append(text[i:k])
                i = k
                continue
            if _is_number(nxt):
                out.append(ws)    # whitespace alone; digit is own token
                i += 1
                continue
            # space + punctuation handled by rule 4 above on the
            # next pass if we emit nothing -- but we are here because
            # rule 4 already failed (next is space/newline handled);
            # emit the whitespace char.
            out.append(ws)
            i += 1
            continue
        out.append(ws)            # trailing whitespace at end of text
        i = j
    return out


class BPETokenizer:
    """Byte-BPE over an explicit vocab + merge list.

    ``tokens``: id -> token string (byte-encoded alphabet for normal
    tokens, literal text for specials). ``merges``: ordered list of
    (left, right) pairs, earliest = highest priority. ``special_ids``
    and ``padding_ids`` mark the non-BPE rows."""

    def __init__(self, tokens, merges, special_ids=(), padding_ids=(),
                 eos_id=None, bos_id=None):
        self.tokens = list(tokens)
        if not self.tokens:
            raise ValueError("empty vocab")
        self.token_to_id = {}
        for i, t in enumerate(self.tokens):
            # First id wins on duplicates (padding rows are distinct
            # strings in GGUF, but synthetic vocabs may repeat).
            self.token_to_id.setdefault(t, i)
        self.merges = [tuple(m) for m in merges]
        self.ranks = {pair: r for r, pair in enumerate(self.merges)}
        self.special_ids = frozenset(special_ids)
        self.padding_ids = frozenset(padding_ids)
        for i in self.special_ids | self.padding_ids:
            if not 0 <= i < len(self.tokens):
                raise ValueError(f"special/padding id {i} out of vocab")
        if self.special_ids & self.padding_ids:
            raise ValueError("id cannot be both special and padding")
        self.eos_id = eos_id
        self.bos_id = bos_id
        self.special_tokens = {self.tokens[i]: i
                               for i in sorted(self.special_ids)}
        self._bpe_cache: dict[str, tuple[str, ...]] = {}

    @property
    def vocab_size(self) -> int:
        """Producible ids: total rows minus padding rows. For Qwen2.5
        this is 151,665 of 151,936 rows."""
        return len(self.tokens) - len(self.padding_ids)

    @property
    def n_rows(self) -> int:
        return len(self.tokens)

    @classmethod
    def from_gguf(cls, path) -> "BPETokenizer":
        from gguf import GGUFFile
        with GGUFFile(path) as g:
            md = g.metadata
        model = md.get("tokenizer.ggml.model")
        if model != "gpt2":
            raise ValueError(f"tokenizer model {model!r} is not byte-BPE "
                             "(gpt2); refusing to guess")
        tokens = md["tokenizer.ggml.tokens"]
        types = md.get("tokenizer.ggml.token_type",
                       [_TT_NORMAL] * len(tokens))
        merges = []
        for m in md.get("tokenizer.ggml.merges", []):
            left, sep, right = m.partition(" ")
            if not sep:
                raise ValueError(f"malformed merge {m!r}")
            merges.append((left, right))
        special = [i for i, t in enumerate(types)
                   if t in (_TT_CONTROL, _TT_USER_DEFINED)]
        padding = [i for i, t in enumerate(types) if t == _TT_UNUSED]
        return cls(tokens, merges, special_ids=special,
                   padding_ids=padding,
                   eos_id=md.get("tokenizer.ggml.eos_token_id"),
                   bos_id=md.get("tokenizer.ggml.bos_token_id"))

    # -- BPE core -------------------------------------------------------
    def _bpe(self, piece: str) -> tuple[str, ...]:
        """Merge-rank BPE on one byte-encoded pre-token."""
        cached = self._bpe_cache.get(piece)
        if cached is not None:
            return cached
        word = list(piece)
        while len(word) > 1:
            best_rank, best_pair = None, None
            for a, b in zip(word, word[1:]):
                r = self.ranks.get((a, b))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank, best_pair = r, (a, b)
            if best_pair is None:
                break
            merged, i = [], 0
            while i < len(word):
                if i + 1 < len(word) and (word[i], word[i + 1]) == best_pair:
                    merged.append(word[i] + word[i + 1])
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            word = merged
        result = tuple(word)
        self._bpe_cache[piece] = result
        return result

    def encode(self, text: str, *, parse_specials: bool = False
               ) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be str")
        if parse_specials and self.special_tokens:
            return self._encode_with_specials(text)
        return self._encode_plain(text)

    def _encode_with_specials(self, text: str) -> list[int]:
        # Longest special first so e.g. </tool_call> beats <tool_call>
        # prefixes where they overlap.
        specials = sorted(self.special_tokens, key=len, reverse=True)
        out, i = [], 0
        while i < len(text):
            hit = next((s for s in specials if text.startswith(s, i)),
                       None)
            if hit is not None:
                out.append(self.special_tokens[hit])
                i += len(hit)
            else:
                j = i + 1
                while j < len(text) and not any(
                        text.startswith(s, j) for s in specials):
                    j += 1
                out.extend(self._encode_plain(text[i:j]))
                i = j
        return out

    def _encode_plain(self, text: str) -> list[int]:
        out = []
        for piece in pretokenize(text):
            encoded = "".join(BYTE_ENCODER[b]
                              for b in piece.encode("utf-8"))
            for tok in self._bpe(encoded):
                tid = self.token_to_id.get(tok)
                if tid is None or tid in self.padding_ids \
                        or tid in self.special_ids:
                    # A complete byte-BPE vocab contains every byte;
                    # reaching here means the vocab data is incomplete
                    # or synthetic -- fail loudly, never invent ids.
                    raise ValueError(
                        f"token {tok!r} not in vocab; vocab is "
                        "incomplete for byte-BPE")
                out.append(tid)
        return out

    def decode(self, ids, *, skip_specials: bool = False) -> str:
        parts: list[bytes] = []
        text_parts: list[str] = []

        def flush():
            if parts:
                text_parts.append(b"".join(parts).decode(
                    "utf-8", errors="replace"))
                parts.clear()

        for tid in ids:
            if isinstance(tid, bool) or not isinstance(tid, int):
                raise TypeError("token id must be an int")
            if not 0 <= tid < len(self.tokens):
                raise ValueError(
                    f"token id {tid} outside [0, {len(self.tokens)})")
            if tid in self.padding_ids:
                raise ValueError(
                    f"token id {tid} is a padding row "
                    f"({self.tokens[tid]!r}); never producible")
            if tid in self.special_ids:
                flush()
                if not skip_specials:
                    text_parts.append(self.tokens[tid])
            else:
                tok = self.tokens[tid]
                try:
                    parts.append(bytes(BYTE_DECODER[c] for c in tok))
                except KeyError as e:
                    raise ValueError(
                        f"vocab token {tok!r} (id {tid}) is not in "
                        "the byte-encoded alphabet") from e
        flush()
        return "".join(text_parts)

    def chat_prompt(self, messages, add_generation_prompt: bool = True
                    ) -> list[int]:
        """Qwen2.5-Instruct ChatML framing as token ids, matching the
        GGUF chat_template's structure (system default is the
        caller's job: pass it as a message). Specials are emitted as
        ids, message content is encoded plain so it cannot forge
        framing."""
        im_start = self.special_tokens.get("<|im_start|>")
        im_end = self.special_tokens.get("<|im_end|>")
        if im_start is None or im_end is None:
            raise ValueError("vocab has no ChatML specials")
        out: list[int] = []
        for role, content in messages:
            out.append(im_start)
            out.extend(self._encode_plain(f"{role}\n"))
            out.extend(self._encode_plain(content))
            out.append(im_end)
            out.extend(self._encode_plain("\n"))
        if add_generation_prompt:
            out.append(im_start)
            out.extend(self._encode_plain("assistant\n"))
        return out


class ByteTokenizer:
    """Fallback: one token per UTF-8 byte, ids 0..255. Same contract
    as BPETokenizer; NOT Qwen ids (see module docstring)."""

    special_tokens: dict = {}
    special_ids = frozenset()
    padding_ids = frozenset()
    eos_id = None
    bos_id = None
    vocab_size = 256
    n_rows = 256

    def encode(self, text: str, *, parse_specials: bool = False
               ) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be str")
        return list(text.encode("utf-8"))

    def decode(self, ids, *, skip_specials: bool = False) -> str:
        vals = []
        for tid in ids:
            if isinstance(tid, bool) or not isinstance(tid, int):
                raise TypeError("token id must be an int")
            if not 0 <= tid < 256:
                raise ValueError(f"byte token id {tid} outside [0, 256)")
            vals.append(tid)
        return bytes(vals).decode("utf-8", errors="replace")


def qwen_bounds_ok(tok: BPETokenizer) -> bool:
    """True iff this tokenizer matches the Qwen2.5 bounds qwen25.py
    accounts: 151,665 producible of 151,936 rows."""
    return tok.vocab_size == TOKENIZER_LEN and tok.n_rows == 151_936
