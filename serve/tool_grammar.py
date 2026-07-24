"""Grammar-force Qwen function names to the request's declared tool set.

A small model in an agentic harness can open Qwen's tool-call markup and then
invent a function name. The client rejects the unknown name, and a model too
small to get the indirection right rarely recovers from the error feedback.
This module makes undeclared names unsamplable in the first place.

It is a LATENT constraint, not a grammar over the whole output:

  scanning   mask() is None — the sampler pays nothing — until the model
             emits the ``<tool_call>`` token itself; prose stays free
  forcing    from the opener, only tokens spelling newline +
             ``<function=`` + a DECLARED tool name are sampleable; EOS and
             everything else stay masked until the name is complete
  released   the moment ``>`` closes the function-name tag, all constraint
             stops (parameter markup/values stay free-form), and the FSM
             re-arms for the next opener

REQUIRED / FORCED tool_choice adds a preamble that COMPELS a call (not just a
best-effort prompt string). The trap was thinking: with reasoning on the model
emits ``<think>…</think>`` before its answer, and clamping the first token to
``<tool_call>`` would delete the reasoning. Those markers are single vocab
tokens, so the FSM watches for ``</think>`` in the committed
stream and clamps only AFTER it: reason freely, then the sole sampleable token
is the tool-call opener. With thinking off (or once it has closed) the opener
is forced immediately; before it has opened, the model may still start a
channel. So `required` becomes a hard guarantee while the model keeps its job —
choosing WHICH tool — and the mandate to call AT ALL becomes structural.

Matching is BYTE-level against the vocab piece strings (same extraction as
grammar.build_piece_table: <0xNN> tokens are their byte, ▁ is space,
specials never match), so every BPE split of a legal name is admissible —
assuming one canonical tokenization is exactly the trap this avoids. And
the forced region can never dead-end: each trie edge is reachable through
single-byte pieces, so the mask always admits at least one token.

Cost model: masks are memoized per trie node, and compiled tries are cached
per declared-name set (an agent sends the identical tool list every turn) —
steady state is a dict hit on the few forced steps per call and None
everywhere else. Fail-open by contract: a tokenizer this can't index (no
markup specials, exotic pieces) disables the table with one stderr note and
requests run exactly as before.
"""
from __future__ import annotations

import sys

import numpy as np

from .thinking import CLOSE as CHANNEL_CLOSE, OPEN as CHANNEL_OPEN
from .tool_call import CALL, CLOSE, OPEN
from .token_bytes import piece_bytes, uses_bytelevel

_RELEASE_BYTE = ord(">")


class _Node:
    __slots__ = ("kids", "end")

    def __init__(self):
        self.kids: dict[int, _Node] = {}
        self.end = False  # a declared name is complete here


#: sentinel: the piece crossed ``>`` into the free-form parameter region
_RELEASED = object()


class ToolNameTable:
    """Per-process piece index + compiled-trie cache. Build once, next to the
    tokenizer; .grammar(tools) hands out a fresh per-request FSM."""

    def __init__(self, tokenizer, vocab: int):
        self.ok = False
        self._tries: dict[tuple, _Trie] = {}
        try:
            toks = tokenizer.convert_ids_to_tokens(list(range(vocab)))
            bytelevel = uses_bytelevel(toks)
            special = (set(tokenizer.all_special_tokens)
                       | set(tokenizer.get_added_vocab().keys()))
            self.vocab = vocab
            self.pieces: list[bytes] = [b""] * vocab
            self.open_ids: set[int] = set()
            self.close_ids: set[int] = set()
            # Qwen thinking markers: the require preamble waits for </think>
            # before it clamps to the tool opener.
            self.chan_open_ids: set[int] = set()
            self.chan_close_ids: set[int] = set()
            self.first = np.full(vocab, -1, dtype=np.int16)  # first byte per piece
            for i, t in enumerate(toks):
                if not t:
                    continue
                if t == OPEN:
                    self.open_ids.add(i)
                elif t == CLOSE:
                    self.close_ids.add(i)
                elif t == CHANNEL_OPEN:
                    self.chan_open_ids.add(i)
                elif t == CHANNEL_CLOSE:
                    self.chan_close_ids.add(i)
                if t in special:
                    continue  # specials never spell name text
                p = piece_bytes(t, bytelevel)
                if p:
                    self.pieces[i] = p
                    self.first[i] = p[0]
            self._m_call = None        # lazy clamp masks ({opener} / {opener,channel})
            self._m_call_or_think = None
            self.ok = bool(self.open_ids)
            if not self.ok:
                print(f"[tool-name forcing off: {OPEN!r} is not a token of this "
                      "tokenizer]", file=sys.stderr)
        except Exception as e:
            print(f"[tool-name forcing off: piece table failed: {e}]", file=sys.stderr)

    def mask_call(self) -> np.ndarray:
        """Clamp mask: only the tool-call opener is sampleable (require, after
        thinking has closed / with thinking off)."""
        if self._m_call is None:
            m = np.zeros(self.vocab, dtype=bool)
            m[list(self.open_ids)] = True
            self._m_call = m
        return self._m_call

    def mask_call_or_think(self) -> np.ndarray:
        """Clamp mask: the tool-call opener OR a thinking-channel open — the
        require preamble before the model has committed to either."""
        if self._m_call_or_think is None:
            m = np.zeros(self.vocab, dtype=bool)
            m[list(self.open_ids | self.chan_open_ids)] = True
            self._m_call_or_think = m
        return self._m_call_or_think

    def grammar(self, tools, force_name=None, require=False,
                thinking_open=False, thinking_enabled=True) -> "ToolNameGrammar | None":
        """Fresh FSM for these OpenAI-shape tools (None if nothing forceable).

        `force_name` (a forced tool_choice) restricts the FSM to that single
        name, so ``<function=<force_name>>`` is the only emittable call. If it is not
        among the declared tools, returns None (nothing to force — the caller's
        prompt instruction still stands).

        `require` (a required/forced tool_choice) turns on the preamble that
        COMPELS a call: `thinking_open` says the prompt already left a thought
        channel open (reason first, clamp on close); `thinking_enabled` says the
        model may still open one (so don't clamp the very first token)."""
        if not self.ok:
            return None
        names = set()
        for t in tools or []:
            n = ((t or {}).get("function") or {}).get("name")
            if (isinstance(n, str) and n
                    and not any(c in n for c in "<>\r\n")):
                names.add(n)
        if force_name is not None:
            names &= {force_name}
        if not names:
            return None
        key = tuple(sorted(names))
        trie = self._tries.get(key)
        if trie is None:
            if len(self._tries) >= 8:  # a client rarely rotates tool sets
                self._tries.pop(next(iter(self._tries)))
            trie = self._tries[key] = _Trie(self, key)
        return ToolNameGrammar(self, trie, require=require, thinking_open=thinking_open,
                               thinking_enabled=thinking_enabled)


class _Trie:
    """Canonical newline + ``<function=`` + each declared name as a byte trie
    (a node's mask depends only on the trie and the vocab, both fixed here)."""

    def __init__(self, table: ToolNameTable, names: tuple[str, ...]):
        self.table = table
        self.root = _Node()
        for name in names:
            cur = self.root
            for b in ("\n" + CALL).encode() + name.encode():
                cur = cur.kids.setdefault(b, _Node())
            cur.end = True
        self._masks: dict[int, np.ndarray] = {}

    def step(self, node: _Node, piece: bytes):
        """Where `piece` lands from `node`: a deeper _Node, _RELEASED (crossed
        ``>`` after a complete name), or None (inadmissible)."""
        for b in piece:
            kid = node.kids.get(b)
            if kid is not None:
                node = kid
            elif node.end and b == _RELEASE_BYTE:
                return _RELEASED  # parameter markup is free after the name
            else:
                return None
        return node

    def mask(self, node: _Node) -> np.ndarray:
        m = self._masks.get(id(node))
        if m is not None:
            return m
        tb = self.table
        m = np.zeros(tb.vocab, dtype=bool)
        firsts = list(node.kids)
        if node.end:
            firsts.append(_RELEASE_BYTE)
        # only pieces whose first byte is a legal edge can be admissible —
        # cuts the 262k walk to the few thousand starting with those bytes
        for i in np.flatnonzero(np.isin(self.table.first, firsts)):
            if self.step(node, tb.pieces[i]) is not None:
                m[i] = True
        self._masks[id(node)] = m
        return m


class ToolNameGrammar:
    """generate-loop hooks (mask/accept), one instance per request/choice.

    Two layers: the require PREAMBLE (only when `require`, until the first call
    opens) that compels a ``<tool_call>``, and NAME forcing (always) once one
    has. `_pre` drives the preamble:
      "thinking"  inside an open <think> block -> reason freely, clamp on close
      "maythink"  may still open a channel OR the call (nothing else)
      "forcecall" thinking done/off -> the tool-call opener is the only token
      None        not required, or a call has already opened -> preamble off"""

    def __init__(self, table: ToolNameTable, trie: _Trie, require: bool = False,
                 thinking_open: bool = False, thinking_enabled: bool = True):
        self._tb = table
        self._trie = trie
        self._node: _Node | None = None  # None = scanning, no constraint
        if not require:
            self._pre = None
        elif thinking_open:               # prompt left a channel open: reason, then clamp
            self._pre = "thinking"
        elif thinking_enabled:            # a channel may still open before the call
            self._pre = "maythink"
        else:                             # thinking off -> force the opener now
            self._pre = "forcecall"

    def mask(self, vocab: int):
        if self._pre is not None:         # require preamble: compel the call
            if self._pre == "thinking":
                return None               # free reasoning until the channel closes
            if self._pre == "maythink":
                return self._tb.mask_call_or_think()
            return self._tb.mask_call()   # "forcecall"
        return None if self._node is None else self._trie.mask(self._node)

    def snapshot(self):
        """Opaque state token (the whole FSM state is the trie node plus the
        preamble phase). Speculative decoding drafts k tokens ahead then may
        reject some, so the spec loop snapshots here, advances through the draft
        chain to get per-position masks, and restore()s to the committed state
        before the accept pass — see serve.spec.spec_stream. O(1), no alloc."""
        return (self._node, self._pre)

    def restore(self, snap) -> None:
        self._node, self._pre = snap

    def accept(self, tid: int) -> None:
        if self._pre is not None:         # require preamble
            if self._pre == "thinking":
                if tid in self._tb.chan_close_ids:
                    self._pre = "forcecall"   # reasoning done -> clamp the opener next
                return                    # ignore a stray opener inside the channel
            if self._pre == "maythink" and tid in self._tb.chan_open_ids:
                self._pre = "thinking"
                return
            if tid in self._tb.open_ids:  # the compelled call opens -> hand to name FSM
                self._pre = None
                self._node = self._trie.root
            return
        if tid in self._tb.open_ids:  # (re)arm — even mid-force, safest reset
            self._node = self._trie.root
            return
        if self._node is None:
            return
        if tid in self._tb.close_ids:  # only maskable at a complete name
            self._node = None
            return
        nxt = self._trie.step(self._node, self._tb.pieces[tid])
        # A non-Node here is _RELEASED (crossed ``>``) or None — the latter only
        # if the sampler's fully-masked fallback ignored the mask. Both mean
        # stop constraining: fail open, never wedge a generation.
        self._node = nxt if isinstance(nxt, _Node) else None
