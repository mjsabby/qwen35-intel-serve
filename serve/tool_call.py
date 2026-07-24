"""Parse Qwen's XML-shaped function calls into OpenAI ``tool_calls``.

Qwen emits::

    <tool_call>
    <function=get_weather>
    <parameter=city>
    Paris
    </parameter>
    </function>
    </tool_call>
"""
from __future__ import annotations

import json
import re
import uuid

OPEN, CLOSE = "<tool_call>", "</tool_call>"
CALL = "<function="
FUNCTION_CLOSE = "</function>"
PARAMETER_CLOSE = "</parameter>"

_FUNCTION = re.compile(r"<function=([^>\r\n]+)>(.*?)</function>", re.S)
_PARAMETER = re.compile(r"<parameter=([^>\r\n]+)>(.*?)</parameter>", re.S)


def _value(text: str):
    text = text.strip()
    if not text:
        return ""
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return text


def parse_tool_calls(text: str) -> list[dict]:
    """Return OpenAI-shape function calls found in generated Qwen text."""
    calls = []
    pos = 0
    while True:
        start = text.find(OPEN, pos)
        if start < 0:
            break
        end = text.find(CLOSE, start + len(OPEN))
        body = text[start + len(OPEN):end if end >= 0 else len(text)]
        pos = end + len(CLOSE) if end >= 0 else len(text)
        for match in _FUNCTION.finditer(body):
            name = match.group(1).strip()
            if not name:
                continue
            arguments = {
                p.group(1).strip(): _value(p.group(2))
                for p in _PARAMETER.finditer(match.group(2))
                if p.group(1).strip()
            }
            calls.append({
                "id": "call_" + uuid.uuid4().hex[:24],
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(arguments, ensure_ascii=False),
                },
            })
    return calls


def strip_tool_calls(text: str) -> str:
    """Remove complete or trailing incomplete tool-call blocks."""
    while True:
        start = text.find(OPEN)
        if start < 0:
            return text.strip()
        end = text.find(CLOSE, start + len(OPEN))
        text = (text[:start] +
                (text[end + len(CLOSE):] if end >= 0 else ""))
