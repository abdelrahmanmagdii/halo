"""Convert free UltraChat and Hermes downloads to Harmony-compatible conversations."""

import ast
import json
import random
import re
import urllib.parse
import urllib.request
from pathlib import Path

ULTRACHAT = "HuggingFaceH4/ultrachat_200k"
HERMES = "NousResearch/hermes-function-calling-v1"
HERMES_REVISION = "dae3e1d28cfbcf4b915c04ea1e072030529b4bda"
HERMES_URL = f"https://huggingface.co/datasets/{HERMES}/resolve/{HERMES_REVISION}/func-calling-singleturn.json"
VIEWER = "https://datasets-server.huggingface.co/rows"
TOOL_CALL = re.compile(r"\s*<tool_call>\s*(.*?)\s*</tool_call>\s*", re.DOTALL)
RESERVED = re.compile(r"<\|(?:start|end|return|call|channel|message|endoftext)\|>")


def cached_download(url, path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=30) as response:
            data = json.load(response)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        temporary.replace(path)
        return data
    return json.loads(path.read_text(encoding="utf-8"))


def ultrachat_trajectory(record):
    messages = []
    for message in record["messages"]:
        role, text = message["role"], message["content"]
        if role not in {"system", "user", "assistant"} or not isinstance(text, str) or RESERVED.search(text):
            return None
        normalized = {"role": role, "content": text}
        if role == "assistant":
            if not text.strip():
                return None
            normalized["thinking"] = ""
        messages.append(normalized)
    if not messages or messages[-1]["role"] != "assistant":
        return None
    return {"item_id": record["prompt_id"], "source": ULTRACHAT, "messages": messages, "tools": None}


def hermes_trajectory(record):
    # The vendored Harmony template renders only the first call of any message.
    # Keep single-call examples where the source target can be preserved in full.
    messages = record["conversations"]
    if [message["from"] for message in messages] != ["system", "human", "gpt"]:
        return None
    system, user, assistant = (message["value"] for message in messages)
    match = TOOL_CALL.fullmatch(assistant)
    if match is None or "<tool_call>" in match[1]:
        return None
    payload = match[1].removeprefix(r"\n").removesuffix(r"\n").strip()
    try:
        try:
            call = json.loads(payload)
        except json.JSONDecodeError:
            # Some original Hermes argument literals use Python single quotes.
            call = ast.literal_eval(payload)
        tools = json.loads(record["tools"])
        names = {tool["function"]["name"] for tool in tools if tool["type"] == "function"}
        if call["name"] not in names or not isinstance(call["arguments"], dict):
            return None
    except (SyntaxError, ValueError, KeyError, TypeError):
        return None
    instruction = (
        re.sub(
            r" You are provided with function signatures within <tools>\s*</tools> XML tags\."
            r"| <tools>\s*</tools>(?=\.)",
            "",
            system,
            count=1,
        )
        .split("<tools>", 1)[0]
        .strip()
    )
    if any(RESERVED.search(text) for text in (instruction, user, match[1], record["tools"])):
        return None
    item_id = record["id"]
    return {
        "item_id": item_id,
        "source": HERMES,
        "tools": tools,
        "messages": [
            {"role": "system", "content": instruction},
            {"role": "user", "content": user},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"call_{item_id}",
                        "type": "function",
                        "function": {
                            "name": call["name"],
                            "arguments": json.dumps(call["arguments"], ensure_ascii=False),
                        },
                    }
                ],
            },
        ],
    }


def ultrachat(cache, *, offline=False):
    # Public dataset viewer serves at most 100 records per page. Cache raw pages
    # so both repeats and later larger runs can reuse the same downloaded records.
    for offset in range(0, 207_865, 100):
        path = cache / f"ultrachat_train_sft_{offset}.json"
        if offline and not path.exists():
            break
        query = urllib.parse.urlencode(
            {
                "dataset": ULTRACHAT,
                "config": "default",
                "split": "train_sft",
                "offset": offset,
                "length": 100,
            }
        )
        page = cached_download(f"{VIEWER}?{query}", path)
        records = page["rows"]
        if not records:
            break
        for entry in records:
            trajectory = ultrachat_trajectory(entry["row"])
            if trajectory:
                yield trajectory


def hermes(cache, *, offline=False):
    path = cache / "hermes_func_calling_singleturn.json"
    records = json.loads(path.read_text()) if offline else cached_download(HERMES_URL, path)
    random.Random(0).shuffle(records)
    for record in records:
        trajectory = hermes_trajectory(record)
        if trajectory:
            yield trajectory


def anchor_sources(cache: Path, *, offline=False):
    return ultrachat(cache, offline=offline), hermes(cache, offline=offline)
