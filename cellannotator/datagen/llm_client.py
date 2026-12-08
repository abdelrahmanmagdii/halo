"""Baseten chat completions with a durable reservation and response cache."""

import fcntl
import hashlib
import http.client
import json
import os
import random
import time
import urllib.error
import urllib.request
from collections import Counter
from contextlib import contextmanager
from decimal import Decimal
from email.utils import parsedate_to_datetime
from pathlib import Path
from threading import Lock

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
JUDGE_MODEL = "openai/gpt-oss-120b"
URL = "https://inference.baseten.co/v1/chat/completions"
# Ledger units of $0.0000001, using Baseten's public uncached rates.
INPUT_RATE, OUTPUT_RATE = 3, 12
UNITS_PER_DOLLAR = 10_000_000
CACHED_INPUT_RATE = Decimal("0.007") / 1_000_000
MODEL_RATES = {MODEL: (INPUT_RATE, OUTPUT_RATE, CACHED_INPUT_RATE), JUDGE_MODEL: (1, 5, None)}
RETRY_HTTP = {429, *range(500, 600)}


class SpendLimit(RuntimeError):
    pass


class APIError(RuntimeError):
    pass


class TemporaryAPIError(APIError):
    pass


def baseten_key(env_file):
    if os.getenv("BASETEN_API_KEY"):
        return os.environ["BASETEN_API_KEY"]
    for path in env_file:
        if not path.is_file():
            continue
        for line in path.read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip().removeprefix("export ").strip() == "BASETEN_API_KEY":
                key = value.strip().strip("\"'")
                if key:
                    return key
    raise APIError("Set BASETEN_API_KEY in the environment or .env")


def retry_after(headers):
    value = headers.get("Retry-After") if headers else None
    if not value:
        return 0
    try:
        return max(0, int(value))
    except ValueError:
        try:
            return max(0, parsedate_to_datetime(value).timestamp() - time.time())
        except (ValueError, TypeError, OverflowError):
            return 0


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class BasetenClient:
    """Share a ledger across workers, reserving each attempt before network I/O."""

    def __init__(
        self,
        path,
        *,
        env_files=(),
        cap_usd="1.00",
        full=False,
        transport=None,
        attempts=3,
        timeout=20,
        pause=time.sleep,
        request_interval=0,
        reuse=None,
    ):
        cap = Decimal(str(cap_usd))
        maximum = Decimal("20.00" if full else "1.00")
        if not cap.is_finite() or not 0 < cap <= maximum:
            raise ValueError(f"cap_usd must be positive and at most ${maximum}")
        if attempts < 1:
            raise ValueError("attempts must be positive")
        self.cap = int(cap * UNITS_PER_DOLLAR)
        self.path = Path(path)
        self.attempts, self.timeout, self.pause = attempts, timeout, pause
        self.key = baseten_key(env_files) if transport is None else None
        self.transport = transport if transport is not None else self._post
        self.request_interval = request_interval
        self._next_request = 0
        self._gate = Lock()
        self._lock = Lock()
        self._offset = self._sequence = self._spent = 0
        self._charges, self._cached = {}, {}
        self._invalid = False
        self._imported = {}
        self._reused = set()
        self._local_hits = Counter()
        if reuse and reuse.exists():
            with reuse.open("rb") as handle:
                fcntl.flock(handle, fcntl.LOCK_SH)
                for line in handle:
                    if not line.endswith(b"\n"):
                        break
                    event = json.loads(line)
                    if "response" in event:
                        self._imported[(event["item_id"], event["signature"])] = event["response"]

    def _post(self, body):
        request = urllib.request.Request(
            URL,
            data=json.dumps(body).encode(),
            method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"},
        )
        opener = urllib.request.build_opener(NoRedirect())
        with opener.open(request, timeout=self.timeout) as result:
            return json.load(result)

    @contextmanager
    def _ledger(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self.path.open("a+b") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            if handle.tell() < self._offset:
                raise APIError("spend ledger was truncated while the client was active")
            handle.seek(self._offset)
            while line := handle.readline():
                if not line.endswith(b"\n"):
                    # Only an incomplete final write can be removed safely.
                    handle.truncate(self._offset)
                    break
                self._apply(json.loads(line), handle.tell())
            yield handle

    def _apply(self, event, offset):
        attempt = event["attempt"]
        prior = self._charges.get(attempt)
        self._spent += event["units"] - (prior["units"] if prior else 0)
        self._charges[attempt] = event
        if "response" in event:
            self._cached[event["item_id"]] = event
        if event["kind"] == "invalid_usage":
            self._invalid = True
        self._sequence += 1
        self._offset = offset

    def _append(self, handle, event):
        handle.seek(0, os.SEEK_END)
        handle.write(json.dumps(event, separators=(",", ":")).encode() + b"\n")
        handle.flush()
        os.fsync(handle.fileno())
        self._apply(event, handle.tell())

    def stats(self, item_ids=None, *, model=None):
        with self._ledger():
            charges = [
                event for event in self._charges.values() if model is None or event.get("model", MODEL) == model
            ]
            model_calls = len({event["item_id"] for event in charges})
            stats = {
                "spent_upper_usd": sum(event["units"] for event in charges) / UNITS_PER_DOLLAR,
                "attempts": len(charges),
                "model_calls": model_calls,
                "transport_retries": len(charges) - model_calls,
                "responses": sum("response" in event for event in charges),
                "imported_cache_hits": len(self._reused),
                "local_cache_hits": sum(self._local_hits.values()) if model is None else self._local_hits[model],
            }
        observed = Decimal(0)
        prompt = completion = 0
        for event in charges:
            if "response" in event:
                reply = event["response"]
                prompt += reply["prompt_tokens"]
                completion += reply["completion_tokens"]
                cached = reply.get("cached_prompt_tokens", 0)
                input_rate, _, cache_rate = MODEL_RATES[event.get("model", MODEL)]
                observed += Decimal(event["units"]) / UNITS_PER_DOLLAR
                if cache_rate is not None:
                    observed += cached * (cache_rate - Decimal(input_rate) / UNITS_PER_DOLLAR)
        stats["prompt_tokens"] = prompt
        stats["completion_tokens"] = completion
        stats["api_usage_usd"] = float(observed)
        stats["unreconciled_attempts"] = sum("response" not in event for event in charges)
        if item_ids is not None:
            stats["sample_usd"] = (
                sum(event["units"] for event in charges if event["item_id"].split(":", 1)[0] in item_ids)
                / UNITS_PER_DOLLAR
            )
        return stats

    def _pace(self):
        if not self.request_interval:
            return
        while True:
            with self._gate:
                now = time.monotonic()
                delay = self._next_request - now
                if delay <= 0:
                    self._next_request = now + self.request_interval
                    return
            self.pause(delay)

    def complete(self, item_id, messages, *, max_tokens, model=MODEL):
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("max_tokens must be an explicit positive integer")
        roles = [message["role"] for message in messages]
        if roles not in (["user"], ["system", "user"]):
            raise ValueError("teacher requests must be text-only with one user prompt")
        # Reserve UTF-8 bytes plus fixed text-only framing for the input and the
        # entire output limit. Ambiguous failures retain their full reservation.
        prompt_bound = 512 + sum(len(message["content"].encode()) for message in messages)
        input_rate, output_rate, _ = MODEL_RATES[model]
        reserved = prompt_bound * input_rate + max_tokens * output_rate
        body = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }
        if model == MODEL:
            body["chat_template_kwargs"] = {"thinking": False}
        signature = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        locks = self.path.parent / (self.path.name + ".locks")
        locks.mkdir(parents=True, exist_ok=True)
        bucket = int(hashlib.sha256(item_id.encode()).hexdigest()[:2], 16)
        with (locks / f"{bucket:02x}").open("ab") as item_lock:
            fcntl.flock(item_lock, fcntl.LOCK_EX)
            with self._ledger():
                local = self._cached.get(item_id)
                if local:
                    if local["signature"] != signature:
                        raise APIError("cached item request changed; use a separate ledger")
                    self._local_hits[model] += 1
                    return local["response"]
                inherited = self._imported.get((item_id, signature))
                if inherited is not None:
                    self._reused.add(item_id)
                    return inherited
            return self._request(item_id, signature, body, prompt_bound, reserved)

    def _request(self, item_id, signature, body, prompt_bound, reserved):
        for attempt in range(self.attempts):
            self._pace()
            with self._ledger() as handle:
                if self._invalid:
                    raise APIError("provider usage exceeded the reserved bounds; ledger is halted")
                if self._spent + reserved > self.cap:
                    raise SpendLimit("Baseten spend cap reached before the next request")
                event = {"item_id": item_id, "signature": signature, "attempt": self._sequence, "model": body["model"]}
                self._append(handle, {**event, "kind": "reserved", "units": reserved})
            delay = 2**attempt + random.random()
            try:
                response = self.transport(body)
            except urllib.error.HTTPError as exc:
                reason = f"Baseten HTTP {exc.code}"
                if exc.code not in RETRY_HTTP:
                    raise APIError(reason) from None
                delay = max(delay, retry_after(exc.headers))
                if exc.code == 429:
                    with self._gate:
                        self._next_request = max(self._next_request, time.monotonic() + delay)
            except (urllib.error.URLError, TimeoutError, http.client.HTTPException, ConnectionError):
                reason = "Baseten transport failure"
            except (ValueError, UnicodeError):
                raise APIError("Baseten returned malformed response JSON") from None
            else:
                return self._settle(response, event, body["max_tokens"], prompt_bound, reserved)
            if attempt + 1 < self.attempts:
                self.pause(delay)
        raise TemporaryAPIError(reason) from None

    def _settle(self, response, event, max_tokens, prompt_bound, reserved):
        try:
            usage = response["usage"]
            prompt, completion = usage["prompt_tokens"], usage["completion_tokens"]
            if type(prompt) is not int or type(completion) is not int:
                raise ValueError
            if not 0 <= prompt <= prompt_bound or not 0 <= completion <= max_tokens:
                raise ValueError
        except (ValueError, KeyError, TypeError):
            with self._ledger() as handle:
                self._append(handle, {**event, "kind": "invalid_usage", "units": reserved})
            raise APIError("Baseten response has missing or out-of-bounds usage") from None
        details = usage.get("prompt_tokens_details")
        cached = details.get("cached_tokens", 0) if isinstance(details, dict) else 0
        if type(cached) is not int or not 0 <= cached <= prompt:
            cached = 0
        try:
            choice = response["choices"][0]
            content = choice["message"]["content"]
            if content is not None and not isinstance(content, str):
                raise TypeError
            content = content.replace(self.key, "[redacted]") if self.key and content else content
            finish = choice["finish_reason"]
            if finish not in {"stop", "length", "content_filter", "tool_calls"}:
                finish = "unknown"
        except (KeyError, IndexError, TypeError):
            raise APIError("Baseten returned a malformed completion") from None
        result = {
            "content": content,
            "finish_reason": finish,
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "cached_prompt_tokens": cached,
        }
        input_rate, output_rate, _ = MODEL_RATES[event["model"]]
        units = prompt * input_rate + completion * output_rate
        with self._ledger() as handle:
            self._append(handle, {**event, "kind": "completed", "units": units, "response": result})
        return result
