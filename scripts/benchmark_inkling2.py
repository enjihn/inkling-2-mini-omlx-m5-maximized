#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Measure maximum-effort Inkling chat requests on an isolated oMLX endpoint."""

import argparse
from bisect import bisect_right
import hashlib
import json
from pathlib import Path
import plistlib
import statistics
import subprocess
import time
from urllib.request import Request, urlopen

from omlx.api.tool_calling import convert_tools_for_template
from transformers import AutoTokenizer

MODEL = "inkling-mini-native"
EFFORT = 0.99
TASKS = {
    "coding": (
        "Each inventory observation below has a record number and quantity.",
        "Write a Python function that reads observations of this form, rejects malformed "
        "records, and returns the IDs of the three largest quantities, breaking ties "
        "by ascending record number. Explain the complexity and include three tests.",
    ),
    "math": (
        "The following is a ledger of observations for an earlier shipment.",
        "For a new batch, choose four distinct numbers from 1 through 12. How many "
        "unordered selections sum to 26? Give the exact count and derive it in two ways.",
    ),
    "conversation": (
        "These are inventory notes from a fictional community center.",
        "Draft a brief, friendly note to volunteers explaining how to record borrowed "
        "supplies and whom to ask if a quantity is unclear. Avoid inventing names.",
    ),
    "tool": (
        "The following lines are old observations and may be stale.",
        "Use the inventory_lookup function to get the current quantity for record 37. "
        "The historical notes are insufficient. Make the tool call now.",
    ),
}
TOOLS = [{
    "type": "function",
    "function": {
        "name": "inventory_lookup",
        "description": "Get the current quantity for an inventory record.",
        "parameters": {
            "type": "object",
            "properties": {"record": {"type": "integer"}},
            "required": ["record"],
        },
    },
}]


def request_for(tokenizer, kind, target, index, max_tokens, temperature=1.0, seed=None):
    intro, task = TASKS[kind]
    records = [
        f"Record {n}: inventory quantity {(29 * n + 7 * index) % 211}.\n"
        for n in range(1, target // 5 + 1)
    ]
    tools = TOOLS if kind == "tool" else None
    template_tools = convert_tools_for_template(tools)

    def prompt(count, padding=""):
        content = f"{intro}\n{''.join(records[:count])}{padding}\n{task}"
        messages = [{"role": "user", "content": content}]
        rendered = tokenizer.apply_chat_template(
            messages, tools=template_tools, reasoning_effort=EFFORT,
            add_generation_prompt=True, tokenize=False,
        )
        count = len(tokenizer.encode(rendered, add_special_tokens=False))
        return messages, rendered, count

    low, high = 0, len(records)
    while low < high:
        mid = (low + high + 1) // 2
        if prompt(mid)[2] <= target:
            low = mid
        else:
            high = mid - 1

    for padding in range(30):
        messages, rendered, count = prompt(low, " note" * padding)
        if count == target:
            break
    else:
        raise ValueError(f"Could not construct the {target}-token {kind} prompt")

    if "Thinking effort level: 0.99" not in rendered:
        raise ValueError("The official template did not render maximum reasoning effort")
    body = {
        "model": MODEL, "messages": messages, "max_tokens": max_tokens,
        "reasoning_effort": EFFORT, "temperature": temperature, "top_p": 1.0,
        "top_k": 0, "min_p": 0.0, "repetition_penalty": 1.0, "stream": True,
        "stream_options": {"include_usage": True},
    }
    if tools:
        body["tools"] = tools
    if seed is not None:
        body["seed"] = seed + index * len(TASKS) + list(TASKS).index(kind)
    return body, hashlib.sha256(rendered.encode()).hexdigest()


def stream_request(url, body, tokenizer):
    started = time.monotonic()
    request = Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    usage, finish, request_id = None, None, None
    answer, reasoning, tool_calls = [], [], []
    first_visible_at = last_visible_at = None
    with urlopen(request, timeout=600) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            data = line[6:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            request_id = event.get("id") or request_id
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                visible_delta = delta.get("content") or ""
                if visible_delta:
                    last_visible_at = time.monotonic()
                    if first_visible_at is None:
                        first_visible_at = last_visible_at
                    answer.append(visible_delta)
                reasoning.append(delta.get("reasoning_content") or "")
                tool_calls.extend(delta.get("tool_calls") or [])
                finish = choice.get("finish_reason") or finish
    if usage is None or finish is None:
        raise RuntimeError("The benchmark stream omitted final usage or finish reason")
    seconds = time.monotonic() - started
    visible = "".join(answer)
    visible_tokens = len(tokenizer.encode(visible, add_special_tokens=False))
    emitted_tok_s = None
    if first_visible_at is not None and last_visible_at > first_visible_at:
        first_tokens = len(tokenizer.encode(answer[0], add_special_tokens=False))
        emitted_tok_s = max(0, visible_tokens - first_tokens) / (last_visible_at - first_visible_at)
    return {
        "usage": usage, "finish_reason": finish, "answer": visible,
        "request_id": request_id,
        "reasoning": "".join(reasoning), "tool_calls": tool_calls,
        "request_seconds": seconds,
        "visible_tok_s": visible_tokens / seconds,
        "visible_emission_tok_s": emitted_tok_s,
    }


def read_request_trace(stream, result, temperature=1.0):
    for line in stream:
        row = json.loads(line)
        if row["request_id"] == result["request_id"]:
            break
    else:
        raise RuntimeError(f"Missing producer trace for {result['request_id']}")
    if not row["effort_0_99_in_prompt"]:
        raise RuntimeError("The server-rendered prompt is missing maximum reasoning effort")
    if row["sampling"] != {
        "temperature": temperature, "top_p": 1.0, "top_k": 0, "min_p": 0.0,
        "repetition_penalty": 1.0,
    }:
        raise RuntimeError(f"Unexpected sampler settings {row['sampling']}")
    if sum(count for _, _, count in row["commits"]) != result["usage"]["completion_tokens"]:
        raise RuntimeError("Producer commit count and API usage disagree")
    if temperature == 0.0 and len(row.get("generated_token_ids", [])) != row["completion_tokens"]:
        raise RuntimeError("Greedy capture requires the full raw token ID sequence")
    return row


def decode_calendar(trace, previous_decode):
    """Put commits on a cumulative decode clock, excluding prefill and TTFT."""
    events = trace["commits"]
    if not events:
        return previous_decode, []
    first_time = trace["first_token"] or events[0][0]
    calendar = [
        (previous_decode + max(0, end - first_time), count)
        for start, end, count in events if end > first_time
    ]
    return previous_decode + max(0, events[-1][1] - first_time), calendar


def window_rate(calendar, start, stop):
    timestamps = [at for at, _ in calendar]
    left, right = bisect_right(timestamps, start), bisect_right(timestamps, stop)
    return sum(count for _, count in calendar[left:right]) / (stop - start)


def mac_counters():
    commands = {
        "power": ["pmset", "-g", "batt"],
        "thermal": ["pmset", "-g", "therm"],
        "swap": ["sysctl", "-n", "vm.swapusage"],
        "vm_stat": ["vm_stat"],
    }
    counters = {
        label: subprocess.run(command, capture_output=True, text=True, check=False).stdout
        for label, command in commands.items()
    }
    gpu = subprocess.run(
        ["ioreg", "-a", "-r", "-c", "AGXAccelerator", "-d", "1"],
        capture_output=True, check=False,
    )
    if gpu.returncode == 0 and gpu.stdout:
        keys = ("Device Utilization %", "Renderer Utilization %", "Alloc system memory")
        stats = [device.get("PerformanceStatistics", {}) for device in plistlib.loads(gpu.stdout)]
        counters["gpu"] = [{key: device[key] for key in keys if key in device} for device in stats]
    return counters


def sustained(args, tokenizer, output, trace_stream, context):
    clock, calendar, index = 0.0, [], 0
    elapsed_start = time.monotonic()
    next_counter = 0
    measure_start = elapsed_start + args.warmup_seconds
    wall_started = None
    while clock < args.sustained_seconds:
        for kind in args.cases:
            body, prompt_hash = request_for(
                tokenizer, kind, context, index, args.max_tokens, seed=args.seed
            )
            warmup = time.monotonic() < measure_start
            if not warmup and wall_started is None:
                wall_started = time.monotonic()
            result = stream_request(args.url, body, tokenizer)
            verify_context(result, kind, context)
            trace = read_request_trace(trace_stream, result)
            record = {
                "settings": args.settings_label, "case": kind, "repeat": index,
                "starting_context": context, "prompt_sha256": prompt_hash,
                "warmup": warmup, "seed": body.get("seed"), **result,
            }
            if not warmup:
                clock, commits = decode_calendar(trace, clock)
                calendar.extend(commits)
                record["decode_elapsed"] = clock
                if clock >= next_counter:
                    record["mac_counters"] = mac_counters()
                    next_counter += 60
            print(json.dumps(record), file=output, flush=True)
            if clock >= args.sustained_seconds:
                break
        index += 1
        print(f"{context} accumulated decode seconds {clock:.1f}", flush=True)
    duration = args.sustained_seconds
    tail_start = max(0, duration - 300)
    print(json.dumps({
        "settings": args.settings_label, "context": context, "decode_seconds": duration,
        "measurement_wall_seconds": time.monotonic() - wall_started,
        "mean_tok_s": window_rate(calendar, 0, duration),
        "final_five_minute_tok_s": window_rate(calendar, tail_start, duration),
        "minute_tok_s": [
            window_rate(calendar, start, min(start + 60, duration))
            for start in range(0, duration, 60)
        ],
    }), file=output, flush=True)


def verify_context(result, kind, target):
    usage = result["usage"]
    if usage["prompt_tokens"] != target:
        raise ValueError(
            f"{kind}: endpoint confirmed {usage['prompt_tokens']} prompt tokens, expected {target}"
        )
    if usage.get("prompt_tokens_details", {}).get("cached_tokens", 0):
        raise ValueError(f"{kind}: benchmark unexpectedly reused a prompt prefix")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-directory", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:18082/v1/chat/completions")
    parser.add_argument("--contexts", nargs="+", type=int, default=[1024, 4096, 8192, 16384, 32768, 65536])
    parser.add_argument("--cases", nargs="+", choices=tuple(TASKS), default=list(TASKS))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--settings-label", required=True)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--request-trace", type=Path)
    parser.add_argument("--sustained-seconds", type=int, default=0)
    parser.add_argument("--warmup-seconds", type=int, default=300)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--seed", type=int, help="Base seed for paired diagnostic runs")
    args = parser.parse_args()
    if args.sustained_seconds and not args.request_trace:
        parser.error("Sustained measurements require --request-trace")
    if args.greedy and (not args.request_trace or args.sustained_seconds):
        parser.error("Greedy capture requires --request-trace and a finite request count")
    tokenizer = AutoTokenizer.from_pretrained(args.model_directory, local_files_only=True)
    trace_stream = args.request_trace.open() if args.request_trace else None
    with args.output.open("x") as out:
        for target in args.contexts:
            if args.sustained_seconds:
                sustained(args, tokenizer, out, trace_stream, target)
                continue
            rates = []
            for index in range(args.repeats):
                for kind in args.cases:
                    temperature = 0.0 if args.greedy else 1.0
                    body, prompt_hash = request_for(
                        tokenizer, kind, target, index, args.max_tokens, temperature, args.seed
                    )
                    result = stream_request(args.url, body, tokenizer)
                    usage = result["usage"]
                    record = {
                        "settings": args.settings_label, "case": kind, "repeat": index,
                        "starting_context": target, "prompt_sha256": prompt_hash,
                        "seed": body.get("seed"), **result,
                    }
                    verify_context(result, kind, target)
                    if trace_stream:
                        trace = read_request_trace(trace_stream, result, temperature)
                        record["prefill_chunks"] = trace.get("prefill_chunks", [])
                        if args.greedy:
                            record["generated_token_ids"] = trace["generated_token_ids"]
                    print(json.dumps(record), file=out, flush=True)
                    rate = usage.get("generation_tokens_per_second")
                    if rate is not None:
                        rates.append(rate)
                    print(f"{target} {kind} {rate} tok/s ({usage['completion_tokens']} tokens)", flush=True)
            if rates:
                print(f"{target} median {statistics.median(rates):.2f} tok/s", flush=True)


if __name__ == "__main__":
    main()
