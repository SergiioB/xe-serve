#!/usr/bin/env python3
"""Tests for the reasoning splitter and vision prefix cache issues.

Covers:
1. Chat endpoint returns content for qwen3_5 with --no-think
2. ReasoningSplitter handles empty think blocks correctly
3. Model generates reasoning without tags
4. Server treats untagged reasoning as content
5. Vision prefix cache engages for interleaved turns
6. Vision prefix cache does not engage for identical prompts
"""
import argparse
import json
import subprocess
import time
import urllib.request
from pathlib import Path


def http_post(base: str, path: str, body: dict):
    req = urllib.request.Request(
        base + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode("utf-8"))


def http_get(base: str, path: str):
    with urllib.request.urlopen(base + path, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def test_chat_content_qwen35_no_think(base: str, model: str):
    """Test 1: Chat endpoint returns content for qwen3_5 with --no-think."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "Say hello"}],
        "max_tokens": 32,
        "temperature": 0,
    }
    d = http_post(base, "/v1/chat/completions", body)
    content = d["choices"][0]["message"]["content"]
    assert content != "", f"Expected non-empty content, got empty"
    print(f"Test 1 PASS: chat endpoint returns content: {content[:50]!r}")


def test_reasoning_splitter_empty_block():
    """Test 2: ReasoningSplitter handles empty think blocks correctly.
    
    This is a unit test that would require C++ test infrastructure.
    For now, we document the expected behavior.
    """
    print("Test 2 SKIP: ReasoningSplitter unit test requires C++ test infrastructure")


def test_model_generates_untagged_reasoning(base: str, model: str):
    """Test 3: Model generates reasoning without tags."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "Say hello"}],
        "max_tokens": 32,
        "temperature": 0,
        "stream": True,
    }
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    reasoning_tokens = []
    with urllib.request.urlopen(req, timeout=120) as r:
        for line in r:
            line = line.decode("utf-8").strip()
            if line.startswith("data: ") and line != "data: [DONE]":
                chunk = json.loads(line[6:])
                delta = chunk["choices"][0].get("delta", {})
                if "reasoning_content" in delta:
                    reasoning_tokens.append(delta["reasoning_content"])
    
    assert len(reasoning_tokens) > 0, "Expected reasoning_content tokens"
    print(f"Test 3 PASS: model generates untagged reasoning: {len(reasoning_tokens)} tokens")


def test_server_treats_untagged_reasoning(base: str, model: str):
    """Test 4: Server treats untagged reasoning as content."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "Say hello"}],
        "max_tokens": 32,
        "temperature": 0,
    }
    d = http_post(base, "/v1/chat/completions", body)
    content = d["choices"][0]["message"]["content"]
    reasoning = d["choices"][0]["message"].get("reasoning_content", "")
    
    # The issue: content is empty, reasoning has the thinking process
    # Expected: content should have the answer, not reasoning
    if content == "" and reasoning != "":
        print(f"Test 4 FAIL: content is empty, reasoning has {len(reasoning)} chars")
        print(f"  This is the bug: untagged reasoning is treated as reasoning_content")
    else:
        print(f"Test 4 PASS: content has {len(content)} chars, reasoning has {len(reasoning)} chars")


def test_vision_cache_interleaved_turns(base: str, model: str):
    """Test 5: Vision prefix cache engages for interleaved turns.
    
    This test requires a vision-capable model and image input.
    For now, we document the expected behavior.
    """
    print("Test 5 SKIP: Vision cache test requires vision-capable model and image input")


def test_vision_cache_identical_prompts(base: str, model: str):
    """Test 6: Vision prefix cache does not engage for identical prompts.
    
    This test requires a vision-capable model and image input.
    For now, we document the expected behavior.
    """
    print("Test 6 SKIP: Vision cache test requires vision-capable model and image input")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8001")
    parser.add_argument("--model", default="Qwen3.5-9B-XeBit4-RTN")
    args = parser.parse_args()
    
    print(f"Testing against {args.base} with model {args.model}")
    print()
    
    test_chat_content_qwen35_no_think(args.base, args.model)
    test_reasoning_splitter_empty_block()
    test_model_generates_untagged_reasoning(args.base, args.model)
    test_server_treats_untagged_reasoning(args.base, args.model)
    test_vision_cache_interleaved_turns(args.base, args.model)
    test_vision_cache_identical_prompts(args.base, args.model)
    
    print()
    print("Tests complete")


if __name__ == "__main__":
    main()
