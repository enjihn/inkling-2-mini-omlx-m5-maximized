"""A large number of repeated captures cannot qualify a greedy corpus."""

import json
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("second_digest", ["a" * 64, "b" * 64])
def test_greedy_minimum_counts_distinct_rendered_prompts(tmp_path, second_digest):
    receipt = tmp_path / "receipts.jsonl"
    common = {
        "starting_context": 4096,
        "case": "coding",
        "usage": {"completion_tokens": 2},
        "generated_token_ids": [21, 9],
        "finish_reason": "stop",
    }
    rows = [
        {**common, "repeat": 0, "prompt_sha256": "a" * 64},
        {**common, "repeat": 1, "prompt_sha256": second_digest},
    ]
    receipt.write_text("".join(json.dumps(row) + "\n" for row in rows))
    cli = Path(__file__).resolve().parents[1] / "scripts" / "compare_inkling2_greedy.py"

    checked = subprocess.run(
        [sys.executable, str(cli), "--minimum-cases", "2", str(receipt), str(receipt)],
        capture_output=True, text=True, check=False,
    )

    if second_digest == rows[0]["prompt_sha256"]:
        assert checked.returncode != 0
        assert "Only 1 of 2 required distinct rendered prompts" in checked.stderr
    else:
        assert checked.returncode == 0, checked.stderr
        assert json.loads(checked.stdout)["distinct_prompts"] == 2
