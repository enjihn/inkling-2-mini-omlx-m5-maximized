"""Write a measured long-context chat request to stdout."""

import argparse
import json
import sys

FILLER = "Archived background observation: routine checks completed and no change was requested.\n"
CASES = {
    "retrieval": (
        18716,
        23,
        (
            "Parcel 0341 has seal 569467.",
            "Parcel 2713 has seal 215769.",
            "Parcel 8420 has seal 730195.",
        ),
        "Return the seal numbers of parcels 0341, 2713 and 8420 in that order "
        "as a JSON array of integers. Return only the JSON array.",
    ),
    "coding": (
        18714,
        24,
        (
            "Order eligibility rule one: status must equal the string ready.",
            "Order eligibility rule two: quantity must be at least 5.",
            "Order eligibility rule three: zone must not equal the string restricted.",
        ),
        "Write Python function qualify_orders(orders). Each order is a dictionary "
        "with id, status, quantity, and zone. Return a sorted list of ids satisfying "
        "all three eligibility rules. Return only Python code in a fenced code block.",
    ),
}
# The suffix is the total rendered input length with the pinned chat template.
CASES["retrieval-262401"] = (18735, 14, *CASES["retrieval"][2:])
CASES["retrieval-65536"] = (4673, 17, *CASES["retrieval"][2:])
CASES["retrieval-98303"] = (7013, 24, *CASES["retrieval"][2:])
CASES["retrieval-261633"] = (18680, 16, *CASES["retrieval"][2:])
CASES["structured-131097"] = (
    9356,
    17,
    (
        "The agency's depot is named Westhaven.",
        "The agency uses electric forklifts.",
        "The delivery target is 18 hours.",
    ),
    'Return only one JSON object with keys "depot", "equipment", and "target_hours", '
    "using the agency facts. Use an integer for target_hours.",
)


CASES["structured-24577"] = (1747, 23, *CASES["structured-131097"][2:])

CASES["structured-73728"] = (5258, 20, *CASES["structured-131097"][2:])
CASES["structured-73729"] = (5258, 21, *CASES["structured-131097"][2:])
CASES["retrieval-81920"] = (5843, 21, *CASES["retrieval"][2:])

def request(task, model):
    lines, padding, facts, question = CASES[task]
    text = ["Read this archive and answer the request at the end.\n"]
    previous = 0
    for fraction, fact in zip((1, 4, 7), facts):
        position = fraction * lines // 8
        text.extend((FILLER * (position - previous), fact, "\n"))
        previous = position
    text.extend((FILLER * (lines - previous), " note" * padding, "\nRequest: ", question))
    return {
        "model": model,
        "messages": [{"role": "user", "content": "".join(text)}],
        "reasoning_effort": 0.99,
        "chat_template_kwargs": {"reasoning_effort": 0.99},
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 0,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
        "seed": 20261205,
        "max_tokens": 8192,
        "stream": True,
        "stream_options": {"include_usage": True},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=CASES)
    parser.add_argument("--model", default="inkling-mini-native")
    args = parser.parse_args()
    json.dump(request(args.task, args.model), sys.stdout)
    sys.stdout.write("\n")
