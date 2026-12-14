import json
from pathlib import Path


def get_samples():
    path = Path(__file__).with_name("samples.jsonl")
    samples = []

    with path.open(encoding="utf-8") as file:
        for line in file:
            sample = json.loads(line)
            samples.append(sample)

    return samples