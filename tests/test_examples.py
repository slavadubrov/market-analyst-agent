"""The README and a figure use the numbers of ``examples/compare_modes.json``."""

import json
import runpy
from pathlib import Path

EXAMPLE = Path(__file__).parents[1] / "examples" / "compare_modes.py"


def test_published_token_counts_still_describe_the_same_calls():
    example = runpy.run_path(str(EXAMPLE))
    published = json.loads(EXAMPLE.with_suffix(".json").read_text())

    def shape(calls):
        """The name of each call, and the parts that it reads at all."""
        return [(call["call"], [part for part in example["PARTS"] if call[part]]) for call in calls]

    for mode, question in example["QUESTIONS"].items():
        assert shape(example["measure"](question, len)) == shape(published[mode])
