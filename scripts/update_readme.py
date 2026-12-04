#!/usr/bin/env python3
"""Replace README.md result placeholders with real measured markdown outputs."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

SECTIONS: tuple[tuple[str, Path], ...] = (
    ("EVAL_TABLE", Path("results/eval_results.md")),
    ("LOADTEST_TABLE", Path("results/loadtest_results.md")),
    ("MACHINE", Path("results/machine.md")),
)


def replace_section(readme_text: str, marker: str, content: str) -> str:
    begin_tag = f"<!-- {marker}:BEGIN -->"
    end_tag = f"<!-- {marker}:END -->"
    literal_tag = f"<!-- {marker} -->"
    wrapped = f"{begin_tag}\n{content.strip()}\n{end_tag}"

    pattern = re.compile(
        rf"{re.escape(begin_tag)}.*?{re.escape(end_tag)}",
        flags=re.DOTALL,
    )
    if pattern.search(readme_text):
        return pattern.sub(lambda _m: wrapped, readme_text, count=1)
    if literal_tag in readme_text:
        return readme_text.replace(literal_tag, wrapped, 1)
    raise ValueError(f"Placeholder {literal_tag!r} not found in README.md")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inject results/*.md tables into README.md.")
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    args = parser.parse_args()

    text = args.readme.read_text(encoding="utf-8")
    updated = False
    for marker, result_path in SECTIONS:
        if not result_path.exists():
            print(f"[SKIP] {result_path} does not exist yet")
            continue
        section_content = result_path.read_text(encoding="utf-8")
        text = replace_section(text, marker, section_content)
        updated = True
        print(f"[OK]   Updated {marker} from {result_path}")

    if updated:
        args.readme.write_text(text, encoding="utf-8")
        print(f"Updated {args.readme}")


if __name__ == "__main__":
    main()
