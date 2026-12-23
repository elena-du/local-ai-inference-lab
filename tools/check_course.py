"""Check the course for broken structure before publishing an update.

    python tools/check_course.py

Fails (exit 1) on:
  - relative links in README.md or lessons/ that do not resolve;
  - bare "Lesson N" references outside code blocks (link them instead);
  - a lesson link whose label number does not match its target file;
  - a lesson title number that does not match its file name;
  - a "You are ready for ..." pointer that is not the next lesson in order;
  - a lesson missing a required section;
  - text damaged by encoding (mojibake).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LESSONS = ROOT / "lessons"
REQUIRED = ["> **Builds on:**", "**You are here**", "The key idea of this lesson is:", "## Goals", "## Completion check"]
MOJIBAKE = re.compile("\u00e2\u20ac|\u00e2\u2020|\u00c3[\u0080-\u00bf]|\u00c2[\u00a0-\u00bf]")
LINK = re.compile(r"\[([^\]]*)\]\(([^)\s]+)\)")
BARE = re.compile(r"(?<!\[)\b[Ll]essons? (\d+)\b(?!\]|\s*[-\u2013]\s*\d)")
READY = re.compile(r"You are ready for \[([^\]]+)\]\(([^)]+)\)")


def lesson_files() -> list[Path]:
    return sorted(p for p in LESSONS.glob("[0-9][0-9]_*.md"))


def prose(text: str) -> str:
    """Text with fenced code blocks blanked out, keeping line numbers."""
    return re.sub(r"```.*?```", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)


def check() -> list[str]:
    errors: list[str] = []
    docs = [ROOT / "README.md", *sorted(LESSONS.rglob("*.md"))]
    order = [p.name for p in lesson_files()]

    for doc in docs:
        rel = doc.relative_to(ROOT)
        raw = doc.read_bytes().decode("utf-8")
        text = prose(raw)
        for n, line in enumerate(text.splitlines(), 1):
            for label, target in LINK.findall(line):
                if re.match(r"^(https?:|mailto:|#)", target):
                    continue
                path = (doc.parent / target.split("#")[0]).resolve()
                if not path.exists():
                    errors.append(f"{rel}:{n}: broken link -> {target}")
                    continue
                number = re.fullmatch(r"(?:Lessons? )?(\d+)", label.strip())
                prefix = re.match(r"(\d\d)_", path.name)
                if number and prefix and int(number.group(1)) != int(prefix.group(1)):
                    errors.append(f"{rel}:{n}: link label '{label}' points to {path.name}")
            without_links = LINK.sub(lambda m: "x" * len(m.group(0)), line)
            for m in BARE.finditer(without_links):
                errors.append(f"{rel}:{n}: bare reference '{m.group(0)}' (link it)")
        for n, line in enumerate(raw.splitlines(), 1):
            if MOJIBAKE.search(line):
                errors.append(f"{rel}:{n}: encoding damage: {line.strip()[:60]}")

    for i, path in enumerate(lesson_files()):
        rel = path.relative_to(ROOT)
        text = path.read_bytes().decode("utf-8")
        title = re.match(r"# (\d\d) - ", text)
        if not title or title.group(1) != path.name[:2]:
            errors.append(f"{rel}: title number does not match file name")
        if path.name.startswith(("00_", "99_")):
            continue
        for section in REQUIRED:
            if section not in text:
                errors.append(f"{rel}: missing '{section}'")
        ready = READY.search(text)
        expected = order[i + 1] if i + 1 < len(order) else None
        if ready and expected and Path(ready.group(2)).name != expected:
            errors.append(f"{rel}: 'ready for' points to {ready.group(2)}, expected {expected}")
    return errors


def main() -> int:
    errors = check()
    for error in errors:
        print(error)
    count = len(lesson_files())
    print(f"{len(errors)} problem(s) in {count} lesson files." if errors else f"Course OK: {count} lesson files checked.")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
