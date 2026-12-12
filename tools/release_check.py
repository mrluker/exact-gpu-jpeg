"""The checks a tree must pass before it is pushed anywhere public (the release's last step; the squashed tree).

usage: python tools/release_check.py [root]

1. No placeholder left in what is published: README.md, CHANGELOG.md and docs/ (Markdown) must not contain the word
   PLACEHOLDER (in capitals): a section waiting for numbers says so with it, and is filled in before a release.
2. tools/privacy_scan.py on the same root: 0 hits.

Prints every hit as path:line: text, then PASS or FAIL; exits 1 on any hit.
"""
import glob
import os
import subprocess
import sys

WORD = "PLACEHOLDER"


def placeholders(root):
    """[(path relative to root, line number, the line)] of every line with WORD in the published Markdown."""
    files = [os.path.join(root, "README.md"), os.path.join(root, "CHANGELOG.md")]
    files += sorted(glob.glob(os.path.join(root, "docs", "**", "*.md"), recursive=True))
    hits = []
    for p in files:
        if not os.path.isfile(p):
            continue
        with open(p, encoding="utf-8", errors="replace") as f:
            for n, line in enumerate(f, 1):
                if WORD in line:
                    hits.append((os.path.relpath(p, root), n, line.strip()))
    return hits


def main(argv):
    root = os.path.abspath(argv[1] if len(argv) > 1 else os.path.join(os.path.dirname(__file__), ".."))
    bad = 0
    for path, n, line in placeholders(root):
        print(f"{path}:{n}: {WORD} left: {line[:160]}")
        bad += 1
    scan = os.path.join(os.path.dirname(os.path.abspath(__file__)), "privacy_scan.py")
    r = subprocess.run([sys.executable, scan, root], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout.rstrip())
        print("privacy_scan: hits (above)")
        bad += 1
    else:
        print("privacy_scan: 0 hits")
    print("FAIL" if bad else "PASS")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
