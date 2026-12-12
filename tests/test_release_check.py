"""tools/release_check.py: a tree whose published docs still hold a placeholder fails the release check; a clean one
passes. Needs no GPU. (The repository itself is not checked here: a branch may hold a placeholder until the numbers
come; the check is the release's last step, on the tree to be pushed.)"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(ROOT, "tools", "release_check.py")


def _tree(tmp_path, readme):
    (tmp_path / "docs").mkdir()
    (tmp_path / "README.md").write_text(readme, encoding="utf-8")
    (tmp_path / "CHANGELOG.md").write_text("# Changelog\n", encoding="utf-8")
    (tmp_path / "docs" / "a.md").write_text("A page.\n", encoding="utf-8")
    return tmp_path


def _run(root):
    return subprocess.run([sys.executable, TOOL, str(root)], capture_output=True, text=True)


def test_a_placeholder_fails_the_release_check(tmp_path):
    root = _tree(tmp_path, "# x\n\n**PLACEHOLDER, not for release: the table goes here.**\n")
    r = _run(root)
    assert r.returncode == 1 and "README.md:3: PLACEHOLDER left" in r.stdout and "FAIL" in r.stdout, r.stdout


def test_a_placeholder_in_the_docs_fails_too(tmp_path):
    root = _tree(tmp_path, "# x\n")
    (root / "docs" / "a.md").write_text("<!-- PLACEHOLDER-0.2.0-BIG-CARDS -->\n", encoding="utf-8")
    r = _run(root)
    assert r.returncode == 1 and "a.md:1" in r.stdout, r.stdout


def test_a_clean_tree_passes(tmp_path):
    r = _run(_tree(tmp_path, "# x\n\nNumbers.\n"))
    assert r.returncode == 0 and r.stdout.rstrip().endswith("PASS"), r.stdout


def test_the_placeholder_in_this_tree_is_found():
    """While the release branch holds its marked placeholder, the check names it (and would fail a public push)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("release_check", TOOL)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    hits = m.placeholders(ROOT)
    readme = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
    assert any(h[0] == "README.md" for h in hits) == (m.WORD in readme)


def test_only_the_readme_may_hold_the_placeholder():
    """The release's one marked placeholder is the README's: a docs page or the changelog that names the word (a
    reference row describing the check, say) would fail every release check."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("release_check", TOOL)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert [h for h in m.placeholders(ROOT) if h[0] != "README.md"] == []
