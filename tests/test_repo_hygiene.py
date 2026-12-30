import subprocess
import os

def test_hygiene():
    out = subprocess.run(["git", "ls-files"], capture_output=True, text=True, cwd=os.path.dirname(os.path.dirname(__file__)))
    files = [f for f in out.stdout.splitlines() if f and f != "tests/test_repo_hygiene.py"]
    banned_strings = ["api_key", "password", "secret"]
    banned_paths = ["/home/", "/mnt/", "C:\\"]
    for f in files:
        if f.startswith("results/"):
            continue
        if f.startswith("docs/audit-") and f.endswith(".md"):
            continue
        if f.endswith(".csv") and not f.startswith("examples/sample-data/"):
            raise AssertionError(f"tracked csv: {f}")
        full = os.path.join(os.path.dirname(os.path.dirname(__file__)), f)
        try:
            with open(full, "rb") as fh:
                data = fh.read().decode("utf-8", errors="ignore")
        except Exception:
            continue
        for s in banned_strings:
            assert s not in data, f"{s} in {f}"
        for p in banned_paths:
            assert p not in data, f"{p} in {f}"


def _root():
    return os.path.dirname(os.path.dirname(__file__))


def test_no_pandas_runtime_dependency():
    import tomllib

    with open(os.path.join(_root(), "pyproject.toml"), "rb") as fh:
        data = tomllib.load(fh)
    deps = data["project"]["dependencies"]
    assert not any(d.lower().startswith("pandas") for d in deps), deps
    with open(os.path.join(_root(), "constraints-ci.txt")) as fh:
        constraints = fh.read()
    assert "pandas" not in constraints


def test_readme_documents_public_exports():
    import parapix

    with open(os.path.join(_root(), "README.md")) as fh:
        readme = fh.read()
    missing = [n for n in parapix.__all__ if n != "__version__" and n not in readme]
    assert missing == [], missing
