"""Final feature check: one PASS/FAIL line per item. No LLM, no network.

Run: PYTHONPATH=eval:. python eval/final_check.py
"""
import glob
import re
import subprocess
import sys
from pathlib import Path

rows = []


def add(name, ok, detail=""):
    rows.append((name, bool(ok), detail))


def run(cmd, env_extra=None):
    import os
    env = {**os.environ, **(env_extra or {})}
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, env=env)
    return p.returncode, (p.stdout + p.stderr).strip().splitlines()


rc, out = run("python -m pytest tests -q")
add("all unit tests pass", rc == 0, out[-1] if out else "")

for g in sorted(glob.glob("eval/check_*gate.py")):
    rc, out = run(f"python {g}", {"PYTHONPATH": "eval:."})
    add(f"gate {Path(g).name}", rc == 0, out[-1] if out else "")

trust = Path("agentic_rag/trust.py").read_text(encoding="utf-8")
add("low-confidence refusal is OFF by default", 'os.getenv("LOW_CONFIDENCE_REFUSAL", "false")' in trust)

cache_hits = [p for p in glob.glob("agentic_rag/*.py") if "SEMANTIC_CACHE" in Path(p).read_text(encoding="utf-8")]
cache_ok = any(re.search(r'SEMANTIC_CACHE[A-Z_]*", ?"(false|0|off)"', Path(p).read_text(encoding="utf-8")) for p in cache_hits)
add("semantic cache is OFF by default", cache_ok, ", ".join(cache_hits) or "flag not found")

req = Path("requirements.txt").read_text(encoding="utf-8").lower()
for pkg in ("faster-whisper", "av=="):
    add(f"requirements.txt has {pkg}", pkg in req)

rc, out = run("git ls-files")
tracked = out
add(".env is not tracked", ".env" not in tracked)
secret = re.compile(r"(gsk_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,})")
leaks = []
for f in tracked:
    try:
        if secret.search(Path(f).read_text(encoding="utf-8", errors="ignore")):
            leaks.append(f)
    except Exception:
        pass
add("no API key pattern in tracked files", not leaks, ", ".join(leaks))
add("report exists", Path("eval/results/REPORT.md").exists())
add("CI workflow exists", Path(".github/workflows/ci.yml").exists())
rc, out = run("git status --short")
add("working tree is clean", not out, f"{len(out)} changed files")

width = max(len(n) for n, _, _ in rows)
for n, ok, d in rows:
    print(("PASS " if ok else "FAIL ") + n.ljust(width) + (f"  {d}" if d else ""))
print(f"{sum(1 for _, ok, _ in rows if ok)}/{len(rows)} final checks passed")
sys.exit(0 if all(ok for _, ok, _ in rows) else 1)
