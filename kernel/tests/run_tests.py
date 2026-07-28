"""Dependency-free test runner for the reference kernel."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


def main() -> int:
    path = Path(__file__).with_name("test_kernel.py")
    spec = importlib.util.spec_from_file_location("test_kernel", path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    failures = []
    for name in sorted(n for n in vars(module) if n.startswith("test_")):
        try:
            getattr(module, name)()
            print(f"PASS {name}")
        except Exception as exc:
            failures.append((name, exc))
            print(f"FAIL {name}: {exc}")
    print(f"{len(failures)} failed / {len([n for n in vars(module) if n.startswith('test_')])} total")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
