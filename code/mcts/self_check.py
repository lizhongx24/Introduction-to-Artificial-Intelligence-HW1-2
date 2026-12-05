"""公开自检：检查模型、搜索与自博弈接口。"""

from __future__ import annotations
import runpy
import traceback
from pathlib import Path


def run_checks(progress=None, cancel=None):
    namespace = runpy.run_path(
        str(Path(__file__).resolve().parent / "tests/test_core.py")
    )
    results = []
    for name, fn in namespace.items():
        if name.startswith("test_") and callable(fn):
            if cancel:
                cancel()
            try:
                fn()
                row = dict(name=name, passed=True, error="")
            except Exception:
                row = dict(name=name, passed=False, error=traceback.format_exc())
            results.append(row)
            if progress:
                progress(
                    dict(
                        message=("通过：" if row["passed"] else "待修正：") + name,
                        check=row,
                    )
                )
    return dict(
        checks=results, passed=sum(r["passed"] for r in results), total=len(results)
    )


if __name__ == "__main__":
    result = run_checks(lambda e: print(e["message"]))
    for r in result["checks"]:
        if not r["passed"]:
            print(r["error"])
    print(f"公开自检：{result['passed']}/{result['total']} 项通过")
    raise SystemExit(0 if result["passed"] == result["total"] else 1)
