"""Run mypy on shared code and each independent Dataiku llm.py entrypoint."""

import subprocess
import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    groups = [["python-lib", "scripts"]]
    groups.extend(
        [
            [str(path.relative_to(root))]
            for path in sorted((root / "python-llms").glob("*/llm.py"))
        ]
    )
    failed = False
    for paths in groups:
        print(f"mypy: {' '.join(paths)}", flush=True)
        result = subprocess.run(
            [sys.executable, "-m", "mypy", *paths], cwd=root, check=False
        )
        failed = failed or result.returncode != 0
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
