"""Run or reopen the explicitly deterministic findings example."""

import json
import sys
from pathlib import Path

from transect import render

from .layer import load_findings, run_findings
from .models import RunConfig


def main() -> None:
    if len(sys.argv) != 3 or sys.argv[1] not in ("run", "load"):
        raise SystemExit(
            "usage: python -m examples.findings.run run CONFIG_PATH | load SCAN_PATH"
        )
    if sys.argv[1] == "load":
        result = load_findings(sys.argv[2])
        render(result, viewer=False, open_report=False)
    else:
        payload = json.loads(Path(sys.argv[2]).read_text())
        source = payload.pop("source")
        result = run_findings(source, RunConfig.model_validate(payload))
    print(
        json.dumps(
            {"scan_location": result.scan_location, "report_paths": result.report_paths}
        )
    )


if __name__ == "__main__":
    main()
