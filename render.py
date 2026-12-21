"""Bundle a portable report. All inputs are local experiment outputs."""

import json
from pathlib import Path

data = {
    n: json.loads(Path(n + ".json").read_text())
    for n in ("adaptation", "evaluation", "missions", "attention")
}
page = (
    Path("report.template")
    .read_text()
    .replace(
        "__DATA__", json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    )
)
Path("index.html").write_text(page)
