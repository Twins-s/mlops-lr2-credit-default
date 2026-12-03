"""Правка значений раздела params.yaml с сохранением комментариев.

yaml.safe_dump переписывает файл целиком и теряет комментарии; здесь меняются
только значения нужных ключей, остальной текст файла остаётся как был.

    from params_edit import set_section
    set_section("train", {"model": "random_forest", "max_depth": 10})
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

PARAMS = Path("params.yaml")
LINE = re.compile(
    r"^(?P<indent>\s+)(?P<key>\w+):(?P<value>[^#]*?)(?P<comment>\s+#.*)?$"
)


def set_section(section: str, changes: dict[str, Any], path: Path = PARAMS) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    inside, done = False, set()
    for i, line in enumerate(lines):
        if re.match(rf"^{section}:\s*(#.*)?$", line):
            inside = True
            continue
        if inside and line and not line[0].isspace():
            inside = False
        match = LINE.match(line) if inside else None
        if match and match["key"] in changes:
            value = yaml.safe_dump(changes[match["key"]], default_flow_style=True)
            value = value.strip().removesuffix("...").strip()
            comment = match["comment"] or ""
            lines[i] = f"{match['indent']}{match['key']}: {value}{comment}"
            done.add(match["key"])
    missing = set(changes) - done
    if missing:
        raise KeyError(f"в разделе {section} нет ключей: {sorted(missing)}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    current = yaml.safe_load(path.read_text(encoding="utf-8"))[section]
    assert all(current[k] == v for k, v in changes.items()), "значения не применились"
