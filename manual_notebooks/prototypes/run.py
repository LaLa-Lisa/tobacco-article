"""Запуск прототипов: загрузка весов, инференс и один шаг обучения.

Пример:
    python -m manual_notebooks.prototypes.run rtdetrv2
    python -m manual_notebooks.prototypes.run all --device cpu
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import common, efficientvit, pidnet, rtdetrv2

BACKENDS = {"rtdetrv2": rtdetrv2, "pidnet": pidnet, "efficientvit": efficientvit}
DEFAULT_IMAGE = common.ROOT / "data" / "export-1796395887" / "images" / "image_000001.png"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run backend prototypes on one image")
    parser.add_argument("backend", nargs="?", default="all",
                        choices=[*BACKENDS, "all"])
    parser.add_argument("--image", default=str(DEFAULT_IMAGE))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-record", action="store_true",
                        help="Do not update prototypes/results.json")
    arguments = parser.parse_args(argv)
    image = Path(arguments.image)
    if not image.is_file():
        raise SystemExit(f"Image not found: {image}")
    selected = list(BACKENDS) if arguments.backend == "all" else [arguments.backend]
    for name in selected:
        print(f"== {name} ==", flush=True)
        payload = BACKENDS[name].smoke(image, device=arguments.device)
        if not arguments.no_record:
            common.record(payload)
        print(json.dumps(payload, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
