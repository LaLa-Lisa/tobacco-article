"""Зафиксированные исходники провайдеров вне PyPI.

RT-DETRv2, PIDNet и EfficientViT не публикуются как пакеты, поэтому адаптеры
держат только пины коммитов, а код выгружается в игнорируемый каталог
`experiments/.backends/`. Импорт SDK остаётся отложенным: discovery и
`weight_status` не клонируют репозитории и не загружают torch.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
VENDOR_DIR = ROOT / "experiments" / ".backends"


@dataclass(frozen=True)
class Repo:
    key: str
    url: str
    commit: str
    sparse: tuple[str, ...]
    entry: str


REPOS: dict[str, Repo] = {
    "rtdetr": Repo(
        key="rtdetr",
        url="https://github.com/lyuwenyu/RT-DETR.git",
        commit="0e359ab8821311d31108c3956111bf261a556056",
        sparse=("rtdetrv2_pytorch",),
        entry="rtdetrv2_pytorch",
    ),
    "pidnet": Repo(
        key="pidnet",
        url="https://github.com/XuJiacong/PIDNet.git",
        commit="4c158cf24ce432f0a8cb43364fae38d93cee0dc3",
        sparse=("models", "configs"),
        entry=".",
    ),
    "efficientvit": Repo(
        key="efficientvit",
        url="https://github.com/mit-han-lab/efficientvit.git",
        commit="de7d7733cc0329f391b33f1f459271562ec27bd5",
        sparse=("efficientvit",),
        entry=".",
    ),
}


def checkout(key: str) -> Path:
    """Выгрузить код провайдера на зафиксированном коммите (один раз)."""
    spec = REPOS[key]
    destination = VENDOR_DIR / key
    if (destination / ".git").is_dir():
        if all((destination / member).exists() for member in spec.sparse):
            return destination
        import shutil

        shutil.rmtree(destination, ignore_errors=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
                        spec.url, str(destination)], check=True)
        subprocess.run(["git", "-C", str(destination), "sparse-checkout", "set",
                        *spec.sparse], check=True)
        head = subprocess.check_output(["git", "-C", str(destination), "rev-parse", "HEAD"],
                                       text=True).strip()
        if head != spec.commit:
            subprocess.run(["git", "-C", str(destination), "fetch", "--depth", "1", "origin",
                            spec.commit], check=True)
            subprocess.run(["git", "-C", str(destination), "checkout", "--detach",
                            "FETCH_HEAD"], check=True)
    except Exception:
        import shutil

        shutil.rmtree(destination, ignore_errors=True)
        raise
    return destination


def activate(key: str) -> Path:
    """Выгрузить код и добавить его точку импорта в начало sys.path."""
    path = checkout(key)
    entry = (path / REPOS[key].entry).resolve()
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))
    return path
