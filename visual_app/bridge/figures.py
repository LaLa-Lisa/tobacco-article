"""Рендер публикационных PNG-фигур для моста приложения visual_app.

Модуль не подключает matplotlib на уровне импорта: тяжёлые зависимости
загружаются внутри :func:`render`. Благодаря этому подкоманды ``discovery`` и
``devices`` работают в окружении без научных библиотек, а сам файл остаётся
импортируемым всегда.

Запрос приходит из Rust-приложения одним JSON-объектом; результат — словарь с
путём к PNG, размером файла и пиксельными габаритами.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

KINDS = ("bar", "grouped_bar", "scatter")

# Запасная палитра: серия без явного цвета получает следующий цвет по кругу.
DEFAULT_COLORS = ("#8B7CF5", "#4C9F70", "#E4A11B", "#3E7CB1", "#C05746", "#7A5C9E")
ACCENT = "#8B7CF5"
GRID_COLOR = "#CFCFCF"
TEXT_COLOR = "#1A1A1A"
AXIS_COLOR = "#4A4A4A"

# Габариты ограничены, чтобы приложение не могло случайно запросить
# гигантский холст или нечитаемую миниатюру.
MIN_INCHES = 2.0
MAX_INCHES = 12.0
MIN_DPI = 150
MAX_DPI = 600
DEFAULT_WIDTH = 4.2
DEFAULT_HEIGHT = 3.0
DEFAULT_DPI = 300

# Подписи значений не должны превращать столбцы в частокол текста.
MAX_LABELLED_BARS = 8

# Единый стиль публикационной фигуры: без «дашборда», только данные и оси.
_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.titleweight": "normal",
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "legend.frameon": False,
    "axes.edgecolor": AXIS_COLOR,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "text.color": TEXT_COLOR,
    "axes.labelcolor": TEXT_COLOR,
    "xtick.color": AXIS_COLOR,
    "ytick.color": AXIS_COLOR,
    "grid.color": GRID_COLOR,
    "grid.linestyle": "--",
    "grid.alpha": 0.5,
    "grid.linewidth": 0.6,
}


def _finite(value, field: str) -> float | None:
    """Вернуть конечное число или ``None`` для пропуска (метрика отсутствует).

    ``NaN``/``inf`` и нечисловой мусор считаются ошибкой запроса: такие данные
    нельзя молча рисовать, иначе фигура покажет выдуманную точку.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"Поле {field} должно быть числом, а не логическим значением")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Поле {field} должно быть числом, получено {value!r}") from None
    if not math.isfinite(number):
        raise ValueError(f"Поле {field} должно быть конечным числом")
    return number


def _output_path(raw) -> Path:
    """Проверить путь назначения и создать родительские каталоги."""
    if isinstance(raw, os.PathLike):
        raw = os.fspath(raw)
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Поле output должно быть непустым путём к PNG-файлу")
    path = Path(raw).expanduser()
    if path.suffix.lower() != ".png":
        raise ValueError("Поле output должно указывать на файл с расширением .png")
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    if path.is_dir():
        raise ValueError(f"Поле output указывает на каталог: {path}")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ValueError(f"Не удалось создать каталог для фигуры: {exc}") from exc
    return path


def _dimension(raw, default: float, field: str) -> float:
    """Размер в дюймах с ограничением 2.0..12.0."""
    number = _finite(default if raw is None else raw, field)
    if number is None:  # недостижимо: default всегда задан числом
        number = default
    return min(max(number, MIN_INCHES), MAX_INCHES)


def _dpi(raw) -> int:
    """Разрешение PNG с ограничением 150..600."""
    number = _finite(DEFAULT_DPI if raw is None else raw, "dpi")
    if number is None:  # недостижимо: default всегда задан числом
        number = DEFAULT_DPI
    return int(min(max(round(number), MIN_DPI), MAX_DPI))


def _y_range(raw) -> tuple[float, float] | None:
    """Проверить явный диапазон оси Y ``[min, max]``."""
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError("Поле y_range должно быть списком из двух чисел [min, max]")
    low = _finite(raw[0], "y_range[0]")
    high = _finite(raw[1], "y_range[1]")
    if low is None or high is None:
        raise ValueError("Границы y_range не могут быть пустыми")
    if low >= high:
        raise ValueError("Поле y_range должно задавать возрастающий диапазон: min < max")
    return low, high


def _categories(payload: dict) -> list[str]:
    raw = payload.get("categories")
    if not isinstance(raw, (list, tuple)):
        raise ValueError("Поле categories должно быть списком подписей")
    if not raw:
        raise ValueError("Поле categories не должно быть пустым для столбчатой диаграммы")
    return [str(item) for item in raw]


def _bar_series(payload: dict, category_count: int) -> list[dict]:
    """Разобрать серии столбчатой диаграммы и проверить длины."""
    raw = payload.get("series")
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError("Поле series должно содержать хотя бы одну серию")
    series: list[dict] = []
    for index, item in enumerate(raw):
        number = index + 1
        if not isinstance(item, dict):
            raise ValueError(f"Серия #{number} должна быть JSON-объектом")
        label_raw = item.get("label")
        label = str(label_raw) if label_raw is not None else f"Series {number}"
        values_raw = item.get("values")
        if not isinstance(values_raw, (list, tuple)):
            raise ValueError(f"Поле values серии «{label}» должно быть списком")
        if len(values_raw) != category_count:
            raise ValueError(
                f"Длина values серии «{label}» ({len(values_raw)}) не совпадает "
                f"с числом категорий ({category_count})"
            )
        values = [
            _finite(value, f"values серии «{label}» [{position}]")
            for position, value in enumerate(values_raw)
        ]
        series.append({"label": label, "values": values, "color": item.get("color")})
    return series


def _points(payload: dict) -> list[dict]:
    """Разобрать точки рассеяния; отсутствующие координаты пропускаются."""
    raw = payload.get("points")
    if not isinstance(raw, (list, tuple)):
        raise ValueError("Поле points должно быть списком точек")
    points: list[dict] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"Точка #{index + 1} должна быть JSON-объектом")
        x_value = _finite(item.get("x"), f"points[{index}].x")
        y_value = _finite(item.get("y"), f"points[{index}].y")
        label_raw = item.get("label")
        points.append(
            {
                "x": x_value,
                "y": y_value,
                "label": str(label_raw) if label_raw is not None else None,
            }
        )
    return points


def _resolve_color(raw, index: int, mcolors) -> str:
    """Цвет серии: явный из запроса или запасной из палитры."""
    if raw is None:
        return DEFAULT_COLORS[index % len(DEFAULT_COLORS)]
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"Цвет серии #{index + 1} должен быть строкой в формате #RRGGBB")
    try:
        mcolors.to_rgba(raw)
    except ValueError:
        raise ValueError(f"Некорректный цвет серии #{index + 1}: {raw!r}") from None
    return raw


def _accent_color(payload: dict, mcolors) -> str:
    """Акцент рассеяния: цвет первой серии, иначе базовый фиолетовый."""
    raw = payload.get("series")
    if isinstance(raw, (list, tuple)) and raw and isinstance(raw[0], dict):
        return _resolve_color(raw[0].get("color"), 0, mcolors)
    return ACCENT


def _label(payload: dict, key: str) -> str:
    value = payload.get(key)
    return str(value) if value is not None else ""


def _decorate(axes, payload: dict, *, x_grid: bool, title_pad: float = 8) -> None:
    """Общие элементы публикационной фигуры: заголовок, подписи, сетка."""
    # Заголовок слева: правый верх занят легендой, поэтому они не спорят
    # за одно и то же место над осями.
    axes.set_title(_label(payload, "title"), fontsize=9, pad=title_pad, loc="left")
    axes.set_xlabel(_label(payload, "x_label"), fontsize=8)
    axes.set_ylabel(_label(payload, "y_label"), fontsize=8)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    axes.tick_params(axis="both", labelsize=7, length=2.5, width=0.6, pad=2)
    # Лёгкая пунктирная сетка строго под данными.
    axes.grid(True, axis="y", linestyle="--", alpha=0.5, color=GRID_COLOR, linewidth=0.6)
    if x_grid:
        axes.grid(True, axis="x", linestyle="--", alpha=0.5, color=GRID_COLOR, linewidth=0.6)
    axes.set_axisbelow(True)


def _bar_limits(values: list[float], y_range: tuple[float, float] | None):
    """Границы оси Y: явный диапазон важнее эвристики.

    Для неотрицательных метрик ось начинается с нуля — так честнее сравнивать
    модели. Отрицательные значения получают симметричный запас.
    """
    if y_range is not None:
        return y_range
    if not values:
        return 0.0, 1.0
    low = min(values)
    high = max(values)
    if low >= 0.0:
        return 0.0, (high * 1.15 if high > 0.0 else 1.0)
    if high <= 0.0:
        return (low * 1.15 if low < 0.0 else -1.0), 0.0
    span = high - low
    if span <= 0.0:
        span = 1.0
    return low - 0.08 * span, high + 0.12 * span


def _draw_bars(axes, payload: dict, categories, series, colors, y_range, mcolors) -> None:
    """Столбцы и сгруппированные столбцы с аккуратной группировкой."""
    category_count = len(categories)
    series_count = len(series)
    positions = list(range(category_count))
    # Шаг группы фиксирован (0.8), а сам столбец чуть уже — появляется зазор.
    step = 0.8 / series_count
    width = step * 0.9
    total_bars = category_count * series_count
    labelled: list[tuple] = []
    values: list[float] = []

    for index, (item, color) in enumerate(zip(series, colors)):
        offset = (index - (series_count - 1) / 2.0) * step
        xs: list[float] = []
        ys: list[float] = []
        for position, value in enumerate(item["values"]):
            if value is None:  # метрика отсутствует — столбец не рисуется
                continue
            xs.append(positions[position] + offset)
            ys.append(value)
            values.append(value)
        if not xs:
            continue
        face = mcolors.to_rgba(color, 0.85)
        bars = axes.bar(
            xs,
            ys,
            width=width,
            color=face,
            edgecolor=color,
            linewidth=0.5,
            label=item["label"],
            zorder=3,
        )
        labelled.extend(zip(bars, ys))

    low, high = _bar_limits(values, y_range)
    axes.set_ylim(low, high)

    if total_bars <= MAX_LABELLED_BARS and labelled:
        span = high - low
        for bar, value in labelled:
            axes.text(
                bar.get_x() + bar.get_width() / 2.0,
                value + span * 0.015,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=6,
                color=TEXT_COLOR,
                zorder=4,
            )

    axes.set_xticks(positions)
    axes.set_xticklabels(categories)
    if category_count > 4:
        for label in axes.get_xticklabels():
            label.set_rotation(20)
            label.set_rotation_mode("anchor")
            label.set_horizontalalignment("right")
    for label in axes.get_xticklabels():
        label.set_fontsize(7)
    axes.set_xlim(-0.6, category_count - 0.4)

    if series_count > 1:
        # Легенда над осями: внутри графика она перекрывала бы подписи
        # значений у самых высоких столбцов. Заголовок поднят выше легенды,
        # чтобы даже длинное название не пересекалось с ней.
        axes.legend(
            loc="lower right",
            bbox_to_anchor=(1.0, 1.0),
            frameon=False,
            fontsize=7,
            handlelength=1.2,
            columnspacing=1.2,
            handletextpad=0.5,
            borderaxespad=0.1,
            ncol=min(series_count, 3),
        )

    _decorate(axes, payload, x_grid=False, title_pad=20 if series_count > 1 else 8)


def _draw_scatter(axes, payload: dict, points, accent: str, y_range) -> None:
    """Точки рассеяния без соединительных линий и с подписями моделей."""
    valid = [
        point for point in points if point["x"] is not None and point["y"] is not None
    ]
    if valid:
        xs = [point["x"] for point in valid]
        ys = [point["y"] for point in valid]
        axes.scatter(
            xs,
            ys,
            s=28,
            c=accent,
            edgecolors=accent,
            linewidths=0.0,
            zorder=3,
        )
        # Подписи близких точек чередуются сверху и снизу: иначе они
        # накладываются друг на друга (например, yolov8n и yolov8m).
        ordered = sorted(valid, key=lambda point: point["x"])
        span = (max(xs) - min(xs)) or 1.0
        above = True
        previous_x = None
        placements = []
        for point in ordered:
            if previous_x is not None and point["x"] - previous_x < span * 0.12:
                above = not above
            else:
                above = True
            placements.append((point, above))
            previous_x = point["x"]
        for point, is_above in placements:
            if point["label"]:
                axes.annotate(
                    point["label"],
                    (point["x"], point["y"]),
                    textcoords="offset points",
                    xytext=(0, 4) if is_above else (0, -10),
                    ha="center",
                    va="bottom" if is_above else "top",
                    fontsize=6.5,
                    color=TEXT_COLOR,
                    zorder=4,
                )

    # Задержка автоподбора: ~5% по X, чтобы крайние точки не липли к рамке.
    axes.margins(x=0.05)
    if y_range is not None:
        axes.set_ylim(y_range)
    else:
        axes.margins(y=0.08)

    _decorate(axes, payload, x_grid=True)


def render(request: dict) -> dict:
    """Нарисовать фигуру по запросу и сохранить её в PNG.

    Возвращает словарь ``{"path", "bytes", "width_px", "height_px"}``.
    """
    if not isinstance(request, dict):
        raise ValueError("Запрос фигуры должен быть JSON-объектом")

    kind = request.get("kind")
    if kind not in KINDS:
        raise ValueError(
            f"Неизвестный тип фигуры: {kind!r}; допустимо: {', '.join(KINDS)}"
        )

    output = _output_path(request.get("output"))
    width = _dimension(request.get("width"), DEFAULT_WIDTH, "width")
    height = _dimension(request.get("height"), DEFAULT_HEIGHT, "height")
    dpi = _dpi(request.get("dpi"))
    y_range = _y_range(request.get("y_range"))

    if kind == "scatter":
        points = _points(request)
        categories: list[str] = []
        series: list[dict] = []
    else:
        categories = _categories(request)
        series = _bar_series(request, len(categories))
        points = []

    # Matplotlib подключается только здесь: discovery/devices обходятся без него.
    import matplotlib

    matplotlib.use("Agg")  # неинтерактивный backend: PNG без дисплея
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    colors = [
        _resolve_color(item["color"], index, mcolors)
        for index, item in enumerate(series)
    ]
    accent = _accent_color(request, mcolors) if kind == "scatter" else ACCENT

    with plt.rc_context(_STYLE):
        figure, axes = plt.subplots(figsize=(width, height), dpi=dpi)
        try:
            if kind == "scatter":
                _draw_scatter(axes, request, points, accent, y_range)
            else:
                _draw_bars(axes, request, categories, series, colors, y_range, mcolors)
            figure.tight_layout(pad=0.3)
            # bbox_inches="tight" убирает пустые поля; фиксированный padding
            # делает результат воспроизводимым без дат и прочих метаданных.
            figure.savefig(
                output,
                dpi=dpi,
                bbox_inches="tight",
                pad_inches=0.02,
                facecolor="white",
                format="png",
            )
        finally:
            plt.close(figure)

    from PIL import Image

    with Image.open(output) as image:
        width_px, height_px = image.size
    return {
        "path": str(output),
        "bytes": output.stat().st_size,
        "width_px": width_px,
        "height_px": height_px,
    }
