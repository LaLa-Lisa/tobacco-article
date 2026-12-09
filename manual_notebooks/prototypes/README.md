# Прототипы недостающих бэкендов

Статус на 2026-12-08: прототипы трёх провайдеров проверены реальным запуском на
CPU (Apple M3) и затем **интегрированы** в `scripts/backends/` и реестр.
Пакет сохранён как воспроизводимая проверка официальных исходников, весов и
формата вывода; рабочий контур использует `scripts/backends/rtdetrv2.py`,
`pidnet.py`, `efficientvit.py` и `semantic.py`.

Итоговый разбор и таблица решений — в
[notes/backends_decision.md](../../notes/backends_decision.md).

## Точный список

| Бэкенд | Вариант | Роль | Вердикт |
| --- | --- | --- | --- |
| `rtdetrv2` | RT-DETRv2-S, `rtdetrv2_r18vd_120e_coco` | DETR-семейство, второй детектор | Интегрирован |
| `pidnet` | PIDNet-S, Cityscapes 19 → 3 класса | Семантический контроль «почва/табак/сорняк» | Интегрирован (оговорка о весах) |
| `efficientvit` | EfficientViT-B0 Cityscapes | Более лёгкий семантический вариант | Интегрирован |

Остальные отключённые записи (`yolov5`, `yolov6`, `yolov7`, `yolov13`,
`damo-yolo`, `d-fine`, `deim`, `deimv2`, `rt-detrv4`, `tia-yolov5`,
`yoloc-tiny`, `weedense`, `efficientvit-sam`) не входят в минимальный набор:
подробности и причины — в решении.

## Запуск

```bash
# Один раз: необязательные зависимости прототипов (в основной venv или отдельной)
.venv-notebooks/bin/pip install -r manual_notebooks/requirements-prototypes.txt

# Один бэкенд или все три
.venv-notebooks/bin/python -m manual_notebooks.prototypes.run rtdetrv2
.venv-notebooks/bin/python -m manual_notebooks.prototypes.run all
```

Клоны репозиториев кладутся в `experiments/.prototypes/` (Git-ignored), веса —
в `weights/prototypes/` (Git-ignored). Оба каталога создаются автоматически.
Веса проверяются по SHA-256; при несовпадении загрузка не публикуется.

Для EfficientViT на macOS прототип ставит заглушки `onnx`, `onnxsim` и
`triton`: репозиторий импортирует их даже для инференса, а колёс `triton` под
macOS нет. Заглушки не участвуют в вычислениях.

## Результаты (CPU, batch=1, 352×480)

| Бэкенд | Загрузка | Инференс | Выход | Один шаг обучения |
| --- | ---: | ---: | --- | --- |
| RT-DETRv2-S | ~1.5 с | ~0.2 с | 8 детекций, `(labels, boxes, scores)` | критерий RT-DETR, backward OK |
| PIDNet-S | ~0.1–0.7 с | ~0.13 с | 19-классовая карта, stride 8 | 3 класса, 451/453 тензора, backward OK |
| EfficientViT-B0 | ~0.3–1.2 с | ~0.1 с | 19-классовая карта, stride 8 | 3 класса, backward OK |

Числа — один прогон на `image_000001.png`; это проверка работоспособности, а не
бенчмарк FPS. Время плавает из-за состояния CPU; loss и grad одного шага
зависят от случайной инициализации и случайной цели, поэтому в таблице
оставлен сам факт успешного backward. Точные значения последнего прогона — в
[results.json](results.json). Полные данные — в [results.json](results.json).

## Проверка весов

| Ключ | Файл | Размер | SHA-256 | Лицензия | Источник |
| --- | --- | ---: | --- | --- | --- |
| `rtdetrv2_r18vd` | `rtdetrv2_r18vd_120e_coco_rerun_48.1.pth` | 81 198 974 | `2ace5218…` | Apache-2.0 | официальный release `lyuwenyu/RT-DETR` v0.2 |
| `pidnet_s` | `LibrePIDNets-sem.pt` | 30 739 544 | `7a59373a…` | MIT | HF-зеркало `LibreYOLO/LibrePIDNets-sem`, происхождение — upstream commit `4c158cf` |
| `efficientvit_seg_b0_cityscapes` | `efficientvit_seg_b0_cityscapes.pt` | 2 924 013 | `923d6fdd…` | Apache-2.0 | официальный HF `han-cai/efficientvit-seg` |

Важно: официальные ссылки автора PIDNet на Google Drive возвращают 404/401
(проверено 2026-12-08), README репозитория прямо предупреждает об этом.
HF-зеркало загружается в `models/pidnet.py` без переименований: все 453
базовых тензора и выходы **побитово совпадают** с копией из Qualcomm AI Hub
(`SHA-256 b51aa935…`, 0 расхождений по тензорам, max abs diff = 0.0). Для публикации нужно либо
заархивировать проверенный файл с SHA-256 в проекте, либо получить у авторов
разрешение/новую ссылку; выдавать зеркало за официальный источник нельзя.

## Совместимость с датасетом

- RT-DETRv2: `scripts/mmdet_dataset.py::export_coco` проверен на подвыборке
  (`train` 2 изображения / 8 рамок, `val` 1 / 3, класс `tobacco`). COCO JSON
  содержит `images`, `annotations`, `categories` и сохраняет исходные выборки.
- PIDNet / EfficientViT: маски датасета содержат `0/1/2`
  (почва/табак/сорняк). `common.semantic_label_ids` сохраняет их как trainIds
  `0/1/2`; неизвестное значение — ошибка. Это тот трёхклассовый контроль,
  которого не хватало семантическому обучению «только табак»; production
  использует ту же схему в `scripts/semantic_control.py`.

## Что осталось после интеграции

1. **Выполнено:** адаптеры в `scripts/backends/`, `ModelSpec`/`get_backend`,
   `MODELS`, `MODELS_REGESTRY`.
2. **Выполнено:** пара config+weights и указатель `<id>.json` в `artifacts.py`.
3. **Выполнено:** семантическая карта переводится в `Prediction` областями
   табака/сорняка; почва остаётся в `native.class_map`. Это представление для
   интерфейса, а не отдельный instance-сегментатор.
4. **Выполнено:** коммиты зафиксированы в `_vendor.REPOS`, зависимости — в
   `manual_notebooks/requirements-backends.txt`.
5. **Осталось:** полный пилот на всём датасете (не smoke), COCO mAP для
   RT-DETRv2 и решение по провенансу весов PIDNet.
