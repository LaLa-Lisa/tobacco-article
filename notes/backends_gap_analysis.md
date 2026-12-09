# Недостающие бэкенды: анализ разрыва

Назначение: подготовить добавление новых провайдеров в `manual_notebooks/scripts/`.
Статус на 2026-12-04: варианты MMDetection (`rtmdet`, `rtmdet-x`, `faster-rcnn`,
`rtmdet-ins`) уже добавлены. Обновление 2026-12-08: по явной задаче
интегрированы `rtdetrv2`, `pidnet` и `efficientvit` — см. 0.1 и
[backends_decision.md](backends_decision.md).

Срез по состоянию репозитория на 2026-12-04. Сведения о самих моделях взяты из
[research/sota_models/report.md](../research/sota_models/report.md) и
[research/sota_instance_segment/report.md](../research/sota_instance_segment/report.md);
всё, что касается точного API конкретного SDK, помечено как «проверить по исходникам»
и требует той же проверки, что делалась для RF-DETR (по исходникам wheel), прежде
чем запись можно будет включить.

## 0. Статус реализации

**Реализовано (MMDetection):** `rtmdet` (вариант s), `rtmdet-x`, `faster-rcnn`
(r50-fpn 1x) и `rtmdet-ins` (tiny, `segment`). Адаптер
[scripts/backends/mmdetection.py](../manual_notebooks/scripts/backends/mmdetection.py)
обобщён, экспорт
[scripts/mmdet_dataset.py](../manual_notebooks/scripts/mmdet_dataset.py)
поддерживает полигоны, реестр
[scripts/registry.py](../manual_notebooks/scripts/registry.py) содержит
конкретные `constructor`/`checkpoint`. Подробности — в 1.6.

Проверено автономно: `tests/test_mmdetection.py` — 12 тестов; полный
`manual_notebooks/tests` — 115 тестов, из них 6 ошибок RF-DETR (симлинки) и
1 расхождение пути benchmark review — известные ограничения среды, не регрессии;
`visual_app/tests` — 46 тестов; discovery показывает новые модели как
`trainable`/`predictable`. Реальный `mmdet` в окружении не установлен, поэтому
download/train/predict реального SDK не запускались: имена конфигов и весов
сверены с исходниками open-mmlab v3.3.0, логика покрыта имитациями.

**Остаются неинтегрированными:** YOLOv5/v6/v7/v13, DAMO-YOLO, D-FINE,
DEIM/DEIMv2/RT-DETRv4, TIA-YOLOv5, YOLOC-tiny, PIDNet, EfficientViT,
WeedSense, EfficientViT-SAM. Для большинства нет установленных SDK и/или
подтверждённых весов, а правило репозитория запрещает фиктивные реализации;
порядок интеграции — в 4.9. RT-DETRv2, PIDNet и EfficientViT проверены
прототипами (см. 0.1) и затем интегрированы в реестр; остальные записи
остаются отключёнными.

### 0.1. Обновление 2026-12-08: решение и прототипы

Проведена отдельная проверка и созданы прототипы: подробности и таблица
решений — [backends_decision.md](backends_decision.md). Кратко:

- **Нужны:** `rt-detrv2-s` (RT-DETRv2-S, r18vd) и `pidnet-s` (PIDNet-S).
- **Резерв:** `efficientvit` (EfficientViT-B0).
- **Отложены/исключены:** остальные записи; причины — в решении.
- Все три прототипа реально запущены на CPU: загрузка, инференс и один шаг
  обучения. Код — [manual_notebooks/prototypes](../manual_notebooks/prototypes/README.md),
  результаты — `manual_notebooks/prototypes/results.json`.
- Веса скачаны и сверены по SHA-256. Официальные ссылки автора PIDNet на
  Google Drive мертвы (404/401); используется HF-зеркало: все 453 базовых
  тензора и выходы побитово совпадают с копией Qualcomm AI Hub. Это остаётся
  оговоркой для публикации.
- **Интегрированы:** `rt-detrv2-s`, `pidnet-s` и `efficientvit` добавлены в
  `scripts/registry.py`, фабрику и адаптеры; `download/train/predict` работают
  через общий контур, артефакты — пара config+weights с указателем `<id>.json`.
  Полный пилот на всём датасете пока не заменяет smoke-прогоны.
- Полный `manual_notebooks/tests` на 2026-12-08: 160 тестов, 4 известных
  падения среды (3 benchmark и 1 расхождение `/private/var` vs `/var` в
  mmdetection); тесты прототипов (6) и новых бэкендов (17) проходят.
  `visual_app/tests` — 85 тестов.

## 1. Список недостающих бэкендов

Источник — отключённые записи `scripts/registry.py` и `scripts/common.py`
(реализованные MMDetection-варианты см. в 1.6).

### 1.1. Детекция (по семействам YOLO вне Ultralytics)

| Модель в реестре | Провайдер / репозиторий | Примечание |
| --- | --- | --- |
| `yolov5` | Ultralytics `ultralytics/yolov5` | Отдельный SDK, не `ultralytics` |
| `yolov6` | Meituan `meituan/YOLOv6` | v3.0; конфиг `.py` на вариант |
| `yolov7` | `WongKinYiu/yolov7` | hyp + cfg `.yaml` |
| `yolov13` | iMoonLab `iMoonLab/YOLOv13` | проверить точный репозиторий и формат |
| `damo-yolo` | Alibaba `tiny_vidar_damo/damo-yolo` | конфиг `.py`, COCO |

### 1.2. Детекция (семейство DETR)

| Модель в реестре | Провайдер / репозиторий | Примечание |
| --- | --- | --- |
| `rt-detrv2`, `rt-detrv2-s` | `lyuwenyu/RT-DETR` (Paddle / PyTorch) | COCO + конфиг |
| `d-fine` | `Peterande/D-FINE` | COCO + конфиг |
| `deim` | `intellindust-ml/DEIM` | на основе RT-DETR/D-FINE |
| `deimv2` | DEIMv2 / DINOv3 | проверить репозиторий и размеры |
| `rt-detrv4` | RT-DETRv4 | проверить репозиторий (DSI/GAM) |

### 1.3. Сельскохозяйственные детекторы

| Модель в реестре | Провайдер / репозиторий | Примечание |
| --- | --- | --- |
| `tia-yolov5` | Wang et al. 2022 (на базе YOLOv5) | нужен доступ к коду/весам авторов |
| `yoloc-tiny` | Tang et al. 2024 (на базе YOLOv7) | нужен доступ к коду/весам авторов |

### 1.4. Семантическая сегментация (контроль «почва/культура/сорняк»)

| Модель в реестре | Провайдер / репозиторий | Примечание |
| --- | --- | --- |
| `pidnet`, `pidnet-s` | `XuJiacong/PIDNet` | Cityscapes-подобные пиксельные маски |
| `efficientvit` | MIT Han Lab `mit-han-lab/efficientvit` | ADE20K/Cityscapes |
| `weedsense` | WeedSense, 2025 | проверить формат и доступность весов |

### 1.5. Сегментация по подсказкам

| Модель в реестре | Провайдер / репозиторий | Примечание |
| --- | --- | --- |
| `efficientvit-sam` | `mit-han-lab/efficientvit` (SAM-ветка) | только download/predict, как SAM |

### 1.6. Варианты внутри уже реализованного MMDetection

**Статус: реализовано.** Вместо отключённых записей реестр содержит конкретные
варианты официального model zoo 3.3.0 (имена сверены с `metafile.yml`):

| Модель в реестре | Реализованный вариант | Задача |
| --- | --- | --- |
| `rtmdet` | `rtmdet_s_8xb32-300e_coco` | detect |
| `rtmdet-x` | `rtmdet_x_8xb32-300e_coco` | detect |
| `faster-rcnn` | `faster-rcnn_r50_fpn_1x_coco` | detect |
| `rtmdet-ins` | `rtmdet-ins_tiny_8xb32-300e_coco` | segment |

Что изменено в `scripts/backends/mmdetection.py`:

- `_require` обобщён: принимает любой конкретный `mmdetection`-вариант с
  `constructor`+`checkpoint`, отвергает семейства без варианта и чужие бэкенды.
- `_source` выбирает каталог конфига и URL весов по семейству: `rtmdet` —
  `v3.0/rtmdet/{config}/{file}`, `faster_rcnn` — `v2.0/faster_rcnn/...`
  (конфиг с дефисом, каталог весов с подчёркиванием).
- `_training_config` получил ветку `segment`: `LoadAnnotations(with_mask=True)`,
  `save_best='coco/segm_mAP'`; `custom_hooks` опционален (у Faster R-CNN его нет);
  выборки копируются перед сменой `ann_file`, чтобы `test_dataloader =
  val_dataloader` не смешивал val и test.
- `MMDetectionPredictor.predict` возвращает маски экземпляров для `rtmdet-ins`.

`scripts/mmdet_dataset.py::export_coco` теперь экспортирует и полигоны
(`segment`): абсолютные координаты, `segmentation`, рамку и площадь.

Ограничение: обучение `rtmdet-ins` требует полигональной разметки, которой
текущий детекционный датасет не даёт; загрузка и предсказание работают, а
обучение завершается понятной ошибкой о несовместимой разметке.

## 2. Какой формат датасета нужен каждому

Текущее общее предположение: `DatasetSpec` описывает локальный YAML YOLO
(`data.yaml` со списками `train.txt`/`val.txt`/`test.txt`), задачи `detect`,
`segment`, `semantic`. Границы уже выходят за это допущение двумя готовыми
преобразователями, которые следует переиспользовать:

- `scripts/mmdet_dataset.py::export_coco` — экспорт YOLO в COCO JSON по выборкам;
- `scripts/rfdetr_dataset.py::stage_dataset` — подготовка каталогов
  `train/images`, `train/labels` с сохранением состава и хешей.

### 2.1. YOLO txt (совместимо с текущим YAML почти без изменений)

- `yolov5`, `yolov7`, `tia-yolov5`, `yoloc-tiny` — принимают YOLO `.txt` и
  `data.yaml` со списками или каталогами. Текущий `tobacco_migrated` подходит
  почти напрямую; отличие только в мелочах соглашений путей.
- `yolov6` — YOLO `.txt`, но собственный `data.yaml` (пары `train:`/`val:` со
  строками `image_dir`/`label_dir` или списками `.txt`) и `.py`-конфиг модели.
  Требуется лёгкая подготовка YAML + указание конфига, а не преобразование разметки.
- `yolov13` — вероятно Ultralytics-подобный YOLO; проверить, унаследован ли
  формат `data.yaml`.

### 2.2. COCO JSON (нужен общий экспорт, который уже есть)

- `damo-yolo`, `rt-detrv2`, `rt-detrv2-s`, `d-fine`, `deim`, `deimv2`,
  `rt-detrv4` — обучаются по COCO (`annotations/instances_*.json` + каталог
  изображений). `export_coco` уже делает эту работу для MMDetection; её нужно
  переиспользовать в новых DETR-адаптерах. Ключевые требования: сохранить
  train/val/test и порядок классов, не создавать новое случайное разбиение.

### 2.3. Пиксельные маски для семантики (не полигоны)

- `pidnet`, `efficientvit`, `weedsense` — нужны покадровые метки классов
  (PNG/`*_labelIds.png` или эквивалент). Текущий датасет уже имеет
  `semantic_masks/` (1 = табак, 2 = сорняки), поэтому кандидатный путь — тот же
  приём, что в `scripts/semantic_dataset.py`: производный YAML/списки со
  значениями масок и сопоставлением классов. Но для честного контроля
  «культура/сорняк/почва» нужно, чтобы модель училась предсказывать и weed, а не
  только табак — это расходится с текущим ограничением «только табак» для
  `yolo26n-sem`. Решение о классах для семантического контроля — отдельное
  решение эксперимента, его нельзя закладывать молча.

### 2.4. Без обучающего датасета

- `efficientvit-sam` — инференс по подсказкам, как SAM: нужен только чекпоинт,
  датасет не требуется. В `visual_app` такие модели недоступны для одиночного
  кадра (нужны точки/рамки/текст).

## 3. Гиперпараметры по провайдерам

Общий контракт — `TrainConfig(epochs, image_size, batch, device, seed, options,
backend_options)` с `options_for(backend)`. Все поля, управляющие общим потоком
(`data`, `epochs`, `imgsz`, `batch`, `device`, `seed`, каталоги), зарезервированы
и не переопределяются через `options`. Ниже — что дополнительно нужно каждому
провайдеру; значения помечены «проверить по исходникам SDK».

### 3.1. YOLOv5 / TIA-YOLOv5

- Штатные `--imgsz --batch --epochs --device --seed --workers --project --name`.
- Оптимизатор и расписание через `hyp`: `lr0`, `lrf`, `momentum`,
  `weight_decay`, `warmup_epochs`, `warmup_momentum`, `warmup_bias_lr`.
- Loss-веса `box/obj/cls`, `fl_gamma`; аугментации `hsv_*`, `degrees`,
  `translate`, `scale`, `shear`, `perspective`, `flipud/lr`, `mosaic`, `mixup`,
  `copy_paste`, `cache`.
- Следствие: `backend_options["yolov5"]` понадобится как открытый словарь
  `hyp`-параметров, а не плоские поля. Не все аугментации имеют смысл для
  маленького датасета — выбор значений закрепить до запуска.

### 3.2. YOLOv6

- Основное в `.py`-конфиге модели: `batch_size`, `epochs`, `img_size`,
  `optimizer` (SGD/Adam), `lr0`, `lr1` (слой/голова), `momentum`,
  `weight_decay`, `warmup_epochs`, `warmup_momentum`, `warmup_bias_lr`,
  расписание `sched` (cosine/linear/multi-step).
- Ряд значений живёт в конфиге, а не в CLI — адаптер должен либо править конфиг
  перед запуском, либо использовать поддерживаемые CLI-переопределения.
  Конфликт с плоским `TrainConfig` сильнее, чем у YOLOv5.

### 3.3. YOLOv7 / YOLOC-tiny

- `--img-size --batch-size --epochs --device --workers`, плюс `--hyp`
  (`.yaml` hyp-файл) и `--cfg` (`.yaml` архитектуры).
- Гиперпараметры те же, что у YOLOv5 (`lr0`, `lrf`, `momentum`, `weight_decay`,
  `warmup_*`, аугментации), плюс специфичные anchor/мозаика. Нужен `--cfg` под
  конкретный размер; не выводить его из идентификатора.

### 3.4. DAMO-YOLO

- `.py`-конфиг на вариант (`damo/config/*.py`): `epochs`, `batch_size`,
  `img_size`, `lr`, `optimizer`, `scheduler`, аугментации. Параметры задаются
  правкой конфига; CLI-переопределений меньше, чем у YOLO-семейств.
- Обучение по COCO — значит сначала `export_coco`.

### 3.5. RT-DETRv2 / RT-DETRv2-s

- COCO + конфиг (`configs/rtdetrv2/*.yml` или `.py` в зависимости от ветки):
  `ep`, `lr`, `batch_size`, `weight_decay`, `clip_max_norm`, `ema`,
  количество decoder-слоёв, `eval_spatial_size`. Число decoder-слоёв — значимый
  переключатель «качество/скорость», его надо фиксировать в манифесте.
- Два варианта реализации (PaddleDetection и `lyuwenyu/RT-DETR` PyTorch) имеют
  разные форматы конфига и артефактов — выбрать один и закрепить версию.

### 3.6. D-FINE / DEIM / DEIMv2 / RT-DETRv4

- COCO + конфиг; типичные: `ep` (12–30+), `lr`, `batch_size`, `weight_decay`,
  `clip_max_norm`, `ema`, `patience`/ранний останов, а у D-FINE — связанные с
  FDR/GO-LSD параметры; у DEIMv2/RT-DETRv4 — выбор backbone (HGNetv2, DINOv3),
  который меняет и размер, и runtime.
- Важно: часть моделей обучается на Objects365 → COCO; для честного сравнения
  фиксировать «какой чекпоинт как дообучался», как в отчёте.

### 3.7. PIDNet / PIDNet-S

- Пиксельные маски + конфиг (`.yaml`): `lr`, `epochs`, `batch_size`,
  `crop_size`, `base_size`, `momentum`, `weight_decay`, `warmup`, scheduler
  (poly/step), аугментации (scale/rotate/flip). `crop_size` критичен для мелких
  сорняков и для памяти — в текущем `TrainConfig.image_size` есть, но семантика
  crop при тайлинге отличается.

### 3.8. EfficientViT (сегментация)

- ADE20K/Cityscapes-формат масок + конфиг: `lr`, `epochs`, `batch_size`,
  `crop_size`, `weight_decay`, `warmup`, scheduler, аугментации. Ветка
  `seg_model_zoo`/`applications/segmentation` — формат артефактов и конфига
  проверить по репозиторию.

### 3.9. WeedSense

- Формат датасета, способ обучения и гиперпараметры не проверялись по коду —
  пометить как «нужна отдельная проверка исходников и доступности весов», прежде
  чем планировать адаптер.

### 3.10. MMDetection-варианты (расширение существующего адаптера)

- `rtmdet`/`rtmdet-x`: те же механизмы, что у `rtmdet-tiny`, но другой
  `constructor`/конфиг/чекпоинт; обобщить `_require` и выбор конфига.
- `faster-rcnn`: two-stage, другой `train_pipeline` (RPN+ROI), аугментации и
  чекпоинт; `_training_config` сейчас жёстко прописывает RTMDet-пайплайн.
- `rtmdet-ins`: задача `segment`, нужен `LoadAnnotations(with_mask=True)` и
  COCO с полигонами/масками; текущий `export_coco` ориентирован на рамки —
  проверить, экспортирует ли он сегментацию, или добавить путь для масок.

## 4. Подводные камни и конфликты

### 4.1. Контрактные и фабричные

- `ModelSpec.unavailable_reason` допускает только `ultralytics`, `rfdetr`,
  `mmdetection`. Любой новый backend-строковый идентификатор (например,
  `yolov6`, `rtdetrv2`, `pidnet`) не будет опознан, пока список не расширен.
  Одного нового `elif` в `get_backend` недостаточно.
- `get_backend` должен оставаться с отложенным импортом SDK (импорт каталога и
  `weight_status` не загружают torch/пакеты). Для каждого нового провайдера —
  свой `_provider()` и `_require()`.
- `MODELS` и `MODELS_REGESTRY` должны обновляться парно и проходить
  `validate_registry`. Семейства без конкретного чекпоинта остаются
  недоступными (как `rt-detr`, `rf-detr`).

### 4.2. Артефакты: один `.pt` против пары config+weights

- `artifacts.resolve_artifacts` и `trained_artifacts` знают только два случая:
  одиночный `.pt` и `mmdetection`-указатель `<id>.json` на пару. DETR-семейства
  (RT-DETRv2, D-FINE, DEIM, RT-DETRv4) и YOLOv6/v13 тоже требуют пары
  «конфиг + веса» для воспроизводимого `load` и замера FPS. Нужен общий
  multi-artifact-путь (по образцу mmdetection), иначе `weight.py` и
  `visual_app/_resolve_weights` сломаются на таких провайдерах.
- `weights/trained/<id>.pt` — соглашение «удобная копия последних весов». Для
  провайдеров с конфигом расширение `.pt` обманчиво (у RF-DETR уже так и
  зафиксировано). Лучше повторять подход mmdetection: указатель `<id>.json`
  на пару, а не копировать в `.pt`.

### 4.3. Формат датасета и разбиения

- Общее правило (AGENTS.md): при преобразовании сохранять состав train/val/test
  и порядок классов, не создавать новое случайное разбиение. `export_coco` это
  уже делает; новые адаптеры обязаны его переиспользовать, а не писать свой.
- COCO-экспорт для instance-сегментации (RTMDet-Ins) требует масок/полигонов,
  которых в текущей детекционной разметке может не быть — это зависимость от
  готовности разметки сегментации, а не только от адаптера.
- Семантические провайдеры (PIDNet/EfficientViT/WeedSense) требуют решения о
  классах: текущий приём «weed → ignore» годится только для цели «только табак».
  Для семантического контроля нужен другой целевой набор классов, и это меняет
  семантику производного датасета.

### 4.4. Гиперпараметры против плоского `TrainConfig`

- Большинство новых провайдеров живут на конфигах (`.py`/`.yml`), а не на
  CLI-флагах. Переносить их в `options`/`backend_options` как плоский словарь
  неудобно и рискованно (переопределение зарезервированных полей). Нужно либо
  разрешить адаптеру править конфиг-файл с белым списком полей, либо завести
  `backend_options` как структурированный конфиг. Сейчас `options_for` просто
  сливает dict — для конфигов этого мало.
- Зарезервированные наборы полей (`reserved`) у каждого адаптера свои; при
  добавлении нового не копировать набор Ultralytics/RF-DETR, а выводить из
  SDK-конфига (как `train_cls.model_fields` у RF-DETR).

### 4.5. visual_app и семантический результат

- `visual_app` инференс строит детекции (`boxes_xyxy`/`scores`/`class_ids`) и
  контуры масок. Семантические провайдеры возвращают попиксельную карту, а не
  рамки; текущий `Prediction` под них не рассчитан. Либо оставить их
  `predictable=false` (как `yolo26n-sem`), либо ввести отдельный семантический
  результат — это отдельное решение, а не часть «добавить бэкенд».
- Для контуров масок новых instance-сегментаторов `visual_app/_mask_polygons`
  полагается на `native.masks.xy` (Ultralytics) или OpenCV по бинарным маскам.
  DETR-семейства с масками должны отдавать маски в координатах исходного кадра,
  иначе заливка на canvas съедет.

### 4.6. Версии SDK и окружение

- Каждый новый провайдер должен фиксировать версию SDK (как RF-DETR
  `==1.12.1`, MMDetection `==3.3.0`) и держать её в отдельном
  `requirements-*.txt`; обновление версии — перепроверить API и тесты вместе.
- Часть провайдеров несовместимы по окружению: MMDetection уже требует
  отдельный venv (`torch 2.1.0+cpu`, старый numpy); DETR-семейства могут
  конфликтовать по версиям torch/torchvision и CUDA. Один общий venv под все
  бэкенды, скорее всего, не соберётся — фиксировать это в плане окружений.
- На Windows именованные каналы под песочницей DSH блокируются (уже известный
  `PermissionError`); это касается и любых новых провайдеров с multiprocessing.

### 4.7. Лицензии и публикуемые артефакты

- Лицензии отличаются и влияют на распространение весов/производных:
  Ultralytics AGPL-3.0, YOLOv5 AGPL-3.0, YOLOv6/YOLOv7 GPL-3.0, RF-DETR /
  MMDetection / RT-DETR / SAM2 Apache-2.0, SAM3 собственная лицензия. Для
  MDPI-подачи проверить лицензии выбранных провайдеров и чекпоинтов до фиксации
  среды (значения по отчёту — перепроверить на момент интеграции).

### 4.8. Бюджет и приоритет

- Бюджет — максимум 72 GPU-часа. Добавление бэкенда ≠ обучение, но каждый
  провайдер требует пилотной проверки (download/train/predict + FPS), которая
  тратит бюджет. По todo.md приоритет: компактный YOLO baseline, одна
  современная YOLO, компактный RF-DETR, один MMDetection-кандидат; семантический
  контроль — только если помещается в бюджет. Поэтому расширять MMDetection
  (`rtmdet`-размеры, при необходимости `rtmdet-ins`) и один DETR-кандидат
  (RT-DETRv2 или D-FINE/DEIMv2) оправданнее, чем реализовывать все семейства
  списка сразу.

### 4.9. Порядок интеграции (рекомендация)

1. **Выполнено:** расширен существующий `mmdetection` (`rtmdet`, `rtmdet-x`,
   `faster-rcnn`, `rtmdet-ins`) — см. 1.6.
2. **Выполнено:** RT-DETRv2-S (`rt-detrv2-s`, r18vd) интегрирован с
   COCO-экспортом и парой config+weights. Официальные веса, критерий и
   предсказание работают; см. [backends_decision.md](backends_decision.md).
3. **Выполнено:** PIDNet-S (семантический контроль) и EfficientViT-B0
   (резерв) интегрированы с трёхклассовым циклом. У PIDNet официальные ссылки
   автора мертвы, используется HF-зеркало с совпадающими тензорами; провенанс
   весов остаётся решением для публикации.
4. YOLOv5/v6/v7 и аграрные модели — только если нужен конкретный baseline;
   у них самый высокий риск несовместимости окружений при малом приросте к уже
   реализованному Ultralytics.
5. `damo-yolo`, `yolov13`, `weedsense`, `efficientvit-sam`, `d-fine`, `deim`,
   `deimv2`, `rt-detrv4` — отложить до подтверждения доступности кода/весов и
   отдельной задачи.

## 5. Что проверить до включения каждой записи

Для уже реализованных MMDetection-вариантов проверены официальный репозиторий
и тег v3.3.0, точные config/checkpoint из `metafile.yml`, формат датасета
(COCO), совместимость задач и версия SDK. Реальный пилот на весах не выполнялся.

Для новых записей, перед тем как снять `Disabled`, по аналогии с RF-DETR:

- официальный репозиторий, тег/коммит и лицензия;
- точный формат датасета (YOLO/COCO/пиксельные маски) и требуемые поля конфига;
- фактические имена файлов весов (не выводить из идентификатора);
- набор гиперпараметров и что из них CLI, а что только конфиг;
- имена выходных артефактов обучения и метрик (для `manifest.json` и
  `metrics.csv`/эквивалента);
- совместимость задач (detect/segment/semantic/prompt) с весами;
- версия SDK и закрепление в `requirements-*.txt`.

После этого — маршрут через фабрику + тесты на артефакты, ошибки и координаты
результата (как в `manual_notebooks/tests/`), и отдельно — реальный пилот на
локальных весах, без смешивания с имитациями.
