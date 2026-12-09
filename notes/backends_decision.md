# Недостающие бэкенды: решение и проверка

Дата: 2026-12-08. Основание: [backends_gap_analysis.md](backends_gap_analysis.md),
[research/sota_models/report.md](../research/sota_models/report.md),
[notes/todo.md](todo.md). Проверка выполнена на Apple M3, Python 3.12,
torch 2.10, CPU; это проверка работоспособности, а не измерение FPS.
Обновление 2026-12-08: бэкенды интегрированы в `scripts/backends/` и реестр,
см. раздел 11.

## Кратко

Точный минимальный список — **два бэкенда**:

1. **RT-DETRv2-S** (`rt-detrv2-s`, `rtdetrv2_r18vd_120e_coco`) — детектор
   DETR-семейства, следующий шаг после MMDetection.
2. **PIDNet-S** (`pidnet-s`, Cityscapes 19 классов) — семантический контроль
   «почва / табак / сорняк».

Дополнительно проверен **EfficientViT-B0** как более лёгкий семантический
резерв: официальные веса доступны, но официального скрипта обучения
семантике в репозитории нет.

Все три прототипа запущены на реальных весах: загрузка, инференс и один шаг
обучения. Веса скачаны и сверены по SHA-256. Официальные ссылки автора PIDNet
на Google Drive мертвы (404/401), поэтому используется HF-зеркало с явным
происхождением: все 453 базовых тензора и выходы побитово совпадают с копией
Qualcomm AI Hub.

## 1. Что именно проверялось

Для каждого кандидата:

- официальный репозиторий, зафиксированный коммит и лицензия;
- точный URL весов (не выведенный из идентификатора), HTTP-статус и размер;
- SHA-256 скачанного файла;
- загрузка весов в официальную модель без переименований;
- инференс на реальном изображении проекта;
- один forward/backward (для детектора — с настоящим критерием RT-DETR);
- совместимость формата датасета (COCO для детектора, попиксельные маски
  для семантики).

Команды воспроизведения — в конце. Результаты прогонов —
[manual_notebooks/prototypes/results.json](../manual_notebooks/prototypes/results.json).

## 2. Точный список и решение по каждой отключённой записи

В реестре отключены 18 записей. Решение:

| Запись реестра | Решение | Причина |
| --- | --- | --- |
| `rt-detrv2-s` | **Нужен, реализовать** | Конкретный вариант RT-DETRv2-S (r18vd, COCO 48.1 AP); официальные веса и код |
| `pidnet-s` | **Нужен, реализовать** | Семантический контроль; полный официальный код обучения; веса — через проверенное зеркало |
| `efficientvit` | **Резерв, проверить** | Официальные веса HF; официального seg-обучения в репозитории нет; на macOS нужны заглушки |
| `rt-detrv2` | Семейство, не отдельная модель | Размер не выбран; после `rt-detrv2-s` второй размер — отдельное решение |
| `pidnet` | Семейство, не отдельная модель | То же: реализуется `pidnet-s` |
| `d-fine` | Отложить | Веса проверены (15.5 МБ, 200 OK), но это замена RT-DETRv2, а не дополнение; бюджет на один DETR |
| `deim` | Отложить | Тот же класс задач; нет бюджета на второй DETR |
| `deimv2` | Отложить | Требует проверки backbone/DINOv3 и доступности весов; вне текущего бюджета |
| `rt-detrv4` | Отложить | Появляется как отдельный репозиторий; вне текущего бюджета |
| `yolov5` | Отложить | Дублирует уже реализованный Ultralytics; нужен только как исторический baseline |
| `yolov6` | Отложить | Свой `.py`-конфиг и SDK; высокий риск окружения при малом приросте |
| `yolov7` | Отложить | То же; нужен только конкретный baseline |
| `yolov13` | Отложить | Проверка репозитория/формата весов не входила в этот раунд |
| `damo-yolo` | Отложить | Угаданный URL весов дал 404; нужен отдельный разбор релизов |
| `tia-yolov5` | Исключить | Нет проверенных публичных кода/весов авторов |
| `yoloc-tiny` | Исключить | Нет проверенных публичных кода/весов авторов |
| `weedsense` | Исключить | Нет проверенных кода/весов |
| `efficientvit-sam` | Отложить | Prompt-сегментация, не семантический контроль; другая задача |

Итог: **2 обязательных + 1 резервный** бэкенд. Остальные 15 записей либо
дублируют уже реализованные семейства, либо не имеют проверяемых весов, либо
не помещаются в бюджет 72 GPU-часов.

## 3. Почему именно эти

- Уже реализованы три семейства: Ultralytics (YOLO), RF-DETR, MMDetection
  (RTMDet, Faster R-CNN, RTMDet-Ins).
- В плане (4.9) следующий шаг — один DETR-провайдер, затем семантический
  контроль. RT-DETRv2 — первый кандидат; он же отрабатывает общий путь
  «конфиг + веса» в `artifacts.py`/`weight.py`.
- Семантический контроль нужен для честного сравнения с картой
  «почва/культура/сорняк»; текущая модель `yolo26*-sem` учится только табаку,
  а weed переводит в `ignore`. PIDNet-S даёт полный официальный цикл обучения
  и подходит для краевого сценария.
- EfficientViT-B0 проверен как более лёгкая альтернатива (0.7M параметров,
  4.4G MACs), но его нельзя ставить основным: в официальном репозитории нет
  скрипта обучения семантике, а импорт на macOS требует заглушек `triton`.

## 4. Проверка весов

| Ключ | Файл | Размер, байт | SHA-256 | Лицензия | Источник |
| --- | --- | ---: | --- | --- | --- |
| `rtdetrv2_r18vd` | `rtdetrv2_r18vd_120e_coco_rerun_48.1.pth` | 81 198 974 | `2ace52184b620204004509b72752ac7bfe64aadaf7fc1d076b18df8ab5a5c77e` | Apache-2.0 | официальный release `lyuwenyu/RT-DETR` v0.2 |
| `pidnet_s` | `LibrePIDNets-sem.pt` | 30 739 544 | `7a59373a7dc1686021fdf1cca051dd24c8b7e84c7fe01db595446568e2a32350` | MIT | HF `LibreYOLO/LibrePIDNets-sem`, upstream commit `4c158cf` |
| `efficientvit_seg_b0_cityscapes` | `efficientvit_seg_b0_cityscapes.pt` | 2 924 013 | `923d6fdd5e93640cc0c2f3f213764f34e80b477cd98a6b294d870ea6df5acc50` | Apache-2.0 | официальный HF `han-cai/efficientvit-seg` |
| `dfine_n_coco` (резерв) | `dfine_n_coco.pth` | 15 489 558 | `41973938d2784d38a9836990d805b8392855ebf611aba55f0f7add90e110744c` | Apache-2.0 | официальный release `Peterande/storage` dfinev1.0 |

URL:

- RT-DETRv2: `https://github.com/lyuwenyu/storage/releases/download/v0.2/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth`
  (HTTP 200).
- D-FINE-N: `https://github.com/Peterande/storage/releases/download/dfinev1.0/dfine_n_coco.pth`
  (HTTP 200).
- PIDNet-S HF: `https://huggingface.co/LibreYOLO/LibrePIDNets-sem/resolve/main/LibrePIDNets-sem.pt`
  (HTTP 200).
- PIDNet-S Qualcomm: `https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/pidnet/v2/PIDNet_S_Cityscapes_val.pt`
  (HTTP 200, 31 145 857 байт, SHA-256 `b51aa935bdb64a0779d776f38267fd49f7cce59413910abbbf0a74934b3d7c01`).
- EfficientViT-B0: `https://huggingface.co/han-cai/efficientvit-seg/resolve/main/efficientvit_seg_b0_cityscapes.pt`
  (HTTP 200).

### PIDNet: важная оговорка

- Официальные ссылки автора в README (`Google Drive`) на 2026-12-08:
  одиночные файлы — 404, папка — 401. README прямо предупреждает, что ссылки
  сломаны.
- Проверены два независимых зеркала: HF `LibrePIDNets-sem.pt` и Qualcomm AI
  Hub `PIDNet_S_Cityscapes_val.pt`. Оба загружаются в `models/pidnet.py`:
  все 453 базовых тензора совпали, выходы на изображении — **побитово**
  (0 расхождений, max abs diff = 0.0).
- Для публикации нельзя выдавать зеркало за официальный источник. Нужно либо
  заархивировать проверенный файл с SHA-256 в проекте, либо получить у авторов
  новую ссылку/разрешение. Иначе семантическим бэкендом становится
  EfficientViT-B0.

### RT-DETRv2: скрытая загрузка backbone

Конфиг `rtdetrv2_r18vd_120e_coco.yml` содержит `PResNet.pretrained: True`.
При построении модели это скачивает ещё 42.8 МБ ImageNet-весов, хотя полный
COCO-чекпоинт всё равно их перезаписывает. Прототип выключает
`PResNet.pretrained` до построения модели. При интеграции это нужно повторить,
иначе загрузка станет невоспроизводимой и медленной.

### Отложенные веса (глубоко не проверялись)

- **YOLOv5s, YOLOv6s, YOLOv7**: HEAD отдаёт 302 на release asset GitHub;
  файлы доступны, но в текущем бюджете не нужны.
- **DAMO-YOLO**: угаданный URL релиза дал 404; точный asset не подтверждён.
- **DEIM, DEIMv2, RT-DETRv4**: репозитории доступны (HTTP 200), веса не
  сверялись — отложены вместе с задачей.
- **YOLOv13**: в этом раунде не проверялся.
- **TIA-YOLOv5, YOLOC-tiny, WeedSense**: проверенных публичных кода/весов не
  найдено; в план не включаются.

## 5. Результаты прототипов

Все три — CPU, batch=1, изображение
`data/export-1796395887/images/image_000001.png` (352×480).

| Бэкенд | Загрузка | Инференс | Выход | Один шаг обучения |
| --- | ---: | ---: | --- | --- |
| RT-DETRv2-S | ~1.5 с | ~0.2 с | 8 детекций; `(labels, boxes, scores)` | критерий RT-DETR, backward OK |
| PIDNet-S | ~0.1–0.7 с | ~0.13 с | карта 19 классов, stride 8 | 3 класса, 451/453 тензора, backward OK |
| EfficientViT-B0 | ~0.3–1.2 с | ~0.1 с | карта 19 классов, stride 8 | 3 класса, backward OK |

Что именно доказано:

- **RT-DETRv2-S**: официальный конфиг и веса загружаются без
  `torch.hub`-кэша; deploy-модель возвращает `labels/boxes/scores` в
  координатах исходного кадра; настоящий `criterion` RT-DETR считает
  `loss_vfl/loss_bbox/loss_giou` и aux/DN-ветки, backward проходит.
- **PIDNet-S**: 19-классовый Cityscapes-чекпоинт загружается в
  `get_pred_model("pidnet-s", 19)`; из него собирается 3-классовая модель,
  загружаются 451 из 453 тензоров (две головы не совпадают по форме), и один
  CE-шаг назад проходит. Это и есть сценарий дообучения под
  «почва/табак/сорняк».
- **EfficientViT-B0**: официальный HF-чекпоинт загружается в
  `create_efficientvit_seg_model`; голова заменяется на 3 класса, backward
  проходит. Импорт требует `timm`, `omegaconf`, `segment-anything` и заглушек
  `onnx`/`onnxsim`/`triton` на macOS.

Числа — один прогон; время плавает из-за состояния CPU, а loss/grad шага
обучения зависят от случайной инициализации и случайной цели. Это не заменяет
warmed-up FPS/p95 и пиковую память; точные значения — в `results.json`.

## 6. Совместимость с датасетом

### Детектор (RT-DETRv2)

`scripts/mmdet_dataset.py::export_coco` проверен на подвыборке:

- `train`: 2 изображения, 8 рамок;
- `val`: 1 изображение, 3 рамки;
- класс `tobacco` (id 1), выборки сохранены, COCO JSON содержит
  `images`/`annotations`/`categories`.

Этого достаточно для DETR-обучения; менять разбиение не нужно.

### Семантика (PIDNet / EfficientViT)

Маски проекта содержат `0/1/2` (фон/табак/сорняк). Для семантического
контроля предлагается отображение:

```text
0 (почва/фон) -> 0 (soil)
1 (табак)     -> 1 (tobacco)
2 (сорняк)    -> 2 (weed)
```

`scripts/semantic_control.py` реализует это отображение и отвергает
неизвестные значения. Проверка на реальной маске
`semantic_masks/image_000001.png`: вход `0/1/2` — 44 852 / 44 380 / 79 728
пикселей, выход `0/1/2` — те же 44 852 / 44 380 / 79 728. Это принципиально
отличается от текущего `yolo26*-sem`, где weed переводится в `ignore`: для
контроля «почва/культура/сорняк» модель учит все три класса.

Принято: soil — третий класс 0, а не `ignore`. Альтернативный вариант
«soil → ignore» не используется; для предсказания в интерфейсе soil остаётся
в `native.class_map`, а области табака/сорняка приводятся к классам 0/2.

## 7. Готовность к интеграции

### RT-DETRv2-S — высокая

- Код: `lyuwenyu/RT-DETR`, commit `0e359ab8821311d31108c3956111bf261a556056`.
- Артефакты: пара `config` + `weights` (как у MMDetection).
- Датасет: COCO через существующий `export_coco`.
- Адаптер: по образцу `mmdetection.py` — отдельный процесс обучения
  `tools/train.py`, загрузка через `YAMLConfig` + state dict.
- Зависимости: `tensorboard` (в текущем venv отсутствует, ставится из
  `requirements-prototypes.txt`), `faster-coco-eval`, `PyYAML`, `torch>=2.0`.
- Обязательно: `PResNet.pretrained = False` при загрузке полного чекпоинта.

### PIDNet-S — высокая, но с оговоркой о весах

- Код: `XuJiacong/PIDNet`, commit `4c158cf24ce432f0a8cb43364fae38d93cee0dc3`.
- Артефакты: YAML-конфиг + веса; обучение — `tools/train.py` с YACS-конфигом.
- Датасет: Cityscapes-подобные каталоги (`images` + `*_labelIds.png`), списки
  `train.lst`/`val.lst`; нужен конвертер из масок проекта.
- Веса: официальные ссылки мертвы; HF/Qualcomm-зеркало. Это блокер
  публикационной воспроизводимости, а не технической загрузки.
- 3-классовая голова собирается из 19-классового чекпоинта (проверено).

### EfficientViT-B0 — инференс готов, обучение — нет

- Код: `mit-han-lab/efficientvit`, commit `de7d7733cc0329f391b33f1f459271562ec27bd5`.
- Веса: официальный HF, Apache-2.0.
- Официального `train_efficientvit_seg_model.py` в репозитории нет (есть
  demo/eval); для дообучения нужен свой цикл или сторонний trainer.
- На macOS репозиторий импортирует `triton` (нет колёс), `onnx`/`onnxsim` и
  `segment_anything`; прототип ставит заглушки. Для production-адаптера это
  нужно оформить явно или запускать на Linux.
- Разумная роль: лёгкий inference-baseline/резерв, а не основной обучаемый
  контроль.

## 8. Риски и что осталось

1. **PIDNet weights**: архивировать проверенный файл и SHA-256 или получить
   официальную ссылку. Иначе для статьи использовать EfficientViT.
2. **Semantic contract**: **выполнено как представление** — `region_prediction`
   переводит карту классов в `Prediction` связными компонентами табака и
   сорняка; почва остаётся в `native.class_map`. Отдельный `SemanticPrediction`
   не вводился; это осознанное представление для интерфейса, а не instance-
   сегментация.
3. **Multi-artifact path**: **выполнено** — `ModelSpec.config` и указатель
   `<id>.json` используются RT-DETRv2/PIDNet/EfficientViT.
4. **Pilot**: smoke-прогоны на 4–6 изображениях выполнены; нужен пилот на
   всём разбиении с `manifest.json`, метриками и замером памяти; бюджет —
   ограниченный пилот, не полное обучение.
5. **Лицензии**: RT-DETRv2 Apache-2.0; PIDNet MIT (зеркало MIT); EfficientViT
   Apache-2.0; D-FINE Apache-2.0, но Objects365-чекпоинты имеют условия
   датасета — использовать COCO-only вариант.

## 9. Порядок внедрения

1. **Осталось:** зафиксировать решение по PIDNet-весам (архив + SHA или
   EfficientViT).
2. **Выполнено:** `rt-detrv2-s` — адаптер, реестр, `MODELS`, тесты,
   артефакты config+weights, COCO-обучение.
3. **Выполнено:** `pidnet-s` и `efficientvit` — `semantic_control` с тремя
   классами, семантический цикл, адаптеры и тесты.
4. **Выполнено:** семантическая карта переводится в `Prediction` областями;
   отдельный тип не потребовался.
5. **Осталось:** полный пилот на всём датасете, COCO mAP для RT-DETRv2,
   замер памяти; только после этого переносить числа в статью.

## 10. Воспроизведение

```bash
# Необязательные зависимости прототипов
.venv-notebooks/bin/pip install -r manual_notebooks/requirements-prototypes.txt

# Все три прототипа (скачают веса и клонируют код в игнорируемые каталоги)
.venv-notebooks/bin/python -m manual_notebooks.prototypes.run all

# Один бэкенд
.venv-notebooks/bin/python -m manual_notebooks.prototypes.run rtdetrv2
```

Код прототипов: [manual_notebooks/prototypes](../manual_notebooks/prototypes/README.md).
Веса: `weights/prototypes/` (Git-ignored). Клоны: `experiments/.prototypes/`
(Git-ignored). Результаты: `manual_notebooks/prototypes/results.json`.


## 11. Интеграция (2026-12-08)

Бэкенды добавлены в рабочий контур проекта:

- **Реестр и фабрика:** `rt-detrv2-s`, `pidnet-s`, `efficientvit` включены в
  `scripts/registry.py` (download/train/predict), `get_backend` и
  `ModelSpec.unavailable_reason`. Семейства `rt-detrv2`/`pidnet` остаются
  отключёнными: нужен конкретный вариант.
- **Артефакты:** `ModelSpec` получил `config`, `url`, `sha256`.
  `artifacts.resolve_artifacts` и `trained_artifacts` используют пару
  «конфиг + веса» и указатель `weights/trained/<id>.json`.
- **Исходники:** `scripts/backends/_vendor.py` выгружает закреплённые коммиты
  в `experiments/.backends/` (Git-ignored); discovery и `weight_status` этого
  не делают.
- **RT-DETRv2:** `scripts/backends/rtdetrv2.py` — официальный конфиг/веса,
  COCO-пилот на `export_coco`, официальный критерий, `best.pth`/`last.pth`,
  `config.yml` с числом классов и `eval_spatial_size`. Обучение на MPS
  отклоняется понятной ошибкой (`grid_sampler_2d_backward`); инференс на MPS
  работает.
- **PIDNet/EfficientViT:** `scripts/semantic_control.py` готовит трёхклассовые
  маски (0=soil, 1=tobacco, 2=weed); `scripts/backends/semantic.py` — общий
  CE-цикл, mIoU/pixel accuracy, `region_prediction` для интерфейса.
- **Приложение:** `visual_app/bridge/providers.py` проверяет новые зависимости;
  discovery показывает три модели как `trainable`/`predictable`; инференс
  через `bridge/main.py run` проверен для всех трёх.

Проверки: 18 новых автономных тестов, 160 тестов `manual_notebooks` (4
известных падения среды), 85 тестов `visual_app`. Реальные smoke-прогоны:
RT-DETRv2 — 1 эпоха, 128 px, 4 train/2 val изображения; PIDNet-S и
EfficientViT-B0 — 1 эпоха, 128 px, трёхклассовые маски, `status=complete`.

Остаётся: полный пилот на всём датасете, COCO mAP для RT-DETRv2 и решение по
провенансу весов PIDNet. Семантическое предсказание остаётся представлением
областей (не instance-сегментацией); почва хранится в `native.class_map`.
