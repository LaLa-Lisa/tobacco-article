# Работа с моделями в ручных ноутбуках

Для измерения FPS, задержки и памяти используйте `fps_measure.ipynb`.
Настройки, ограничения, CPU/CUDA и варианты расширения для MPS/Jetson описаны
в [руководстве по измерениям](scripts/benchmark/README.md). Ноутбук использует включённые
`common.MODELS`. Перед замером он проверяет исходные веса и скачивает недостающие
в `weights/original/`. Каждая модель измеряется в отдельном процессе.

Открывайте `models_training.ipynb` из этого каталога в Python-окружении с
Ultralytics, NumPy, pandas, PyYAML, Pillow, IPython и matplotlib. В окружении
проекта `.venv` установлен Ultralytics 8.4.191; эта версия использовалась для
проверки предсказаний на CPU. Окружение `.venv-notebooks` позволяет запускать
автономные тесты, но Ultralytics в нём пока не установлен. Для RF-DETR и новых бэкендов нужна отдельная установка, описанная ниже.

## Выбор моделей и реестр

`common.MODELS` — единственный словарь булевых флагов выбора моделей.
Модели `yolov8n` и `yolo26n` включены. `common.MODELS_REGESTRY` описывает
реализации с теми же ключами; такое написание имени сохранено намеренно.
Метаданные находятся в `scripts/registry.py`.

Перед запуском семейства нужно указать конкретный файл весов. Например:

```python
from dataclasses import replace
import scripts.common as cmn

cmn.MODELS_REGESTRY["rt-detr"] = replace(
    cmn.MODELS_REGESTRY["rt-detr"], checkpoint="rtdetr-l.pt"
)
cmn.MODELS["rt-detr"] = True
```

В реестре задаётся точное имя файла весов исходного проекта.
Например, идентификатору `yolov12n` соответствует `yolo12n.pt`.
Исходные веса сохраняют имя файла провайдера, а копии обученных весов
для удобной загрузки используют `<local-model-id>.pt`.

MMDetection поддерживает детекторы `rtmdet-tiny`, `rtmdet` (вариант s),
`rtmdet-x`, `faster-rcnn` (r50-fpn 1x) и instance-сегментацию `rtmdet-ins`
(tiny). Дополнительно реализованы `rt-detrv2-s` (RT-DETRv2-S), `pidnet-s`
(семантика «почва/табак/сорняк») и `efficientvit` (EfficientViT-B0). Семейства
`rt-detrv2`, `pidnet` и остальные записи без конкретного варианта остаются
отключёнными. Проверка наличия весов доступна без импорта Ultralytics. До
начала скачивания проверяется весь список: неподдерживаемые модели и семейства
без конкретного варианта вызывают понятную ошибку.

## Обучение и предсказание

Параметры и флаг `RUN_TRAINING` задаются в ноутбуке. Включённые модели обучаются последовательно. Записи,
поддерживающие только предсказание, недоступные реализации и семейства без
варианта пропускаются с указанием причины. Некорректный датасет или непредвиденная
ошибка обучения останавливают выполнение; завершённые запуски остаются на диске.

`DatasetSpec` задаёт YAML датасета YOLO и задачу (`detect`, `segment` или `semantic`).
Ultralytics проверяет датасет при обучении; RF-DETR предварительно готовит структуру каталогов. Текущий датасет содержит разметку для детекции; адаптеры
Ultralytics и RF-DETR строят для `segment` полигоны из рамок и маски табака
(см. ниже), MMDetection по-прежнему требует готовых полигонов. Пути разрешаются по правилам Ultralytics: предпочтительны абсолютный
путь к датасету и абсолютные пути в файлах выборок. Пути с `./` отсчитываются
от каталога файла выборки.

### Сегментация экземпляров табака

Задача `segment` в адаптерах Ultralytics и RF-DETR вызывает
`scripts.seg_dataset.stage_segment_dataset`: рамка ∩ маска табака → крупнейшая
8-связная компонента → полигон (`approxPolyDP`). Производный каталог
`<run>/segment/` содержит символьные ссылки на изображения, полигональные
labels и `index.json` с соответствием подготовленных и исходных файлов;
исходные `data.yaml`, разметка и маски не изменяются. Готовые полигональные
labels используются как есть. Источник масок (`semantic_masks` или
`masks/tobacco`), значение класса, число полигонов и пропусков записываются в
`manifest.json` (`segment`). Если нет ни полигонов, ни масок, запуск
останавливается до обучения. MMDetection полигоны из рамок не строит: его
подготовка по-прежнему требует полигональной разметки.

### Семантическая сегментация табака

Задача `semantic` использует не YOLO-полигоны, а PNG-маски датасета
(`semantic_masks/`, `masks/` или `gt_masks/`). Обучение ограничено табаком:
адаптер Ultralytics вызывает `scripts.semantic_dataset.stage_semantic_dataset`,
которая пишет `<run>/semantic.yaml` с `masks_dir`, `nc: 1`, `names: {0: tobacco}`
и `label_mapping`, где значение табака становится 1, а weed и любые другие
значения масок — 255 (`ignore`). Исходный `data.yaml` и маски не изменяются.
Значение табака берётся из `annotations/instances.json` (категория `tobacco`),
а если файла нет — из соглашения датасета (1). Разметка и подготовка описаны
в `manifest.json` запуска (`semantic`).

```python
from scripts.backends import get_backend
from scripts.contracts import DatasetSpec, TrainConfig

spec = cmn.MODELS_REGESTRY["yolo26n-sem"]
backend = get_backend(spec)
run = backend.train(spec, backend.download(spec),
                    DatasetSpec(cmn.DATA_YAML, "semantic"), TrainConfig(device="cuda:0"))
```

Метрики такого запуска — `metrics/mIoU` и `metrics/pixel_acc`; `visual_app`
показывает mIoU. Модели `yolo26n-sem` и `yolo26s-sem` заявлены только для
скачивания и обучения: предсказание семантической карты в общий `Prediction`
пока не переведено. Для `pidnet-s` и `efficientvit` предсказание реализовано:
карта классов переводится в области табака и сорняка (см. ниже).

Каждый запуск сохраняет лучшие и последние веса и файл `manifest.json`.
Он содержит метаданные модели, хеш исходных весов, версию Ultralytics,
заданные и фактические настройки, путь к YAML и задачу датасета, а также метрики.
Для загрузки конкретного эксперимента используйте `run.best_artifacts`;
`weights/trained/<id>.pt` — удобная копия весов последнего успешного запуска.

```python
from scripts.contracts import DatasetSpec, TrainConfig
from scripts.workflows import train_models, load_model

batch = train_models(DatasetSpec(cmn.DATA_YAML), TrainConfig(device="cuda:0"))
run = batch.runs["yolo26n"]
predictor = load_model(run.model_id, run.best_artifacts, device="cuda:0")
results = predictor.predict("image.jpg", imgsz=640, conf=0.25)
```

Предсказание принимает одно изображение: путь к локальному файлу, объект PIL
или массив NumPy формы H×W×3, типа uint8, с порядком каналов BGR.
Модель загружается при первом обращении и переиспользуется объектом predictor.
Результаты содержат массивы NumPy на CPU: рамки, оценки уверенности,
идентификаторы и названия классов, а при наличии — булевы маски в координатах
исходного изображения. `result.native` сохраняет исходный результат Ultralytics
и средства визуализации. Обученные веса не подменяются предобученными автоматически.

## MMDetection: RTMDet, Faster R-CNN и RTMDet-Ins

Для Linux x86-64 с CPU проверено отдельное окружение Python 3.11. Из корня репозитория:

```bash
python3.11 -m venv .venv-mmdetection
source .venv-mmdetection/bin/activate
python -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install --only-binary=mmcv --find-links https://download.openmmlab.com/mmcv/dist/cpu/torch2.1/index.html -r manual_notebooks/requirements-mmdetection.txt
python -m pip install jupyterlab -r manual_notebooks/scripts/benchmark/requirements.txt
python -m jupyterlab
```

Для CUDA выберите совместимые сборки PyTorch, torchvision и MMCV с операторами для той же версии CUDA. [Инструкция MMDetection](https://mmdetection.readthedocs.io/en/v3.3.0/get_started.html)

В ядре этого окружения выберите детектор перед скачиванием:

```python
from scripts import common as cmn
from scripts.backends import get_backend
from scripts.contracts import DatasetSpec, TrainConfig
from scripts.workflows import train_models, load_model

cmn.MODELS.update(dict.fromkeys(cmn.MODELS, False))
cmn.MODELS["rtmdet-tiny"] = True
spec = cmn.MODELS_REGESTRY["rtmdet-tiny"]
initial = get_backend(spec).download(spec)
batch = train_models(DatasetSpec(cmn.DATA_YAML), TrainConfig(epochs=1, device="cpu"))
```

Адаптер берёт конфигурацию из пакета MMDetection 3.3.0 и сохраняет её рядом с исходными весами.
Варианты `rtmdet` (s), `rtmdet-x`, `faster-rcnn` (r50-fpn 1x) и `rtmdet-ins` (tiny)
задают имя конфига в `constructor`, а файл весов — в `checkpoint` реестра; размер
не выводится из идентификатора. Для `rtmdet-ins` обучение требует полигональной
разметки: текущий детекционный датасет её не содержит, поэтому предсказание
работает, а обучение останавливается понятной ошибкой о несовместимой разметке.
В каталоге запуска находятся `config.py`, COCO JSON каждой исходной выборки, лучшие и последние веса,
а также манифест с контрольными суммами исходных данных и метриками валидации.
Пилот использует постоянный learning rate из исходного конфига, масштабирование с сохранением пропорций,
дополнение до квадрата и случайное горизонтальное отражение при обучении. Размер входа кратен 32.
Лучшая эпоха выбирается по `coco/bbox_mAP` на val. Параметр `num_workers` задаётся в
`backend_options["mmdetection"]`. Устройства задаются как `cpu` или `cuda:N`.

```python
from scripts.artifacts import trained_artifacts

artifacts = trained_artifacts(spec)  # Указатель на лучшую эпоху последнего успешного запуска
predictor = load_model(spec.id, artifacts, device="cpu")
predictions = predictor.predict(cmn.DATASET_PATH / "images/image_000001.png", conf=0.25)
CHECKPOINTS = {spec.id: artifacts}  # Для run_benchmarks в fps_measure.ipynb
```

Указатель `weights/trained/rtmdet-tiny.json` содержит пути к паре файлов в каталоге запуска.
Повторный вызов `train_models` пропускает готовую пару. Для отдельного эксперимента вызовите
`get_backend(spec).train(spec, initial, dataset, config)` и используйте `run.best_artifacts` или
`run.last_artifacts`. Прежние каталоги запусков сохраняются.

Проверка на CPU выполнена с Python 3.11.14, PyTorch 2.1.0+cpu, torchvision 0.16.0+cpu,
MMCV 2.1.0, MMEngine 0.10.7 и MMDetection 3.3.0. На синтетических изображениях проверены
скачивание, одна эпоха обучения, загрузка лучшей эпохи, три типа входного изображения и отдельный процесс измерения FPS.
Качество детекции табака и производительность на полевых данных требуют отдельных экспериментов.

## Предсказание по подсказкам

Адаптер поддерживает текстовые подсказки YOLOWorld и YOLOE, визуальные подсказки
YOLOE, точки и рамки семейства SAM, подсказки FastSAM, а также текст и примеры
объектов SAM3. Примеры приведены в ноутбуке. Текстовые классы YOLOWorld и YOLOE
сохраняются в объекте predictor до замены. Для независимого состояния подсказок
создайте новый predictor.

Семейство SAM и FastSAM здесь поддерживают только предсказание.
Нормализованные результаты не назначают семантические классы маскам,
полученным без классификации. Текст и примеры объектов в SAM3 обрабатываются
через семантический интерфейс, точки и рамки — через интерактивный.
Сопровождение объектов на видео с сохранением состояния в этот API не входит.
Некоторые операции требуют дополнительных зависимостей Ultralytics или
отдельного разрешения на получение весов. Скачанные вручную веса поместите
по пути исходных весов, заданному в реестре.

Документация исходных интерфейсов:
[модели Ultralytics](https://docs.ultralytics.com/models/),
[YOLOE](https://docs.ultralytics.com/models/yoloe/),
[SAM3](https://docs.ultralytics.com/models/sam-3/).

## Проверка

Из корня репозитория:

```bash
.venv-notebooks/bin/python -m unittest discover -s manual_notebooks/tests -v
```

Тесты используют временные файлы и имитации провайдеров; скачивание весов,
GPU и обучение не требуются. Реальное предсказание на CPU проверено отдельно
для двух включённых моделей. Остальные конструкторы и передача подсказок
проверены с имитациями провайдеров. Короткие реальные прогоны обучения
выполнены для семантики (`yolo26n-sem`) и сегментации экземпляров
(`yolov8n-seg`, `rf-detr-seg-n`); предсказание по подсказкам SAM3 не
запускалось.

## Подготовка нового датасета

Общий путь датасета — `data/tobacco_migrated`, конфигурация — `data.yaml`.
Перед обучением запустите `dataset_notebooks/07_prepare_yolo_split.ipynb`
с `RUN_SPLIT = True`. Он создаёт новое случайное разбиение 80/10/10
с фиксируемым seed, без использования кампаний и прежних разбиений.
Пути обученных весов и правила пропуска существующих весов не изменены.

## Бэкенд RF-DETR

Установка в окружение ноутбука: `pip install -r manual_notebooks/requirements-rfdetr.txt`
(из корня репозитория). Адаптер рассчитан на RF-DETR 1.12.1.
Доступны `rf-detr-n`, `rf-detr-s`, `rf-detr-m`, `rf-detr-l` и соответствующие
`rf-detr-seg-n/s/m/l`. Новые варианты выключены; включайте их через `cmn.MODELS`
до скачивания. Семейства `rf-detr` и `rf-detr-seg` требуют явных конструктора
и файла весов. Ultralytics RT-DETR остаётся отдельной записью `rt-detr`.

RF-DETR поддерживает скачивание, обучение и предсказание для детекции и
сегментации экземпляров. Исходный YOLO YAML преобразуется в каталог со ссылками
на изображения и разметку внутри запуска: сохраняются исходные train/val/test,
порядок классов, хеши YAML, списков, изображений и разметки. Исходные файлы не
меняются. Отсутствующая разметка означает негативное изображение. Для сегментации
адаптер сначала вызывает `stage_segment_dataset` и готовит полигоны из рамок и
маски табака (см. выше), а затем `stage_dataset`; готовый полигональный YAML
используется как есть, прямоугольники в маски не превращаются. Происхождение
полигонов записывается в `manifest.json` (`segment`).

`TrainConfig.backend_options` задаёт параметры конкретного провайдера:
`{"ultralytics": {"workers": 0, "plots": True}, "rfdetr": {"num_workers": 0}}`.
Они перекрывают одноимённые общие `options`. Общие поля нельзя переопределять
через options. Размер изображения детекторов кратен 32; сегментации Nano — 12,
остальных вариантов — 24. Например, 384 подходит всем указанным вариантам.
Настройки разрешения не округляются. Подсказки RF-DETR не поддерживаются.

`run.best_artifacts` указывает на `checkpoint_best_total.pth`, `last_artifacts` —
на `last.ckpt`. Копия последних успешных лучших весов сохраняет совместимый путь
`weights/trained/<id>.pt`; расширение не меняет формат содержимого. Загрузка
восстанавливает архитектуру, классы и разрешение из метаданных весов. `imgsz`
при предсказании должен совпадать с этим разрешением; `conf` задаёт порог.
Нормализованный результат можно показать через `scripts.visualization.plot_prediction`.

Документация: [обучение](https://rfdetr.roboflow.com/latest/learn/train/),
[датасеты](https://rfdetr.roboflow.com/latest/learn/train/dataset-formats/).


## Бэкенды RT-DETRv2, PIDNet и EfficientViT

Установка: `pip install -r manual_notebooks/requirements-backends.txt`.
Исходники провайдеров не публикуются в PyPI: `scripts/backends/_vendor.py`
выгружает закреплённые коммиты в `experiments/.backends/` (Git-ignored).
Discovery и `weight_status` не клонируют репозитории и не импортируют torch.

- `rt-detrv2-s` — детектор COCO. `download` публикует конфиг и веса рядом с
  `weights/original/`; `artifacts.py` использует указатель `<id>.json`.
  Обучение — контролируемый пилот на `export_coco` с официальной моделью и
  критерием RT-DETR: число классов берётся из датасета, `PResNet.pretrained`
  выключен, `eval_spatial_size` равен размеру запуска. Метрика запуска —
  train/val loss; COCO mAP пока не считается. Обучение на MPS отклоняется
  понятной ошибкой: обратный проход deformable attention требует
  `grid_sampler_2d_backward`, которого нет в MPS; инференс на MPS работает.
  COCO-веса — только стартовая точка, а не модель табака: после дообучения
  на датасете проекта класс 0 становится `tobacco` и защитный контур
  интерфейса начинает работать. Все три записи по умолчанию выключены в
  `common.MODELS`; включайте нужную.
- `pidnet-s` и `efficientvit` — трёхклассовая семантика `0=soil, 1=tobacco,
  2=weed`. `scripts/semantic_control.py` проверяет маски 0/1/2 и сохраняет
  исходные train/val/test; общий `scripts/backends/semantic.py` обучает
  CE-пилот, считает mIoU и pixel accuracy, сохраняет best/last.
- Предсказание семантики возвращает `Prediction` со связными компонентами
  табака и сорняка; почва остаётся в `native.class_map`. Для проектной
  трёхклассовой модели классы приводятся к соглашению интерфейса:
  tobacco → 0, weed → 2, soil не выдаётся. Это представление для интерфейса и
  метрик, а не instance-сегментация. Предобученные Cityscapes-веса не значат
  табак: до дообучения их регионы — демонстрация, а не контроль.
- Веса PIDNet: официальные ссылки автора мертвы (404/401). Используется
  HF-зеркало; все 453 базовых тензора и выходы совпадают с копией Qualcomm AI
  Hub. Перед публикацией нужно заархивировать файл с SHA-256 или получить у
  авторов новую ссылку.
- EfficientViT на macOS импортирует `triton`/`onnx`/`onnxsim`; адаптер ставит
  минимальные заглушки, не участвующие в вычислениях. Официального
  seg-обучения в репозитории нет, поэтому используется общий семантический
  цикл проекта.

Пилотные циклы приводят кадр к квадратному `image_size` без letterbox; для
сравнения с официальным протоколом обучения это нужно заменить на resize с
сохранением пропорций и pad/crop.

`TrainConfig.backend_options` для новых провайдеров принимает `lr`,
`weight_decay`, `num_workers` и `grad_clip`; общие поля переопределять нельзя.
Обучение пишет `best.pth`, `last.pth`, `config.yml` и `manifest.json`, а
`weights/trained/<id>.json` публикует пару «конфиг + веса».
