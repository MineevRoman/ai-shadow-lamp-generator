# Руководство пользователя, справочник CLI и REST API

Подробная документация по режимам работы `ai-shadow-lamp-generator` (`silhouette-forge`), параметрам командной строки, формату отчётов, локальному веб-интерфейсу и диагностике ошибок.

---

## 1. Жизненный цикл ассетов

В проекте действует строгое разделение исходных данных, временных сборок и финальных моделей:

```text
source/  --->  outputs/<run_id>/  --->  production/<name>/
```

- **`source/`** — входные фотографии и силуэты, шаблоны промптов (`source/prompts/`) и пресеты LED (`source/presets/led_presets.yaml`).
- **`outputs/<run_id>/`** — результаты конкретной генерации (в `.gitignore`). Можно свободно перезаписывать и сравнивать варианты.
- **`production/<name>/`** — проверенные релизы для печати. Записывать сюда напрямую нельзя: перенос выполняется только командой `promote` (или `POST /api/runs/{run_id}/promote`) после проверки контрольных сумм SHA-256, водонепроницаемости, связности (`connected_components == 1`) и оптического порога `stencil_iou >= 0.92`.

---

## 2. Основные режимы и понятия

### Полярность проекции (`--polarity`)
- **`light_silhouette`** (по умолчанию) — сам объект **вырезается** из стенки абажура (`solid = 0`), окружающий пластик остаётся непрозрачным (`solid = 1`). На тёмную стену проецируется **светящийся силуэт**. Внутренние светлые детали (например, глаза кота или отверстие в кольце) становятся «плавающими островами» и автоматически соединяются перемычками.
- **`dark_shadow`** — вокруг объекта вырезается световое окно с прочной внешней рамкой, а сам объект остаётся из пластика (`solid = 1`) и отбрасывает **тёмную тень внутри светлого ореола**. Чтобы объект не слипался с рамкой окна, сегментатор автоматически добавляет внутренний зазор (ореол `+0.05` к `window_margin_ratio`).

### Режим ИИ-сегментации (`--ai-mode`)
- **`auto`** (по умолчанию):
  1. Если у файла есть альфа-канал (`RGBA`, `LA` или `P` с прозрачностью) и доля прозрачных пикселей лежит в диапазоне `(5%, 95%)` — используется альфа-канал (`method: alpha_channel`), нейросеть не запускается.
  2. Иначе вычисляется яркость по ITU-R BT.709. Если не менее `85%` пикселей имеют яркость `<= 45` или `>= 210` — изображение считается готовым Ч/Б силуэтом и обрабатывается порогом (`method: threshold_bt709`).
  3. Для обычных фотографий со сложным фоном запускается локальная модель `rembg` / `ONNX Runtime` (`isnet-general-use`, веса кэшируются в `models/cache/`).
- **`always`** — принудительно запускает нейросетевое удаление фона `rembg`.
- **`never`** — полностью отключает ИИ и использует только альфа-канал / порог BT.709.

### Форма плафона (`--lamp-type`)
- **`cylinder`** (по умолчанию) — полый цилиндрический абажур с наклонными лучевыми каналами.
- **`box`** — прямоугольный полый короб (квадратное сечение со стороной `2 * inner_radius_mm` внутри).
- **`wall_mount`** — **настенная лампа с круговым ореолом 360°**: плоская задняя монтажная пластина (под замочную скважину сверху, два потайных отверстия M4 и нижний кабель-канал `-Y`), закрытая передняя антибликовая крышка и поворотный байонет на 3 лепестка (`split-parts`) либо монолитный купол со сводом 45° (`single-body`). Свет проецируется назад на стену `Z = 0` со всех сторон от лампы. Рекомендуется `--projection-width-mm 420` и `--led-preset point_led_5mm`.

### Режим сборки (`--assembly-mode`)
- **`split-parts`** (по умолчанию) — раздельные `shade.stl` и `base.stl`, каждая деталь лежит плоско на столе `Z = 0`. В базе вырезается посадочный паз с радиальным зазором `clearance_mm = 0.25 мм`.
- **`single-body`** — монолитная деталь `lamp_single_body.stl`, где плафон перекрывается с основанием базы без зазора и объединяется через `manifold3d` в одну связную компоненту (`connected_components == 1`).

### Повторение проекции (`--repeat-count`)
- Значение от `1` до `4`:
  - `1` — проекция только на переднюю стену `+Y`.
  - `2` — две одинаковые проекции напротив друг друга (`0°` и `180°`).
  - `4` — четыре проекции по кругу (`0°`, `90°`, `180°`, `270°`).
  - Валидатор автоматически проверяет, чтобы сектора не перекрывались: `repeat_count * angular_span_deg <= 345°`.

---

## 3. Справочник CLI-команд

Точки входа `ai-shadow-lamp` и `silhouette-forge` полностью идентичны. Ниже используются вызовы через `uv run ai-shadow-lamp`.

### `examples` — генерация тестовых изображений
```bash
uv run ai-shadow-lamp examples
```
Создаёт в `source/examples/`:
- `asymmetric_cat.png` — асимметричный кот со светлыми глазами (проверяет отсутствие зеркального переворота и авто-мостики);
- `concentric_rings.png` — концентрические кольца (проверяет цепочечный бриджинг вложенных островов);
- `synthetic_photo.png` — цветное RGB-изображение с градиентным фоном (для проверки ИИ-режима).

### `extract` — только извлечение силуэта и лечение островов
```bash
uv run ai-shadow-lamp extract <image> [ОПЦИИ]
```

| Опция | По умолчанию | Описание |
| :--- | :--- | :--- |
| `--out-dir` | `outputs/extract` | Каталог для сохранения `mask_raw.png` и `mask_bridged.png` |
| `--ai-mode` | `auto` | `auto` \| `always` \| `never` |
| `--polarity` | `light_silhouette` | `light_silhouette` \| `dark_shadow` |
| `--invert` | `False` | Инвертировать выделенный объект (например, белый силуэт на чёрном фоне) |
| `--resolution` | `512` | Разрешение квадратного холста маски (`128..2048`) |

### `build` — полный пайплайн генерации 3D-модели
```bash
uv run ai-shadow-lamp build <image> [ОПЦИИ]
```

| Опция | По умолчанию | Допустимые значения / диапазон | Описание |
| :--- | :--- | :--- | :--- |
| `--lamp-type` | `cylinder` | `cylinder` \| `box` \| `wall_mount` | Форма абажура |
| `--assembly-mode` | `split-parts` | `split-parts` \| `single-body` | Раздельные детали или монолитный корпус |
| `--polarity` | `light_silhouette` | `light_silhouette` \| `dark_shadow` | Светлый силуэт или тёмная тень |
| `--led-preset` | `led_tealight_38mm` | Ключ из `led_presets.yaml` | Аппаратный пресет источника света |
| `--ai-mode` | `auto` | `auto` \| `always` \| `never` | Стратегия сегментации |
| `--wall-thickness-mm` | `1.6` | `1.2..5.0` | Толщина стенки плафона (мм) |
| `--projection-width-mm` | `220.0` | `40.0..1200.0` | Ширина проекции на стене (мм) |
| `--wall-distance-mm` | `250.0` | `80.0..1500.0` | Расстояние от LED до стены `Y = +D_wall` (мм) |
| `--sector-angle-deg` | `360.0` | `20.0..360.0` | Угловой размер сектора проекции для `wall_mount` (°) |
| `--sector-center-deg` | `90.0` | `0.0..359.9` | Направление центра сектора (`90°` — вверх над лампой, `0°` — справа, `180°` — слева, `270°` — вниз) |
| `--sector-mapping` | `auto` | `auto` \| `planar` \| `arc` \| `canvas` | Укладка картинки в сектор: `planar` (ровно без искажений, `≤ 160°`), `arc` (дугой/веером, `20°..360°`), `canvas` (готовый круг 360°); `auto` выбирает `planar` при `≤ 135°`, `arc` при `135°..359.5°`, `canvas` при `360°` |
| `--repeat-count` | `1` | `1..4` | Количество копий силуэта вокруг оси `Z` |
| `--invert` | `False` | флаг | Инвертировать яркость/маску объекта |
| `--run-id` | UTC-метка | строка | Имя папки результата в `outputs/` |

Дополнительные параметры (доступны через Python API `PipelineConfig` в `pipeline/config.py`):
- `SilhouetteConfig`: `ai_model` (`isnet-general-use` | `u2net` | `silueta`), `canvas_resolution` (`512`, `128..2048`), `threshold` (`128`, `1..254`), `window_margin_ratio` (`0.08`, `0.03..0.25`), `min_bridge_width_mm` (`1.4`, `1.2..5.0`), `min_feature_area_mm2` (`1.2`, `0.4..25.0`), `simplify_tolerance_mm` (`0.12`, `0.02..1.0`).
- `LampGeometryConfig`: `inner_radius_mm` (`36.0`, `22.0..120.0`), `total_height_mm` (`96.0`, `45.0..250.0`), `base_plate_height_mm` (`4.0`, `2.4..15.0`), `bottom_collar_height_mm` (`14.0`, `8.0..40.0`), `top_rim_height_mm` (`8.0`, `4.0..30.0`), `led_z_mm` (`52.0`, `15.0..220.0`), `clearance_mm` (`0.25`, `0.10..0.60`), `cylinder_sections` (`128`, `64..360`).
- `PipelineConfig`: `min_stencil_iou` (`0.92`, `0.5..1.0`).

### `validate` — проверка готового STL-файла
```bash
uv run ai-shadow-lamp validate production/asymmetric_cat/shade.stl
```
Печатает JSON-отчёт (`is_watertight`, `is_winding_consistent`, `volume_mm3`, `connected_components`, `degenerate_faces`, `bbox_min_mm`, `bbox_max_mm`, `z_min_mm`, `passed`, `errors`). При нарушении инвариантов завершается с кодом `1`.

### `promote` — промоушен проверенной сборки в `production/`
```bash
uv run ai-shadow-lamp promote <run_id> [--name <имя_релиза>]
```
Повторно сверяет SHA-256 всех файлов, `all_meshes_watertight`, `connected_components == 1` и `stencil_iou >= min_stencil_iou`, затем копирует финальные файлы в `production/<name>/` и формирует `manifest.json`.

### `serve` — запуск локального Web UI и REST API
```bash
uv run ai-shadow-lamp serve --host 127.0.0.1 --port 8000
```

---

## 4. Состав артефактов и расшифровка `report.json`

### Файлы в `outputs/<run_id>/`
| Файл | Назначение |
| :--- | :--- |
| `shade.stl` | Бинарный STL плафона, поставленный ровно на `Z = 0` для печати |
| `base.stl` | Бинарный STL базы с посадочным пазом, гнездом LED и задним кабель-каналом (`-Y`) |
| `lamp_single_body.stl` | Единый монолитный STL (создаётся только при `--assembly-mode single-body`) |
| `lamp_assembly.3mf` | Мульти-объектная сборка (`base` + `shade`) в мировых координатах для OrcaSlicer / Bambu Studio |
| `mask_raw.png` | Исходная бинарная маска до удаления мелких артефактов и установки перемычек |
| `mask_bridged.png` | Цветная карта готового трафарета: пластик — тёмно-серый, вырез — светло-кремовый, добавленные авто-мостики — оранжевый (`#ff6b35`) |
| `shadow_preview.png` | Визуальная симуляция тени на стене с учётом диаметра излучателя (тёплый свет LED) |
| `unfolded_stencil.svg` | Векторная 2D-развёртка вырезов в миллиметрах (для проверки или импорта в CAD) |
| `report.json` | Полный JSON-отчёт: конфиг, метрики, проверки сеток и SHA-256 всех файлов |

При промоушене в `production/<name>/` переносятся `shade.stl`, `base.stl`, `lamp_assembly.3mf`, `shadow_preview.png`, `mask_bridged.png`, `unfolded_stencil.svg` (плюс `lamp_single_body.stl`, если был создан) и файл `manifest.json`.

### Метрики в `report.json -> metrics`
- **`stencil_iou`** — точность совпадения тени от повторно загруженного `shade.stl` с исправленной маской `mask_bridged.png`. Релизный гейт: `>= 0.92`.
- **`target_iou`** — совпадение тени с исходной маской `mask_raw.png` (отличается от `stencil_iou` на площадь добавленных перемычек и удалённой пыли).
- **`mirrored_target_iou`** — IoU с горизонтально отзеркаленной исходной маской; на асимметричном силуэте должно быть заметно ниже `target_iou` (доказывает отсутствие зеркального переворота).
- **`penumbra_mm`** — геометрическая ширина полутени на стене при выбранном пресете LED.
- **`initial_islands`** / **`bridges_added`** / **`remaining_islands`** — сколько плавающих островов найдено изначально, сколько перемычек построено и сколько осталось (`remaining_islands` должно быть `0`).
- **`removed_pinholes`** / **`removed_specks`** — число удалённых микроотверстий и точек мусора с площадью меньше `min_feature_area_mm2`.
- **`all_meshes_watertight`**, **`all_single_component`**, **`passed_optical_gate`** — булевы флаги успешного прохождения всех проверок.

---

## 5. Локальный REST API (`pipeline/web/app.py`)

| Метод и путь | Описание |
| :--- | :--- |
| `GET /` | Отдаёт веб-интерфейс (`pipeline/web/static/index.html`) |
| `GET /api/health` | Проверка живости: `{"status": "ok"}` |
| `GET /api/presets` | Возвращает словарь `presets` из `led_presets.yaml` и `defaults` для `geometry` и `silhouette` |
| `POST /api/generate` | Принимает `multipart/form-data`: обязательное поле `file` и опциональные поля `lamp_type`, `assembly_mode`, `polarity`, `led_preset`, `ai_mode`, `wall_thickness_mm`, `projection_width_mm`, `wall_distance_mm`, `repeat_count`, `invert`. Возвращает `{"run_id", "report", "files"}` |
| `GET /api/runs/{run_id}/files/{filename}` | Скачивание артефакта из `outputs/<run_id>/` с защитой от path traversal |
| `POST /api/runs/{run_id}/promote?name=<name>` | Промоушен запуска в `production/<name>/`; возвращает `{"promoted_to", "name"}` |

---

## 6. Частые ошибки валидации и как их исправить

| Сообщение об ошибке | Причина и решение |
| :--- | :--- |
| `Horizontal angular span (...) must be < 110 deg` | Слишком широкая проекция для выбранного расстояния до стены. Уменьшите `--projection-width-mm` или увеличьте `--wall-distance-mm`. |
| `repeat_count=... overlaps angular sectors` | При повторении по кругу сектора накладываются (`repeat_count * span > 345°`). Уменьшите `repeat_count` или сузьте `projection_width_mm`. |
| `Projected vertical window on lamp wall [...] must fit inside [...]` | Вертикальные лучи задевают нижний воротник или верхний обод плафона. Увеличьте `--wall-distance-mm`, уменьшите `--projection-width-mm`, либо скорректируйте `total_height_mm` / `led_z_mm` в `LampGeometryConfig`. |
| `LED preset '...' requires inner_radius_mm >= ...` | Посадочный диаметр выбранного LED-пресета (например, `bambu_led_kit_mh001` Ø60.5 мм) не помещается внутрь текущего `inner_radius_mm` с учётом зазора и стенки стакана. Увеличьте `inner_radius_mm`. |
| `Extracted subject covers ...% of canvas` | Сплошной белый или чёрный кадр, либо неверная полярность. Проверьте флаг `--invert`, параметр `threshold` или переключите `--ai-mode always`. |
| `Cutout ratio (...) is outside printable range [0.5%, 90%]` | После очистки и авто-перемычек вырез исчез или почти вся стенка вырезана. Упростите силуэт, уменьшите `min_bridge_width_mm` или проверьте `--polarity`. |
| `Promotion failed: stencil_iou (...) < required (0.9200)` | Симуляция тени не прошла порог качества. Проверьте `mask_bridged.png` и `shadow_preview.png`, уменьшите `simplify_tolerance_mm` или проверьте масштаб. |
