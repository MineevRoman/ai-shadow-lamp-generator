# AI Shadow Lamp Generator (`silhouette-forge`)

Генератор 3D-печатных оптически точных ламп-проекторов теней из любого изображения или силуэта. Пайплайн автоматически выполняет:

1. **Сегментацию объекта** — на обычных фотографиях через ИИ (`ISNet` / `rembg`, `ONNX Runtime CPU`), а на готовых Ч/Б силуэтах и прозрачных PNG — быстрый детерминированный обход по яркости ITU-R BT.709 или альфа-каналу.
2. **Лечение 2D-топологии** — 4-связный поиск «плавающих островов» (например, глаз или внутренних колец) и автоматическую установку структурных перемычек по кратчайшему пути (`min_bridge_width_mm >= 1.2 мм`).
3. **Обратное оптическое проектирование** — вычитание усечённых 3D-пирамид лучей (`manifold3d`) вместо наивной нормальной экструзии, чтобы стенки отверстий совпадали с направлением света от излучателя и не давали паразитных теней.
4. **Параметрическую CAD-базу** — построение подставки под конкретный LED-пресет с посадочным пазом и задним кабель-каналом (`-Y`) на `build123d`.
5. **Строгую проверку и экспорт** — контроль 2-manifold (`is_watertight`, `is_winding_consistent`, `volume > 0`, `connected_components == 1`, `Z >= 0`) и прямую перспективную симуляцию тени с порогом качества **`stencil_iou >= 0.92`**.

---

## Быстрый старт

### 1. Установка зависимостей (Python 3.12 через `uv`)

```bash
uv sync --python 3.12
```

### 2. Генерация тестовых примеров (опционально)

```bash
uv run ai-shadow-lamp examples
```

Команда создаёт три эталонных файла в `source/examples/`: `asymmetric_cat.png`, `concentric_rings.png` и `synthetic_photo.png`.

### 3. Сборка лампы из CLI

Обе команды — `ai-shadow-lamp` и `silhouette-forge` — запускают один и тот же CLI-интерфейс:

```bash
# Цилиндрический абажур + отдельная база под LED-свечу 38 мм
uv run ai-shadow-lamp build source/examples/asymmetric_cat.png \
  --lamp-type cylinder \
  --assembly-mode split-parts \
  --led-preset led_tealight_38mm \
  --run-id my-cat

# Эквивалентный алиас: прямоугольный короб с точечным светодиодом 5 мм
uv run silhouette-forge build source/my_art.png \
  --lamp-type box \
  --led-preset point_led_5mm

# Настенный гексагон 360° (6 плоских панелей + центральный столб LED + круглая закрывашка)
# Версия без передней крышки (--no-cap):
uv run ai-shadow-lamp build source/spartan_omega_360_stencil.png \
  --lamp-type wall_hex \
  --polarity dark_shadow \
  --ai-mode never \
  --led-preset smd_point_1mm \
  --projection-width-mm 1000 \
  --no-cap \
  --run-id wall-hex-spartan-omega-360-nocap

# Настенная лампа 360° с круговым узором (крепление на замочную скважину + M4 и байонет)
uv run ai-shadow-lamp build source/examples/circular_mandala.png \
  --lamp-type wall_mount \
  --led-preset point_led_5mm \
  --projection-width-mm 420 \
  --run-id demo-wall-mandala

# Настенная лампа 360° в плоском круглом корпусе без внешнего фланца (стиль «КИНО», dark_shadow)
uv run ai-shadow-lamp build source/yuri_khoy_round_stencil.png \
  --lamp-type wall_round \
  --polarity dark_shadow \
  --led-preset point_led_5mm \
  --projection-width-mm 1050 \
  --lamp-center-x 0.50 \
  --lamp-center-y 0.72 \
  --subject-scale 0.95 \
  --no-bridges \
  --run-id wall-yuri-khoy-round

# Прямоугольный настенный короб 360° (без внешнего фланца, внутренний фиксатор)
uv run ai-shadow-lamp build source/sektor_gaza_kino_stencil_nobridge.png \
  --lamp-type wall_box \
  --polarity dark_shadow \
  --led-preset point_led_5mm \
  --projection-width-mm 750 \
  --no-bridges

# Настенная лампа по картинке в ограниченном угловом секторе (110° ровно над лампой)
uv run ai-shadow-lamp build source/examples/asymmetric_cat.png \
  --lamp-type wall_mount \
  --sector-angle-deg 110 \
  --sector-center-deg 90 \
  --sector-mapping planar \
  --projection-width-mm 500 \
  --led-preset point_led_5mm
```

### 4. Проверка и промоушен в `production/`

Все сырые сборки сохраняются в `outputs/<run_id>/`. После того как `report.json` подтвердит водонепроницаемость и `stencil_iou >= 0.92`, переведите сборку в продакшен:

```bash
uv run ai-shadow-lamp promote my-cat --name asymmetric_cat
```

### 5. Запуск локального веб-интерфейса

```bash
uv run ai-shadow-lamp serve --host 127.0.0.1 --port 8000
```

После запуска откройте `http://127.0.0.1:8000` в браузере (поддерживаются загрузка фото, настройка параметров, просмотр маски с перемычками, симуляция тени, интерактивное 3D-превью `Three.js` и кнопка промоушена).

---

## Структура каталогов

```text
.
├── AGENTS.md                         # Инженерные инварианты, DFM-правила и оптический гейт
├── pyproject.toml                    # Зависимости (Python >=3.12,<3.14), CLI-алиасы, ruff и pytest
├── pipeline/                         # Основной код пайплайна
│   ├── config.py                     # Pydantic-схемы параметров и загрузка LED-пресетов
│   ├── examples.py                   # Генератор эталонных силуэтов и синтетического фото
│   ├── cli.py                        # Команды examples, extract, build, validate, promote, serve
│   ├── silhouette/                   # Этап 1: сегментация, 4-связный авто-бриджинг, векторизация
│   ├── geometry/                     # Этап 2: лучевые фрустумы, manifold3d, абажуры и база build123d
│   ├── validation/                   # Этап 3: проверки 2-manifold и перспективный симулятор тени
│   ├── export/                       # Этап 4: экспорт STL/3MF/SVG/PNG, SHA-256 и промоутер
│   └── web/                          # FastAPI REST API и одностраничный Three.js превьюер
├── tests/                            # Набор тестов pytest (геометрия, оптика, CLI, Web API)
├── models/registry.yaml              # Реестр моделей сегментации (isnet-general-use, u2net, silueta)
├── source/
│   ├── examples/                     # Эталонные входные изображения
│   ├── presets/led_presets.yaml      # Аппаратные пресеты посадочных мест и излучателей LED
│   └── prompts/                      # Шаблоны промптов и правила генерации трафаретов (image_generation_rules.md)
├── docs/
│   ├── wall-hex-assembly.md          # Сборка гексагон-лампы (столб LED, прозрачная трубка, закрывашка, панели 1..6)
│   ├── printing-guide.md             # Руководство по 3D-печати и безопасности LED
│   ├── user-guide.md                 # Полное руководство пользователя
│   └── math-and-optics.md            # Оптика обратной проекции и симуляция тени
│   └── prompts/silhouette_cleanup.md # Шаблоны промптов для подготовки чистых Ч/Б силуэтов
├── outputs/<run_id>/                 # Временные артефакты генерации (в .gitignore)
├── production/<name>/                # Проверенные финальные релизы (STL, 3MF, SVG, manifest.json)
├── mcp/                              # Конфигурация и инструкция для Print3D / OpenSCAD MCP
├── docs/                             # Документация проекта на русском языке
└── .agents/skills/                   # Проектные скилы для агентной разработки и проверки
```

---

## Поддерживаемые LED-пресеты (`source/presets/led_presets.yaml`)

| Ключ пресета | Описание | Ø излучателя | Посадка (Ø × глубина) |
| :--- | :--- | :--- | :--- |
| `led_tealight_38mm` | Светодиодная чайная свеча (38–39 мм) | `8.0 мм` | `39.5 × 12.0 мм` |
| `bambu_led_kit_mh001` | Bambu LED Lamp Kit MH001 (шайба 60 мм, USB) | `12.0 мм` | `60.5 × 10.0 мм` |
| `point_led_5mm` | Точечный светодиод 5 мм High-CRI (резкая тень) | `3.0 мм` | `6.0 × 8.0 мм` |
| `smd_point_1mm` | Открытый кристалл SMD/COB 1.2 мм без рассеивателя (ультрарезкая тень) | `1.2 мм` | `6.0 × 6.0 мм` |

> **Безопасность:** все конструкции рассчитаны **строго на холодные LED-излучатели**. Никогда не используйте восковые свечи, открытый огонь или лампы накаливания/галогеновые лампы в деталях из PLA (температура размягчения ~`55 °C`).

---

## Документация

- [Руководство пользователя, справочник CLI и REST API](docs/user-guide.md)
- [Математика, система координат и оптика проекции](docs/math-and-optics.md)
- [Руководство по 3D-печати, настройкам слайсера и сборке](docs/printing-guide.md)
- [Настройка MCP-серверов и замкнутый цикл верификации](mcp/README.md)
- [Шаблоны промптов для подготовки силуэтов](source/prompts/silhouette_cleanup.md)

---

## Тестирование и линтинг

```bash
uv run pytest -v
uv run ruff check pipeline tests
```
