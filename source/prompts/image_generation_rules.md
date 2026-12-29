# Правила генерации изображений для 3D-печатных теневых ламп (`wall_hex` 360° и др.)

Этот гайд задаёт строгие правила, по которым нужно генерировать исходные картинки (в Nano Banana / Midjourney / Flux / GPT Image) для пайплайна `ai-shadow-lamp` / `silhouette-forge`, чтобы:
- трафарет проходил оптический гейт (`stencil_iou >= 0.92`),
- все 6 плоских панелей печатались **без поддержек** и **без висящих островов**,
- на стене получалась резкая, контрастная и узнаваемая тень.

---

## 1. Выбор полярности (режима проекции)

Перед генерацией всегда определи, что именно будет «рисовать» картинку на стене:

| Режим (`--polarity`) | Что на исходнике | Что на стене | Когда выбирать |
|---|---|---|---|
| **`dark_shadow`** *(открытая корона, как Кратос)* | **Чёрный объект `#000000`** на **чистом белом фоне `#FFFFFF`** | Тёмный силуэт объекта на ярко освещённой стене (без тёмного внешнего кольца!) | Персонажи, герои игр/кино, драконы, деревья, совы, эпичные силуэты, которые «расходятся» от центра |
| **`light_silhouette`** *(закрытая рамка, как Вегвизир / Компас)* | **Белые/светлые узоры** на **тёмном фоне** (или чёрные на белом с `--invert`) | Светящиеся линии и символы на тёмной стене | Руны, компасы, мандалы, зодиак, астролябии, космос, витражи, логотипы |

---

## 2. Жёсткие технические требования (для всех режимов)

1. **Только 2 цвета — `#000000` и `#FFFFFF`.**
   - Никаких серых градиентов, виньеток, мягких теней, свечения, дымки, текстур бумаги или цветных вставок.
   - Не рисуйте «фото лампы на стене» — генерируйте **строго плоский 2D-трафарет (ортографический вид)**.
2. **Квадратный холст 1:1 и свободные поля 5–8%.**
   - Рисунок должен занимать `80–86%` кадра и **нигде не касаться краёв изображения**.
3. **Минимальная толщина штриха >= 2.5–3% ширины кадра.**
   - При ширине проекции `700 мм` на стене и радиусе лампы `48 мм` масштаб на пластике примерно `1:7`. Всё тоньше `~2.5%` кадра превратится на панели в нитку тоньше `1.2 мм`, которая либо не пропечатается соплом `0.4 мм`, либо сломается.
   - Избегайте «волосков», тончайших цепей, мелкого текста, пыли, звёздочек-точек и брызг.
4. **Нулевая «пыль» и минимум изолированных островов.**
   - Внутренние замкнутые вырезы (глаза, кольца, руны, окна храма) должны быть крупными и отделёнными прочными перемычками.
   - В `dark_shadow` **каждый чёрный элемент обязан быть соединён с центральным ядром** (иначе в пластике он окажется висящим в воздухе островом, и пайплайн либо удалит его, либо протянет грубую автоматическую перемычку).

---

## 3. Особые правила для настенного гексагона 360° (`wall_hex`)

1. **Центральная «мёртвая зона» (~18–20% диаметра в центре `X=50%, Y=50%`).**
   - В центре кадра физически находится сам шестиугольный корпус лампы (отбрасывает сплошную тень).
   - **Никогда не размещайте в самом центре мелкие важные детали** (глаза, лицо, текст).
   - Идеально, если центр совпадает с естественным массивным ядром сюжета: спина/торс героя (как у Кратоса), ствол дерева, центр компаса/мандалы, солнце, щит.
2. **Радиальная композиция (360°).**
   - Сюжет должен «раскрываться» от центра во все стороны: вверх (голова / ореол / корона), влево-вправо (крылья / руки / оружие / руины / лучи), вниз (ноги / основание / корни).
   - Для орнаментов и колец лучше всего работает **6- или 12-кратная симметрия** (ровно по 1 или 2 элемента на грань гексагона).
3. **Запрет на внешние «коробки» и текст в центре.**
   - Если делаете арт по референсу готовой лампы (где в центре приклеена цветная картинка/логотип корпуса) — **убирайте эту рамку**, заменяя её цельным чёрным ядром силуэта.

---

## 4. Готовые шаблоны промптов для нейросети

### Шаблон A — `dark_shadow` 360° (персонаж / эпичная сцена вокруг центра, по аналогии с Кратосом)

```text
Pure flat 2D black-and-white stencil silhouette artwork for a 360-degree wall shadow projection lamp, square 1:1 canvas.

STRICT TECHNICAL RULES:
- Pure solid #000000 black ink on a pure solid flat #FFFFFF white background ONLY. Zero gray gradients, zero vignette, zero glow, zero textures, zero colors.
- Centered radial composition filling ~82% of the frame with a clean 8% white margin around all four edges.
- Solid black central anchor core at dead-center (X=50%, Y=50%, ~18% diameter) where the hexagonal wall lamp mounts — NO text, NO poster box, NO fine facial details in the center.
- Every black shape radiates outward from the central core and stays physically connected via bold strokes (minimum thickness >= 2.5% of canvas width). ZERO floating black islands, ZERO tiny specks or dust.
- Crisp woodcut / linocut / laser-cut stencil style with bold white internal highlight cuts. Flat orthographic 2D graphic, no 3D rendering.

SUBJECT: <ОПИШИТЕ ПЕРСОНАЖА И ЭЛЕМЕНТЫ ПО КРУГУ: центр, верх, бока, низ>
```

### Шаблон B — `light_silhouette` 360° (руны / зодиак / мандала / космос)

```text
Pure flat 2D white-on-black radial stencil pattern for a 360-degree hexagonal wall shadow projection lamp, square 1:1 canvas.

STRICT TECHNICAL RULES:
- Pure solid #FFFFFF white cutouts on a pure solid #000000 black background ONLY. Zero gradients, zero gray, zero glow, zero textures.
- Radial 360-degree circular composition with 6-fold or 12-fold symmetry, leaving a solid black circular center (~22% diameter) for the lamp body and a solid black outer margin (6% around all edges).
- Bold, clean stencil strokes (minimum black bridge width >= 2.5% of canvas width, minimum white cutout width >= 2% of canvas width).
- No disconnected floating black islands inside white regions; connect all enclosed shapes naturally with sturdy black stencil bridges.
- Flat orthographic 2D vector graphic style.

SUBJECT: <ОПИШИТЕ ОРНАМЕНТ / СИМВОЛЫ / КОЛЬЦА>
```

---

## 5. Быстрый чек-лист перед запуском `ai-shadow-lamp build`

- [ ] Изображение бинаризовано (нет серого фона, виньеток и цветных вставок).
- [ ] По всем 4 сторонам есть чистое поле не меньше 5%.
- [ ] Центральная зона (~18–20%) не содержит критичных мелких деталей.
- [ ] После генерации проверены `shadow_preview.png`, `shadow_preview_realistic.png` и `stencil_iou >= 0.92`.
- [ ] Для режима `dark_shadow` запускаем с `--polarity dark_shadow --ai-mode never` (и опционально `--no-cap` для версии без крышки).
