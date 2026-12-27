# Шаблоны промптов для подготовки и очистки силуэтов

Используйте эти шаблоны при генерации или обработке исходного рисунка в нейросети перед подачей файла в `ai-shadow-lamp` / `silhouette-forge`. Чем чище контраст и меньше мелкой пыли, тем резче и прочнее получится печатная лампа.

---

## Шаблон на русском языке

```text
Преобразуй объект в чистый, максимально контрастный двухцветный чёрно-белый трафаретный силуэт для 3D-печатной лампы-проектора теней.

СТРОГИЕ ПРАВИЛА ГЕОМЕТРИИ И КОНТРАСТА:
1. Только чистый чёрный #000000 и чистый белый #FFFFFF — без градиентов, полутонов, мягкого размытия краёв и текстур.
2. Свободные поля по периметру изображения: объект не должен касаться или обрезать границы кадра.
3. Выразительные, упрощённые формы с плавными непрерывными контурами. Без тончайших волосков, усов и игольчатых деталей тоньше ~3% ширины кадра (минимум 1.2 мм в печати).
4. Полное отсутствие пыли, брызг, мелких точек, звёздочек и случайных фрагментов.
5. Минимум изолированных «островов»: по возможности естественно соединяй внутренние замкнутые области с основным силуэтом прочными трафаретными перемычками.
6. Центрированная композиция, строго прямой (ортографический) плоский 2D-вид без перспективы и объёмного затенения.

Объект: <ОПИШИТЕ ОБЪЕКТ>
Полярность: <Чёрный силуэт на белом фоне (light_silhouette) | Чёрный объект внутри светлого окна (dark_shadow)>
```

---

## Шаблон на английском языке (для генераторов, лучше понимающих EN)

```text
Convert the subject into a pure, high-contrast, two-tone black-and-white stencil silhouette suitable for a 3D-printed shadow projection lamp.

STRICT GEOMETRY & CONTRAST RULES:
1. Pure #000000 black and #FFFFFF white only — zero gradients, zero gray shading, zero soft anti-aliased halos, zero textures.
2. Clean, solid outer margin around the subject so the cutout does not touch or break the image edges.
3. Bold, simplified forms with smooth, continuous curves. Avoid hairline details, thin whiskers, or sharp needle points thinner than ~3% of the image width (minimum 1.2 mm when printed).
4. Zero floating dust, speckles, splatter, stars, or stray isolated dots.
5. Minimize disconnected internal islands: connect enclosed negative/positive regions naturally into the main silhouette using sturdy, intentional stencil bridges wherever possible.
6. Centered composition, upright orientation, orthographic flat 2D graphic style (no perspective tilt or 3D shading).

Subject: <DESCRIBE SUBJECT HERE>
Polarity: <Black silhouette on white background (light_silhouette) | Black subject inside white window (dark_shadow)>
```

---

## Быстрый чек-лист перед запуском пайплайна

- [ ] Файл сохранён в формате PNG или JPEG внутри `source/` (не перезаписывайте `source/presets/` и `source/prompts/`).
- [ ] На фоне нет мелких точек размером 1–3 пикселя.
- [ ] Минимальная толщина перемычек и тонких элементов не меньше `1.2 мм` при целевой ширине проекции `projection_width_mm`.
- [ ] Если внутренние острова неизбежны (например, глаза или кольца), вокруг них достаточно свободного пространства для аккуратной автоматической перемычки.
