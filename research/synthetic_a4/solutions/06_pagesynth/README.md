# PageSynth: симулированные полные страницы

PageSynth — воспроизводимый генератор страниц/строк проекта Turkic OCR. Он строит notebooks, worksheets, tables, maps и другие макеты, добавляет печатные и симулированные рукописные строки, затем применяет capture degradation. Страница имеет PageXML и JSON-разметку. Рукопись задаётся шрифтами и параметрами simulated writer, а не фотографиями реальных людей.

## Код и данные

- Код PageSynth 0.3.0: https://huggingface.co/treoa/turkic-ocr-code
- Выпущенный датасет: https://huggingface.co/datasets/treoa/turkic-ocr-generated-data
- Генератор требует 73 шрифта из fonts_manifest.tsv; шрифты не входят в кодовый пакет и загружаются отдельно.

Пример воспроизведения опубликованного языка:

~~~bash
python src/pagesynth/generate_pages.py \
  --type notebook --lang kk --n 10 --seed 1 --strength mixed \
  --out out/pages --text-dir TEXT --no-personal-fonts
~~~

## Адаптация к русским A4 документам

Русский не входит в готовый список языков. Для запуска по-русски нужно добавить ru в фильтры текста, проверить все буквы, добавить шрифты с подходящими лицензиями и заменить типы страниц на нужные A4 формы и деловые документы. Существующий генератор полезен как готовый ориентир для capture, фонов, переменной плотности и метаданных.

Код — Apache-2.0, опубликованные synthetic данные — CC BY-SA 4.0. Ограничения набора: девять кириллических шрифтов и отсутствие реальной рукописи. См. [карточку кода](https://huggingface.co/treoa/turkic-ocr-code) и [датасет](https://huggingface.co/datasets/treoa/turkic-ocr-generated-data).
