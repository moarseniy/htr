# Scrawler-open: русские рукописные строки и страницы штрихами

Scrawler генерирует векторные pen strokes по одному образцу почерка, без fine-tuning. Для нашего случая важны два режима: отдельные русские строки как рукописные поля в печатном документе; целые рукописные страницы с русской прозой и формулами.

## Установка и быстрый запуск

~~~bash
git clone https://github.com/Levos06/Scrawler-open.git
cd Scrawler-open
python -m pip install -r requirements.txt
python download_weights.py
python download_weights.py --site
python write_line.py "Прошу выдать мне справку о периоде работы." \
  out_line --ref reference_line.npy --ref-text "Точная строка с образца"
~~~

Для генерации рукописной страницы:

~~~bash
python write_pages.py application.txt out --ref reference_line.npy
~~~

Чтобы получить образец из скана, начните с одной контрастной строки длиной примерно 30–50 символов:

~~~bash
python download_weights.py --tracer
python -m pip install -r trace/requirements.txt
python trace/scrawler_trace.py reference_crop.png \
  --out reference.json --svg reference_trace.svg
python make_ref.py reference.json reference_line.npy
~~~

Проверьте reference_trace.svg глазами перед генерацией: ошибка трассировки исходной строки переносится в стиль и ритм выходных штрихов.

Строки можно вставить как изображения в A4 Compositor. Выход страницы — SVG/PDF/PNG плюс strokes.json; сам Scrawler использует pen-stroke модели, а не рукописный font.

## Качество и ограничения

- Русский поддерживается. Статья автора сообщает, что Russian recogniser пометил 95% сгенерированных строк как legible на небольшой выборке из 20 рук; генерация «чистой» страницы оценена визуальным LLM-судьёй на 240 строках, а не full-page OCR benchmark.
- Все text модели иногда заменяют, теряют или добавляют буквы. Генератор предлагает несколько попыток и отбор по recogniser; оставьте независимую проверку и ручной аудит.
- Pages model обучался на tablet notes; стиль может быть лишь приблизительным для официального заявления и печатно-рукописного бланка.
- Код Apache-2.0, веса CC BY-NC 4.0; bilingual model ограничен некоммерческим research use. Проверьте лицензию до применения за пределами исследований.
- Для mixed A4 документа используйте write_line.py как источник рукописного поля; write_pages.py строит заметки и формулы, а не офисную форму с печатным текстом.

Источник и подробные результаты: [Scrawler-open](https://github.com/Levos06/Scrawler-open).

## Пилот для целевых A4-документов

Первый локальный прогон на договоре купли-продажи и заявлении: [Scrawler A4 pilot](../../pilots/scrawler_a4_demo_2026-12-22/README.md). Там сохранены страницы, манифест, исходные строки Scrawler, скрипты генерации и сборки, а также ограничения измеренного качества.
