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

## Пакетный генератор A4

`batch_generate_a4.py` собирает уникальные договоры и заявления, заполняет каждый рукописный абзац текстом на 30–40 слов, назначает одному документу один референс почерка, случайно меняет поля и раскладку, затем пишет A4 PNG и `manifest.jsonl`. При `--count 1000` и доле договоров 0.5 он планирует по 500 документов каждого типа.

Сначала проверьте план без генерации изображений:

~~~bash
python research/synthetic_a4/solutions/20_scrawler_open/batch_generate_a4.py \
  --scrawler-repo /path/to/Scrawler-open \
  --output-dir /tmp/a4-plan-1000 \
  --count 1000 --seed 20261222 --dry-run \
  --demo-hwr200
~~~

Запуск генерации:

~~~bash
python research/synthetic_a4/solutions/20_scrawler_open/batch_generate_a4.py \
  --scrawler-repo /path/to/Scrawler-open \
  --output-dir /path/to/output/a4mixed-1000 \
  --count 1000 --attempts 4 --seed 20261222 \
  --style-ref /path/to/writer-a.npy --style-text "точный текст строки-референса" \
  --style-ref /path/to/writer-b.npy --style-text "точный текст второй строки-референса"
~~~

Все рукописные линии одной страницы используют один назначенный референс. Повторяйте `--style-ref` и `--style-text`, чтобы назначать разные почерки разным документам. Генератор не выбирает HWR200 автоматически: для явного технического smoke его можно включить через `--demo-hwr200`; такой референс не отражает почерки ваших документов.

Генератор сохраняет план, line-level CER, PNG-страницы и manifest. Если процесс остановится после генерации части рукописных строк, повторите команду с `--resume` и тем же output-dir, seed и Scrawler repo; уже созданные строки будут переиспользованы. По умолчанию Scrawler выбирает из четырех кандидатов на строку. В текущей оболочке CUDA недоступна, и 1000 страниц на CPU займут много часов или дней; сначала выполните dry-run и небольшой запуск. Для обучения проверяйте `line_metrics.jsonl` независимым русским HTR, так как CER Scrawler внутренний.

Проверка генератора: `--dry-run --count 1000` создал план на 500 договоров и 500 заявлений с 1000 уникальными текстами и 30–40 словами прозы в каждом. Отдельно проверена реальная генерация и сборка одной страницы каждого типа с `--attempts 1`, а также продолжение после удаления одной сгенерированной строки через `--resume`. Dry-run проверяет тексты и раскладки, но не запускает Scrawler и не создаёт изображения; smoke-страницы находятся в [smoke_runs/current](smoke_runs/current/README.md).

Страницы реального smoke-запуска: [договор и заявление](smoke_runs/current/README.md).

Скрипт поддерживает `--max-line-chars` (по умолчанию 36), `--contract-fraction` и повторные `--print-font`. Каждому документу назначается один стиль, а порядок и поля меняются при каждом seed; для заметной вариативности почерков нужен пул из нескольких `--style-ref`.
