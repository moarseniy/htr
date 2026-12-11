# docTR-Synth-Generator

Полностраничный генератор с русским языком и явно настраиваемыми параметрами формы, рукописных значений и съёмки. По умолчанию рукописные поля изображаются почерковыми шрифтами, с вариациями базовой линии, размера букв и давления пера. Реальная рукопись автора не синтезируется.

## Установка и быстрый запуск

Официальный код: https://github.com/felixdittrich92/docTR-Synth-Generator

~~~bash
python -m pip install doctr-synth-generator
doctr-synth /tmp/doctr-a4 -n 100 -t detection -l ru --layout form
~~~

Для управления долей handwritten полей используйте Python-конфигурацию:

~~~python
from generator import GenerationConfig, SyntheticDatasetGenerator

config = GenerationConfig.flat(
    output_dir="/tmp/doctr-a4-mixed",
    task="detection",
    num_images=300,
    languages=["ru"],
    det_layout="form",
    det_handwriting_prob=0.45,
    capture_prob=0.35,
    det_partial_page_prob=0.10,
)
SyntheticDatasetGenerator(config).generate_dataset()
~~~

## Что выдаёт и как применить

Генератор создаёт печатные документы/формы с отдельными рукописными значениями и detection-метки с геометрией слова. Для обучения docTR страницы уже размечены. Для Qwen page-level SFT понадобится собрать текст страницы в правильном порядке и записать строки task_id/image/gt/source_split=train; это отдельный конверсионный шаг, потому что текущий output package предназначен прежде всего для docTR.

Параметр det_handwriting_prob задаёт шанс рукописного значения в подходящем поле, а не гарантированную долю всех символов страницы. Для полностью рукописных документов нужен отдельный входной шаблон из локального A4 Compositor или переход к line-level генератору.

## Качество и воспроизводимость

- Открытый Apache-2.0 код и быстрый CPU/GPU-независимый генератор; pip install ставит пакет.
- Русский входит в поддерживаемые языки; шрифты проверяются на покрытие символов, а текст/геометрия известны при генерации.
- Фоны, perspective, uneven light, shadow, JPEG и тип страницы контролируются параметрами.
- Основное ограничение: handwritten appearance создаётся шрифтами/симуляцией, поэтому он не даёт распределения настоящих почерков.
- Проверенного downstream результата именно для русского full-page смешанного OCR в этой оценке нет.
