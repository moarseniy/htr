# StackMix на русских рукописных глифах

StackMix собирает новые слова и строки из изображений букв/частей слов в реальном обучающем наборе. Он генерирует визуально реальные формы букв, но соединения между фрагментами могут выглядеть искусственно. Это фрагментный генератор, а не A4 document renderer.

## Воспроизведение

~~~bash
git clone https://github.com/ai-forever/StackMix-OCR.git
cd StackMix-OCR
python -m pip install -r requirements.txt \
  -f https://download.pytorch.org/whl/torch_stable.html
~~~

Для целевой A4 задачи настройка и команды идут в [плане StackMix](PLAN.md). Нужен отдельный набор рукописных line-crops: копировать HKR как target dataset не нужно. В репозитории есть шаблон marking.csv с полями sample_id, path, stage (train/valid/test), text.

Повторите этапы из официального README: обучите базовый распознаватель, создайте all_char_masks.py через prepare_char_masks.py, затем запустите jupyters/usage_stackmix.ipynb для генерации. В README репозитория есть команды обучения и evaluation.

Полученные строки вставляйте в typed A4 page background. Для вашей задачи особенно полезны поля ФИО/адреса, даты, свободные ответы, рукописные пометки и полностью рукописные короткие заявления. Состав страницы и её общий gt формируйте в reading order.

## Что известно о качестве

В русскоязычном эксперименте ИСП РАН StackMix дал трансформеру accuracy 66.68→76.12% на HKR и 48.57→59.00% на Cyrillic Handwriting Dataset; font augmentation тоже помогала, GAN часто уступал. Это результат line/word HTR, его нельзя напрямую переносить на Qwen full-page.

Ограничения: это не новая рука/стиль, а перестановка фрагментов существующего train handwriting; видимые стыки и утрата естественной связности надо отфильтровать.

Источники: [код и ноутбук](https://github.com/ai-forever/StackMix-OCR), [статья](https://arxiv.org/abs/2108.11667), [русскоязычное сравнение](https://www.ispras.ru/proceedings/docs/2023/35/2/isp_35_2023_2_19.pdf).

## План пилота для A4

Подробные этапы, входной формат, команды, gates и сравнение Qwen вариантов описаны в [PLAN.md](PLAN.md).
