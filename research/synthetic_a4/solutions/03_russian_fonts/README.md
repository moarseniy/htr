# Русские рукописные шрифты

Это самый лёгкий русскоязычный путь к точным image/text парам. Репозиторий генератора рисует русский текст почерковыми шрифтами, поддерживает корпусы и шаблоны; статья ИСП РАН также описывает создание кириллического рукописного шрифта из изображений символов.

## Запуск генератора

~~~bash
git clone https://github.com/NastyBoget/HandwritingGeneration.git
cd HandwritingGeneration
python3 -m pip install -r requirements.txt
python3 generate_from_corpus.py \
  --out_dir /tmp/russian-handwriting-lines \
  --corpus_path /path/to/russian_train_text.txt
~~~

Полученные строки можно включить в A4 страницу через [A4 Compositor](../01_a4_compositor/README.md): использовать mode=image и указать правильную строку в поле text. Для полностью рукописной страницы используйте только рукописные блоки.

## Результаты и пределы

Публикация оценивала шрифтовую генерацию на HKR и Cyrillic Handwriting Dataset с двумя распознавателями; средний прирост accuracy составил около 6%. В тех же опытах StackMix чаще был сильнее, но генерация шрифтами не требовала обучения отдельной тяжёлой модели. Это результаты line/word HTR, а не full-page OCR.

Слабое место — регулярные, повторяющиеся глифы: один и тот же шрифт не воспроизводит межбуквенную вариативность конкретного автора. Для смешанного A4 это полезный недорогой baseline, но реальные handwritten фрагменты должны быть отдельным сравнительным вариантом.

Источники: [генератор](https://github.com/NastyBoget/HandwritingGeneration), [статья ИСП РАН](https://www.ispras.ru/proceedings/docs/2023/35/2/isp_35_2023_2_19.pdf), [эксперименты](https://github.com/NastyBoget/hrtr).
