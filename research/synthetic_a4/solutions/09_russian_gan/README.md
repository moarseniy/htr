# ScrabbleGAN и GAN-подходы

GANwriting/ScrabbleGAN строят изображения рукописных слов из текста и style condition. Российская работа по генерации русского HTR сравнивала шрифты, StackMix и GAN и сообщала, что на HKR/Cyrillic Handwriting Dataset GAN обычно уступал StackMix и иногда простому шрифтовому способу.

## Что воспроизводить

Код сравнения и готовые варианты наборов опубликованы авторами:

- эксперименты: https://github.com/NastyBoget/hrtr
- примеры GAN-синтетики: https://huggingface.co/datasets/nastyboget/gan_hkr и https://huggingface.co/datasets/nastyboget/gan_cyrillic

Используйте их как исторический контроль для line-level генерации. Отдельный целевой прирост на смешанных A4 документах не опубликован; модель не производит целую страницу и потребует композитора.

## Решение о приоритете

ScrabbleGAN проверяем как генератор строк с латентным стилем `z`: один `z` используется на все строки документа, для следующего документа выбирается новый. Для смешанных A4 страниц понадобится компоновщик, который поставит строки в печатный договор или заявление.

## Проверенный клон и данные

Проверен официальный клон Amazon: `/home/arseniy/htr-synthetic/convolutional-handwriting-gan`.

- Подтверждено по коду: `model.forward(words, z)` принимает явный вектор. `--single_writer` оставили выключенным: он закрепляет один `z` при обучении и не подходит для разнообразия стилей по датасету.
- Из разрешённых локальных источников: School Notebooks RU содержит 1 557 размеченных train-страниц и координаты строк/слов. В локальной копии HWR200 нашлись сканы только для 300 документов на 20 source ID (1 091 page across all splits); в train split это 864 страницы и 16 source ID. В `annotations/` есть больше JSON, но у них в локальном дереве нет соответствующих page images.
- Для ScrabbleGAN подготовлены размеченные линии School Notebooks и неразмеченные линии HWR200. HWR200 подключён в semi-supervised пути: он участвует в обучении дискриминатора без автоматических текстовых меток. На pilot-наборе School Notebooks сопоставление слов с line-геометрией связало около 99% слов.
- Опубликованный checkpoint `ai-forever/scrabblegan-notebooks` скачан и проверен на совместимость. Его слои и размерности не совпадают с официальным Amazon-клоном, поэтому для текущего запуска он не используется.
- Из checkpoint отдельно восстановлен совместимый генератор `G`; он пишет русские линии без style-reference и с фиксированным `z` на документ, но выдаёт заметные повторяющиеся артефакты. Эти изображения сохранены как baseline в `runs/scrabblegan-school-checkpoint-baseline-v2` и не считаются пригодными для HTR-датасета.
  Контактный лист: [school-checkpoint baseline](../../../../runs/scrabblegan-school-checkpoint-baseline-v2/contact-sheet.png).

## Пайплайн и результаты

1. `prepare_scrabblegan_data.py` вырезает и нормализует line crops, пишет LMDB, алфавит и lexicon. Pilot-набор v4 содержит 4 101 train, 4 430 val и 4 130 test линий School Notebooks; 412 неразмеченных линий HWR200 от 15 source ID. Полный transfer-пакет содержит 63 377/6 440/6 253 School Notebooks line crops и 18 765 HWR200 line crops от 16 source ID.
2. `run_scrabblegan_smoke.py` временно добавляет русские каталоги/алфавит в память процесса, запускает официальный semi-supervised train и сохраняет веса в `runs/`. Клон Amazon не модифицируется.
3. Механический smoke на одной эпохе прошёл на GTX 1650: 16 итераций, чекпойнты `G/D/OCR` сохранены. Короткие pilot-запуски на 64–256 строках без gradient balancing дали нечитаемый вывод; такой режим к генерации обучающего датасета не допускается.
4. `generate_scrabblegan_smoke_lines.py` генерирует проверочные contract/application строки, повторно используя один `z` на документ. Пилот на 256 строках и трёх эпохах завершён; его output не прошёл визуальную проверку.

Balanced pilot на 128 строках дошёл до трёх эпох, но визуально пока не пригоден. Контактный лист: [balanced pilot](../../../../runs/scrabblegan-balanced-lines/contact-sheet.png). Для итоговой оценки требуется полное обучение на размеченной выборке; после него отдельно измерим CER и проверим контактные листы. Полная Blackwell-команда и подготовка окружения находятся в [BLACKWELL_TRAINING.md](BLACKWELL_TRAINING.md). PyTorch 2.16 + CUDA 13.2 поддерживает Blackwell; старый PyTorch 1.6/CUDA 10.1 стек оставлен только для smoke на GTX 1650. [PyTorch 2.16 release](https://pytorch.org/blog/pytorch-2-16-release-blog/).

Текущий workspace не подключён к другому Blackwell-компьютеру. Данные и тренировочный wrapper подготовлены так, чтобы запустить полный прогон там; `BLACKWELL_TRAINING.md` содержит команды.

Источники: [официальный ScrabbleGAN](https://github.com/amzn/convolutional-handwriting-gan), [русский checkpoint на школьных тетрадях](https://huggingface.co/ai-forever/scrabblegan-notebooks).
