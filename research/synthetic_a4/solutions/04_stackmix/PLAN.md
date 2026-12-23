# Проектный план: StackMix для mixed A4 HTR

## Цель

Добавить в обучение Qwen страницы A4, где печатная структура сохранена, а рукописные поля заполнены текстурами реального русского почерка из train-фрагментов. StackMix генерирует только рукописные слова/строки; полную смешанную страницу собирает A4 Compositor.

StackMix выбран первым non-font пилотом из-за опубликованного русского сравнения на HKR/Cyrillic handwriting. Ограничение метода — фрагментная сборка может создавать заметные стыки, поэтому проект включает отдельный quality gate. Ссылки: [AI-Forever StackMix-OCR](https://github.com/ai-forever/StackMix-OCR), [статья ИСП РАН](https://www.ispras.ru/proceedings/docs/2023/35/2/isp_35_2023_2_19.pdf).

## Предусловие по данным

В текущем checkout нет target A4 train manifest и размеченных handwritten line crops. Есть только HWR200 smoke-фрагмент; он не заменяет целевой набор деловых документов. Следовательно, StackMix нельзя запускать на целевой задаче до появления train-кропов и их транскрипций.

## Сразу после clone

Создай отдельное окружение на Python 3.8.x, не меняя окружение vLLM/Qwen. В upstream requirements закреплены PyTorch 1.6.0 + CUDA 10.1 и torchvision 0.7.0; опубликованный wheel имеет тег cp38. Это старый стек, поэтому сначала проверь Python/CUDA и не ставь его поверх текущего HTR environment. Если legacy pin-ы не подходят к машине/GPU, используй отдельный совместимый container/env или сделай dependency-port и проверь базовый CTC.

~~~bash
git clone https://github.com/ai-forever/StackMix-OCR.git
cd StackMix-OCR
python3.8 --version
nvidia-smi
python3.8 -m venv .venv-stackmix
source .venv-stackmix/bin/activate
python -m pip install -r requirements.txt -f https://download.pytorch.org/whl/torch_stable.html
~~~

До любых pilot train-запусков примени в clone patch из этой папки и добавляй --skip_test 1:

~~~bash
git apply /home/arseniy/dev/py_dev/htr/research/synthetic_a4/solutions/04_stackmix/patches/skip-test-during-pilot.patch
~~~

Upstream run_train.py после каждого обучения автоматически считает метрики на строках stage=test. Patch добавляет skip-режим для разработки; реальные test crops оставь вне iterative runs и включи один раз после выбора настроек.

Первая рабочая папка данных должна выглядеть так:

~~~text
STACKMIX_DATA/
  a4mixed/
    marking.csv
    images/
      doc001_line001.png
      doc001_line002.png
  corpora/
    a4_hand_train.txt
~~~

В колонке path указывай путь от STACKMIX_DATA, как в [marking.csv.example](marking.csv.example). Например, для data_dir=/data/a4-stackmix путь к crop будет a4mixed/images/doc001_line001.png. Для каждой строки нужен ровно один crop рукописного поля/строки и её точный текст. Печатные строки не кладём в этот HTR набор: их добавляет A4 compositor при сборке страницы.

Скопируй [a4mixed_config.py.example](a4mixed_config.py.example) в configs/a4mixed.py. В configs/__init__.py импортируй A4MixedConfig и добавь 'a4mixed': A4MixedConfig в CONFIGS. Перед запуском проверь charset: шаблон содержит русские буквы, латиницу, цифры и обычную пунктуацию; добавь символы из train-домена, если они встречаются. Blank token не должен входить в charset. StackMix ожидает line crops высотой 64 px и шириной до 512 px в нашем пилоте.

Файл corpora/a4_hand_train.txt должен содержать разрешённые для обучения тексты по одной строке; этот корпус используется при on-the-fly генерации. В нём не должно быть транскрипций из val/test.

**Утечка test:** upstream scripts/run_train.py автоматически читает stage=test и оценивает test после каждого обучения. До любых итераций наложи локальный patch [skip-test-during-pilot.patch](patches/skip-test-during-pilot.patch); при пилотах запускай с --skip_test 1. Финальную оценку включай один раз с --skip_test 0.

### Контракт входных данных

1. Создать только из разрешённых для обучения страниц A4 image-crops рукописных строк/полей.
2. Для каждого crop сохранить sample_id, путь к изображению, точную транскрипцию и stage=train/valid/test. Дополнительно вести sidecar с source_document_id, автором/стилем (если известен), типом поля и hash исходной страницы.
3. Делить по исходному документу и автору/шаблону до извлечения синтетики. Никакие crop-ы из val/test и их транскрипции не должны попасть в StackMix pool.
4. Если сейчас есть только full-page gt, сначала вручную проверить и разметить line-crops на части train страниц. Печатный текст в StackMix input не смешивать: он добавляется на следующем этапе в A4 layout.

Планировочная оценка для первого полезного pilot — порядка 200–500 рукописных line-crops, распределённых по разным документам и нескольким стилям. Это стартовая оценка, а не требование из статьи; сначала проверить алфавитное покрытие и частоты редких букв.

## Этапы

### 1. Зафиксировать baseline

- Подготовить real-only train/val/test по исходным документам/авторам.
- Запустить текущий full-page OCR на неизменном A4 val и сохранить CER/WER по типам страниц: print-only, mixed, hand-dominant, full-hand.
- Не использовать test для выбора параметров генерации.

**Выход:** manifest hash, baseline run и список документных групп в каждом split.

### 2. Подготовить line-crops и проверить качество исходных меток

- Создать изображения line-crops и marking.csv с полями sample_id, path, stage (train/valid/test), text в формате StackMix-OCR.
- Проверить глазами случайную выборку crops: строка целиком видна, не захватились соседи, текст совпадает с crop.
- Добавить config для целевого набора в StackMix-OCR; dataset_name должен ссылаться на него.

**Переход дальше:** все строки train, нет дублей между split-ами, покрыты кириллица/цифры/пунктуация, которую действительно ожидаем читать.

### 3. Обучить базовый CTC и извлечь маски символов

StackMix сначала обучает line recognizer на настоящих строках, затем использует его выравнивание для извлечения character/ngram masks. Это weak supervision: разметка символов вручную не нужна, но ошибки распознавателя загрязнят библиотеку фрагментов.

Сначала сделай 2-epoch smoke-run с выключенным StackMix: он проверяет config, paths и dataloader, но его checkpoint не подходит для production masks.

~~~bash
python scripts/run_train.py \
  --checkpoint_path "" \
  --experiment_name "a4_stackmix_smoke" \
  --dataset_name "a4mixed" \
  --data_dir "/path/to/STACKMIX_DATA" \
  --output_dir "/path/to/a4_stackmix_runs" \
  --experiment_description "A4 StackMix input smoke" \
  --image_w 512 --image_h 64 \
  --num_epochs 2 --bs 16 --num_workers 2 \
  --use_blot 0 --use_augs 1 --use_stackmix 0 \
  --skip_test 1 --seed 6955
~~~

Если smoke-run проходит и valid CER не показывает явной проблемы, обучи основной CTC baseline на train и выбирай checkpoint по valid CER. Для первого полного прогона можно начать со 100 эпох и batch 32, затем остановить раньше/дольше по valid кривой; число эпох из статьи не переносится автоматически на ваш размер данных.

~~~bash
python scripts/run_train.py \
  --checkpoint_path "" \
  --experiment_name "a4_stackmix_base" \
  --dataset_name "a4mixed" \
  --data_dir "/path/to/STACKMIX_DATA" \
  --output_dir "/path/to/a4_stackmix_runs" \
  --experiment_description "A4 StackMix CTC base" \
  --image_w 512 --image_h 64 \
  --num_epochs 100 --bs 32 --num_workers 4 \
  --use_blot 0 --use_augs 1 --use_stackmix 0 \
  --skip_test 1 --seed 6955
~~~

На выбранном best_cer checkpoint создай маски. Официальный скрипт использует только строки, где stage не valid и не test.

~~~bash
python scripts/prepare_char_masks.py \
  --checkpoint_path "/path/to/a4_stackmix_runs/a4_stackmix_base/best_cer.pt" \
  --data_dir "/path/to/STACKMIX_DATA" \
  --dataset_name "a4mixed" \
  --image_w 512 --image_h 64 --bs 32 --num_workers 4
~~~

Сохрани значения GOOD MASKS/BAD MASKS, проверь частоты классов и вручную проследи происхождение нескольких сложных глифов, цифр и пунктуации. При большом числе ошибочных masks сначала исправляй line crops/transcriptions и базовый CTC, а не переходи к page composition.

### 4. Сгенерировать строки и проверить содержимое

- Собрать текстовые строки только из разрешённого train-домена: поля, даты, адреса, заявления, исправления и комментарии.
- Генерировать варианты по разным seed. Сохранять intended text, source fragment IDs и contributing writer IDs (если известны) рядом с каждой картинкой. StackMix не гарантирует единый стиль автора для каждой синтетической строки.
- Использовать официальный jupyters/usage_stackmix.ipynb для generation из подготовленных masks.
- Проверять линию отдельным распознавателем. Встроенный CTC нельзя использовать как единственный verifier, потому что он же строил выравнивание StackMix.
- Отбрасывать строки с подменой, пропуском, повторами символов и плохо видимыми швами. Порог CER выбрать по ручному аудиту; универсального порога для русского A4 нет.

**Выход:** line-level manifest с image, text, generator=stackmix, seed, source_fragment_ids, contributing_writer_ids, source_split=train и independent_cer.

### 5. Собрать mixed A4 страницы

Для каждой страницы фиксировать печатный шаблон, назначенные handwritten поля и порядок чтения. В A4 Compositor использовать mode=image для StackMix crops, печатные блоки/пустой бланк — отдельными элементами; all-text gt собрать в естественном reading order.

Включить четыре группы страниц: print-only, mixed с разной долей руки, hand-dominant, редкие fully handwritten заявления. Начальные доли брать из real train статистики. При отсутствии статистики использовать разумную смесь и затем заменить её реальными частотами; full-hand не должен случайно стать частым из-за равномерной генерации.

**Выход:** page-level JSONL с task_id, image, gt, source_split=train, source_dataset, handwriting_ratio, generator, seed и списком использованных строк.

### 6. Провести полный page-level quality gate

- Проверить 100–200 синтетических страниц контактным листом, отдельно для каждой доли handwritten.
- Сопоставить текст видимых печатных и рукописных областей с gt, включая даты, цифры и исправления.
- Проверить crop seams, непрерывность строки, поля страницы, перекрытия и порядок чтения.
- Синтетическая страница должна содержать только train тексты/фрагменты; фон и шаблон не должны нести чужой текст без включения его в gt.

### 7. Сравнить обучение

С одинаковым количеством шагов, seed и параметрами текущего Qwen LoRA сравнить:

1. real-only baseline;
2. real + 10% StackMix pages;
3. real + 10% Scrawler pages;
4. real + 25% StackMix pages;
5. после отдельной проверки — смешанный StackMix/Scrawler вариант.

Конвертировать page manifests штатным prepare_qwen_sft.py и выполнить full-page benchmark на неизменном real val. Принять StackMix, если общий CER/WER улучшается и нет явного провала в print-only/mixed/full-hand подгруппах. Только после выбора конфигурации запускать final test.

## Критерий готовности

StackMix считается готовым к полноценному train run, когда line-crops и split-ы проверены, synthetic lines проходят независимую проверку текста, mixed A4 страницы имеют полный gt, а smoke-набор проходит существующий Qwen SFT converter и full-page OCR runner.

## Smoke status — 2026-12-23

- Pyenv `stackmix` imports StackMix with Python 3.8.20 and torch 1.6.0+cu101; CUDA is unavailable in this shell.
- Ran a minimal assembly smoke with manually supplied handwriting tokens from the Scrawler A4 pilot: `350000`, a blank-space token, and `2019`. StackMix's own MWE tokenizer grouped the tokens and `run_stackmix` returned a 64-px handwritten line `350000 2019`.
- Added StackMix-generated `2019` and `350000` fields to a printed contract table with the A4 Compositor; that page has two handwritten fields and is tagged `pilot`.
- Output and runnable scripts: [StackMix fragment smoke](../../pilots/stackmix_smoke_2026-12-23/README.md).
- Also exercised CTC on 17 Scrawler pilot line crops (14 train, 3 valid) in a temporary StackMix checkout. A one-epoch scratch run produced train CER 2.26 and valid CER 1.0; automatic mask generation returned 0 good masks and 14 bad. After 26 completed epochs of a 50-epoch scratch smoke, train CER remained 1.0, so that exploratory run was stopped. This tiny one-writer synthetic set is not enough to bootstrap useful alignment.
- The assembly smoke tests fragment loading, MWE tokenization, and line assembly. It bypasses CTC-derived masks; the CTC smoke did not produce masks. Neither smoke validates target A4 quality.

Next prerequisite: collect a sufficiently varied, accurately transcribed train line set from the target domain, fit a usable CTC recognizer, and produce non-empty `all_char_masks.json`. Then independently verify StackMix lines before building the full A4 document generator.
