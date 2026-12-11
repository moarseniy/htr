# DiffBrush

DiffBrush — diffusion для целой рукописной строки. В отличие от word-патчинга, обучается сохранять взаимное положение слов, интервалы и вертикальное выравнивание. Проверялся на IAM/CVL и китайском handwriting, русский не опубликован.

## Запуск официального примера

~~~bash
git clone https://github.com/dailenson/DiffBrush.git
cd DiffBrush
conda env create -f environment.yml
# Скачайте checkpoint из Model Zoo README и разместите в model_zoo/.
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 generate.py \
  --cfg configs/IAM.yml \
  --stable_dif_path ./model_zoo \
  --dir /tmp/diffbrush-output \
  --pretrained_model model_zoo/PRETRAINED_CHECKPOINT
~~~

## Пригодность и стоимость

Это сильный кандидат, если качество рукописной строки важнее немедленной простоты. Официальный пример использует четыре GPU на генерации; обучение статьи ещё затратнее. Для русского потребуются кириллические содержимое/энкодер и обучающие пары строк. Выходы надо вставить на страницы A4 и проверять по транскрипции до использования в SFT.

Источники: [ICCV 2025 paper](https://arxiv.org/abs/2508.03256), [official code](https://github.com/dailenson/DiffBrush).
