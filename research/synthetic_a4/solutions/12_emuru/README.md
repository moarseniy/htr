# Emuru

Авторегрессионная модель для изображений текста любой длины по образцу стиля. Обучалась на крупной синтетической английской font/calligraphy базе, поэтому может переносить новые визуальные стили, но русский текст не был целевым экспериментом.

## Доступность

- Paper: https://openaccess.thecvf.com/content/CVPR2025/papers/Pippi_Zero-Shot_Styled_Text_Image_Generation_but_Make_It_Autoregressive_CVPR_2025_paper.pdf
- Официальный код: https://github.com/aimagelab/Emuru-autoregressive-text-img
- Публичный VAE: https://huggingface.co/blowing-up-groundhogs/emuru_vae

Репозиторий описывает рабочую среду Python 3.11/CUDA 12.8/RTX 4090. Точный inference описан через Hugging Face model guide и официальные конфиги.

## Для русского смешанного A4

Emuru уместен как генератор длинных handwritten line/image blocks. Для русского нужен проверенный кириллический символьный набор и дообучение на русских синтетических строках; после генерации строки вставляются в print template. Сам по себе Emuru не разрабатывает офисную верстку, бланки или variable-ratio pages.
