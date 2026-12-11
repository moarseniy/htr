# CONSTANT

CONSTANT (WACV 2026) — современная diffusion-модель one-shot имитации почерка, обученная на английском, китайском и предложенном в статье вьетнамском наборе. Авторы публикуют код, checkpoints, sample assets и Vietnamese handwriting dataset. Это word/line-style generation, не full-page document layout.

## Доступность и быстрый preview

- Paper: https://arxiv.org/abs/2603.07543
- Официальный код и ресурсы: https://github.com/duylebkHCM/CONSTANT

В README есть ссылки на pretrained checkpoints и quick-start API. Код доступен, но веса скачиваются отдельно; исходные эксперименты не подтверждают поддержку русского.

## Что переносится на A4

Использовать как внешний генератор строк по русскому style sample можно после адаптации модели на кириллицу и проверки текстовой точности. Затем вставлять строку в печатный бланк. Он не заменяет page compositor и не моделирует сочетание печати с рукописью автоматически.
