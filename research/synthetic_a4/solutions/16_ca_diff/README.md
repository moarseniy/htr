# CA-DIFF

CA-DIFF — опубликованный в 2026 diffusion-подход с progressive writer-aware conditioning, ориентированный на сохранение стиля. В экспериментах есть IAM, CVL и low-resource Norwegian historical data; статьи сообщает о приросте writer classification и HTR относительно ряда diffusion baselines. Он word-level и не проверен на кириллице.

## Доступность

- Статья: https://link.springer.com/article/10.1007/s10032-026-00623-4
- GitHub из статьи: https://github.com/aniketntnu/CA-Diff

В статье сравнения для IAM используют разные baseline-specific splits, поэтому таблицы между этими split-ами напрямую несопоставимы. Это важно учитывать при повторении метрик.

## Для вашего сценария

Если приоритет — стабильный стиль writer-а в рукописных полях, это кандидат после StackMix и готового русского генератора. Для применения нужны русские строки, русскоязычный HTR-фильтр и интеграция word images в смешанные A4 шаблоны. Использовать английский Norwegian/IAM output как русскую синтетику не следует.
