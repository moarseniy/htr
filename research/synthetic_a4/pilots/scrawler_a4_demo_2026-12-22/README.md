# Scrawler pilot: mixed A4 contract and application

This folder contains a small, reproducible pilot for the two document types we agreed to test:

- a printed A4 sale contract with a printed table, handwritten table cells, buyer name, date, and a handwritten condition passage;
- a printed A4 application header with a different applicant name, a multi-line handwritten request, date, and a shorter signature.

The printed page backgrounds and line placement are composed with the local A4 compositor. Scrawler itself generates the handwriting images and stroke traces.

## Files

- `pages/` — the two rendered A4 PNG pages at 300 DPI;
- `manifest.jsonl` — OCR ground truth, image paths, measured handwriting ratios, and `source_split=pilot`;
- `documents.jsonl` — composition inputs;
- `source_lines/` — accepted Scrawler line images, attempts, and stroke traces;
- `source_batches/` — raw multi-line Scrawler outputs used for the paragraph text;
- `rejected_candidates/` — older sentence-per-line examples and candidates not used in the final pages;
- `contract_paragraph_lines.txt`, `application_paragraph_lines.txt` — exact Scrawler input chunks; the chunks break some sentences across lines;
- `hand_lines/` — cropped handwriting images placed on the pages and Scrawler's internal line metrics;
- `backgrounds/` — printed contract and application pages;
- `compose_pilot.py` — rebuilds crops, printed backgrounds, pages, and manifest;
- `generate_scrawler_lines.sh` and `split_scrawler_batch.py` — regenerate and split the two paragraph batches from a local Scrawler-open clone.

## Regenerate

The Scrawler repository is expected to be cloned locally. The script writes into a new output directory and refuses to overwrite an existing one:

~~~bash
ATTEMPTS=1 ./generate_scrawler_lines.sh \
  /path/to/Scrawler-open \
  /tmp/scrawler-lines-rerun
~~~

The script generates both paragraphs in batches, then splits Scrawler's stacked page into per-line source folders. It writes to a new output directory and does not overwrite existing files. After reviewing the generated lines, copy the paragraph folders from its `source_lines/` into this pilot's `source_lines/`, then run `compose_pilot.py`. `ATTEMPTS=4` asks Scrawler to generate and internally rank four candidates per line; on CPU this can take several minutes per paragraph.

Then rebuild the pages from this folder:

~~~bash
python compose_pilot.py
~~~

The compositor needs Pillow and a Cyrillic print font. Its default print font path is `/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf`; use `--print-font` if yours differs.

## What this pilot establishes

- Scrawler produces cursive line images and vector-like stroke traces, so it is not rendering a handwriting font.
- Sentences now continue across line breaks, with uneven right edges and small variations in line starts, so each handwritten block reads as paragraph text.
- The contract has 30 handwritten prose words and the application has 32. Including the table values, names, dates, and signature, each page has 40 handwritten words.
- The manifest contains known text and page metadata, so it is suitable for a smoke check of the downstream OCR pipeline.

## Limits and result

The style reference here is Scrawler's bundled HWR200 example. It is not a sample from the target contract/application documents, so it does not establish a match to the target writers or document scanning conditions. Every row is tagged `pilot`; exclude these pages from training and evaluation datasets.

The contract buyer is Иванов Иван Иванович; the application is from Соколова Дарья Андреевна and has the shorter signature Соколова. The contract is dated 21 December and the application 22 December, so full names and dates are not copied between pages. Handwritten character ratios are 46.4% and 82.3% respectively.

Scrawler's own recognizer reports CER 0.0 for 17 of the 23 accepted handwriting lines; the other scores range up to 0.0625. These are Scrawler's internal checks, not an independent OCR measurement. The `style_closeness` values are also internal. A separate recognizer and human transcript review are still needed before the lines could be accepted as training labels.

The page images are clean synthetic renderings, not scans: no skew, shadows, paper texture, stamps, pen overlap, or camera noise have been added. Scrawler is a line generator; it does not create full printed documents by itself. This pilot uses the compositor for document structure.

The downloaded Scrawler site-model weights are marked CC BY-NC upstream. Review the current model license before commercial use or redistribution.

## Next useful experiment

Use several real handwritten line crops from each relevant writer and domain, after confirming they may be used for this purpose. Generate multiple candidates for representative table values, names, dates, and full statement lines. Score them with an independent Russian HTR/OCR system, review the best candidates manually, and only then scale the layout generator. Keep a real, writer-separated validation set to measure whether synthetic data helps.
