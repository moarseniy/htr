# StackMix fragment-assembly smoke

This smoke checks that the installed StackMix environment can load a small fragment bank and assemble a handwritten line. It uses two Scrawler pilot field crops as source fragments: the handwritten price `350000` and the year `2019`. StackMix's MWE tokenizer groups them with a blank-space fragment and `run_stackmix` joins them as `350000 2019`.

## Result

- Python 3.8.20, torch 1.6.0+cu101; CUDA is unavailable in this shell.
- StackMix imported, loaded the manual token bank, tokenized the target, and returned a 64-px-high image.
- [Generated line](output_native_mwe/stackmix_350000_2019.png) and [smoke metadata](output_native_mwe/manifest.json).
- The A4 integration smoke places StackMix-generated `2019` and `350000` into the printed contract table: [StackMix A4 contract](output_a4_smoke/pages/stackmix_contract_field_smoke.png).

## Run

~~~bash
/home/arseniy/.pyenv/versions/stackmix/bin/python \
  research/synthetic_a4/pilots/stackmix_smoke_2026-12-23/run_stackmix_fragment_smoke.py \
  --stackmix-repo /home/arseniy/htr-synthetic/StackMix-OCR \
  --output-dir /tmp/stackmix-fragment-smoke \
  --price-line research/synthetic_a4/pilots/scrawler_a4_demo_2026-12-22/hand_lines/price.png \
  --year-line research/synthetic_a4/pilots/scrawler_a4_demo_2026-12-22/hand_lines/year.png
~~~

This is a generator-component smoke, not a full StackMix training run. The token table is supplied manually for these two numeric fragments; the official workflow first trains a CTC recognizer and derives `all_char_masks.json` from correctly recognized train lines. No target A4 crop bank is available yet, so the smoke does not establish text quality or suitability for training.

The A4 page is deliberately a minimal field example: its only handwritten content is the two numeric table values. It demonstrates StackMix-to-A4 composition, not the requested 30–40-word handwritten document generator.
