# ScrabbleGAN full training on RTX Blackwell

The GTX 1650 run in the current environment is only a smoke. Use the other Blackwell computer for the full model. Do not copy the old stackmix environment: it contains PyTorch 1.6 built for CUDA 10.1.

## Runtime

Use Python 3.11 and PyTorch 2.16 with CUDA 13.2. PyTorch 2.16 supports Blackwell; TorchVision 0.29.2 is ABI-compatible with PyTorch 2.16. [PyTorch 2.16 release](https://pytorch.org/blog/pytorch-2-16-release-blog/), [TorchVision 0.29 release notes](https://github.com/pytorch/vision/releases).

    python3.11 -m venv .venv-scrabblegan
    source .venv-scrabblegan/bin/activate
    python -m pip install --upgrade pip
    python -m pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu132
    python -m pip install "numpy<2" lmdb==1.4.1 dominate==2.9.1 scipy pillow pandas opencv-python-headless

Check that PyTorch sees every GPU before preparing the full set:

    python -c "import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.is_available(), torch.cuda.device_count()); print(torch.cuda.get_arch_list())"
    nvidia-smi

## Prepare the full training set

The ready transfer package is already built at runs/scrabblegan-blackwell-ready-data (about 478 MB). It contains all School Notebooks train/val/test line crops plus every available scanned HWR200 training page from the local copy: 864 pages, 18,765 line crops, 16 source groups. The local HWR200 tree has scan images under only 20 source IDs, even though its annotation folder contains more JSON records. Copy this directory to the Blackwell host as /data/scrabblegan_ru_lines. If the Blackwell host has a fuller HWR200 image tree, rerun preparation there to include it.

If the raw corpora are already on the Blackwell host, prepare them there instead. The School Notebooks split remains labelled. HWR200 is split by source ID and added as unlabeled scanned line crops, so the same writer does not leak across train and held-out splits.

    python research/synthetic_a4/solutions/09_russian_gan/prepare_scrabblegan_data.py --school-root /data/school_notebooks_RU --hwr200-root /data/HWR200 --output-dir /data/scrabblegan_ru_lines --workers 8

The script writes labelled school_train, school_val, and school_test LMDBs, an unlabeled hwr200_unlabeled LMDB, the Russian character set, and the training lexicon. It keeps handwriting samples at 32 pixels high and clears pale page backgrounds before training.

The Blackwell host is not mounted or remotely reachable from this session, so the full training job has not been started there. The complete transfer package contains 63,377 labelled school-train lines, 6,440 validation lines, 6,253 test lines, and the 18,765 unlabeled HWR200 lines listed above.

Use the updated `train_scrabblegan_blackwell.py` wrapper. It buckets samples by image width before forming batches, reducing padding from long HWR200 lines. The bucket sampler is applied in-process; no upstream clone edits are needed for bucketing. The upstream `TextCollator` still needs the variable-height padding fix described in the workspace conversation, because 16–32 px HWR crops otherwise fail tensor assignment and become blank samples.

The School Notebooks COCO annotations are parsed in memory; allow several GB of system RAM during preparation. The HWR200 page crops are processed with concurrent workers and streamed into LMDB.

## Train

Use all prepared lines and list the visible GPUs in --gpu-ids. The example assumes two devices and starts with batch 16 and the full 64-channel model. Reduce the batch only if the measured per-GPU memory requires it.

    python research/synthetic_a4/solutions/09_russian_gan/train_scrabblegan_blackwell.py --data-dir /data/scrabblegan_ru_lines --checkpoints-dir /data/scrabblegan_checkpoints --name scrabblegan_ru_school_hwr200_v1 --gpu-ids 0,1 --channels 64 --batch-size 16 --niter 100 --niter-decay 0

Gradient balancing stays enabled. The training wrapper uses labelled School Notebooks data for OCR supervision and HWR200 line images for the discriminator. Checkpoints are saved every five epochs. Resume with --continue-train and --epoch-count set to the next epoch, using the same name and checkpoint directory.

The 100-epoch starting point follows the Russian ScrabbleGAN study, which trained its models for 100 epochs before generating synthetic lines: [paper](https://www.mathnet.ru/links/7f93fbaa2bf072e856bb1a6c0845a328/tisp767.pdf).

## Generate a line consistency check

After training, generate a contract and an application body. The generator samples one z per document and reuses it across every line on that page.

    python research/synthetic_a4/solutions/09_russian_gan/generate_scrabblegan_smoke_lines.py --data-dir /data/scrabblegan_ru_lines --checkpoints-dir /data/scrabblegan_checkpoints --name scrabblegan_ru_school_hwr200_v1 --channels 64 --output-dir /data/scrabblegan_line_check

The output is line images plus metadata.json. Inspect those lines and check their transcripts before connecting them to the mixed A4 compositor. The current short pilot output is not suitable for the training dataset yet.
