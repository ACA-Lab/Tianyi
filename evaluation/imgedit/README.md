# ImgEdit Judge on the fixed 50-image subset

[Dataset selection and metric rationale](../README.md#dataset-and-metric-summaries)

## Reproduce the evaluation

From the repository root, keep the same model and output directory across the two stages. The generation stage starts the model process for the frozen requests. The scoring stage consumes the saved outputs.

```sh
python3 evaluation/imgedit/evaluate.py --model flux2_klein_base_4b_edit --generate-only
python3 evaluation/imgedit/evaluate.py --model flux2_klein_base_4b_edit --score-only
```

- Model launcher and inference profile [`run.sh`](../../tianyi/models/flux2_klein_base_4b_edit/run.sh) · `a100-cu124-diffusers039`
- Evaluation and scoring [`evaluate.py`](evaluate.py) · [`_judge.py`](_judge.py) · `a100-cu124-imgedit-eval` scoring profile
- Image versions and runtime dependencies [Docker recipes](../../dockerfiles/README.md) · [Profile configuration](../../scripts/a100_profiles.conf)

FLUX.2 Klein Base 4B loads the pipeline once for the entire JSONL. Its archived route uses model CPU offload. For a separate resident run on an A100 with enough free VRAM, set `TIANYI_FLUX2_DEVICE=cuda:0` for generation and use a different `--output-dir`. This placement is available in the launcher, and its throughput and score still need an A100 run for comparison.

## Archived protocol and outputs

```bash
python3 evaluation/imgedit/evaluate.py --model qwen_image_edit_2511_fp8
```

The command retrieves the public benchmark archive, generates one image per instruction, and scores each edited image together with its source. The fixed single-turn subset covers nine edit categories. Sample order is frozen in [samples.json](samples.json), with seed 42 for the first image and one increment per position. Inputs, requests, edited images, raw Judge responses and metrics are saved in `outputs/<model>/imgedit50/`. [Pinned benchmark and Judge](https://huggingface.co/datasets/sysuyy/ImgEdit/tree/f8de753484a2b6bd37f135fd20d308b66b09a523)

The Judge is the authors' Qwen2.5-VL checkpoint from the dataset's `ImgEdit_Judge` directory. It uses FlashAttention 2, bfloat16, greedy decoding and at most 2,048 new tokens. The rubric for each category comes from the public archive. Two response-format additions reproduce the frozen prompts used for the historical scores.

Each response must contain all three named integer ratings from 1 to 5. Their mean is rounded to two decimals for each example. The dataset score averages those rounded means, rounds to two decimals and divides by five. An ordering violation is recorded whenever rating two or three exceeds rating one under a rubric that requests this constraint. The raw ratings are retained. If the three required scores cannot be parsed, the response is recorded and the run stops without publishing a final score.

For a model-specific protocol on these 50 images, the model directory can include `imgedit_instructions.json`. Its entries bind each source ID to the archived instruction and rubric category used by both inference and scoring. The model README identifies the protocol and its score.

## MetaX C500

[Build the C500 image and select a GPU](../../tianyi/platforms/MUXI_C500/README.md#setup), then run the evaluator from the repository root.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model whitebox_cartoonizer
```

For models scored on A100, follow the model README to run generation and judging on separate hosts. See the [model-specific C500 commands and results](MUXI_C500.md).

## MLU590

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model anime_background_gan_hosoda
```

Build the [shared MLU590 image](../../dockerfiles/README.md#mlu590-images) before the first run. The Judge runs on MLU with Cambricon FlashAttention 2. Results go to `outputs/<model>/imgedit50-mlu590/`.
