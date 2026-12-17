# Stable Diffusion 3.5 Large on MetaX C500

Stable Diffusion 3.5 Large generates images from text using a diffusion transformer, two CLIP encoders, and a T5 encoder. Both platforms load the same FP16 checkpoint and use 1024 × 1024 images, 28 Flow Match Euler steps with shift 3, guidance 4.5, and a seeded CPU generator.

## Inference

Build the shared C500 image and select a render node. Accept the model terms on Hugging Face so the launcher can download the pinned weights on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Stability AI checkpoint](https://huggingface.co/stabilityai/stable-diffusion-3.5-large/tree/ceddf0a7fdf2064ea28e2213e3b84e4afa170a0f)

```sh
bash tianyi/platforms/MUXI_C500/stable_diffusion_3_5_large/run.sh \
  --prompt 'a photo of a bench under a maple tree' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) scores the first 100 prompts
by default. The C500 score was **0.925** and the A100 score was **0.900**.

Rebuild the shared image before running `--full`. This scores all 553 prompts
on C500 and uses OpenCLIP ViT-L/14 with GELU for color recognition. The mean
across six categories was **0.706315** on C500 and **0.705048** on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model stable_diffusion_3_5_large
python3 -m evaluation.geneval.evaluate_MUXIC500 --model stable_diffusion_3_5_large --full
```

### CLIPScore

Both platforms generate one image per caption and score batches of 32
with OpenAI CLIP ViT-L/14. The table reports mean cosine similarity × 100.

| Dataset | Images | Seeds | A100 | C500 |
| --- | ---: | --- | ---: | ---: |
| [PartiPrompts](../../../../evaluation/partiprompts/README.md) | 1,632 | 595–2,226 | 28.2448 | 28.2480 |
| [COCO captions](../../../../evaluation/coco_caption/README.md) | 5,000 | 2,227–7,226 | 26.7107 | 26.7097 |

```sh
python3 -m evaluation.partiprompts.evaluate_MUXIC500
python3 -m evaluation.coco_caption.evaluate_MUXIC500
```

### Matching A100 run

On the A100 host, set `dataset` to `partiprompts` or `coco_caption`.
The preparation step writes the same prompts and seeds to `requests.jsonl`.
The A100 launcher generates the images, then the shared scorer writes
`clipscore.json` in the same directory.

```sh
dataset=partiprompts
export TIANYI_OUTPUT_DIR="$PWD/outputs/stable_diffusion_3_5_large/${dataset}_a100"
bash scripts/run_a100.sh a100-cu124-py310-cpu python3 -m "evaluation.$dataset.evaluate_MUXIC500" --prepare
bash tianyi/models/stable_diffusion_3_5_large/run.sh --requests /outputs/requests.jsonl
bash scripts/run_a100.sh a100-cu124-openai-clip python3 -m evaluation._clipscore_MUXIC500
```
