# HighRiseMixV2 on MetaX C500

HighRiseMixV2 is a Stable Diffusion 1.5 checkpoint for text-to-image generation.
The [shared loader](../../../models/highrise_mix/infer.py) downloads the
[FP16 checkpoint](https://huggingface.co/0RisingStar0/HighRiseMixV2/tree/2f8b6b701a00e10c7b75449c3c0655c52f505b17),
CLIP and the SD 1.5 configuration on first use. The A100 and C500 runs
use DDIM at 512 × 512, 20 steps, guidance 7.5 and eta 0.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to your card's render node.

```sh
bash tianyi/platforms/MUXI_C500/highrise_mix/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
with seeds 42–141. The score averages the single-object and two-object
success rates.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model highrise_mix
```
