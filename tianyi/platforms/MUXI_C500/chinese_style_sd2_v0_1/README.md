# Midu Chinese Style SD 2 v0.1 on MetaX C500

Midu generates Chinese-style artwork from text. The [A100 loader](../../../models/chinese_style_sd2_v0_1/infer.py)
downloads the [checkpoint and WordPiece vocabulary](https://huggingface.co/Midu/chinese-style-stable-diffusion-2-v0.1/tree/e72171a8be05efab9a0de8e48d06cc569cd37217)
on first use. C500 uses eager attention in the text encoder. Both platforms
use FP16 for text encoding and denoising and FP32 for VAE decoding.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated card.
The runner uses 50 Euler steps at 512 × 512 with guidance 7.5 and an empty
negative prompt.

```sh
bash tianyi/platforms/MUXI_C500/chinese_style_sd2_v0_1/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
with CPU seeds 42–141. The evaluator reports the mean of single-object and
two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model chinese_style_sd2_v0_1
```
