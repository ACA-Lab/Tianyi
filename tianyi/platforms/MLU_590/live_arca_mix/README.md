# LiveArcaMix on MLU590

[LiveArcaMix](https://huggingface.co/0RisingStar0/LiveArcaMix/tree/4be4e53b8f43b35864f1f3665f50261f9788629f)
is an SD 1.5 checkpoint for anime illustrations. The [A100 loader](../../../models/live_arca_mix/infer.py)
reads the text encoder, UNet and VAE from `LiveArcaMix-fp16-no-ema.ckpt`.
OpenAI CLIP supplies the tokenizer and encoder configuration.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The launcher downloads the checkpoint and configuration files from Hugging Face.
One MLU590 generates a 512 × 512 image in FP16 with 50 DDIM steps and guidance 7.5.

```sh
bash tianyi/platforms/MLU_590/live_arca_mix/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/live_arca_mix.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and an empty negative prompt. A CPU generator supplies the initial noise
for seeds 42 through 141. The detector scores the images on CPU.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model live_arca_mix
```
