# Poison on MLU590

[Fansy's Poison](https://huggingface.co/Fansy/poison/tree/ed00a1a3300ecb30b15cea033f0268522ab19b51)
is a Stable Diffusion text-to-image checkpoint. The loader reads the text
encoder, UNet and VAE from `poison.ckpt` and runs all three in FP16.
The [SD 1.5 files](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/tree/dc983240dd78d8251f6bbad75fd837e54006b3cc)
provide the tokenizer and pipeline configuration.

## Inference

Use the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images)
and run from the repository root. The first run downloads the checkpoint
and configuration. The [A100 settings](../../../models/poison/config.json)
use 50 DDIM steps, guidance 7.5 and a 512 × 512 canvas.

```sh
bash tianyi/platforms/MLU_590/poison/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/poison.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and generates one image per prompt with CPU seeds 42–141.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model poison
```
