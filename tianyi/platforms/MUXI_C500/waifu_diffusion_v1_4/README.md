# Waifu Diffusion v1.4 E1 on MetaX C500

Waifu Diffusion v1.4 E1 generates anime illustrations from text. The first
run downloads the [E1 checkpoint](https://huggingface.co/hakurei/waifu-diffusion-v1-4/blob/6b239e9a5f0cdeba45131cde0fade1753179da4f/wd-1-4-anime_e1.ckpt)
and the [Stable Diffusion 2 configuration](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2).

## Inference

A100 and C500 share the [sampling settings](../../../models/waifu_diffusion_v1_4/config.json).
Both generate 512 × 512 images with 50 PNDM steps, v-prediction, guidance 7.5,
FP16 denoising and FP32 VAE decoding.

Follow the [C500 setup](../whitebox_cartoonizer/README.md) and run from the
repository root.

```sh
bash tianyi/platforms/MUXI_C500/waifu_diffusion_v1_4/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/waifu.png
```

## Evaluation

The [GenEval evaluator](../../../../evaluation/geneval/README.md) runs the
first 100 prompts with CPU seeds 42–141 and scores the images on the C500.
Each platform matched 1 of 80 single-object prompts and 0 of 20 two-object
prompts in the archived runs. The mean accuracy was **0.00625** on both
platforms, though the successful prompt differed.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model waifu_diffusion_v1_4
```
