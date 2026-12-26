# Foto Assisted Diffusion v0 on MetaX C500

Foto Assisted Diffusion is a Stable Diffusion 1.5 model trained on HDR
photographs and merged with an illustration model. The author recommends
768 × 768 and also publishes 512 × 512 examples. C500 follows the
[A100 configuration](../../../models/foto_assisted_diffusion_v0/config.json) at 512 × 512.

## Inference

Use the shared `tianyi:muxic500` image and set `MUXI_RENDER_DEVICE` to the
allocated render node. The first run downloads the
[Safetensors checkpoint](https://huggingface.co/Dunkindont/Foto-Assisted-Diffusion-FAD_V0/tree/5755e84f7c840f353e573d6bb3bcfd0d90edffee)
and [SD 1.5 configuration](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5).
Both platforms use the checkpoint's FP16 text encoder, U-Net and VAE
with 50 DDIM steps, guidance 7.5 and an empty negative prompt.

```sh
bash tianyi/platforms/MUXI_C500/foto_assisted_diffusion_v0/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/foto_assisted_diffusion_v0/bench.png
```

## Evaluation

Generate and score one image per prompt for the first 100
[GenEval prompts](../../../../evaluation/geneval/README.md).
The CPU generator uses seeds 42–141 on both platforms.
Both platforms scored 0.65, with 76/80 single-object and 7/20 two-object
prompts correct.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model foto_assisted_diffusion_v0
```
