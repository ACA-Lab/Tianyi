# IrisMix v5 on MetaX C500

[IrisMix v5](https://huggingface.co/natsusakiyomi/IrisMix/blob/f636b59c76fb9c67ce11a89100c17de569875ff0/IrisMix-v5.safetensors)
generates anime illustrations from text. The runner uses the v5 checkpoint
with its own text encoder, UNet and VAE in FP16. It shares the
[IrisMix sampling settings](../../../models/iris_mix_v2/config.json)
and generates 512 × 512 images with 50 DDIM steps and guidance 7.5.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to your card's render node. The first run downloads
the checkpoint from Hugging Face and the
[SD 1.5 configuration](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5)
from ModelScope.

```sh
bash tianyi/platforms/MUXI_C500/iris_mix_v5/run.sh \
  --prompt 'a blue bicycle near a garden gate' --seed 42 --output /outputs/bicycle.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
prompts, an empty negative prompt and CPU seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model iris_mix_v5
```
