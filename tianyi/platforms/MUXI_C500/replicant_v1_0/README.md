# Replicant v1.0 on MetaX C500

Replicant is a Waifu Diffusion 1.5 beta fine-tune for illustrated portraits.
The [author's first example](https://huggingface.co/gsdf/Replicant-V1.0/tree/3790fbea66864a5edfc70b4676d683f452e4a8b5)
uses DPM++ 2M Karras with guidance 10 and the re-badprompt embedding.
The A100 rerun and C500 use velocity prediction and FP16 inference.
C500 uses eager attention in CLIP to preserve the causal mask.
The first 20 steps target a 640 × 960 image. A second pass enlarges
the latent by 1.6 and denoises for 20 steps at strength 0.6, producing a
1024 × 1536 image.

## Inference

Build the [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to your card’s render node.
The runner downloads the checkpoint and embedding from Hugging Face and the
[SD 2.1 configuration](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2-1)
from ModelScope.

```sh
bash tianyi/platforms/MUXI_C500/replicant_v1_0/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/replicant_v1_0/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and seeds 42–141. The CPU detector scores the final high-resolution images.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model replicant_v1_0
```
