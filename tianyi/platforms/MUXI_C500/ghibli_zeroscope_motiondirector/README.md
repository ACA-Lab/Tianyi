# Ghibli Zeroscope MotionDirector on MetaX C500

[MotionDirector](https://github.com/showlab/MotionDirector/tree/01a0235c8141674330fd63e2a8ca5ad0dc75f9ff)
combines [Zeroscope](https://huggingface.co/cerspense/zeroscope_v2_576w)
with the [Ghibli checkpoint](https://huggingface.co/danhtran2mind/zeroscope_v2_576w-Ghibli-LoRA)
and its rank-16 spatial and temporal adapters. Both use scale 0.7.
The [A100 configuration](../../../models/ghibli_zeroscope_motiondirector/config.json)
uses a 0.1 noise prior, FP16 weights, 50 DDIM steps and guidance 30.
C500 uses eager CLIP attention during inversion and generation, and computes
temporal self-attention in FP32.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the assigned card. The launcher downloads the model,
adapters and cached training latent from Hugging Face. Each clip contains
16 frames at 512 × 512 and 16 fps.

```sh
bash tianyi/platforms/MUXI_C500/ghibli_zeroscope_motiondirector/run.sh \
  --prompt 'A person swimming in the ocean' --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) generates one clip per
prompt using seeds 42–56. The CPU scorer reports the mean over 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ghibli_zeroscope_motiondirector
```
