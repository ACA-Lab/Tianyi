# Wan-Alpha v2 on MLU590

[Wan-Alpha v2](https://huggingface.co/htdong/Wan-Alpha-v2.0) generates transparent
video from a text prompt. A Gaussian mask shifts the initial noise. The two
decoders produce color and opacity separately. This port uses one MLU590 and
keeps the sequence padding of the four-card A100 run.

## Inference

Build the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
Prepare the shared noise tables once on an A100. Skip this step if the cache
already contains `tianyi/a100-sincos`.

```bash
python3 -m scripts.build_mlu590_sincos
```

If the hosts use separate Hugging Face caches, copy `tianyi/a100-sincos` to
the same location under the MLU host's `HF_HOME`. Run from the repository
root on MLU590. The first run downloads Wan2.1 T2V 14B, the Wan-Alpha weights
and the LightX2V LoRA from Hugging Face.

```bash
bash tianyi/platforms/MLU_590/wan_alpha_v2/run.sh \
    --prompt 'Colorful bubbles float through the air.' --seed 42 --output /outputs/bubbles.mp4
```

Four UniPC steps with CFG 1 and shift 5 produce 49 frames at 848 × 480.
`bubbles.rgba_frames.zip` contains the transparent PNGs. The 16 fps MP4
previews them over neutral gray.

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) scores the RGB previews
for the same 15 prompts and seeds (42–56) as A100. The mean over 16 dimensions
was **0.683154** on MLU590 and **0.705577** on A100.

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan_alpha_v2
```
