# Wan2.1 T2V 1.3B on MetaX C500

Wan2.1 T2V turns a text description into a video. The C500 launcher takes the expanded prompt as input, matching the input to Wan in the A100 run. Both platforms use BF16 denoising, FP32 VAE decoding, a seeded CPU generator, 50 UniPC steps and guidance 5.0. The output is 81 frames at 832 × 480 and 15 fps.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned Diffusers checkpoint on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Wan2.1 checkpoint](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/tree/0fad780a534b6463e45facd96134c9f345acfa5b)

```sh
bash tianyi/platforms/MUXI_C500/wan21_t2v_1_3b/run.sh \
  --prompt 'Wide shot of a swimmer crossing calm ocean water at sunset. The camera follows from the shore as small waves break.' \
  --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

The 15-prompt VBench run uses the expanded text already recorded for A100 and scores each clip against its original prompt. The mean over the 16 dimensions was **0.748891** on C500 and **0.766279** on A100. [VBench evaluation](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan21_t2v_1_3b
```
