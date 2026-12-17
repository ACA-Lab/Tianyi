# HunyuanVideo HeyGen-6 on MLU590

[HeyGen-6](https://huggingface.co/lucataco/hunyuan-musubi-lora-heygen-6) is a rank-32 Musubi LoRA for [HunyuanVideo](https://huggingface.co/tencent/HunyuanVideo). The shared sampler merges the adapter into 320 linear layers and generates 33 frames at 512 × 320 and 24 fps. The transformer runs in BF16 on MLU590 with CPU offload for the FP16 text encoders and VAE.

## Inference

The [model configuration](../../../models/hunyuan_musubi_heygen_6/config.json) pins the Hugging Face downloads. For a new cache, run `python3 -m scripts.build_mlu590_sincos` once on A100 with CUDA 12.4. Copy `sin.raw` and `cos.raw` to `$HF_HOME/tianyi/a100-sincos/` on the MLU host to reproduce the initial noise.

```bash
bash tianyi/platforms/MLU_590/hunyuan_musubi_heygen_6/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/heygen.mp4
```

Both platforms use 30 Euler steps, flow shift 7 and embedded guidance 6. On MLU590 the input projection rounds the convolution to BF16 before adding the bias. SiLU and tanh GELU use tables computed in FP32 at startup.

## Evaluation

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model hunyuan_musubi_heygen_6
```

The evaluator generates one clip for each of the 15 prompts with seeds 42–56. VBench scores the clips on CPU and reports the mean of 16 dimensions.
