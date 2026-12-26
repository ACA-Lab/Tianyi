# HunyuanVideo Cartoon LoRA on MLU590

[Cartoon](https://huggingface.co/strangerzonehf/Hunyuan-t2v-Cartoon-LoRA) is a rank-64 adapter for [HunyuanVideo](https://huggingface.co/tencent/HunyuanVideo). The native sampler merges it into 240 linear layers at scale 1. The transformer runs in BF16 on MLU590. CPU offload keeps the FP16 text encoders and VAE in host memory between calls.

## Inference

The [shared configuration](../../../models/hunyuan_cartoon_lora/config.json) pins the Hugging Face revisions for the base model, text encoders and LoRA. For a new cache, run `python3 -m scripts.build_mlu590_sincos` once on A100 with CUDA 12.4. Copy `sin.raw` and `cos.raw` to `$HF_HOME/tianyi/a100-sincos/` on the MLU host to reproduce the A100 initial noise.

```bash
bash tianyi/platforms/MLU_590/hunyuan_cartoon_lora/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/cartoon.mp4
```

Each clip has 33 frames at 512 × 320 and 24 fps. Both platforms use 35 Euler steps, flow shift 7 and embedded guidance 6.

## Evaluation

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model hunyuan_cartoon_lora
```

The evaluator generates one clip per prompt with seeds 42–56 and scores all 15 clips on CPU. It reports the mean of the 16 VBench dimensions.
