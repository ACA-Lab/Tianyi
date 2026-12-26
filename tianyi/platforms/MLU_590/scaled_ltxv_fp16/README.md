# Scaled LTXV FP16 on MLU590

[Scaled LTXV](https://huggingface.co/convertor/scaled-ltxv) generates short videos from text. The [shared workflow](../../../models/scaled_ltxv_fp16/workflow.json) loads the FP16 LTXV 0.9.5 transformer, VAE and T5-XXL weights from Hugging Face. As on A100, the transformer and VAE run in BF16 and the text encoder runs in FP16.

## Inference

For a new cache, run `python3 -m scripts.build_mlu590_sincos` once on A100 with CUDA 12.4. Copy `freq256.f32` and `ltxv2048.f32` to `$HF_HOME/tianyi/a100-sincos/` on the MLU host. The two files contain the timestep and rotary frequencies.

```bash
bash tianyi/platforms/MLU_590/scaled_ltxv_fp16/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/sample.mp4
```

The sampler uses 30 res_multistep steps and CFG 3. The conditioning frame rate is 25. ComfyUI saves 97 frames at 768 × 512 as animated WebP, then FFmpeg encodes the clip at 24 fps.

## Evaluation

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model scaled_ltxv_fp16
```

The [VBench subset](../../../../evaluation/vbench_t2v/) uses one clip for each of 15 prompts, with seeds 42–56. The mean across 16 dimensions was 0.621804 on MLU590 and 0.615354 on A100.
