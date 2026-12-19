# Remade Lego on MLU590

[Remade Lego](https://huggingface.co/Remade-AI/Lego) gives [Wan2.1 T2V 14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B) the look of a brick animation. The launcher downloads both checkpoints from Hugging Face and merges the 400 text-to-video LoRA pairs in FP32. T5 encodes prompts on the CPU. The BF16 transformer and video decoder run on one MLU590.

## Inference

Run from the repository root. The sampler uses the shared A100 noise tables in `$HF_HOME/tianyi/a100-sincos`. For a new cache, run `python3 -m scripts.build_mlu590_sincos` once on A100 and copy that directory to the MLU host.

```bash
bash tianyi/platforms/MLU_590/remade_lego/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/remade_lego/sample.mp4
```

The [A100 settings](../../../models/remade_lego/config.json) produce 33 frames at 480 × 320 and 8 fps with 12 UniPC steps, guidance 6 and shift 5.

## Evaluation

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model remade_lego
```

The [VBench subset](../../../../evaluation/vbench_t2v/) uses 15 prompts verbatim with seeds 42–56. The CPU scorer averaged 16 dimensions for a score of 0.569624 on MLU590 and 0.564521 on A100. Videos and `vbench_metrics.json` go to `outputs/remade_lego/vbench-t2v15-mlu590/`.
