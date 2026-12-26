# Remade Cyberpunk on MLU590

[Remade Cyberpunk](https://huggingface.co/Remade-AI/Cyberpunk) gives Wan2.1 T2V 14B a neon city aesthetic. The text-to-video model uses 400 adapter pairs and leaves out 80 image-conditioning pairs. The prompt is used verbatim. The first run downloads the [Wan2.1 base](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B) and LoRA from Hugging Face. The transformer runs across two MLU590 cards.

## Inference

Use two available card indices. The [sampling settings](../../../models/remade_cyberpunk/config.json) produce 33 frames at 480 × 320 and 8 fps with 12 UniPC steps, guidance 6 and shift 5.

```bash
MLU_CARDS=0,1 bash tianyi/platforms/MLU_590/remade_cyberpunk/run.sh \
  --prompt 'a tram passing through a neon-lit market at night' \
  --seed 42 --output /outputs/remade_cyberpunk/sample.mp4
```

The sampler reads the shared tables in `$HF_HOME/tianyi/a100-sincos`. For a new cache, run `python3 -m scripts.build_mlu590_sincos` once on A100 and copy that directory to the MLU host.

## Evaluation

```bash
MLU_CARDS=0,1 python3 evaluation/vbench_t2v/evaluate_MLU590.py --model remade_cyberpunk
```

The [VBench subset](../../../../evaluation/vbench_t2v/) uses one clip per prompt and seeds 42–56. The mean of the 16 dimension scores was 0.678713 on MLU590 and 0.683150 on A100.
