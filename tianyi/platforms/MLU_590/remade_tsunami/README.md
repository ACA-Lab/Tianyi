# Remade Tsunami on MLU590

[Remade Tsunami](https://huggingface.co/Remade-AI/Tsunami) adapts Wan2.1 T2V 14B to scenes of incoming waves and flooding. The text prompt is used verbatim. The first run downloads the [Wan2.1 base](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B) and LoRA from Hugging Face. The transformer runs across two MLU590 cards.

## Inference

Use two available card indices. The [sampling settings](../../../models/remade_tsunami/config.json) produce 9 frames at 480 × 320 and 8 fps with 12 UniPC steps, guidance 6 and shift 5.

```bash
MLU_CARDS=0,1 bash tianyi/platforms/MLU_590/remade_tsunami/run.sh \
  --prompt 'a tall wave rolls over an empty pier' \
  --seed 42 --output /outputs/remade_tsunami/sample.mp4
```

The sampler reads the shared tables in `$HF_HOME/tianyi/a100-sincos`. For a new cache, run `python3 -m scripts.build_mlu590_sincos` once on A100 and copy that directory to the MLU host.

## Evaluation

```bash
MLU_CARDS=0,1 python3 evaluation/vbench_t2v/evaluate_MLU590.py --model remade_tsunami
```

The [VBench subset](../../../../evaluation/vbench_t2v/) uses one clip per prompt and seeds 42–56. The mean of the 16 dimension scores was 0.621067 on MLU590 and 0.613670 on A100.
