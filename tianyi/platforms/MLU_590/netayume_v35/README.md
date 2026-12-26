# NetaYume v3.5 Pretrained on MLU590

[NetaYume](https://huggingface.co/duongve/NetaYume-Lumina-Image-2.0)
is a Lumina Image 2.0 checkpoint for anime illustrations. It shares the
[A100 workflow](../../../models/netayume_v35/workflow.json) and adds the
anime instruction to each prompt. Sampling uses 40 `res_multistep` steps,
the `linear_quadratic` schedule, shift 6 and CFG 5.

## Inference

Run from the repository root with the [MLU590 image](../../../../dockerfiles/README.md).
The first run downloads the all-in-one checkpoint. The output is 1024 × 1024.

```bash
bash tianyi/platforms/MLU_590/netayume_v35/run.sh --prompt 'a mountain shrine in winter' \
    --seed 42 --output /outputs/netayume.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and seeds 42–141. The MLU generates the images and the CPU scores them.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model netayume_v35
```
