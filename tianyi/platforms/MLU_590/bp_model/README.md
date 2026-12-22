# BPModel on MLU590

[BPModel](https://huggingface.co/Crosstyan/BPModel) is a Stable Diffusion checkpoint for anime illustrations. The MLU590 runner shares the [checkpoint and sampling settings](../../../models/bp_model/config.json) with A100. It generates 512 × 512 images with 25 PNDM steps and guidance 7.5. Diffusers uses `clip_skip=1` to select the penultimate CLIP layer, which the author calls Clip skip 2.

## Inference

Both platforms use FP32. The first run downloads the Diffusers components from Hugging Face. To match the A100 initial noise, run `python3 -m scripts.build_mlu590_sincos` once on an A100 and share `$HF_HOME/tianyi/a100-sincos` with the MLU host. Run the following command from the repository root.

```bash
bash tianyi/platforms/MLU_590/bp_model/run.sh \
    --prompt 'a mountain village in early spring' --seed 42 \
    --output /outputs/bp_model/sample.png
```

## GenEval

The [evaluator](../../../../evaluation/geneval/README.md) generates 100 images on MLU590 with seeds 42–141 and scores them on CPU. The mean of the single-object and two-object accuracy rates was **0.60625** on MLU590 and **0.61250** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model bp_model
```
