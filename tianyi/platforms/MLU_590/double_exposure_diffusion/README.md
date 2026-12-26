# Double Exposure Diffusion on MLU590

[Double Exposure Diffusion](https://huggingface.co/joachimsallstrom/Double-Exposure-Diffusion/tree/09345645f60a85a46cc554e6c2fe5d49fd704966)
blends two subjects in a single image. Use `dublex style` in a prompt to
combine a silhouette with a landscape or a texture.

## Inference

From the repository root, run the example with the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The runner downloads the Diffusers components from Hugging Face and loads them in FP16.
The [A100 settings](../../../models/double_exposure_diffusion/config.json)
use 50 PNDM steps and guidance 7.5 at 512 × 512.

```bash
tianyi/platforms/MLU_590/double_exposure_diffusion/run.sh \
    --prompt 'dublex style, a stag in silhouette, a pine forest in mist' \
    --seed 42 --output /outputs/stag.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
without the style tag. Both platforms seed the CPU generator with 42–141.
The detector runs on CPU and averages the single-object and two-object accuracies.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model double_exposure_diffusion
```
