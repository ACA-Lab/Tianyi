# Scrappy-Doo LTX-2.3 Pixar Toon on MLU590

[Pixar Toon](https://huggingface.co/Scrappy-Doo/LTX_2.3_Pixar_Toon_Style_LoRa/tree/c98a164e01d784c2b7873cb5e4850434cf94c5e1) gives text-to-video clips a 3D cartoon look. The [A100 workflow](../../../models/scrappy_pixar_toon/workflow.json) combines the style LoRA at strength 1.0 with the LTX-2.3 distilled LoRA at 0.5. Each clip has 17 frames at 576 × 320 and 24 fps, with audio.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The runner downloads the [four weights](../../../models/scrappy_pixar_toon/config.json) from Hugging Face. One MLU590 runs the BF16 denoiser with Euler ancestral CFG++ and guidance 4. The CPU runs Gemma and the VAE and uses AVX2 to combine the LoRA weights.

```sh
bash tianyi/platforms/MLU_590/scrappy_pixar_toon/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/toon.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model scrappy_pixar_toon
```

The [VBench runner](../../../../evaluation/vbench_t2v/README.md) generates one clip per prompt with seeds 42–56. The CPU scorer averages 16 dimensions over the 15-clip test. A100 scored **0.570459** and MLU590 scored **0.588251**.
