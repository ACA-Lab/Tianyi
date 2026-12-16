# LTX-2.3 Claymation on MLU590

The [Claymation LoRA](https://huggingface.co/vrgamedevgirl84/LTX_2.3_Clay_Mation_Style_LoRa/tree/bbf7937db81244e7855adadc459ec7f1813b34ac) gives text-to-video clips the look of stop-motion clay animation. The [A100 workflow](../../../models/ltx23_claymation/workflow.json) combines it at strength 1 with the LTX-2.3 distilled LoRA at 0.5.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The first run downloads the [four weights](../../../models/ltx23_claymation/config.json) from Hugging Face. The CPU runs Gemma and the VAE and computes the LoRA updates with AVX2. The MLU runs the BF16 denoiser for 8 Euler ancestral CFG++ steps at guidance 4.

```sh
bash tianyi/platforms/MLU_590/ltx23_claymation/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx23_claymation.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) scores 15 clips on the CPU. Each clip has 17 frames at 576 × 320 and 24 fps. The mean over 16 dimensions was **0.582061** on MLU590 and **0.565091** on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model ltx23_claymation
```
