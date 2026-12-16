# LTX-2.3 Fantasy Realism on MLU590

The [Fantasy Realism LoRA](https://huggingface.co/vrgamedevgirl84/LTX_2.3_Fantasy_Realism_Style_LoRa/tree/d554012de8e1ef87855a0e6bdb7802836d4d83a2) gives short text-to-video clips a fantasy illustration style. The [A100 workflow](../../../models/ltx23_fantasy_realism/workflow.json) combines it at strength 1 with the LTX-2.3 distilled LoRA at 0.5.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The first run downloads the [four weights](../../../models/ltx23_fantasy_realism/config.json) from Hugging Face. Gemma and the VAE run on the CPU. The MLU runs the BF16 denoiser for 8 Euler ancestral CFG++ steps at guidance 4.

```sh
bash tianyi/platforms/MLU_590/ltx23_fantasy_realism/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx23_fantasy_realism.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) scores 15 clips on the CPU. Each clip has 17 frames at 576 × 320 and 24 fps. The mean over 16 dimensions was **0.675921** on MLU590 and **0.679875** on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model ltx23_fantasy_realism
```
