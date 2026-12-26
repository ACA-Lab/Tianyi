# LTX-2.3 Soft Enhance on MLU590

The [Soft Enhance LoRA](https://huggingface.co/vrgamedevgirl84/LTX_2.3_Soft_Enhance_Style_LoRa/tree/53c45045b8a229b49904f74d2640f30a6ae8a9bb) softens the look of text-to-video clips. The [A100 workflow](../../../models/ltx23_soft_enhance/workflow.json) combines it at strength 0.25 with the LTX-2.3 distilled LoRA at 0.5.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The first run downloads the [four weights](../../../models/ltx23_soft_enhance/config.json) from Hugging Face. Gemma and the VAE run on the CPU. The MLU runs the BF16 denoiser for 8 Euler ancestral CFG++ steps at guidance 4.

```sh
bash tianyi/platforms/MLU_590/ltx23_soft_enhance/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx23_soft_enhance.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) scores 15 clips on the CPU. Each clip has 17 frames at 576 × 320 and 24 fps. The mean over 16 dimensions was **0.579994** on MLU590 and **0.583035** on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model ltx23_soft_enhance
```
