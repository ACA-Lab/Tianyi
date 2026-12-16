# LTX-2.3 Product Commercial on MLU590

The [LTX-2.3 Product Commercial LoRA](https://huggingface.co/SOLRICKS/ltx-2.3-product-ad-style/tree/c219f5cf81ff8886743ebad2f5ce0840b3a9475d) creates short product showcase videos. The [A100 workflow](../../../models/ltx23_product_commercial/workflow.json) pairs it at strength 0.85 with the distilled LoRA at 0.5. The workflow adds the trigger `srx_commercial` to each prompt.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The first run downloads the [four weights](../../../models/ltx23_product_commercial/config.json) from Hugging Face. The MLU runs the BF16 denoiser for 8 Euler ancestral CFG++ steps at guidance 4, then moves layers to host memory to make room for the audio and video decoders.

```sh
bash tianyi/platforms/MLU_590/ltx23_product_commercial/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx23_product_commercial.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) scores 15 clips on the CPU. Each clip has 33 frames at 576 × 320 and 24 fps. The mean over 16 dimensions was **0.533631** on MLU590 and **0.543970** on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model ltx23_product_commercial
```
