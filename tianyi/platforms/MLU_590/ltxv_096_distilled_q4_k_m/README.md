# LTXV 0.9.6 Distilled Q4_K_M on MLU590

[City96’s Q4_K_M model](https://huggingface.co/city96/LTX-Video-0.9.6-distilled-gguf/tree/f5ccd5ad1821ff03addbb1bc97a9f0829adc1026) animates a still image from a text prompt. The [A100 workflow](../../../models/ltxv_096_distilled_q4_k_m/workflow.json) uses the image as the first-frame guide and runs eight LCM steps at guidance 1.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once for the seven LCM noise draws. The launcher downloads the [GGUF model, FP16 T5 and BF16 VAE](../../../models/ltxv_096_distilled_q4_k_m/config.json) from Hugging Face. It writes a 97-frame H.264 clip at 1216 × 704 and 24 fps.

Example input · [bear.jpg](../../../models/ltxv_096_distilled_q4_k_m/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/ltxv_096_distilled_q4_k_m/run.sh \
  --image /workspace/tianyi/models/ltxv_096_distilled_q4_k_m/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/ltxv_096_distilled_q4_k_m/bear.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) scores 15 image and prompt pairs with seeds 42–56. The ten-dimension mean was **0.870653** on MLU590 and **0.869409** on A100.

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltxv_096_distilled_q4_k_m
```
