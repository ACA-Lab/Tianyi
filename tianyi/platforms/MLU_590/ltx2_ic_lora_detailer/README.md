# LTX-2 IC-LoRA Detailer on MLU590

[Detailer](https://huggingface.co/Lightricks/LTX-2-19b-IC-LoRA-Detailer) uses a reference frame to guide LTX-2 video generation. The launcher downloads the 19B FP8 checkpoint, Gemma text encoder and adapter from Hugging Face. The [workflow](../../../models/ltx2_ic_lora_detailer/workflow.json) applies Detailer once at strength 1.0.

## Inference

The sampler runs 50 Euler steps with CFG 4 on one MLU590. The VAE runs on the CPU. The output contains 33 frames at 576 × 320 and 24 fps.

Example input · [bear.jpg](../../../models/ltx2_ic_lora_detailer/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/ltx2_ic_lora_detailer/run.sh \
  --image /workspace/tianyi/models/ltx2_ic_lora_detailer/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/bear.mp4
```

## Evaluation

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltx2_ic_lora_detailer
```

The [VBench I2V subset](../../../../evaluation/vbench_i2v/README.md) pairs 15 reference frames with their original prompts and seeds 42–56. The runner reports the mean of ten dimension scores.
