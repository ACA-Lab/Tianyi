# Remade Deflate on MLU590

[Deflate](https://huggingface.co/Remade-AI/Deflate/tree/ff78a3a46e3bd9f028e50e6d79fbd7649a3036fc) is a Wan2.1 I2V 14B LoRA that makes the subject of a still image appear to lose air. It uses the [A100 workflow](../../../models/remade_wan_i2v.json) with 30 Euler steps, CFG 6, shift 5 and LoRA strength 1.

## Inference

The [shared image](../../../../dockerfiles/README.md#mlu590-images) downloads the FP8 base model and LoRA from Hugging Face. One card caches up to 32 GiB of unpacked FP16 weights during each clip.

Example input · [bear.jpg](../../../models/remade_deflate/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/remade_deflate/run.sh \
  --image /workspace/tianyi/models/remade_deflate/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/deflate.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model remade_deflate
```

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) uses 15 images and unmodified prompts. Both platforms generate 33 frames at 480 × 320 and 8 fps. The CPU scorer preserves CLIP mixed precision for background consistency and aesthetic quality. The ten-dimension mean was **0.765773** on MLU590 and **0.765290** on A100.
