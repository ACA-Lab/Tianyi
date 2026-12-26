# Wan2.2 I2V ArcShot on MLU590

[ArcShot](https://huggingface.co/wangkanai/wan22-fp16-i2v-loras) adds an orbiting camera move to an image. The launcher downloads Wan2.2 I2V A14B, the high-noise adapter and the text encoder and VAE from Hugging Face. The first 20 Euler steps use the adapter at strength 0.8. The last 20 steps use the low-noise model alone.

## Inference

The model generates 33 frames at 480 × 480 and saves a 16 fps MP4.

Example input · [bear.jpg](../../../models/wan22_i2v_arcshot/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/wan22_i2v_arcshot/run.sh \
  --image /workspace/tianyi/models/wan22_i2v_arcshot/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/arcshot.mp4
```

## Evaluation

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan22_i2v_arcshot
```

The evaluator downloads the [VBench I2V](https://github.com/Vchitect/VBench) inputs and generates one clip per image and prompt pair. It averages ten metrics over the same 15 pairs as the A100 run.
