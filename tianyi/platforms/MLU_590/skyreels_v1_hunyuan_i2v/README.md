# SkyReels V1 Hunyuan I2V on MLU590

[SkyReels V1](https://huggingface.co/Skywork/SkyReels-V1-Hunyuan-I2V) animates a still image from a text prompt. The [A100 settings](../../../models/skyreels_v1_hunyuan_i2v/config.json) used here produce 49 frames at 640 × 384 and 24 fps in 15 steps. The runner adds the `FPS-24, ` prefix to the prompt.

## Inference

On the first run, the [author's pipeline](https://github.com/SkyworkAI/SkyReels-V1/tree/cb0ceaa2bef25772ba3096d740922f596b660c17) loads the checkpoints from Hugging Face. Two MLU590 cards process the guidance branches in parallel. TorchAO stores the linear weights in FP8 and computes in BF16.

Example input · [reference.jpg](../../../models/skyreels_v1_hunyuan_i2v/reference.jpg)

```bash
MLU_CARD=0 MLU_CARD2=1 bash tianyi/platforms/MLU_590/skyreels_v1_hunyuan_i2v/run.sh \
  --image /workspace/tianyi/models/skyreels_v1_hunyuan_i2v/reference.jpg \
  --prompt 'A brown bear in the water with a fish in its mouth.' \
  --seed 42 --output /outputs/skyreels_v1_hunyuan_i2v.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) generates 15 videos from fixed image and prompt pairs. The mean over ten dimensions was **0.876680** on MLU590 and **0.882824** on A100.

```bash
MLU_CARD=0 MLU_CARD2=1 python3 evaluation/vbench_i2v/evaluate_MLU590.py --model skyreels_v1_hunyuan_i2v
```
