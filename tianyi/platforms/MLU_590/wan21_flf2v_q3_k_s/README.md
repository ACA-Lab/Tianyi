# Wan2.1 FLF2V Q3_K_S on MLU590

[Wan2.1 FLF2V](https://huggingface.co/city96/Wan2.1-FLF2V-14B-720P-gguf)
generates video from a first frame and an optional last frame. The
[A100 workflow](../../../models/wan21_flf2v_q3_k_s/workflow.json) supplies
only the first frame. It uses 30 UniPC steps with the simple schedule, CFG 5
and shift 5. The result is a 49-frame portrait clip at 720 × 1280 and 16 fps.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the [GGUF checkpoint, UMT5 and Wan VAE](../../../models/wan21_flf2v_q3_k_s/config.json)
from Hugging Face.

Example input · [bear.jpg](../../../models/wan21_flf2v_q3_k_s/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/wan21_flf2v_q3_k_s/run.sh \
  --image /workspace/tianyi/models/wan21_flf2v_q3_k_s/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/flf2v.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) generates 15 clips
from image and prompt pairs with seeds 42–56. It scores the H.264 videos
across ten dimensions, including camera motion.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan21_flf2v_q3_k_s
```
