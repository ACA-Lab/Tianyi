# LTX-2 LoRA TEAR on MLU590

[TEAR](https://huggingface.co/oumoumad/LTX-2-19b-LoRA-TEAR/tree/7cc97ba48620c9aaa245c328c1bd78cd4a88bfb8)
animates an object in a still image so it stretches and tears apart.
The [A100 workflow](../../../models/ltx2_lora_tear/workflow.json) uses the LTX-2 19B
FP8 checkpoint, TEAR at strength 1.0 and the distilled LoRA at 0.5.
First-frame strength is 0.9. Eight Euler ancestral CFG++ steps at CFG 4
produce 65 frames at 512 × 512 and 24 fps.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The runner downloads the weights
from Hugging Face. The denoiser runs on MLU590 in BF16 and the VAE runs on CPU.

Example input · [bear.jpg](../../../models/ltx2_lora_tear/bear.jpg)

```bash
tianyi/platforms/MLU_590/ltx2_lora_tear/run.sh \
  --image /workspace/tianyi/models/ltx2_lora_tear/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/tear.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) uses 15 image and prompt
pairs with seeds 42–56. It leaves each prompt unchanged, without adding the
`TEAR` trigger, and reports the mean of ten dimension scores.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltx2_lora_tear
```
