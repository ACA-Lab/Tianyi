# Wan2.1 Cyberpunk Realistic on MetaX C500

[Cyberpunk Realistic](https://huggingface.co/fofr/wan-14b-cyberpunk-realistic)
is a LoRA for animating a reference image with Wan2.1. The
[A100 workflow](../../../models/wan21_cyberpunk_realistic/workflow.json)
uses the 14B 480p Q4_K_M model, LoRA strength 1, 12 UniPC steps, guidance 5
and shift 5. Each clip has 17 frames at 832 × 480 and 8 fps.

## Inference

Use the [shared C500 image](../whitebox_cartoonizer/README.md). The launcher downloads the
[model files](../../../models/wan21_cyberpunk_realistic/config.json)
from Hugging Face.

Example input · [bear.jpg](../../../models/wan21_cyberpunk_realistic/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/wan21_cyberpunk_realistic/run.sh \
  --image /workspace/tianyi/models/wan21_cyberpunk_realistic/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/wan21_cyberpunk_realistic/sample.mkv
```

## Evaluation

Run the [VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md)
with the same 15 images, prompts and seeds as A100. The evaluator passes
the prompts unchanged and scores ten dimensions on CPU.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_cyberpunk_realistic
```
