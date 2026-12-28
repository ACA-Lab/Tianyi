# Raena Qwen-Image on Ascend 910B

The [workflow](../../../models/raena_qwen_image/workflow.json) applies Lightning before [Raena](https://huggingface.co/Raelina/Raena-Qwen-Image) and renders 1024 × 1408 images in eight Euler steps. The runner downloads the [five weights](../../../models/raena_qwen_image/config.json) from Hugging Face.

```bash
bash tianyi/platforms/Ascend_910B/raena_qwen_image/run.sh --prompt 'A garden at dusk, anime illustration' --output /outputs/garden.png
python3 -m evaluation.geneval.evaluate_ascend910b --model raena_qwen_image
```
