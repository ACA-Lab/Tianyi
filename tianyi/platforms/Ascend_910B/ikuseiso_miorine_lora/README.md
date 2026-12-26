# Miorine Rembran LoRA on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5), [LoRA](https://huggingface.co/ikuseiso/Personal_Lora_collections), and [A100 settings](../../../models/ikuseiso_miorine_lora/config.json).

```bash
bash tianyi/platforms/Ascend_910B/ikuseiso_miorine_lora/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ikuseiso_miorine_lora/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model ikuseiso_miorine_lora
```
