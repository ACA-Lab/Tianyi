# FLUX.2 Klein Smart Character Swap on Ascend 910B

Sign in to Hugging Face with access to [Klein Base 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B). The [adapter](https://huggingface.co/nhathoangfoto/Flux.2-Klein-9B-SmartCharacterSwap) takes a face photo first and a scene second. Both keep their original size.

```bash
bash tianyi/platforms/Ascend_910B/klein_smart_character_swap/run.sh --image /outputs/face.png /outputs/scene.png --prompt 'Replace the identity in the second photo with the person in the first.' --output /outputs/swap.png
```

Evaluate the [50 Rapidata pairs](../../../../evaluation/rapidata_swap/). Inference prepends `jhuangswap ` to the original instruction, which already starts with `jhuangswap,`. The judge sees only the original instruction.

```bash
python3 -m evaluation.rapidata_swap.evaluate_ascend910b --model klein_smart_character_swap
```
