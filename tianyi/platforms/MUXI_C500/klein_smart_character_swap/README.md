# FLUX.2 Klein Smart Character Swap on MetaX C500

Smart Character Swap takes a face crop and a target photograph, in that order. It replaces the subject's identity while preserving the scene, pose and clothing. The [shared configuration](../../../models/klein_smart_character_swap/config.json) uses BF16, a LoRA weight of 0.85, 20 steps, guidance 3 and a 512 × 768 output.

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md) and set `HF_TOKEN` to a token with access to [Klein Base 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B). The first run downloads the base and the [Smart Character Swap adapter](https://huggingface.co/nhathoangfoto/Flux.2-Klein-9B-SmartCharacterSwap).

```sh
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/klein_smart_character_swap/run.sh \
  --image /assets/face.png /assets/scene.jpg \
  --prompt "jhuangswap, replace the face and identity of the person in image 2 with the person in image 1; preserve the hair, clothing, pose, lighting and background of image 2. Photorealistic portrait." \
  --seed 42 --output /outputs/swap.png
```

## Evaluation

```sh
python3 -m evaluation.rapidata_swap.evaluate_MUXIC500 --model klein_smart_character_swap
```

The [50 Rapidata pairs](../../../../evaluation/rapidata_swap/README.md) scored **0.658** on C500 and **0.640** on A100. Both runs used CPU seeds 42–91. The model adds `jhuangswap ` before the dataset instruction. The Judge receives the original instruction.
