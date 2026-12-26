# LTX 2.3 Character Storyboard on MLU590

[Character Storyboard](https://huggingface.co/Muapi/ltx_2.3_multi-ref-character-storyboard/tree/2cf73bbfc28f26f81d656f7a0f1956a1ec9aae0d) is a LoRA for animating a character from reference images. This [workflow](../../../models/ltx23_character_storyboard/workflow.json) takes one image, center-crops it to 768 × 512 and generates 97 frames in eight steps.

## Inference

Run from the repository root with the shared MLU590 image and [A100 noise tables](../chronoedit_14b/README.md#inference). The first run downloads the [pinned checkpoint, Gemma encoder and LoRA](../../../models/ltx23_character_storyboard/config.json) from Hugging Face. The adapter keeps LoRA strength 1 and uses FP32 for the reference encoder’s 3 × 3 × 3 convolutions.

Example input · [bear.jpg](../../../models/ltx23_character_storyboard/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/ltx23_character_storyboard/run.sh \
  --image /workspace/tianyi/models/ltx23_character_storyboard/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/ltx23_character_storyboard/bear.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltx23_character_storyboard
```

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) uses 15 image and prompt pairs. Each clip has one reference, so the ten-dimension mean measures single-reference video quality and consistency.
