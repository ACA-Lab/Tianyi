# Matrix-Game 3.0 on MLU590

[Matrix-Game 3.0](https://github.com/SkyworkAI/Matrix-Game/tree/f670ea99f8e3fe13a80bcd1d4238a267ee595b1d/Matrix-Game-3) takes a starting image, a prompt and keyboard and mouse input. This example uses the author's seeded controls. The clip includes the cursor and controls.

## Inference

The A100 example uses [Steve Hillebrand’s brown bear photo](https://commons.wikimedia.org/wiki/File:Brown-bear-eating-fish-in-river-1152x922.jpg) (CC0). The runner downloads the [distilled weights](https://huggingface.co/Skywork/Matrix-Game-3.0/tree/382aa382a03cec057360755aa72c7735025770bb) on first use. It center-crops the image to 896 × 512 and generates 57 frames at 17 fps in three steps. The DiT uses INT8 projections with INT32 accumulation on one MLU590.

Example input · [reference.jpg](../../../models/matrix_game_3/reference.jpg)

```bash
bash tianyi/platforms/MLU_590/matrix_game_3/run.sh \
  --image /workspace/tianyi/models/matrix_game_3/reference.jpg \
  --prompt 'A brown bear in the water with a fish in its mouth.' \
  --seed 42 --output /outputs/matrix-game.mp4
```

## Evaluation

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model matrix_game_3
```

The [VBench I2V](../../../../evaluation/vbench_i2v/README.md) run pairs 15 images and prompts with seeds 42–56. The score averages nine dimensions. It excludes camera motion because the seed determines the camera path independently of the requested pan.
