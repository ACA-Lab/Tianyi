# SkyReels V2 I2V 14B 720P on MetaX C500

SkyReels V2 animates a reference image from a text prompt. Its native
pipeline generates 121 frames at 1280 × 720 and 24 fps for a landscape image.
C500 uses the same [sampling settings](../../../models/skyreels_v2_i2v_14b_720p_native/config.json)
as A100, with 50 steps, guidance 5 and flow shift 3. The transformer runs
in BF16, moving one block at a time from CPU to the card.

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md) for one card. The launcher downloads the
[SkyReels checkpoint and tokenizers](https://huggingface.co/Skywork/SkyReels-V2-I2V-14B-720P/tree/641b1257f44f81f883bde5614f30b3c6054f2196)
on first use.

Example input · [bear.jpg](../../../models/skyreels_v2_i2v_14b_720p_native/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/skyreels_v2_i2v_14b_720p_native/run.sh \
  --image /workspace/tianyi/models/skyreels_v2_i2v_14b_720p_native/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/skyreels.mp4
```

## Evaluation

The [VBench-I2V evaluation](../../../../evaluation/vbench_i2v/README.md)
uses the same 15 reference images, prompts and seeds as A100 and averages
ten dimension scores.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model skyreels_v2_i2v_14b_720p_native
```
