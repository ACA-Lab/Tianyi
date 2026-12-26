# SkyReels V2 I2V 1.3B 540P on MetaX C500

SkyReels V2 animates a reference image from a text prompt. Its native
pipeline generates 97 frames at 960 × 544 and 24 fps for a landscape image.
C500 uses the same [sampling settings](../../../models/skyreels_v2_i2v_1_3b_540p_native/config.json)
as A100, with 30 steps, guidance 5 and flow shift 3.

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md) for one card. The launcher downloads the
[SkyReels checkpoint and tokenizers](https://huggingface.co/Skywork/SkyReels-V2-I2V-1.3B-540P/tree/e86231f3882225e5a93eeec740c77bc7f01954ca)
on first use.

Example input · [bear.jpg](../../../models/skyreels_v2_i2v_1_3b_540p_native/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/skyreels_v2_i2v_1_3b_540p_native/run.sh \
  --image /workspace/tianyi/models/skyreels_v2_i2v_1_3b_540p_native/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/skyreels.mp4
```

## Evaluation

The [VBench-I2V evaluation](../../../../evaluation/vbench_i2v/README.md)
uses the same 15 reference images, prompts and seeds as A100 and averages
ten dimension scores.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model skyreels_v2_i2v_1_3b_540p_native
```
