# Wan 2.2 General I2V LoRA on MetaX C500

This pair of LoRA adapters animates a reference image with Wan 2.2 through
LightX2V. Both platforms merge the adapters into the high- and low-noise
experts at strength 1.0 and run in BF16 with block offload. The sampler uses
40 steps, guidance 5 for each expert, shift 5 and boundary 0.9. The 480 × 832
resolution setting gives 624 × 624 videos for the square benchmark inputs,
with 17 frames at 16 fps.
[Base weights](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B/tree/206a9ee1b7bfaaf8f7e4d81335650533490646a3) · [Adapters](https://huggingface.co/lopi999/Wan2.2-I2V_General-NSFW-LoRA/tree/aeef17d7fa51d753ab7d1004ddb4f218a95d756d)

## Inference

Build the shared C500 image and select the allocated render node. The first
run downloads the base model and adapters.
[C500 setup](../whitebox_cartoonizer/README.md)

Example input · [bear.jpg](../../../models/wan22_general_i2v_lora/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/wan22_general_i2v_lora/run.sh \
  --image /workspace/tianyi/models/wan22_general_i2v_lora/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/bear.mp4
```

## Evaluation

Both platforms use 15 fixed VBench I2V image and prompt pairs and seeds 42
through 56. C500 scores the generated videos on CPU. The benchmark scored
0.791403 on C500 and 0.791723 on A100.
[VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan22_general_i2v_lora
```
