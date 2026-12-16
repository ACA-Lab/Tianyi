# CogVideoX-Fun 5B InP on MLU590

[CogVideoX-Fun 5B InP](https://huggingface.co/alibaba-pai/CogVideoX-Fun-5b-InP/tree/d1447696bee31ee95178ad600d5778b1d24029de) takes a photo as the first frame and fills the next 48 frames from a prompt. The output is 672 × 384 at 8 fps. Both platforms use [50 Euler steps and guidance 6](../../../models/cogvideox_fun_5b_inp/config.json). The MLU keeps T5 and the transformer in BF16 and the VAE in FP32 on one card.

## Inference

Prepare the [shared A100 tables](../chronoedit_14b/README.md#inference) once, including `freq3072.f32` for the timestep embedding. The first run downloads the checkpoint from Hugging Face. Put the input image in the repository's `outputs` directory.

```sh
bash tianyi/platforms/MLU_590/cogvideox_fun_5b_inp/run.sh --image /outputs/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/cogvideox_fun_5b_inp/sample.mp4
```

## Evaluation

The [VBench I2V](../../../../evaluation/vbench_i2v/README.md) run uses 15 image and prompt pairs with seeds 42–56. The ten-dimension mean was **0.815448** on MLU590 and **0.815199** on A100.

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model cogvideox_fun_5b_inp
```
