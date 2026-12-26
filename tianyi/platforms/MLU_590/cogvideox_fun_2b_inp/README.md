# CogVideoX-Fun 2B InP on MLU590

[CogVideoX-Fun 2B InP](https://huggingface.co/alibaba-pai/CogVideoX-Fun-2b-InP/tree/09547e032867562d66e3f8645ddf64497b1ae058) keeps the input image as the first frame and generates the next 48 from a prompt. The [A100 configuration](../../../models/cogvideox_fun_2b_inp/config.json) uses DDIM with 50 steps and guidance 6. Each video is 672 × 384 at 8 fps.

## Inference

The first run downloads the weights from Hugging Face. The initial noise uses the [shared A100 tables](../chronoedit_14b/README.md#inference). T5, the transformer and the VAE run in BF16 on one MLU590. Inactive components move to host memory between stages.

Example input · [bear.jpg](../../../models/cogvideox_fun_2b_inp/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/cogvideox_fun_2b_inp/run.sh \
  --image /workspace/tianyi/models/cogvideox_fun_2b_inp/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/cogvideox_fun_2b_inp/sample.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model cogvideox_fun_2b_inp
```

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) generates 15 videos with seeds 42–56. The CPU scorer checks that all 49 frames decode and averages ten dimensions. The recorded scores were **0.795266** on MLU590 and **0.795873** on A100.
