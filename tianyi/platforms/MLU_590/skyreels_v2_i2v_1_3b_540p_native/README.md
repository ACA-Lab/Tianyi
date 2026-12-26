# SkyReels V2 I2V 1.3B on MLU590

SkyReels animates a reference image from a text prompt. The native 540P
pipeline generates 97 frames at 24 fps on one MLU590. It uses 30 UniPC steps,
guidance 5 and shift 3. The transformer runs in BF16 and the VAE weights
stay in FP32. The MLU path uses PyTorch scaled dot-product attention.

## Inference

The first run downloads the [checkpoint and tokenizers](https://huggingface.co/Skywork/SkyReels-V2-I2V-1.3B-540P/tree/e86231f3882225e5a93eeec740c77bc7f01954ca).

Example input · [bear.jpg](../../../models/skyreels_v2_i2v_1_3b_540p_native/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/skyreels_v2_i2v_1_3b_540p_native/run.sh \
  --image /workspace/tianyi/models/skyreels_v2_i2v_1_3b_540p_native/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/bear.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model skyreels_v2_i2v_1_3b_540p_native
```

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) downloads the
reference images, generates 15 clips and reports the mean of 10 dimensions.
