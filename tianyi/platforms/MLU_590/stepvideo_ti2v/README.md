# StepVideo TI2V on MLU590

[StepVideo TI2V](https://github.com/stepfun-ai/Step-Video-TI2V) animates a still image from a text prompt. The VAE encodes the image as the first frame. Four MLU590 cards share the BF16 transformer, with the text encoders and VAE on the fourth card.

## Inference

The shared MLU590 image downloads the [checkpoint](https://huggingface.co/stepfun-ai/stepvideo-ti2v/tree/3d7471a88c57ddc1387b2eae46cd003dafbc8c5b) on first use.

Example input · [reference.jpg](../../../models/stepvideo_ti2v/reference.jpg)

```sh
MLU_CARDS=0,1,2,3 bash tianyi/platforms/MLU_590/stepvideo_ti2v/run.sh \
  --image /workspace/tianyi/models/stepvideo_ti2v/reference.jpg \
  --prompt 'The subject turns toward the camera.' \
  --seed 42 --output /outputs/bear.mp4
```

The sampler uses 50 steps, guidance 9, time shift 13 and motion score 5. The author’s exporter crops the 992 × 544 frames to 960 × 540 and writes 102 frames at 25 fps.

## Evaluation

```sh
MLU_CARDS=0,1,2,3 python3 evaluation/vbench_i2v/evaluate_MLU590.py --model stepvideo_ti2v
```

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) downloads the 15 reference images and uses the same prompts and seeds (42–56) as A100. The mean across ten dimensions was **0.826126** on MLU590 and **0.818330** on A100.
