# I2VGen-XL on MLU590

[I2VGen-XL](https://huggingface.co/ali-vilab/i2vgen-xl/tree/39e1979ea27be737b0278c06755e321f2b4360d5)
animates an image from a text prompt. The [A100 settings](../../../models/i2vgen_xl/config.json)
give 16 frames at 448 × 256 and 8 fps. Both platforms resize the RGB image with
bicubic interpolation and use 20 DDIM steps with guidance 7.5.

## Inference

The runner downloads
the checkpoint from Hugging Face and moves each component to MLU590 for FP16
inference. The CPU generator supplies the initial noise.

Run from the repository root with the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images).

Example input · [bear.jpg](../../../models/i2vgen_xl/bear.jpg)

```bash
tianyi/platforms/MLU_590/i2vgen_xl/run.sh \
  --image /workspace/tianyi/models/i2vgen_xl/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/bear.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) uses the same 15 reference
images, prompts and seeds (42–56) as A100. The MLU590 image runs all ten judges
on CPU and reports their mean score.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model i2vgen_xl
```
