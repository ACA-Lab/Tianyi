# TurboWan 2.2 A14B I2V on MLU590

[TurboWan 2.2](https://huggingface.co/TurboDiffusion/TurboWan2.2-I2V-A14B-720P) animates a still image from a text prompt. The two INT8 experts share a four-step ODE schedule. The launcher downloads both checkpoints, the Wan VAE and the UMT5 text encoder from the same revisions as [A100](../../../models/turbowan22_a14b_i2v/config.json).

## Inference

The sampler chooses the frame dimensions from the image aspect ratio. The MLU runs the experts and VAE, while the host handles the FP64 updates between denoising steps.

Example input · [bear.jpg](../../../models/turbowan22_a14b_i2v/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/turbowan22_a14b_i2v/run.sh \
  --image /workspace/tianyi/models/turbowan22_a14b_i2v/bear.jpg \
  --prompt 'A bear fishing in a stream' \
  --seed 42 --output /outputs/turbowan22_a14b_i2v/sample.mp4
```

## VBench I2V

The evaluation uses 15 image and prompt pairs with seeds 42–56. Each clip has 81 frames at 16 fps. The final score averages ten dimensions. CLIP scores background consistency and aesthetic quality on the MLU, and the other eight run on CPU.

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model turbowan22_a14b_i2v
```
