# Wan2.2-Fun-A14B-InP on MLU590

Wan2.2-Fun-A14B-InP animates a still image using a text prompt. VideoX-Fun
keeps the input image in the first frame and masks the remaining 80 frames.
Both denoisers stay on the MLU in BF16. The CPU handles the complex128
rotary embeddings.

## Inference

The first run downloads the [checkpoint](https://huggingface.co/alibaba-pai/Wan2.2-Fun-A14B-InP/tree/2d27b954ae261511085d2c98365729b15d2a235a).
The [A100 configuration](../../../models/wan22_fun_a14b_inp/config.json) sets
50 flow-matching steps, guidance 6, shift 5 and a TeaCache threshold of 0.1.
The output is an 832 × 480 MP4 at 16 fps.

Example input · [bear.jpg](../../../models/wan22_fun_a14b_inp/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/wan22_fun_a14b_inp/run.sh \
  --image /workspace/tianyi/models/wan22_fun_a14b_inp/bear.jpg \
  --prompt 'a brown bear in the water' \
  --seed 42 --output /outputs/bear.mp4
```

## Evaluation

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan22_fun_a14b_inp
```

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) uses 15 image and prompt
pairs. The mean over 10 dimensions was **0.858025** on MLU590 and **0.883535** on A100.
