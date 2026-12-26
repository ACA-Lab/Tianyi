# Wan2.1 I2V 14B 480P on MLU590

Wan2.1 I2V 14B animates a reference image with a text prompt. This variant loads the publisher's native checkpoint through LightX2V and runs BF16 denoising on one MLU590. LightX2V moves transformer blocks from host memory to the MLU as it needs them. It uses 50 steps with guidance 5 and sampling shift 5, then writes 81 frames at 16 fps. The output dimensions follow the input aspect ratio within a budget of 480 × 832 pixels. [Publisher checkpoint](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P/tree/6b73f84e66371cdfe870c72acd6826e1d61cf279)

## Inference

From the repository root, place the reference image at `outputs/wan21_i2v_14b_native_480p/reference.jpg`. The shared image downloads the weights from Hugging Face on first use.

```sh
bash tianyi/platforms/MLU_590/wan21_i2v_14b_native_480p/run.sh \
  --image /outputs/wan21_i2v_14b_native_480p/reference.jpg \
  --prompt 'A bird takes flight over a lake.' \
  --seed 42 --output /outputs/wan21_i2v_14b_native_480p/sample.mp4
```

## Evaluation

The evaluator downloads the 15 VBench I2V condition images. In the archived run, the square inputs produced 624 × 624 clips and scored **0.829093** across ten dimensions. [VBench I2V protocol](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan21_i2v_14b_native_480p
```

Videos and `vbench_metrics.json` are saved under `outputs/wan21_i2v_14b_native_480p/vbench-i2v15-mlu590/`.
