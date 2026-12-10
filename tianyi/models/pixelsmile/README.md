# PixelSmile

Edit a person's expression with the PixelSmile preview LoRA and
Qwen-Image-Edit-2511. The shared CUDA 12.4 image splits the transformer across
two A100s. The author pipeline crops inputs to 512 × 512 and runs 50 steps with
expression conditioning.

Example input · [portrait.jpg](portrait.jpg)

```bash
GPU_ID=0,1 bash tianyi/models/pixelsmile/run.sh \
    --image /workspace/tianyi/models/pixelsmile/portrait.jpg --expression happy --scale 1.0 \
    --seed 42 --output outputs/pixelsmile.png
python3 -m evaluation.ffe_expression.evaluate --model pixelsmile
```

The archived [FFE-Bench expression evaluation](../../../evaluation/ffe_expression/README.md)
scored **3.28 / 5 = 0.656** over 50 portraits.

[Author code](https://github.com/Ammmob/PixelSmile/tree/904624630b2675b2137300a1eaf10f1f3dc1bfa8) · [Preview weights](https://huggingface.co/PixelSmile/PixelSmile/tree/c9a15a2f544f1af6c3daa38800f54388099bb21a)
