# Qwen-Image-Layered FP8

M002000 separates an image into four RGBA layers. It uses the publisher's E4M3FN transformer, casts the stored weights to BF16 for one A100 and uses the Qwen-Image-Layered text encoder, captioner and VAE. The native captioner supplies the English prompt. Sampling uses 50 steps, normalized true CFG 4 and the 640 resolution bucket. [FP8 checkpoint](https://huggingface.co/T5B/Qwen-Image-Layered-FP8) · [Base model](https://huggingface.co/Qwen/Qwen-Image-Layered) · [Settings](config.json)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/qwen_image_layered_fp8/run.sh --image /workspace/tianyi/models/qwen_image_layered_fp8/castle.jpg --output-dir /outputs/layers
python3 evaluation/iss075_layer_reconstruction/evaluate.py --model qwen_image_layered_fp8
```

The four-layer recomposition scored **0.046288** mean normalized RGB absolute error on ten ISS075 photos. [Evaluation](../../../evaluation/iss075_layer_reconstruction)
