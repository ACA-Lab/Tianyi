# ERNIE-Image on MLU590

[Baidu ERNIE-Image](https://huggingface.co/baidu/ERNIE-Image/tree/5346b31d68c9c23758ba56ef8be5e9dc174c7f99)
expands a text prompt before generating an image. One MLU590 runs the
prompt enhancer, text encoder and transformer in BF16. The VAE decodes
in FP32 with tiling enabled.

## Inference

Run from the repository root with the [shared image](../../../../dockerfiles/README.md#mlu590-images).
The launcher downloads the checkpoint from Hugging Face. The [A100 settings](../../../models/ernie_image/config.json)
use 50 FlowMatch Euler steps, guidance 4.0 and 1024 × 1024 output.

```sh
bash tianyi/platforms/MLU_590/ernie_image/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/ernie.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts.
Each request seeds the prompt enhancer and the image generator with the
same value, from 42 to 141. The enhancer samples text on the device, so the
expanded prompts can differ between A100 and MLU590. GenEval scores the
images on CPU.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model ernie_image
```
