# Portrait+ on MetaX C500

Portrait+ is a Stable Diffusion checkpoint for generating portraits from text.
Both platforms use FP16 denoising and FP32 VAE decoding with 50 PNDM steps,
guidance 7.5, and CPU-seeded noise at 512 × 512.
[Hugging Face weights](https://huggingface.co/wavymulder/portraitplus/tree/edc3dc5233916dd716d1413dc2f8d427cb4f3e69)

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md).
The first run downloads the model from Hugging Face.

```sh
export MUXI_RENDER_DEVICE=/dev/dri/renderD128  # Use your card's render node.
bash tianyi/platforms/MUXI_C500/portrait_plus/run.sh \
  --prompt "studio portrait of a musician" --seed 42 --output /outputs/portrait.png
```

## Evaluation

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model portrait_plus
```

Both archived image sets scored **0.550** with the same
[GenEval scorer](../../../../evaluation/geneval/README.md) over the first 100
public prompts.
