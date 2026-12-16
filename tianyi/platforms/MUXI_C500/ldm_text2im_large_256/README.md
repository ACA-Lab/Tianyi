# CompVis LDM Text-to-Image Large 256 on MetaX C500

[CompVis LDM](https://huggingface.co/CompVis/ldm-text2im-large-256/tree/30de525ca11a880baea4962827fb6cb0bb268955)
uses BERT to condition a latent diffusion model that generates 256 × 256 images.
The [A100 configuration](../../../models/ldm_text2im_large_256/config.json)
uses FP16 weights, 50 DDIM steps and guidance 6. C500 reconstructs the initial
noise from the device seed and rounds UNet convolution products to FP16
before adding the bias.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to the assigned render node. The launcher downloads
the released checkpoint and tokenizer from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/ldm_text2im_large_256/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates images for the
first 100 prompts using seeds 42–141 and runs the detector on C500.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ldm_text2im_large_256
```
