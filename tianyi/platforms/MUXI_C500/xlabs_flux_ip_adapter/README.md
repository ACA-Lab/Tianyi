# XLabs FLUX IP-Adapter on MetaX C500

[XLabs FLUX IP-Adapter](https://huggingface.co/XLabs-AI/flux-ip-adapter)
combines a reference image with a text prompt. It projects CLIP ViT-L/14
features into four tokens for the BF16 FLUX.1-dev backbone.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500), set
`MUXI_RENDER_DEVICE` to the assigned render node and save your reference
as `outputs/reference.jpg`. Copy the
[shared A100 lookup table](../pyramid_flow_sd3/README.md#inference) to
`outputs/a100-trig.npz`. The runner downloads the base weights from
ModelScope and the image encoder and adapter from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/xlabs_flux_ip_adapter/run.sh \
  --image /outputs/reference.jpg --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/bench.png
```

The [A100 configuration](../../../models/xlabs_flux_ip_adapter/config.json)
uses 512 × 512 images, 20 steps, guidance 4, true guidance 3 and IP scale
1.5. The runner offloads the model to CPU between stages.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) pairs each prompt with
a COCO 2014 validation image. It uses seeds 42–594 and averages the six
category scores.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model xlabs_flux_ip_adapter --full
```
