# Zero123++ v1.1 on MetaX C500

Zero123++ v1.1 turns one object image into a grid of six 320 × 320 views. C500 and A100 use the same FP16 checkpoint and 28 Euler ancestral steps with guidance scale 4. The C500 implementation runs the FP16 text encoder on the host CPU and uses the accelerator for image generation. [Model weights](https://huggingface.co/sudo-ai/zero123plus-v1.1/tree/36df7de980afd15f80b2e1a4e9a920d7020e2654)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to your allocated render node. The first run downloads the weights from Hugging Face.

Example input · [mug.png](../../../models/zero123plus_v11/mug.png)

```sh
bash tianyi/platforms/MUXI_C500/zero123plus_v11/run.sh \
  --image /workspace/tianyi/models/zero123plus_v11/mug.png --seed 42 \
  --output /outputs/views.png
```

## Evaluation

```sh
python3 -m evaluation.gso_zero123plus.evaluate_MUXIC500
```

The evaluation downloads the public Google Scanned Objects renderings and compares the six generated-view distributions against the 100 input images. The recorded C500 means were **KID 0.0099542** and **FID 176.9381**. [Evaluation](../../../../evaluation/gso_zero123plus)
