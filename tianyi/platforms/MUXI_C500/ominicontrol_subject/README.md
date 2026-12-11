# OminiControl subject_512 on MetaX C500

OminiControl generates a new scene around an object from a reference image using FLUX.1-dev and the subject_512 adapter. This route uses the same 512 × 512 output, 24 inference steps, BF16 weights, text guidance of 3.5 and image guidance of 1.5 as the A100 evaluation. C500 uses PyTorch attention.

Use the shared [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500). Accept the [FLUX.1-dev terms](https://huggingface.co/black-forest-labs/FLUX.1-dev), set `HF_TOKEN` and set `MUXI_RENDER_DEVICE` to the allocated card's render node. The launcher downloads the pinned base and [subject adapter](https://huggingface.co/Yuanshi/OminiControl) from Hugging Face on first use.

Place `object.png` in the repository's `outputs/` directory and run from the repository root.

```bash
tianyi/platforms/MUXI_C500/ominicontrol_subject/run.sh \
  --image /outputs/object.png \
  --prompt "A product photograph of the reference object on a wooden tabletop." \
  --seed 42 --output /outputs/ominicontrol.png
```

The [GSO-30 evaluation](../../../../evaluation/ominicontrol_gso30/) generates 30 images and measures object identity retrieval against 450 gallery views.
