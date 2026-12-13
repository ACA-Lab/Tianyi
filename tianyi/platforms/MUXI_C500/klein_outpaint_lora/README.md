# Klein 4B Outpaint LoRA on MetaX C500

[Outpaint](https://huggingface.co/fal/flux-2-klein-4B-outpaint-lora)
extends a scene into a green border around the image. The launcher fits
the RGB input within 512 × 512 using Lanczos resampling and preserves its
aspect ratio.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run
downloads [FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)
and the adapter from Hugging Face.

Save an image with a green border as `outputs/photo.jpg`. Run from the repository root.
The launcher adds the adapter's trigger phrase to your instruction.

```sh
bash tianyi/platforms/MUXI_C500/klein_outpaint_lora/run.sh \
    --image /outputs/photo.jpg --prompt "Extend the sky and hills beyond the original photo." \
    --seed 42 --output /outputs/klein_outpaint_lora/result.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 source images
and CPU seeds 42–91. Both platforms use BF16, model CPU offload, eight
steps and guidance 1. The judge sees the original editing instruction.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_outpaint_lora
```
