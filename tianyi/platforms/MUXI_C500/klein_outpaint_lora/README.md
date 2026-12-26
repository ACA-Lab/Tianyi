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

Run from the repository root.
The launcher adds the adapter's trigger phrase to your instruction.

Example input · [room-panorama-condition.png](../../../models/klein_outpaint_lora/room-panorama-condition.png)

```sh
bash tianyi/platforms/MUXI_C500/klein_outpaint_lora/run.sh \
  --image /workspace/tianyi/models/klein_outpaint_lora/room-panorama-condition.png \
  --prompt 'Extend the room on both sides.' \
  --seed 42 --output /outputs/klein_outpaint_lora/result.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 source images
and CPU seeds 42–91. Both platforms use BF16, model CPU offload, eight
steps and guidance 1. The judge sees the original editing instruction.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_outpaint_lora
```
