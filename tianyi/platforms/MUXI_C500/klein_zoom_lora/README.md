# Klein 4B Zoom LoRA on MetaX C500

The [Zoom adapter](https://huggingface.co/fal/flux-2-klein-4B-zoom-lora) zooms in on a region highlighted in red. The launcher fits the image within 512 × 512 while preserving its aspect ratio and adds the adapter's trigger phrase to your instruction.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads [FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) and the adapter from Hugging Face.

Example input · [marked-sign.png](../../../models/klein_zoom_lora/marked-sign.png)

```sh
bash tianyi/platforms/MUXI_C500/klein_zoom_lora/run.sh \
  --image /workspace/tianyi/models/klein_zoom_lora/marked-sign.png \
  --prompt 'Zoom in on the red sign.' \
  --seed 42 --output /outputs/klein_zoom_lora.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) evaluates 50 edits with CPU seeds 42–91. Both platforms use BF16, model CPU offload, eight steps and guidance 1.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_zoom_lora
```
