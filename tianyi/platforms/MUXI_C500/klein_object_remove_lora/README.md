# Klein 4B Object Remove LoRA on MetaX C500

The [Object Remove adapter](https://huggingface.co/fal/flux-2-klein-4B-object-remove-lora) removes the highlighted object from a photo. The launcher fits the image within 512 × 512 while preserving its aspect ratio and adds the adapter's trigger phrase to your instruction.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500), set `MUXI_RENDER_DEVICE` to the allocated render node and put a marked photo in `outputs/photo.jpg`. The first run downloads [FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) and the adapter from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/klein_object_remove_lora/run.sh \
  --image /outputs/photo.jpg --prompt "Remove the chair and keep the floor intact." \
  --seed 42 --output /outputs/klein_object_remove_lora.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) evaluates 50 edits with CPU seeds 42–91. Both platforms use BF16, model CPU offload, eight steps and guidance 1.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_object_remove_lora
```
