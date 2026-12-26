# Klein 4B Background Remove LoRA on MetaX C500

[Background Remove](https://huggingface.co/fal/flux-2-klein-4B-background-remove-lora)
isolates the main subject of a photo. The pipeline takes the full RGB image
and selects the output size.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run
downloads [FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)
and the adapter from Hugging Face.

Run from the repository root.
The launcher adds the adapter's trigger phrase to your instruction.

Example input · [portrait.jpg](../../../models/klein_background_remove_lora/portrait.jpg)

```sh
bash tianyi/platforms/MUXI_C500/klein_background_remove_lora/run.sh \
  --image /workspace/tianyi/models/klein_background_remove_lora/portrait.jpg \
  --prompt 'Isolate the person from the background.' \
  --seed 42 --output /outputs/klein_background_remove_lora/result.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 source images
and CPU seeds 42–91. Both platforms use BF16, model CPU offload, eight
steps and guidance 1. The judge sees the original editing instruction.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_background_remove_lora
```
