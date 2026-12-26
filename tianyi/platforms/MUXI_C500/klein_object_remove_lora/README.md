# Klein 4B Object Remove LoRA on MetaX C500

The [Object Remove LoRA](https://huggingface.co/fal/flux-2-klein-4B-object-remove-lora)
removes a highlighted object and fills the gap from its surroundings.
The [author's settings](https://fal.ai/models/fal-ai/flux-2/klein/4b/base/edit/lora/api#schema)
use FLUX.2 Klein 4B Base in BF16 with LoRA weight 1.1, 28 steps and guidance 5.
The pipeline aligns the image dimensions to its grid while preserving the aspect ratio.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md) and set `MUXI_RENDER_DEVICE` to the card's render node. The launcher downloads the
[base model](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B)
and adapter from Hugging Face.

Example input · [marked-sign.png](../../../models/klein_object_remove_lora/marked-sign.png)

```sh
bash tianyi/platforms/MUXI_C500/klein_object_remove_lora/run.sh \
  --image /workspace/tianyi/models/klein_object_remove_lora/marked-sign.png \
  --prompt 'Remove the marked sign.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses the fixed 50 images
with CPU seeds 42–91. The judge sees the original image and instruction.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model klein_object_remove_lora
```
