# Turnaround Sheet Kontext LoRA on MetaX C500

The Turnaround Sheet LoRA lays out several views of a subject in one wide image.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
The first run downloads [FLUX.1 Kontext](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev)
from ModelScope and the [adapter](https://huggingface.co/reverentelusarca/kontext-turnaround-sheet-lora-v1) from Hugging Face.

Example input · [avatar.png](../../../models/turnaround_sheet_kontext_lora/avatar.png)

```sh
bash tianyi/platforms/MUXI_C500/turnaround_sheet_kontext_lora/run.sh \
  --image /workspace/tianyi/models/turnaround_sheet_kontext_lora/avatar.png \
  --prompt 'Show front, side and back views of this character.' \
  --seed 42 --output /outputs/result.png
```

The pipeline uses the original image as its condition and generates a 1024×512 sheet in BF16. It uses a CPU generator, 25 steps and guidance 3.5.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) evaluates 50 edits with seeds 42 through 91.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model turnaround_sheet_kontext_lora
```
