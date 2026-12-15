# Qwen Image Edit 2511 Lightning (4 steps) on MetaX C500

The BF16 Lightning LoRA lets Qwen Image Edit 2511 follow an editing instruction in four denoising steps.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
Place a source photo in `outputs/input.jpg`. The first run downloads the weights from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/qwen_edit_2511_lightning_4step/run.sh \
  --image /outputs/input.jpg --prompt 'Change the curtains to teal and keep the lighting unchanged.' \
  --seed 42 --output /outputs/result.png
```

The pipeline takes one RGB image at its original resolution. It uses adapter strength 1, true CFG 1 and sequential CPU offload.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 source images and instructions with CPU seeds 42–91. The judge scores each result on three dimensions.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_2511_lightning_4step
```
