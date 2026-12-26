# Qwen Image Edit 2511 Lightning (4 steps) on MetaX C500

The BF16 Lightning LoRA lets Qwen Image Edit 2511 follow an editing instruction in four denoising steps.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
The runner downloads the
[Qwen Image Edit 2511 base model](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9)
and the [four-step Lightning LoRA](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning/blob/d74eba145674fd7e31b949324e148e21e7118abd/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors) on first use.

Example input · [castle.jpg](../../../models/qwen_edit_2511_lightning_4step/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/qwen_edit_2511_lightning_4step/run.sh \
  --image /workspace/tianyi/models/qwen_edit_2511_lightning_4step/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/result.png
```

The pipeline takes one RGB image at its original resolution. It uses adapter strength 1, true CFG 1 and sequential CPU offload.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 source images and instructions with CPU seeds 42–91. The judge scores each result on three dimensions.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_2511_lightning_4step
```
