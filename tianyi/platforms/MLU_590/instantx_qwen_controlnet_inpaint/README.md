# InstantX Qwen Image ControlNet Inpainting on MLU590

[InstantX ControlNet](https://huggingface.co/InstantX/Qwen-Image-ControlNet-Inpainting) adds masked editing to [Qwen Image](https://huggingface.co/Qwen/Qwen-Image). This ImgEdit workflow uses a white mask over the entire frame, so the instruction can change every pixel. Both models download from Hugging Face on first use.

## Inference

The [shared runner](../../../models/instantx_qwen_controlnet_inpaint/infer.py) produces a 512 × 512 image in 30 steps with true CFG 4 and ControlNet strength 1. The BF16 weights stay on one MLU590. The MLU image uses `torch.where` to apply the mask across all three color channels.

Example input · [castle.jpg](../../../models/instantx_qwen_controlnet_inpaint/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/instantx_qwen_controlnet_inpaint/run.sh \
  --image /workspace/tianyi/models/instantx_qwen_controlnet_inpaint/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

Run all 50 [ImgEdit](../../../../evaluation/imgedit/README.md) instructions with seeds 42–91. Generation and scoring both run on MLU590.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model instantx_qwen_controlnet_inpaint
```

The normalized mean was 0.490 on MLU590 and 0.502 on A100.
