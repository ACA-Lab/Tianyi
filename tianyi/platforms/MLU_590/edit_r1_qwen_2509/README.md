# Edit-R1 Qwen Image Edit 2509 on MLU590

[Edit-R1](https://huggingface.co/chestnutlzj/Edit-R1-Qwen-Image-Edit-2509) is a LoRA for instruction-based image editing with [Qwen Image Edit 2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509). The launcher downloads both checkpoints from Hugging Face and keeps the BF16 pipeline on one MLU590.

## Inference

Place a photo at `outputs/input.jpg`. The pipeline takes the original RGB image and the instruction without a prompt prefix. The [A100 settings](../../../models/edit_r1_qwen_2509/config.json) use 40 steps, true CFG 4, guidance 1 and LoRA weight 1.

```bash
bash tianyi/platforms/MLU_590/edit_r1_qwen_2509/run.sh \
  --image /outputs/input.jpg --prompt "Turn the photo into a watercolor painting." \
  --seed 42 --output /outputs/watercolor.png
```

## Evaluation

[ImgEdit Judge](../../../../evaluation/imgedit/README.md) scores 50 edits generated with seeds 42–91. The normalized mean was **0.766** on MLU590 and **0.790** on A100.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model edit_r1_qwen_2509
```
