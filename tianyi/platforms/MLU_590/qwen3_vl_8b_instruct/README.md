# Qwen3-VL 8B Instruct on MLU590

Qwen3-VL 8B Instruct processes an image together with a text prompt. This runner uses the pinned Hugging Face release for single-image captions. It uses BF16 and PyTorch scaled dot-product attention, with greedy decoding capped at 512 new tokens. [Weights](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b)

## Inference

Run from the repository root after putting an image at `outputs/qwen3_vl_8b_instruct/input.jpg`. The command writes the caption to a text file.

```sh
bash tianyi/platforms/MLU_590/qwen3_vl_8b_instruct/run.sh \
  --image /outputs/qwen3_vl_8b_instruct/input.jpg \
  --output /outputs/qwen3_vl_8b_instruct/caption.txt
```

## Evaluation

The evaluator downloads the 25 selected COCO val2014 images and generates one caption per image using the same prompt as A100. The archived MLU590 run scored **0.452239 CIDEr-D** across all 25 images. [COCO Caption protocol](../../../../evaluation/coco_caption/README.md)

```sh
python3 evaluation/coco_caption/evaluate_MLU590.py --model qwen3_vl_8b_instruct
```

Captions and `metrics.json` are saved under `outputs/qwen3_vl_8b_instruct/coco_caption25-mlu590/`.
