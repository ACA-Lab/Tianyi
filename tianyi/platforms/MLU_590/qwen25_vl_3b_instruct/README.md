# Qwen2.5-VL 3B Instruct on MLU590

Qwen2.5-VL 3B Instruct answers questions about images. This runner uses it to caption one image at a time. The shared MLU590 image downloads the pinned weights and image processor from Hugging Face, loads the model in FP16 and generates captions without sampling. [Weights](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/tree/66285546d2b821cf421d4f5eb2576359d3770cd3)

## Inference

Place an image at `outputs/qwen25_vl_3b_instruct/input.jpg` and run from the repository root. The caption is saved as text alongside the image.

```sh
bash tianyi/platforms/MLU_590/qwen25_vl_3b_instruct/run.sh \
  --image /outputs/qwen25_vl_3b_instruct/input.jpg \
  --output /outputs/qwen25_vl_3b_instruct/caption.txt
```

## Evaluation

The evaluator downloads the 25 selected COCO val2014 images and scores their captions with the same CIDEr-D and BLEU code as A100. The archived MLU590 run scored **0.879572 CIDEr-D** across all 25 images. [COCO Caption protocol](../../../../evaluation/coco_caption/README.md)

```sh
python3 evaluation/coco_caption/evaluate_MLU590.py --model qwen25_vl_3b_instruct
```

Captions and `metrics.json` are saved under `outputs/qwen25_vl_3b_instruct/coco_caption25-mlu590/`.
