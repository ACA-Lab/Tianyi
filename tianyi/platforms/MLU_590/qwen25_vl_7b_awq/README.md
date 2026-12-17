# Qwen2.5-VL 7B Instruct AWQ on MLU590

[Qwen2.5-VL](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct-AWQ/tree/536a35794df8831aa814970ee8f89eff577e7718) answers questions about an image. The 196 AWQ layers keep their packed 4-bit weights and use AutoAWQ's Triton kernel. The model runs on one MLU590 with FP16 and SDPA.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images) and place a photo in `outputs/`. The first run downloads the checkpoint from Hugging Face. Greedy decoding stops after at most 16 new tokens.

```bash
bash tianyi/platforms/MLU_590/qwen25_vl_7b_awq/run.sh \
  --image /outputs/person.jpg --prompt "Which hand is raised?"
```

## Evaluation

[COCO spatial VQA](../../../../evaluation/coco_spatial_vqa/README.md) asks whether a joint is above or below the person's nose. The evaluator downloads 100 COCO val2014 photos, checks their hashes and runs the questions in order with seeds 42–141. It saves the answers and exact-match accuracy under `outputs/qwen25_vl_7b_awq/coco_spatial_vqa-mlu590/`.

```bash
python3 evaluation/coco_spatial_vqa/evaluate_MLU590.py --model qwen25_vl_7b_awq
```
