# Qwen2.5-VL 7B Instruct on MLU590

Qwen2.5-VL 7B Instruct captions an RGB image using a text prompt. The runner uses the same BF16 checkpoint and slow image processor as A100. It uses scaled dot-product attention and greedy decoding with up to 512 new tokens. [Weights and A100 settings](../../../models/qwen25_vl_7b_instruct/README.md)

```sh
bash tianyi/platforms/MLU_590/qwen25_vl_7b_instruct/run.sh \
    --image /outputs/photo.jpg --output /outputs/caption.txt
```

The evaluator uses the fixed 25-image COCO val2014 subset and reports CIDEr-D and BLEU-4. [COCO evaluation](../../../../evaluation/coco_caption/README.md)

```sh
python3 evaluation/coco_caption/evaluate_MLU590.py --model qwen25_vl_7b_instruct
```
