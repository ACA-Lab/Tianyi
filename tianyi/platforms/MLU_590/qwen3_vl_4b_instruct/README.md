# Qwen3-VL 4B Instruct on MLU590

Qwen3-VL 4B Instruct generates a caption from an RGB image and a text prompt. The shared A100 and MLU590 setup uses pinned BF16 weights, the slow image processor and greedy decoding with up to 512 new tokens. [Weights and A100 settings](../../../models/qwen3_vl_4b_instruct/README.md)

```sh
bash tianyi/platforms/MLU_590/qwen3_vl_4b_instruct/run.sh \
    --image /outputs/photo.jpg --output /outputs/caption.txt
```

The evaluator captions the same 25 COCO val2014 images as A100 and reports CIDEr-D and BLEU-4. [COCO evaluation](../../../../evaluation/coco_caption/README.md)

```sh
python3 evaluation/coco_caption/evaluate_MLU590.py --model qwen3_vl_4b_instruct
```
