# Advanced Vision SigLIP2 SO400M/16 on MLU590

This runner combines the 512-pixel [Advanced Vision image tower](https://huggingface.co/ostris/ComfyUI-Advanced-Vision/tree/667d6988e049e2c5697ed694d8601ea810c33f28) with its [Google SigLIP2 text tower](https://huggingface.co/google/siglip2-so400m-patch16-512/tree/ceea1cba8130d8271436da4828633198c176a775). Both run in BF16. The output gives one cosine similarity per caption.

```sh
bash tianyi/platforms/MLU_590/siglip2_advanced_vision/run.sh \
    --image /outputs/skier.jpg --text 'a skier' 'a cyclist'
```

```sh
python3 evaluation/coco2017_retrieval/evaluate_MLU590.py --model siglip2_advanced_vision
```

The [COCO evaluation](../../../../evaluation/coco2017_retrieval/) uses the same 100 validation images and 500 captions as A100. It reports both directions of Recall@1, Recall@5 and Recall@10.
