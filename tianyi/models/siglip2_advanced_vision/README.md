# Advanced Vision SigLIP2 SO400M/16

The ComfyUI Advanced Vision release contains a 512-pixel SigLIP2 vision tower. The tested retrieval model pairs those weights with the matching Google text tower. It encodes RGB images and captions on one A100 in BF16 and computes cosine similarity between normalized FP32 features. [Vision tower](https://huggingface.co/ostris/ComfyUI-Advanced-Vision/tree/667d6988e049e2c5697ed694d8601ea810c33f28) · [Paired encoder](https://huggingface.co/google/siglip2-so400m-patch16-512/tree/ceea1cba8130d8271436da4828633198c176a775)

Example input · [skier.jpg](skier.jpg)

```sh
bash tianyi/models/siglip2_advanced_vision/run.sh --image /workspace/tianyi/models/siglip2_advanced_vision/skier.jpg --text 'a wooden bench' 'a pine tree'
python3 evaluation/coco2017_retrieval/evaluate.py --model siglip2_advanced_vision
```

On the 100-image COCO subset the paired encoder achieved mean bidirectional recall **0.9487** across ranks 1, 5 and 10. [COCO evaluation](../../../evaluation/coco2017_retrieval/README.md)
