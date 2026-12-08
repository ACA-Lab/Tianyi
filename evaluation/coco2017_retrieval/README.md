# COCO 2017 image-text retrieval

The original draw with seed 42 selected validation rows 4,000–4,099. Each of the 100 photographs has five human captions. The evaluator fetches the pinned caption table and original COCO JPEGs, then scores all 50,000 image-caption pairs on one A100. Image batches contain four photos, and text batches contain 16 captions. [COCO captions](https://huggingface.co/datasets/phiyodr/coco2017/tree/036f3f8291db64d17faad9b09e59dd30bb65c4d7) · [Image fixture](images.jsonl)

```sh
python3 evaluation/coco2017_retrieval/evaluate.py --model siglip2_advanced_vision
```

Image-to-text retrieval succeeds if any of the image's five captions appears in the top K. Text-to-image retrieval succeeds if the caption's image appears in the top K. The reported metric is the arithmetic mean of both directions at K = 1, 5 and 10. The output includes the six recalls and the full similarity matrix in fixture order.

On MetaX C500, build the [shared image](../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The fixture order and image, text, and ranking parameters are shared with A100.

```sh
python3 -m evaluation.coco2017_retrieval.evaluate_MUXIC500 --model siglip2_advanced_vision
```
