# VideoCoF-Bench evaluation

The evaluation downloads the first 25 sorted IDs in each of the four VideoCoF-Bench tasks. It uses seeds 42 through 141 in that order and scores all 33 edited frames per clip. The author scorer reports the raw CLIP-T logit, CLIP-F, Q-edit and DINOv2 temporal consistency. [Benchmark dataset](https://huggingface.co/datasets/XiangpengYang/VideoCoF-Bench/tree/db9c5e4c36f9cc0ea6ef0a735441bbe89577e390)

## MetaX C500

Use the shared C500 image and an allocated render node. Generation uses that card and the CLIP and DINOv2 scorers run on CPU. Videos and `metrics.json` are written to `outputs/videocof/`. [VideoCoF inference](../../tianyi/platforms/MUXI_C500/videocof/README.md)

```sh
python3 -m evaluation.videocof.evaluate_MUXIC500 --model videocof
```
