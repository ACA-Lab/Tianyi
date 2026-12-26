# White-box Cartoonizer on MLU590

White-box Cartoonizer turns a photo into a cartoon without a text prompt. It limits the shorter edge to 720 pixels, crops to a multiple of eight, and runs the exported network in FP32 on MLU590. The ONNX adapter preserves TensorFlow's bilinear resize coordinates.

The first run downloads the [original SavedModel](https://huggingface.co/sayakpaul/whitebox-cartoonizer/tree/c880046530255a7e07c2f430ef5948e869bb0dcf) and caches the adapted ONNX graph.

Example input · [castle.jpg](../../../models/whitebox_cartoonizer/castle.jpg)

```sh
TIANYI_OUTPUT_DIR="$PWD/outputs" tianyi/platforms/MLU_590/whitebox_cartoonizer/run.sh \
  --image /workspace/tianyi/models/whitebox_cartoonizer/castle.jpg \
  --output /outputs/cartoon.png
```

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model whitebox_cartoonizer
```

ImgEdit runs 50 source photos and writes Judge results to `outputs/whitebox_cartoonizer/imgedit50-mlu590/`.
