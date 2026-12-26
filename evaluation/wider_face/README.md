# RetinaFace on WIDER FACE

The evaluator uses 100 WIDER FACE validation images sampled across event categories. It measures VOC all-points AP at IoU 0.5 and reports precision and recall at confidence 0.7. The detector uses a confidence cutoff of 0.02, NMS at IoU 0.4 and FaceXLib's built-in resizing. [WIDER FACE dataset](https://huggingface.co/datasets/CUHK-CSE/wider_face)

```sh
python3 -m evaluation.wider_face.evaluate
```

## MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/README.md#setup)
and run from the repository root. The evaluator downloads the validation
images and annotations from Hugging Face. It cycles through the sorted
event categories until it has 100 images with valid face boxes.

```sh
python3 evaluation/wider_face/evaluate_MUXIC500.py --model facexlib_retinaface
```

The [RetinaFace runner](../../tianyi/platforms/MUXI_C500/facexlib_retinaface/README.md)
writes detections to `outputs/facexlib_retinaface/wider_face/predictions.json`.
The same directory contains `metrics.json` with average precision, precision,
recall and F1. Use `--output-dir` to keep results from different runs separate.
