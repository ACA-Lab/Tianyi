# RetinaFace on WIDER FACE

The evaluator uses 100 WIDER FACE validation images sampled across event categories. It measures VOC all-points AP at IoU 0.5 and reports precision and recall at confidence 0.7. The detector uses a confidence cutoff of 0.02, NMS at IoU 0.4 and FaceXLib's built-in resizing. [WIDER FACE dataset](https://huggingface.co/datasets/CUHK-CSE/wider_face)

```sh
python3 -m evaluation.wider_face.evaluate
```

For MetaX C500, set `MUXI_RENDER_DEVICE` to the allocated render node and run:

```sh
python3 evaluation/wider_face/evaluate_MUXIC500.py --model facexlib_retinaface
```
