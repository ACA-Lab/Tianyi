# 7-Scenes Chess relative depth

```sh
python3 evaluation/seven_scenes_depth/evaluate.py --model stream3r
```

For MetaX C500, set `MUXI_RENDER_DEVICE` to the allocated render node and run:

```sh
python3 evaluation/seven_scenes_depth/evaluate_MUXIC500.py --model loger
python3 evaluation/seven_scenes_depth/evaluate_MUXIC500.py --model stream3r
```

The C500 scores are in `outputs/<model>/seven_scenes_depth_muxic500/metrics.json`.

Frames 0 and 10 from Chess test sequence 03 are evaluated together. The dataset loader retrieves the selected sequence from the original Microsoft archive. Only RGB images enter the model. The scorer converts Kinect depth values from millimeters to meters and bilinearly resizes each predicted map to 640 × 480. [Microsoft 7-Scenes dataset](https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/)

For each frame, select pixels with positive finite prediction and reference. Multiply the prediction by the ratio of the reference median to the prediction median over that mask, compute its mean absolute relative error, then average the two frame scores. This proxy measures relative depth on one sequence.
