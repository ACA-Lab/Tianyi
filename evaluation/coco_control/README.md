# COCO ControlNet condition evaluation

The recorded COCO val2014 subset uses every fourth entry of a frozen 100-image list. It contains 25 official COCO photographs and captions, with sample indices 0, 4, …, 96. The preparation step downloads each JPEG from the public COCO bucket using its image ID. The manifest records its SHA-256, caption ID and prompt. Each model documents its own archived score. [COCO dataset](https://cocodataset.org/#download)

For Canny evaluation, convert the original RGB photograph to grayscale, apply OpenCV Canny at thresholds 100 and 200, then resize the edge map to 512 × 512 with nearest-neighbor interpolation. Use the same Canny thresholds on the generated image. An edge matches when it falls within a radius-two elliptical dilation of the other map. Average the per-image harmonic means of precision and recall. A score of 1 indicates complete agreement within that tolerance. Training-set overlap with these validation images is unknown.

```sh
python3 evaluation/coco_control/evaluate.py --model controlnet_v11p_sd15_canny
```

The command writes the 25 conditions, requests, generated images, individual scores and mean under `outputs/<model>/coco_control25/`. For inference on your own edge map, run the model’s `run.sh` using `--image`, `--prompt`, `--seed` and `--output`.
