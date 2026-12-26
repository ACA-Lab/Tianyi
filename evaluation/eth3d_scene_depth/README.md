# ETH3D sampled multi-view depth

```sh
python3 evaluation/eth3d_scene_depth/evaluate.py --model map_anything
```

Each of five scenes contributes three original distorted RGB views and their corresponding rendered depth maps. `frames.json` preserves the order of the sample drawn with seed 42. The scorer decodes each little-endian float32 depth map using the original image dimensions, then applies the author's RGB/depth resize and crop to 518 × 336. [ETH3D](https://www.eth3d.net/datasets) · [Frozen source files](https://huggingface.co/datasets/Uniiii/eth3d_v2/tree/13889499fb744e11d87ec23a881bedf39ce49051)

The three views of each scene are inferred together. Among pixels with positive finite reference and predicted depth, compute median(reference / prediction) across the three views. Each view's AbsRel uses this common scene scale. The primary score averages the 15 per-image values. The results include the depth and camera arrays, unscaled AbsRel, aligned δ₁ and the fraction of valid reference pixels covered by each prediction.

## MetaX C500

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The C500 launcher uses the same 15 views, preprocessing and scoring as A100. It writes results under `outputs/<model>/eth3d_scene_depth_muxic500` by default. [C500 image](../../dockerfiles/Dockerfile_MUXIC500)

```sh
python3 -m evaluation.eth3d_scene_depth.evaluate_MUXIC500 --model map_anything
python3 -m evaluation.eth3d_scene_depth.evaluate_MUXIC500 --model map_anything_apache
python3 -m evaluation.eth3d_scene_depth.evaluate_MUXIC500 --model map_anything_v1
python3 -m evaluation.eth3d_scene_depth.evaluate_MUXIC500 --model omnivggt
python3 -m evaluation.eth3d_scene_depth.evaluate_MUXIC500 --model vgg_ttt
python3 -m evaluation.eth3d_scene_depth.evaluate_MUXIC500 --model dvlt
python3 -m evaluation.eth3d_scene_depth.evaluate_MUXIC500 --model hunyuanworld_mirror
```
