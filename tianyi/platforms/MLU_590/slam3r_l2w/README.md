# SLAM3R Local-to-World on MLU590

SLAM3R reconstructs a scene from two RGB images. Image-to-Points predicts
the initial geometry, then Local-to-World uses the point maps and image tokens
to register the second view in the first camera's coordinate system. Both
stages run on one MLU590 in FP32 with TF32 matrix multiplication enabled.

## Inference

Example inputs · [kitchen-00.jpg](../../../models/slam3r_l2w/kitchen-00.jpg) · [kitchen-08.jpg](../../../models/slam3r_l2w/kitchen-08.jpg)

```sh
bash tianyi/platforms/MLU_590/slam3r_l2w/run.sh \
  --first /workspace/tianyi/models/slam3r_l2w/kitchen-00.jpg \
  --second /workspace/tianyi/models/slam3r_l2w/kitchen-08.jpg \
  --output /outputs/world.npz
```

The launcher downloads the [Image-to-Points](https://huggingface.co/siyan824/slam3r_i2p/tree/cc168f3855052a207a579cc6f421b110cd75db7e)
and [Local-to-World](https://huggingface.co/siyan824/slam3r_l2w/tree/4abb40ec5fb423d0beb0a2bc0804dfa603123cff)
checkpoints. `outputs/world.npz` contains a 224 × 224 point map and confidence
map for each input. [SLAM3R source](https://github.com/PKU-VCL-3DV/SLAM3R/tree/f531d841ab743217a4464344119a350eb0556d17)

## Evaluation

```sh
python3 evaluation/seven_scenes_points/evaluate_MLU590.py --model slam3r_l2w
```

The [7-Scenes evaluator](../../../../evaluation/seven_scenes_points/README.md)
downloads Chess frames 0 and 10 and compares the predicted points with Kinect
depth. It reports scale-aligned Chamfer distance in meters separately for the
test sequence `seq-03` and the earlier training-sequence check `seq-01` in
`outputs/slam3r_l2w/seven_scenes_points/metrics.json`.
