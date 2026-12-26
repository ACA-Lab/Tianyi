# SLAM3R Local-to-World on MetaX C500

SLAM3R generates local point maps with Image-to-Points, then registers them to the first camera with Local-to-World. Both stages use the same FP32 checkpoints, 224-pixel preprocessing and image tokens as A100. The NPZ contains two point maps and their confidence maps. [Image-to-Points weights](https://huggingface.co/siyan824/slam3r_i2p/tree/cc168f3855052a207a579cc6f421b110cd75db7e) · [Local-to-World weights](https://huggingface.co/siyan824/slam3r_l2w/tree/4abb40ec5fb423d0beb0a2bc0804dfa603123cff) · [Author source](https://github.com/PKU-VCL-3DV/SLAM3R/tree/f531d841ab743217a4464344119a350eb0556d17)

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads both checkpoints from Hugging Face.

Example inputs · [kitchen-00.jpg](../../../models/slam3r_l2w/kitchen-00.jpg) · [kitchen-08.jpg](../../../models/slam3r_l2w/kitchen-08.jpg)

```sh
bash tianyi/platforms/MUXI_C500/slam3r_l2w/run.sh \
  --first /workspace/tianyi/models/slam3r_l2w/kitchen-00.jpg \
  --second /workspace/tianyi/models/slam3r_l2w/kitchen-08.jpg \
  --output /outputs/world.npz
```

## Evaluation

The [7-Scenes evaluator](../../../../evaluation/seven_scenes_points) downloads the Chess sequences from Microsoft and reconstructs frames 0 and 10 of each sequence. It reports the mean scale-aligned Chamfer distance in meters separately for test sequence 03 and training sequence 01.

```sh
python3 evaluation/seven_scenes_points/evaluate_MUXIC500.py --model slam3r_l2w
```

Read the two scores in `outputs/slam3r_l2w/seven_scenes_points_muxic500/metrics.json`. Lower values indicate a closer match to Kinect depth.
