# SLAM3R Image-to-Points on MLU590

SLAM3R takes two RGB views and predicts a point map and a confidence map for
each view. Both point maps use the first camera's coordinates. The MLU590
launcher downloads the author's checkpoint from Hugging Face and runs the
224-pixel preprocessing and FP32 inference with TF32 matmul enabled.
[Author implementation](https://github.com/PKU-VCL-3DV/SLAM3R/tree/f531d841ab743217a4464344119a350eb0556d17) · [Checkpoint](https://huggingface.co/siyan824/slam3r_i2p/tree/cc168f3855052a207a579cc6f421b110cd75db7e)

## Inference

Example inputs · [kitchen-00.jpg](../../../models/slam3r_i2p/kitchen-00.jpg) · [kitchen-08.jpg](../../../models/slam3r_i2p/kitchen-08.jpg)

```sh
bash tianyi/platforms/MLU_590/slam3r_i2p/run.sh \
  --first /workspace/tianyi/models/slam3r_i2p/kitchen-00.jpg \
  --second /workspace/tianyi/models/slam3r_i2p/kitchen-08.jpg \
  --output /outputs/points.npz
```

## Evaluation

```sh
python3 evaluation/seven_scenes_points/evaluate_MLU590.py --model slam3r_i2p
```

The evaluator downloads frames 0 and 10 of the 7-Scenes Chess sequence and
reports scale-aligned Chamfer distance against the Kinect depth maps.
[7-Scenes point maps](../../../../evaluation/seven_scenes_points/README.md)
