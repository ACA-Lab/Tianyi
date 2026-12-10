# SLAM3R Image-to-Points

Pass two RGB images to the I2P checkpoint on one A100. The output stores both point maps in the first camera's coordinate system, with one confidence map per image. [Author implementation](https://github.com/PKU-VCL-3DV/SLAM3R/tree/f531d841ab743217a4464344119a350eb0556d17) · [Checkpoint](https://huggingface.co/siyan824/slam3r_i2p/tree/cc168f3855052a207a579cc6f421b110cd75db7e)

Example inputs · [kitchen-00.jpg](kitchen-00.jpg) · [kitchen-08.jpg](kitchen-08.jpg)

```sh
bash tianyi/models/slam3r_i2p/run.sh --first /workspace/tianyi/models/slam3r_i2p/kitchen-00.jpg --second /workspace/tianyi/models/slam3r_i2p/kitchen-08.jpg --output /outputs/points.npz
python3 evaluation/seven_scenes_points/evaluate.py --model slam3r_i2p
```

Mean scale-aligned Chamfer distance on frames 0 and 10 of 7-Scenes Chess seq-03 was **0.3849121349082894 m**. [Evaluation](../../../evaluation/seven_scenes_points/README.md)
