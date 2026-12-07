# SLAM3R Local-to-World on MetaX C500

SLAM3R generates local point maps with Image-to-Points, then registers them to the first camera with Local-to-World. Both stages use the same FP32 checkpoints, 224-pixel preprocessing and image tokens as A100. The NPZ contains two point maps and their confidence maps. [Image-to-Points weights](https://huggingface.co/siyan824/slam3r_i2p/tree/cc168f3855052a207a579cc6f421b110cd75db7e) · [Local-to-World weights](https://huggingface.co/siyan824/slam3r_l2w/tree/4abb40ec5fb423d0beb0a2bc0804dfa603123cff) · [Author source](https://github.com/PKU-VCL-3DV/SLAM3R/tree/f531d841ab743217a4464344119a350eb0556d17)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500), set `MUXI_RENDER_DEVICE` to the allocated render node and place the images in the host's `outputs` directory. The first run downloads both checkpoints from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/slam3r_l2w/run.sh --first /outputs/first.png --second /outputs/second.png --output /outputs/world.npz
python3 evaluation/seven_scenes_points/evaluate_MUXIC500.py --model slam3r_l2w
```

The evaluator downloads Chess training sequence 01 from Microsoft 7-Scenes and runs frames 0 and 10 together. The archived two-frame scale-aligned Chamfer distance was **1.569357 m** on C500 and **1.569405 m** on A100. [Evaluation](../../../../evaluation/seven_scenes_points)
