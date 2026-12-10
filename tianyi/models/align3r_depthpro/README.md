# Align3R Depth Pro

Apple Depth Pro estimates a depth prior for each RGB image. Align3R fuses the two priors with the images and returns one point map and confidence map per view on one A100. This reproduces the recorded two-frame forward pass. [Align3R source](https://github.com/jiah-cloud/Align3R/tree/463f0d65511d723b3a0fe4c355f366a4d750fe27) · [Align3R weights](https://huggingface.co/cyun9286/Align3R_DepthPro_ViTLarge_BaseDecoder_512_dpt/tree/2c153701d862e32da0f6cc4f68473603c0d57d01) · [Depth Pro](https://github.com/apple/ml-depth-pro)

Example inputs · [kitchen-00.jpg](kitchen-00.jpg) · [kitchen-08.jpg](kitchen-08.jpg)

```sh
bash tianyi/models/align3r_depthpro/run.sh --first /workspace/tianyi/models/align3r_depthpro/kitchen-00.jpg --second /workspace/tianyi/models/align3r_depthpro/kitchen-08.jpg --output /outputs/points.npz
python3 evaluation/seven_scenes_valid_depth/evaluate.py --model align3r_depthpro
```

The Depth Pro run scored **0.38055007060674767 m** on two frames from the 7-Scenes Chess test sequence, using only valid Kinect depths for the reference. The historical tracker also records **1.1287990117434628 m** for an earlier RGB-prior experiment. Its archived inputs and outputs could not be recovered together. The model index reports the Depth Pro run. [Evaluation](../../../evaluation/seven_scenes_valid_depth/README.md)
