# Raulc FLUX OpenPose ControlNet

Generate an image from a pose map with [Raulc's ControlNet](https://huggingface.co/raulc0399/flux_dev_openpose_controlnet/tree/247c1aafeed66b65ef2c12657f6da41694286f7a), FLUX.1-dev and the [XLabs XFlux sampler](https://github.com/XLabs-AI/x-flux/tree/47495425dbed499be1e8e5a6e52628b07349cba2). The launcher downloads the checkpoints and uses BF16 with CPU offload.

Example input · [pose.png](pose.png)

```bash
bash tianyi/models/raulc_flux_openpose/run.sh --image /workspace/tianyi/models/raulc_flux_openpose/pose.png \
    --prompt "A full-body photo of a person standing with arms slightly out" --seed 42 --output /outputs/pose.png
```

```bash
python3 evaluation/coco_openpose/evaluate.py --model raulc_flux_openpose
```

The archived run used one A100, 512 × 512 outputs, 20 steps, guidance 4 and ControlNet weight 0.9. Mean OKS was **0.1010647830** across the [100 COCO val2014 pose conditions](../../../evaluation/coco_openpose/), with a person detected in 53 outputs.
