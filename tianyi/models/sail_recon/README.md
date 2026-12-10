# SAIL-Recon

Estimate world-to-camera poses from a sequence of images on one A100. The model uses its key-value cache and BF16 autocast. [Checkpoint](https://huggingface.co/HKUST-SAIL/SAIL-Recon/tree/a1a19b873cef76e1869a6e6e53aef308254cb3bc) · [Upstream code](https://github.com/HKUST-SAIL/sail-recon/tree/9045ec5ebe3f5b16af62376ee0782907532b5120)

Example inputs · [kitchen-00.jpg](kitchen-00.jpg) · [kitchen-08.jpg](kitchen-08.jpg)

```sh
tianyi/models/sail_recon/run.sh --images /workspace/tianyi/models/sail_recon/kitchen-00.jpg /workspace/tianyi/models/sail_recon/kitchen-08.jpg --output /outputs/poses.npz
```

The CO3D evaluation scores eight views per scene over all 28 unordered pairs and averages the 50 scene AUCs equally. The archived AUC@30° was **0.9590476190476189** over 1,400 pairs. [Scene selection](../../../evaluation/co3d_pose/scenes.json)

```sh
python3 -m evaluation.co3d_sail_recon.evaluate
```
