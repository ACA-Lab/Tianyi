# SAIL-Recon on MLU590

SAIL-Recon estimates world-to-camera poses from ordered RGB views. It uses
the author's key-value cache and BF16 autocast, with FP32 pose decoding.
[Checkpoint](https://huggingface.co/HKUST-SAIL/SAIL-Recon/tree/a1a19b873cef76e1869a6e6e53aef308254cb3bc) · [Author source](https://github.com/HKUST-SAIL/sail-recon/tree/9045ec5ebe3f5b16af62376ee0782907532b5120)

## Inference

Example inputs · [kitchen-00.jpg](../../../models/sail_recon/kitchen-00.jpg) · [kitchen-08.jpg](../../../models/sail_recon/kitchen-08.jpg)

```sh
bash tianyi/platforms/MLU_590/sail_recon/run.sh \
  --images /workspace/tianyi/models/sail_recon/kitchen-00.jpg \
           /workspace/tianyi/models/sail_recon/kitchen-08.jpg \
  --output /outputs/poses.npz
```

The saved NPZ contains the predicted poses in input order.

## Evaluation

```sh
python3 evaluation/co3d_sail_recon/evaluate_MLU590.py --model sail_recon
```

The evaluator downloads 50 CO3D scenes, scores all 28 view pairs per scene and
reports mean AUC@30°. [Scene selection](../../../../evaluation/co3d_pose/scenes.json)
