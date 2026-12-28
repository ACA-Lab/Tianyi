# OmniVGGT on Ascend 910B

[OmniVGGT](https://huggingface.co/Livioni/OmniVGGT) predicts depth from RGB views of the same scene. Camera poses and depth priors are left empty.

```bash
bash tianyi/platforms/Ascend_910B/omnivggt/run.sh --images /workspace/tianyi/models/omnivggt/kitchen-{00,08}.jpg --output /outputs/depths.npz
python3 -m evaluation.eth3d_scene_depth.evaluate_ascend910b --model omnivggt
```

[ETH3D](https://huggingface.co/datasets/Uniiii/eth3d_v2) uses three views per scene and aligns the depth scale once per scene.
