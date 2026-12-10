# HunyuanWorld-Mirror

Reconstruct a scene from multiple RGB views without pose, camera or depth priors. The trained camera, depth, point, normal and Gaussian heads are enabled. The NPZ saves per-view depth, poses, intrinsics, point maps, normals and confidences. The launcher downloads the author implementation, subject to Tencent’s community license. [Checkpoint](https://huggingface.co/tencent/HunyuanWorld-Mirror/tree/5574b7b0d5ac9d80e8a92976222370a0d20a57a0) · [Author license](https://github.com/Tencent-Hunyuan/HunyuanWorld-Mirror/blob/c61300e47ce06db2f02c8e2551aae68be7ae3a0b/License.txt)

Example inputs · [kitchen-00.jpg](kitchen-00.jpg) · [kitchen-08.jpg](kitchen-08.jpg)

```sh
bash tianyi/models/hunyuanworld_mirror/run.sh --images /workspace/tianyi/models/hunyuanworld_mirror/kitchen-00.jpg /workspace/tianyi/models/hunyuanworld_mirror/kitchen-08.jpg --output /outputs/scene.npz
python3 evaluation/eth3d_scene_depth/evaluate.py --model hunyuanworld_mirror
```

On one A100, mean scene-scale-aligned AbsRel was **0.037435470956067245** over 15 ETH3D views. [Evaluation](../../../evaluation/eth3d_scene_depth/README.md)
