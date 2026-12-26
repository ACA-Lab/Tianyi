# HunyuanWorld-Mirror on MetaX C500

HunyuanWorld-Mirror predicts depth, camera poses, 3D points and normals from several RGB views. The C500 and A100 runs use the same weights, 518-pixel crop preprocessing and BF16 autocast. C500 uses PyTorch's native scaled dot-product attention. [Model weights](https://huggingface.co/tencent/HunyuanWorld-Mirror/tree/5574b7b0d5ac9d80e8a92976222370a0d20a57a0) · [Tencent model license](https://github.com/Tencent-Hunyuan/HunyuanWorld-Mirror/blob/c61300e47ce06db2f02c8e2551aae68be7ae3a0b/License.txt)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to your allocated render node. The first run downloads the checkpoint from Hugging Face.

Example inputs · [kitchen-00.jpg](../../../models/hunyuanworld_mirror/kitchen-00.jpg) · [kitchen-08.jpg](../../../models/hunyuanworld_mirror/kitchen-08.jpg)

```sh
bash tianyi/platforms/MUXI_C500/hunyuanworld_mirror/run.sh \
  --images /workspace/tianyi/models/hunyuanworld_mirror/kitchen-00.jpg \
           /workspace/tianyi/models/hunyuanworld_mirror/kitchen-08.jpg \
  --output /outputs/scene.npz
```

## Evaluation

```sh
python3 evaluation/eth3d_scene_depth/evaluate_MUXIC500.py --model hunyuanworld_mirror
```

Evaluation groups 15 public ETH3D views by scene and scores depth after aligning scale within each scene. The mean AbsRel was **0.037463** on C500 and **0.037435** on A100. [Evaluation](../../../../evaluation/eth3d_scene_depth)
