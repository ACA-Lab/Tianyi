# OmniVGGT

Predict one depth map per RGB view. The recorded evaluation supplies no camera poses, intrinsics or observed depth. OmniVGGT initializes its DINOv2 architecture locally and then loads every trained parameter from its safetensors checkpoint. [Checkpoint](https://huggingface.co/Livioni/OmniVGGT/tree/29c676258c17b950afc3f19daa62d726bc331116) · [Author implementation](https://github.com/Livioni/OmniVGGT-official/tree/c8cbfc6bcd57a07bf08a1f97804da9827847af8c)

Example inputs · [kitchen-00.jpg](kitchen-00.jpg) · [kitchen-08.jpg](kitchen-08.jpg)

```sh
bash tianyi/models/omnivggt/run.sh --images /workspace/tianyi/models/omnivggt/kitchen-00.jpg /workspace/tianyi/models/omnivggt/kitchen-08.jpg --output /outputs/depths.npz
python3 evaluation/eth3d_scene_depth/evaluate.py --model omnivggt
```

The original single-A100 evaluation obtained mean scene-scale-aligned AbsRel **0.024097139139970143** over 15 ETH3D images in five scenes. [Evaluation](../../../evaluation/eth3d_scene_depth/README.md)
