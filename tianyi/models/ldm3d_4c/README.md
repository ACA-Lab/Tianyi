# Intel LDM3D-4C

Generate a 512 × 512 RGB image and a depth map from one caption. The four-channel VAE uses a single normalized channel for depth. The run used revision `c13fe5c` on one A100 with FP16, 50 DDIM steps and CFG 7.5. [Intel checkpoint](https://huggingface.co/Intel/ldm3d-4c/tree/c13fe5cac0fbd103ac5bbc8ec3909befbad8159e)

```sh
bash tianyi/models/ldm3d_4c/run.sh --prompt "Two giraffes in a room with people looking at them." --seed 42 --output-dir /outputs/ldm3d_4c
python3 evaluation/coco_person_rgbd/evaluate.py --model ldm3d_4c
```

Mean CLIP ViT-L/14 cosine similarity was **0.25748490884900094** across 100 RGB images. The archived run cast normalized depth directly to integers. Its 100 depth files contain only values 0 and 1. This implementation scales that channel to 16 bits before writing the PNG. The evaluation uses only RGB and preserves the original RGB quantization. [Evaluation](../../../evaluation/coco_person_rgbd)
