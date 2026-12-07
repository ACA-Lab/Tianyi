# Intel LDM3D-4C on MetaX C500

LDM3D-4C uses a four-channel VAE to generate a 512 × 512 RGB image and a single-channel depth map from one caption. The C500 and A100 runs use the same FP16 checkpoint, 50 DDIM steps and guidance scale of 7.5. [Intel checkpoint](https://huggingface.co/Intel/ldm3d-4c/tree/c13fe5cac0fbd103ac5bbc8ec3909befbad8159e)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to your allocated render node. The first run downloads the weights from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/ldm3d_4c/run.sh --prompt "Two giraffes in a room with people looking at them." --seed 42 --output-dir /outputs/ldm3d_4c
python3 evaluation/coco_person_rgbd/evaluate_MUXIC500.py --model ldm3d_4c
```

Both platforms use the shared inference function to scale normalized depth to the full 16-bit PNG range when saving it. The original archives cast the normalized values directly and stored 0 or 1. The evaluation scores only RGB image alignment for the same 100 COCO captions. The mean CLIP ViT-L/14 cosine was **0.2615531153976917** on C500 and **0.25748490884900094** on A100. [Evaluation](../../../../evaluation/coco_person_rgbd)
