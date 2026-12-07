# Intel LDM3D on MetaX C500

LDM3D generates an RGB image and a matching 16-bit depth PNG from a text prompt. Its six-channel VAE stores depth in two bytes. The C500 run uses the same FP16 checkpoint, 50 DDIM steps and guidance scale of 7.5 as A100. [Intel checkpoint](https://huggingface.co/Intel/ldm3d/tree/6ac14146d5f6751f407241a52f68d958d2102c9a)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to your allocated render node. The first run downloads the weights from Hugging Face. The command writes `rgb.png` and `depth.png` to the host's `outputs/ldm3d` directory.

```sh
bash tianyi/platforms/MUXI_C500/ldm3d/run.sh --prompt "Two giraffes in a room with people looking at them." --seed 42 --output-dir /outputs/ldm3d
python3 evaluation/coco_person_rgbd/evaluate_MUXIC500.py --model ldm3d
```

The evaluation downloads the official COCO 2014 annotations and uses 100 validation captions. It reports mean CLIP ViT-L/14 cosine similarity for the RGB images. The C500 run scored **0.26950115591287616**, compared with **0.27242153242230416** on A100. [Evaluation](../../../../evaluation/coco_person_rgbd)
