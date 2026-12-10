# SDXL DexiNed Soft-Edge ControlNet

Generate from a soft-edge map and a caption with [SargeZT's ControlNet](https://huggingface.co/SargeZT/controlnet-sd-xl-1.0-softedge-dexined/tree/8d5a5ada1875299b771016abc6fa583245095b21) on [SDXL 1.0](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0).

Example input · [soft-edges.png](soft-edges.png)

```bash
bash tianyi/models/sdxl_dexined_controlnet/run.sh --image /workspace/tianyi/models/sdxl_dexined_controlnet/soft-edges.png \
    --prompt "A wooden bench in a park" --seed 42 --output /outputs/dexined.png
```

```bash
python3 evaluation/coco_control/evaluate.py --model sdxl_dexined_controlnet
```

The archived A100 run used 512 × 512 images, 30 Euler ancestral steps and guidance 7.5. The 25 COCO val2014 images use every fourth entry from the frozen 100-image set. The same [DexiNed BIPED checkpoint](https://huggingface.co/kornia/dexined/tree/49f77dcd38b6d3612bc762390e27792e9898d6e1) extracts both the input and generated edges. The mean per-image F1 with a two-pixel tolerance was **0.87846661**.
