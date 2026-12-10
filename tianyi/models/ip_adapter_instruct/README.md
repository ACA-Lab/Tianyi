# IP-Adapter-Instruct

The [SDXL IP-Adapter-Instruct SDK](https://github.com/unity-research/IP-Adapter-Instruct/tree/57efbe40a4a05d5688a869804244f9312a660efb) takes the source image and edit instruction as its query. The runner downloads the [adapter](https://huggingface.co/CiaraRowles/IP-Adapter-Instruct/tree/62dbb1772a88916fcbc6411a7a5fccfa69c3e684), SDXL base and CLIP image encoder from their pinned revisions. It generates 1024 × 1024 images in FP16 with 30 DDIM steps on one A100.

Example input · [room.jpg](room.jpg)

```bash
bash tianyi/models/ip_adapter_instruct/run.sh \
    --image /workspace/tianyi/models/ip_adapter_instruct/room.jpg --prompt "Change the wall color to blue" \
    --seed 42 --output outputs/ip_adapter_instruct/room.png
```

The archived [ImgEdit50](../../../evaluation/imgedit/README.md) score was **0.43** (2.15 out of 5).

```bash
python3 evaluation/imgedit/evaluate.py --model ip_adapter_instruct
```
