# LTX 2.3 VR-Outpaint IC-LoRA

```sh
tianyi/models/ltx23_vr_outpaint/run.sh --prompt 'a person swimming in ocean' \
  --seed 42 --output /outputs/video.mp4
```

The archived A100 workflow uses LTX 2.3 Distilled 1.1 with the adapter at strength 1. It generates 97 frames at 768 × 512 and 24 fps with eight Euler ancestral CFG++ steps. [Adapter](https://huggingface.co/Muapi/vr-outpaint-ic-lora-ltx2.3-equirectangular-outpaint-lora)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model ltx23_vr_outpaint
```

The 15-prompt text-only VBench proxy averaged **0.6204922222543352** across 16 dimensions. It uses an empty video latent and no panorama input. [Evaluation](../../../evaluation/vbench_t2v/README.md)
