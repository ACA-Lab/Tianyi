# LingBot 1.3B ComfyUI on MLU590

LingBot 1.3B is a text-to-video checkpoint with an experimental image-conditioned workflow. The MLU590 launcher runs the same 832 × 480 workflow as A100 with 41 frames at 24 fps, 20 FlowUniPC steps and BF16 weights. It downloads the DiT, vision-language encoder and VAE from the pinned [Hugging Face release](https://huggingface.co/realrebelai/LingBot_ComfyUI/tree/65ede0df6bf6f7800aa74622b5048c769298d966).

Example input · [source.jpg](../../../models/lingbot_13b_comfy/source.jpg)

```sh
TIANYI_OUTPUT_DIR="$PWD/outputs" tianyi/platforms/MLU_590/lingbot_13b_comfy/run.sh \
  --image /workspace/tianyi/models/lingbot_13b_comfy/source.jpg \
  --prompt 'A brown bear in the water with a fish in its mouth.' \
  --output /outputs/lingbot-13b.mp4
```

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model lingbot_13b_comfy
```

Evaluation runs the 15 frozen VBench I2V pairs and writes the ten-dimension mean to `outputs/lingbot_13b_comfy/vbench-i2v15-mlu590/vbench_metrics.json`. Some clips exhibit weak motion or scene drift.
