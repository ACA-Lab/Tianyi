# Xinsir Scribble SDXL on MLU590

The runner extracts black strokes from a reference image and uses them to guide SDXL. It uses the archived FP16 pipeline with 20 Euler steps, guidance 6.5, control strength 0.8 and a CPU random generator. [ControlNet](https://huggingface.co/xinsir/controlnet-scribble-sdxl-1.0/tree/0bed4973b80c2329f76e0abf4196c51dfbf9108c) · [SDXL base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0/files?Revision=3bc892782d6062ef9e880390ee8b2d5d69273f38)

Example input · [bench.jpg](../../../models/xinsir_scribble_sdxl/bench.jpg)

```sh
bash tianyi/platforms/MLU_590/xinsir_scribble_sdxl/run.sh \
  --image /workspace/tianyi/models/xinsir_scribble_sdxl/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/bench.png
```

GenEval uses 100 prompts with class-matched COCO val2014 references and reports the mean across the prompt categories present in this subset.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model xinsir_scribble_sdxl
```
