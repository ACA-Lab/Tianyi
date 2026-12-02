# Fable 5 LTX 2.3

Generate a 33-frame vintage illustration on one A100.

```sh
bash tianyi/models/fable5_ltx/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/fable5_ltx/swimmer.mp4
```

The workflow uses the LTX 2.3 22B development checkpoint, its distilled LoRA at strength 0.5 and Fable at strength 1.0. The checkpoint and Gemma text encoder come from Hugging Face. The style adapter comes from the author's Civitai release and matches the archived weight file by SHA-256. [Style adapter](https://civitai.com/models/2759067?modelVersionId=3106515) · [Weight sources](config.json)

The A100 run passed each prompt unchanged and used eight Euler ancestral CFG++ steps with manual sigmas and CFG 1. It encoded the 896 × 1152 frames at 24 fps with generated audio. [ComfyUI workflow](workflow.json)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model fable5_ltx
```

All 15 archived videos decoded successfully. The mean across 16 VBench dimensions was **0.707186**. [VBench evaluation](../../../evaluation/vbench_t2v/README.md)
