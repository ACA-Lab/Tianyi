# Fable 5 LTX 2.3 on MLU590

Fable 5 adds vintage illustration styling to the LTX-2.3 22B video model.
The workflow uses the Fable LoRA at strength 1 and the distilled LoRA at
0.5. It samples in BF16 with eight Euler ancestral CFG++ steps, CFG 1
and the workflow's manual sigmas. It produces a 33-frame clip at 896 × 1152
and 24 fps with generated audio.
[Author style adapter](https://civitai.com/models/2759067?modelVersionId=3106515)

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The launcher downloads the checkpoints from Hugging Face and the style
adapter from Civitai.

```bash
tianyi/platforms/MLU_590/fable5_ltx/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/clip.mp4
```

VBench uses the same 15 prompts and 16 dimensions as A100.
[VBench protocol](../../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model fable5_ltx
```
