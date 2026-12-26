# FastHunyuan Q4_0 on MLU590

FastHunyuan is a distilled HunyuanVideo text-to-video model. The Q4_0 workflow generates 97 frames at 960 × 544 and 24 fps with six Euler steps and CFG 7. The shared image downloads the GGUF checkpoint, text encoders and VAE from Hugging Face. [Checkpoint](https://huggingface.co/city96/FastHunyuan-gguf/tree/d76ab5a3db63330e1d2dfb3f3efe0a2e4636b3e7) · [Workflow](../../../models/fast_hunyuan_q4_0/workflow.json)

## Inference

The denoiser and VAE run in BF16. Joint attention processes 256 queries at a time against the full keys and values. The FP8 LLaVA text encoder computes in FP16 and builds its RoPE frequency table on CPU.

```sh
bash tianyi/platforms/MLU_590/fast_hunyuan_q4_0/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 \
  --output /outputs/fast_hunyuan_q4_0/sample.mp4
```

## Evaluation

VBench uses 15 fixed prompts and checks for 97 decoded frames per clip. Three CLIP dimensions run on MLU590 and the other 13 run on CPU in the shared image. The archived mean was **0.619072**. [VBench protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model fast_hunyuan_q4_0
```
