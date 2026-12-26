# Wan2.1 T2V 1.3B Q4_0 on MetaX C500

This text-to-video model uses a Q4_0 Wan transformer and a Q4_K_M UMT5 text
encoder. C500 uses the calcuis GGUF loaders with the shared A100 workflow.
Sampling uses 30 UniPC steps with the simple schedule, guidance 6 and shift 8.
ComfyUI saves 25 frames at 480 × 480 and 16 fps directly to MP4.
[Checkpoints](https://huggingface.co/calcuis/wan-1.3b-gguf/tree/0652f175f44055eb60cca26dd7cd89c14abe22ce) · [Workflow](../../../models/wan21_t2v_1_3b_q4_0/workflow.json)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render
node. The launcher downloads the public weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/wan21_t2v_1_3b_q4_0/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan21-q4.mp4
```

The VBench evaluation uses the same 15 prompts and seeds as A100. The C500
acceptance score across the 16 dimensions was **0.634579**.
[VBench protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan21_t2v_1_3b_q4_0
```
