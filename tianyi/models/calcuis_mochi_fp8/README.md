# Mochi FP8 (calcuis)

The transformer, T5 encoder and VAE all use the publisher’s FP8 E4M3FN checkpoints. The ComfyUI graph generates 25 frames at 512 × 512 and 24 fps on one A100, with 30 Euler steps, the simple schedule and CFG 4.5. The original output is a quality-80 animated WebP. Each decoded RGB frame is encoded losslessly in H.264 RGB for scoring. [Publisher weights](https://huggingface.co/calcuis/mochi/tree/54a99c5a80694efcb29b454cf2e1c731682b8a85) · [Graph](workflow.json)

```sh
bash tianyi/models/calcuis_mochi_fp8/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/calcuis_mochi_fp8/sample.mp4
```

Run `M000322-mochi-t2v15-20261124` decoded all 15 clips. With one sample per prompt its 16-dimension VBench proxy score was **0.725176** (`vbench_macro_mean_16dims_T2V_proxy_15prompts_25f_512sq_30step`). [Frozen evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model calcuis_mochi_fp8
```
