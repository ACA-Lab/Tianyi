# calcuis Mochi FP8 on MetaX C500

This text-to-video checkpoint packages Mochi, its T5 text encoder and its VAE
in FP8 E4M3FN. The shared A100 workflow uses 30 Euler steps with the simple
schedule, guidance 4.5 and a CPU VAE. It writes 25 frames at 512 × 512 and
24 fps. [Checkpoints](https://huggingface.co/calcuis/mochi/tree/54a99c5a80694efcb29b454cf2e1c731682b8a85) · [Workflow](../../../models/calcuis_mochi_fp8/workflow.json)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render
node. The launcher downloads the public weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/calcuis_mochi_fp8/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/mochi-fp8.mp4
```

VBench scores all 25 frames for each of the 15 prompts. The C500 acceptance run
scored **0.690933** across the 16 dimensions.
[VBench protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model calcuis_mochi_fp8
```
