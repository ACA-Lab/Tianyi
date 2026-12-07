# Forza-ia

Forza-ia decodes a 128-dimensional Gaussian latent into a 64 × 64 drawing.
C500 and A100 use the same public FP32 decoder weights and CPU random
generator. [Published checkpoint](https://huggingface.co/Finisha-LLM/Forza-ia/tree/6dfe0097ea035267179b49bbe558488554f94cd6)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render
node. The launcher downloads the checkpoint on first use.

```sh
bash tianyi/platforms/MUXI_C500/forza_ia/run.sh --seed 42 --output /outputs/forza-ia/drawing.png
```

The evaluation generates 100 drawings with seeds 42–141 and compares their
distribution with 100 public reference drawings. It reports HOG-feature FID
and cubic-kernel KID. [Evaluation protocol](../../../../evaluation/child_drawing_hog/README.md)

```sh
python3 -m evaluation.child_drawing_hog.evaluate_MUXIC500
```
