# LTXV Wallace and Gromit LoRA

A single A100 runs LTX-Video 13B 0.9.7-dev with the publisher’s style LoRA at strength 1 and an FP16 T5 encoder. The A100 run mapped all 384 adapter pairs with ComfyUI’s standard model-only loader. It sampled 41 frames at 768 × 480 and 25 fps using 30 Euler steps, CFG 3, tiled VAE decoding and the original benchmark prompts verbatim. [Publisher weights](https://huggingface.co/Cseti/LTXV-13B-LoRA-Wallace_and_Gromit-v1/tree/59522a09ad0529914e12b65863b35bffe29017df) · [Graph](workflow.json)

```sh
bash tianyi/models/ltxv_wallace_gromit/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltxv_wallace_gromit/sample.mp4
```

Run `M000423-vbench15-20261123` decoded all 15 clips. With one sample per prompt its 16-dimension VBench proxy score was **0.596165** (`vbench_macro_mean_16_41f_proxy`). [Frozen evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model ltxv_wallace_gromit
```
