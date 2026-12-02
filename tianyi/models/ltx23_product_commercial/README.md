# LTX 2.3 Product Commercial

Generate a clip on one A100.

```sh
bash tianyi/models/ltx23_product_commercial/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx23_product_commercial/sample.mp4
```

The archived workflow sampled 33 frames at 576 × 320 with 8 steps and CFG 4. It encodes the output at 24 fps. The model receives the prefix `srx_commercial` before each benchmark prompt. [Model release](https://huggingface.co/SOLRICKS/ltx-2.3-product-ad-style/tree/c219f5cf81ff8886743ebad2f5ce0840b3a9475d) · [ComfyUI workflow](workflow.json)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model ltx23_product_commercial
```

All 15 archived videos decoded successfully. The mean across the 16 VBench dimensions was **0.54397**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)
