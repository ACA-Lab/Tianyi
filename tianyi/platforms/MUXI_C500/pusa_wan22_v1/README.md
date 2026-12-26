# Pusa Wan2.2 V1 on MetaX C500

Pusa animates a reference image using the Wan2.2 T2V A14B model and two
Pusa LoRAs. The shared sampling settings use 30 steps, guidance scale 3 and
49 frames at 256 × 256 and 24 fps. Weights download from Hugging Face.
[Pusa adapters](https://huggingface.co/RaphaelLiu/Pusa-Wan2.2-V1/tree/d66132768e8783a60a53fb05e64938c75e21b2a4) · [Wan2.2 T2V A14B](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B/tree/c8c270b13ee05bfa474194ac9fb07a5868a97cea)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned card's render node.

Example input · [bear.jpg](../../../models/pusa_wan22_v1/bear.jpg)

```sh
tianyi/platforms/MUXI_C500/pusa_wan22_v1/run.sh \
  --image /workspace/tianyi/models/pusa_wan22_v1/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/pusa.mp4
```

The [VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md)
uses the same 15 image–prompt pairs and seeds as A100.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model pusa_wan22_v1
```
