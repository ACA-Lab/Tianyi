# Remade Puppy on MetaX C500

Remade Puppy applies a puppy transformation effect to a reference image. C500 uses the same Wan2.1 I2V 14B scaled FP8 base, LoRA strength 1, 30 Euler steps, simple schedule, guidance 6 and shift 5 as A100. [Published adapter](https://huggingface.co/Remade-AI/Puppy/tree/24e1d6f9bab4bab7ef4e539ff7730ae03ed01464)

Use the shared C500 image and set `MUXI_RENDER_DEVICE`. The launcher downloads the weights, appends the author trigger to the prompt and writes 49 frames at 832 × 480 and 16 fps.

Example input · [bear.jpg](../../../models/remade_puppy/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/remade_puppy/run.sh \
  --image /workspace/tianyi/models/remade_puppy/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/remade-puppy.mp4
```

Evaluation uses the 15 frozen VBench-I2V image and prompt pairs. The CPU evaluator scored C500 at 0.797801 and A100 at 0.797075 across ten dimensions. [Dataset and evaluation](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_puppy
```
