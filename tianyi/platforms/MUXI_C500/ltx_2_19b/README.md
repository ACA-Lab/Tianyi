# LTX-2 19B

LTX-2 19B generates video with synchronized audio from a text prompt. The
shared A100 workflow uses the FP8 checkpoint with BF16 denoising, the Gemma 3
FP4 text encoder, 40 Euler steps and guidance scale 4. It generates 121 frames
at 768 × 512 and 24 fps. The launcher downloads the public checkpoints on first
use. [LTX-2 weights](https://huggingface.co/Lightricks/LTX-2/tree/64f65d09e0b76c96202b5bc09997673184cf9b5d) · [Gemma 3 text encoder](https://huggingface.co/Comfy-Org/ltx-2/tree/ccde4ba417d7900669fd56dd292a883cee11ff37/split_files/text_encoders)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render
node.

```sh
bash tianyi/platforms/MUXI_C500/ltx_2_19b/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx_2_19b/sample.mp4
```

The evaluation runs the same 15 prompts and seeds as A100 and scores the
videos on CPU. The archived 16-dimension VBench mean was **0.643361** on C500
and **0.666995** on A100. [Evaluation protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx_2_19b
```
