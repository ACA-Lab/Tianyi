# AlayaWorld on MetaX C500

[AlayaWorld](https://github.com/AlayaLab/AlayaWorld) generates video worlds
conditioned on a reference image, a text prompt and a camera trajectory.
This entry uses the author's case 1 camera path with four C500 cards. The
BF16 sampler runs four steps with guidance 1 and writes 32 frames at
448 × 256 and 24 fps.

The shared C500 image downloads the AlayaWorld, Gemma and Depth Anything 3
checkpoints from Hugging Face. Set `HF_TOKEN` after accepting the access
terms for the [Gemma checkpoint](https://huggingface.co/google/gemma-3-12b-it-qat-q4_0-unquantized).
Follow the [C500 setup](../README.md#setup) for four GPUs.

Example input · [input.jpg](../../../models/alayaworld/input.jpg)

```sh
bash tianyi/platforms/MUXI_C500/alayaworld/run.sh \
  --image /workspace/tianyi/models/alayaworld/input.jpg \
  --prompt 'A brown bear in the water with a fish in its mouth.' \
  --output /outputs/alayaworld.mp4
```

Run the [VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md)
with the same render nodes. The archived 15-clip C500 score is **0.770622**.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model alayaworld
```
