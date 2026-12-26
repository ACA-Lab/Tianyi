# VBVR-LTX 2.3 on MetaX C500

VBVR-LTX 2.3 generates video and audio from a reference image and a prompt
using the VBVR LoRA on DiffSynth LTX 2.3. The shared workflow conditions frame
zero on the image, samples in BF16 for 40 steps at CFG 3, and exports 33 frames
at 576 × 320 and 16 fps.

Select a render node and use the shared C500 image.

Example input · [bear.jpg](../../../models/vbvr_ltx23/bear.jpg)

```sh
tianyi/platforms/MUXI_C500/vbvr_ltx23/run.sh \
  --image /workspace/tianyi/models/vbvr_ltx23/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/vbvr-ltx23.mp4
```

The launcher downloads the public weights on first use.
[VBVR adapter](https://huggingface.co/Video-Reason/VBVR-LTX2.3-diffsynth/tree/05d6c61f4b53612c308bfa784e6e83ba6438d01a) · [DiffSynth LTX 2.3](https://modelscope.cn/models/DiffSynth-Studio/LTX-2.3-Repackage) · [Gemma text encoder](https://modelscope.cn/models/google/gemma-3-12b-it-qat-q4_0-unquantized)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model vbvr_ltx23
```

The evaluator generates one audiovisual clip per frozen VBench I2V
image–prompt pair and averages ten video scores on CPU.
[Evaluation setup](../../../../evaluation/vbench_i2v/README.md)
