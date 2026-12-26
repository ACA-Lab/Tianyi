# Wan2.2-Fun-A14B-InP on MetaX C500

Wan2.2-Fun-A14B-InP generates video from a reference image and a text prompt.
It places the reference in the first frame and generates 81 frames at 832 × 480
and 16 fps. Both launchers use the author's BF16 checkpoint, flow-matching
sampler with 50 steps, guidance 6, TeaCache and VideoX-Fun writer.
[Checkpoint](https://huggingface.co/alibaba-pai/Wan2.2-Fun-A14B-InP/tree/2d27b954ae261511085d2c98365729b15d2a235a)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render
node.

Example input · [bear.jpg](../../../models/wan22_fun_a14b_inp/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/wan22_fun_a14b_inp/run.sh \
  --image /workspace/tianyi/models/wan22_fun_a14b_inp/bear.jpg \
  --prompt 'a brown bear in the water' \
  --seed 42 --output /outputs/bear.mp4
```

The VBench I2V evaluation uses 15 fixed source images and prompts. Background
consistency uses the original GPU FP16 CLIP scorer. The other nine dimensions
run on CPU. [Evaluation protocol](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan22_fun_a14b_inp
```
