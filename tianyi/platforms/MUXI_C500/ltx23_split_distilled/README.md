# LTX-2.3 Split Distilled on MetaX C500

LTX-2.3 Split Distilled generates video and synchronized audio from a
reference image and prompt. The launcher uses the same split weights and
workflow as A100, including a BF16 video VAE and an FP32 audio VAE.
[Split checkpoints](https://huggingface.co/vantagewithai/LTX-2.3-Split)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher
downloads the weights from Hugging Face on first use.
[C500 setup](../whitebox_cartoonizer/README.md)

Example input · [bear.jpg](../../../models/ltx23_split_distilled/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/ltx23_split_distilled/run.sh \
  --image /workspace/tianyi/models/ltx23_split_distilled/bear.jpg \
  --prompt 'a bear in the water' \
  --seed 42 --output /outputs/river.mp4
```

## Evaluation

The evaluator generates 33 frames at 576 × 320 and 24 fps for each of
the 15 VBench I2V requests. The ten visual dimensions are scored on CPU.
[VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx23_split_distilled
```
