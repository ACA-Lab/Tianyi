# LTX-2.3 Cinemagraph LoRA on MetaX C500

Cinemagraph LoRA animates a still image around the motion described in a
text prompt. C500 uses the A100 two-stage workflow and returns the silent
H.264 clip selected by the evaluator.
[Lightricks model card](https://huggingface.co/Lightricks/LTX-2.3-22b-LoRA-Cinemagraph)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher
downloads the pinned weights from Hugging Face. Accept the model license
there and set `HF_TOKEN` before the first run.
[C500 setup](../whitebox_cartoonizer/README.md)

Example input · [bear.jpg](../../../models/ltx23_cinemagraph_lora/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/ltx23_cinemagraph_lora/run.sh \
  --image /workspace/tianyi/models/ltx23_cinemagraph_lora/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/cinemagraph.mp4
```

## Evaluation

The evaluator generates a 25-frame clip at 24 fps for each of the 15
VBench I2V pairs. The ten-dimension CPU score was 0.742441 on C500 and
0.722062 on A100. [VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx23_cinemagraph_lora
```
