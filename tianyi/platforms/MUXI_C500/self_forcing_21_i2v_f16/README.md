# Self-Forcing 2.1 I2V 1.3B F16 GGUF on MetaX C500

Self-Forcing animates a reference image with a 1.3B Wan model. The A100
[workflow](../../../models/self_forcing_21_i2v_f16/workflow.json) conditions
the video on the image through VACE and uses 30 UniPC steps with the simple
schedule, shift 5 and CFG 5. Each clip has 49 frames at 480 × 832 and 16 fps.
The launcher downloads the [F16 GGUF](https://huggingface.co/Nichonauta/Self-Forcing2.1-I2V-1.3B-GGUF)
and the [UMT5 encoder and VAE](https://www.modelscope.cn/models/Comfy-Org/Wan_2.1_ComfyUI_repackaged).

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) from the
repository root. Set `MUXI_RENDER_DEVICE` to the assigned render node.

Example input · [bear.jpg](../../../models/self_forcing_21_i2v_f16/bear.jpg)

```bash
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
bash tianyi/platforms/MUXI_C500/self_forcing_21_i2v_f16/run.sh \
  --image /workspace/tianyi/models/self_forcing_21_i2v_f16/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/bear.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) uses 15 image and
prompt pairs and scores ten video quality and alignment dimensions on CPU.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model self_forcing_21_i2v_f16
```
