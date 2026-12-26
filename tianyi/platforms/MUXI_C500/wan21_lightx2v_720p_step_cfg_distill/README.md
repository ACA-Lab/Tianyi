# LightX2V Wan2.1 I2V 720p Step and CFG Distill on MetaX C500

The LightX2V rank-64 adapter animates a reference image on a Q3_K_S
conversion of Wan2.1 I2V 14B 720p. The shared graph applies the adapter at
strength 1 and uses four LCM steps, CFG 1 and shift 5. The model label
refers to the base checkpoint. The frozen evaluation uses nine frames
at 8 fps and a 163,840-pixel area limit.
[Adapter](https://huggingface.co/lightx2v/Wan2.1-I2V-14B-720P-StepDistill-CfgDistill-Lightx2v/tree/6a9f4d0873db54e8d54912abb473ec983383221b) · [Quantized base](https://huggingface.co/city96/Wan2.1-I2V-14B-720P-gguf/tree/ea36d5421cc5f5c57e50067a432a8b2c16dd0dae)

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`. The
launcher downloads the pinned weights from Hugging Face.

Example input · [bear.jpg](../../../models/wan21_lightx2v_720p_step_cfg_distill/bear.jpg)

```bash
tianyi/platforms/MUXI_C500/wan21_lightx2v_720p_step_cfg_distill/run.sh \
  --image /workspace/tianyi/models/wan21_lightx2v_720p_step_cfg_distill/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/turtle.mkv
```

## Evaluation

The [VBench-I2V evaluation](../../../../evaluation/vbench_i2v/) uses the
same fifteen reference images, captions and seeds 42–56 on both platforms.

The evaluator scores the nine-frame FFV1 clips on CPU.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_lightx2v_720p_step_cfg_distill
```
