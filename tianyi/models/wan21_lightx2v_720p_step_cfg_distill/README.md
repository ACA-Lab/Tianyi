# Wan2.1 I2V 720p Step and CFG Distill

The LightX2V rank-64 adapter runs on the Q3_K_S conversion of Wan2.1 I2V 14B 720p. The A100 workflow applied all 1,262 patch entries at strength 1. It uses four LCM steps, CFG 1, the simple schedule and shift 5. [Adapter](https://huggingface.co/lightx2v/Wan2.1-I2V-14B-720P-StepDistill-CfgDistill-Lightx2v/tree/6a9f4d0873db54e8d54912abb473ec983383221b) · [Quantized base](https://huggingface.co/city96/Wan2.1-I2V-14B-720P-gguf/tree/ea36d5421cc5f5c57e50067a432a8b2c16dd0dae)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/wan21_lightx2v_720p_step_cfg_distill/run.sh --image /workspace/tianyi/models/wan21_lightx2v_720p_step_cfg_distill/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/wan21_lightx2v_720p_step_cfg_distill/sample.mp4
```

The formal run generated nine frames at 8 fps for each of the 15 frozen reference images, with seeds 42–56. A 163,840-pixel area budget and 16-pixel alignment gave 400 × 400 for these square inputs. ComfyUI saved quality-95 WebP. The scoring clips preserved the decoded RGB pixels with FFV1 in Matroska containers carrying the `.mp4` suffix. The ten-dimension VBench-I2V proxy mean was **0.7168994744785822**. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model wan21_lightx2v_720p_step_cfg_distill
```
