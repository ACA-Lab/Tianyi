# Wan2.1 I2V 720p Step and CFG Distill on Ascend 910B

The [LightX2V adapter](https://huggingface.co/lightx2v/Wan2.1-I2V-14B-720P-StepDistill-CfgDistill-Lightx2v/tree/6a9f4d0873db54e8d54912abb473ec983383221b) generates nine frames in four LCM steps. The VBench clips use FFV1 in Matroska with the original `.mp4` filenames.

```bash
bash tianyi/platforms/Ascend_910B/wan21_lightx2v_720p_step_cfg_distill/run.sh --image /workspace/tianyi/models/wan21_lightx2v_720p_step_cfg_distill/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/wan21_lightx2v_720p_step_cfg_distill/sample.mkv
```

Run the [VBench I2V proxy](../../../../evaluation/vbench_i2v/) with one clip per prompt and score the 15 clips on CPU.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model wan21_lightx2v_720p_step_cfg_distill
```
