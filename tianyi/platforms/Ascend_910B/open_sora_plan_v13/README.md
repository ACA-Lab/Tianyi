# Open-Sora-Plan v1.3 on Ascend 910B

The runner downloads [Open-Sora-Plan v1.3.0 and WFVAE](https://huggingface.co/LanguageBind/Open-Sora-Plan-v1.3.0) and [mT5-XXL](https://huggingface.co/google/mt5-xxl). It uses 30 Euler ancestral steps with guidance scale 7.5.

```bash
bash tianyi/platforms/Ascend_910B/open_sora_plan_v13/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

The [VBench proxy](../../../../evaluation/vbench_t2v/) scores one 33-frame clip per prompt at 640 × 352 and 18 fps.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model open_sora_plan_v13
```
