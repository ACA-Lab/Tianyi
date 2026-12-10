# Phantom Wan 14B FusionX Q6_K

The workflow supplies the same reference image to both Phantom subject slots and uses eight UniPC steps, CFG 1 and shift 5. Each clip contains 25 frames at 24 fps. The output resolution is 832 × 480. [Model](https://huggingface.co/QuantStack/Phantom_Wan_14B_FusionX-GGUF/tree/22ed305cb27b9120638a8d21b90b28eae7d575ec) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```bash
bash tianyi/models/phantom_wan14b_fusionx_q6_k/run.sh --image /workspace/tianyi/models/phantom_wan14b_fusionx_q6_k/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/phantom_wan14b_fusionx_q6_k/sample.mp4
```

Run `M001636-b2-vbenchi2v15-20261115` used seven independent A100 workers. All 15 clips decoded and the mean across ten VBench I2V dimensions was **0.7691270809856161**. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```bash
python3 evaluation/vbench_i2v/evaluate.py --model phantom_wan14b_fusionx_q6_k
```
