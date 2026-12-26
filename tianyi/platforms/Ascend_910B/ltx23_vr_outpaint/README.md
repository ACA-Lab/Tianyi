# LTX 2.3 VR-Outpaint IC-LoRA on Ascend 910B

The runner downloads the [weights](https://huggingface.co/Muapi/vr-outpaint-ic-lora-ltx2.3-equirectangular-outpaint-lora) and generates 97 frames at 768 × 512 and 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/ltx23_vr_outpaint/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx23_vr_outpaint/sample.mp4
```

Score 15 [VBench prompts](../../../../evaluation/vbench_t2v/) across 16 dimensions on CPU.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model ltx23_vr_outpaint
```
