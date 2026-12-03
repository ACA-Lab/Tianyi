# LightX2V Wan2.1 14B StepDistill-CfgDistill

The author’s registered distillation runner loads distill_model.pt and generates 81 frames in four steps with shift 5. The archived run used FlashAttention 2 and disabled classifier-free guidance. The output is 832 × 480 at 16 fps. [Checkpoint](https://huggingface.co/lightx2v/Wan2.1-T2V-14B-StepDistill-CfgDistill/tree/b9baaa9a0c29226dea39043db647d1ced950bbea) · [Sampling settings](sampling.json)

```sh
bash tianyi/models/lightx2v_wan21_cfg_distill/run.sh --prompt "a person swimming in ocean" --seed 42 --output /outputs/lightx2v_wan21_cfg_distill.mp4
```

The one-A100 evaluation produced 15 videos and scored **0.707477** across the 16 VBench T2V dimensions. [VBench protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model lightx2v_wan21_cfg_distill
```
