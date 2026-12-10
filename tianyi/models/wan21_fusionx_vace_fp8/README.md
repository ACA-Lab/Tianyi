# Wan2.1 FusionX VACE FP8

The workflow runs 20 steps at guidance 5 and produces 53 frames at 832 × 480 and 16 fps. The evaluation decoded the animated WebP and encoded its RGB frames in H.264. The sampler saw one A100. [Checkpoint](https://huggingface.co/QuantStack/Wan2.1_T2V_14B_FusionX_VACE/tree/600d23880cccace571c9f8d03bb884c3066890ea) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/wan21_fusionx_vace_fp8/run.sh --image /workspace/tianyi/models/wan21_fusionx_vace_fp8/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/wan21_fusionx_vace_fp8/sample.mp4
```

The 15 videos from `M001645-i2v-04` decoded successfully. The mean over the 10 VBench dimensions was **0.841624**. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model wan21_fusionx_vace_fp8
```
