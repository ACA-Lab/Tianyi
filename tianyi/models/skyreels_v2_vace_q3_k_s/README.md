# SkyReels V2 720p VACE Q3_K_S

The workflow runs 20 steps at guidance 5 and produces 49 frames at 832 × 480 and 16 fps. The evaluation decoded the animated WebP and encoded its RGB frames in H.264. The sampler saw one A100. [Checkpoint](https://huggingface.co/QuantStack/SkyReels-V2-T2V-14B-720P-VACE-GGUF/tree/48b23f98a5cafb33660862e127e736f7b99372a7) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/skyreels_v2_vace_q3_k_s/run.sh --image /workspace/tianyi/models/skyreels_v2_vace_q3_k_s/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/skyreels_v2_vace_q3_k_s/sample.mp4
```

The 15 videos from `M001641-i2v-06` decoded successfully. The mean over the 10 VBench dimensions was **0.742861**. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model skyreels_v2_vace_q3_k_s
```
