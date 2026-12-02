# Wan2.1 T2V FusionX Q6_K

The workflow runs 8 steps at guidance 1 and produces 81 frames at 1024 × 576 and 16 fps. The evaluation decoded the animated WebP and encoded its RGB frames in H.264. The sampler saw one A100. [Checkpoint](https://huggingface.co/QuantStack/Wan2.1_T2V_14B_FusionX-GGUF/tree/b9fdec3189a7a99292ed383edd8f007a61166a97) · [Workflow](workflow.json)

```sh
bash tianyi/models/wan21_t2v_fusionx_q6_k/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan21_t2v_fusionx_q6_k/sample.mp4
```

The 15 videos from `M001644-t2v-01` decoded successfully. The mean over the 16 VBench dimensions was **0.706651**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model wan21_t2v_fusionx_q6_k
```
