# Cosmos 7B Video2World FP8 on Ascend 910B

The runner downloads the [Cosmos weights](https://huggingface.co/calcuis/cosmos/tree/810eab47a39a26b0c2fdd4c737024f4682b8e9ec) and uses the [A100 workflow](../../../models/cosmos_7b_video2world_fp8/workflow.json) to generate 49 frames at 704 × 704 and 24 fps.

```sh
bash tianyi/platforms/Ascend_910B/cosmos_7b_video2world_fp8/run.sh \
    --image /workspace/tianyi/models/cosmos_7b_video2world_fp8/bear.jpg \
    --prompt 'A bear in the water' --seed 42 --output /outputs/bear.mp4
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model cosmos_7b_video2world_fp8
```

Across 15 [VBench I2V cases](../../../../evaluation/vbench_i2v/), the ten-dimension mean was **0.731078** (A100 **0.728386**).
