# commaVQ GPT-2 Medium

commaVQ predicts the codes of an observed 20th front-camera frame from its 19 preceding frames. The VQ encoder uses FP32 and the GPT uses BF16, as on A100. C500 evaluates the same causal attention mask with explicit matrix multiplications. [Published weights](https://huggingface.co/commaai/commavq-gpt2m/tree/bda53e06e6d4cb0e5deaeb2ac62a6875ae3f52a6) · [Upstream code](https://github.com/commaai/commavq/tree/623a27f85689de4db3822cc81654cdf4db1b3da0)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated card's render node.

Example inputs · [road-00.jpg](../../../models/commavq_gpt2m/road-00.jpg) through [road-19.jpg](../../../models/commavq_gpt2m/road-19.jpg)

```bash
bash tianyi/platforms/MUXI_C500/commavq_gpt2m/run.sh \
  --frames /workspace/tianyi/models/commavq_gpt2m/road-{00..19}.jpg \
  --output /outputs/next-frame.npz
```

The NPZ contains the 129 target token IDs and their logits. The separate evaluator scores 429 windows from the nuScenes mini validation split. The archived mean negative log-likelihood was 2.249247 nats/token on C500 and 2.248759 on A100. [Dataset and evaluation](../../../../evaluation/nuscenes_commavq/README.md)

```sh
python3 -m evaluation.nuscenes_commavq.evaluate_MUXIC500
```
