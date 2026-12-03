# commaVQ GPT-2 Medium

Given 19 front-camera images and an observed 20th frame, the FP32 VQ encoder maps each image to 128 codes. The BF16 GPT returns the teacher-forced logits for the last frame, including its start token. The output NPZ contains 129 target IDs and their logits. [Checkpoint](https://huggingface.co/commaai/commavq-gpt2m/tree/bda53e06e6d4cb0e5deaeb2ac62a6875ae3f52a6) · [Upstream model code](https://github.com/commaai/commavq/tree/623a27f85689de4db3822cc81654cdf4db1b3da0)

```sh
bash tianyi/models/commavq_gpt2m/run.sh --frames /outputs/front/{00..19}.jpg --output /outputs/next-frame.npz
python3 evaluation/nuscenes_commavq/evaluate.py --model commavq_gpt2m
```

One A100 scored all 429 windows from the two nuScenes mini validation scenes. Mean next-frame negative log-likelihood was **2.248759 nats/token** over 55,341 tokens. [Dataset and historical preprocessing](../../../evaluation/nuscenes_commavq/README.md)
