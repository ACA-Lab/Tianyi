# commaVQ GPT-2 Medium

Given 19 front-camera images and an observed 20th frame, the FP32 VQ encoder maps each image to 128 codes. The BF16 GPT returns the teacher-forced logits for the last frame, including its start token. The output NPZ contains 129 target IDs and their logits. [Checkpoint](https://huggingface.co/commaai/commavq-gpt2m/tree/bda53e06e6d4cb0e5deaeb2ac62a6875ae3f52a6) · [Upstream model code](https://github.com/commaai/commavq/tree/623a27f85689de4db3822cc81654cdf4db1b3da0)

Example inputs · [road-00.jpg](road-00.jpg) through [road-19.jpg](road-19.jpg)

The example uses a sequence of rendered road frames.

```sh
bash tianyi/models/commavq_gpt2m/run.sh --frames /workspace/tianyi/models/commavq_gpt2m/road-00.jpg /workspace/tianyi/models/commavq_gpt2m/road-01.jpg /workspace/tianyi/models/commavq_gpt2m/road-02.jpg /workspace/tianyi/models/commavq_gpt2m/road-03.jpg /workspace/tianyi/models/commavq_gpt2m/road-04.jpg /workspace/tianyi/models/commavq_gpt2m/road-05.jpg /workspace/tianyi/models/commavq_gpt2m/road-06.jpg /workspace/tianyi/models/commavq_gpt2m/road-07.jpg /workspace/tianyi/models/commavq_gpt2m/road-08.jpg /workspace/tianyi/models/commavq_gpt2m/road-09.jpg /workspace/tianyi/models/commavq_gpt2m/road-10.jpg /workspace/tianyi/models/commavq_gpt2m/road-11.jpg /workspace/tianyi/models/commavq_gpt2m/road-12.jpg /workspace/tianyi/models/commavq_gpt2m/road-13.jpg /workspace/tianyi/models/commavq_gpt2m/road-14.jpg /workspace/tianyi/models/commavq_gpt2m/road-15.jpg /workspace/tianyi/models/commavq_gpt2m/road-16.jpg /workspace/tianyi/models/commavq_gpt2m/road-17.jpg /workspace/tianyi/models/commavq_gpt2m/road-18.jpg /workspace/tianyi/models/commavq_gpt2m/road-19.jpg --output /outputs/next-frame.npz
python3 evaluation/nuscenes_commavq/evaluate.py --model commavq_gpt2m
```

One A100 scored all 429 windows from the two nuScenes mini validation scenes. Mean next-frame negative log-likelihood was **2.248759 nats/token** over 55,341 tokens. [Dataset and historical preprocessing](../../../evaluation/nuscenes_commavq/README.md)
