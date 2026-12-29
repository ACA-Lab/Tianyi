# OnlyFlow on Ascend 910B

[RAFT](https://pytorch.org/vision/stable/models/raft.html) extracts motion on CPU. One 910B generates 40 frames at 8 fps from the first frame, flow and prompt.

```sh
bash tianyi/platforms/Ascend_910B/onlyflow/run.sh --requests /workspace/tianyi/models/onlyflow/sample-request.jsonl
```

The runner fetches [OnlyFlow](https://huggingface.co/obvious-research/onlyflow), [AnimateDiff v3](https://huggingface.co/guoyww/animatediff-motion-adapter-v1-5-3), [IP-Adapter](https://huggingface.co/h94/IP-Adapter) and [SD 1.5](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5).

Score flow direction on the ten [VACE clips](../../../../evaluation/onlyflow_vace/) from [Hugging Face](https://huggingface.co/datasets/ali-vilab/VACE-Benchmark/tree/c70300e817d21c9fdb6bccddecadf8d57e02a0f3).

```sh
python3 -m evaluation.onlyflow_vace.evaluate_ascend910b
```
