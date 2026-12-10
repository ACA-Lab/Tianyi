# Lynx Full

Generate a video from a reference portrait and prompt. The launcher downloads the Lynx adapter, Wan 2.1 base, face models, and safety classifiers. The default uses two A100s. Set `GPU_ID=0` to use one A100 with CPU offload.

Example inputs · [sample-request.jsonl](sample-request.jsonl) · [portrait.jpg](portrait.jpg)

```bash
GPU_ID=0,1 bash tianyi/models/lynx_full/run.sh --requests /workspace/tianyi/models/lynx_full/sample-request.jsonl
```

Each JSON line supplies `image`, `prompt`, `seed`, and `output`. The launcher generates 17 frames at 832×480 and 16 fps.

```bash
GPU_ID=0,1 python3 -m evaluation.lynx_identity.evaluate
```

[Author implementation](https://github.com/bytedance/lynx) · [Identity evaluation](../../../evaluation/lynx_identity/)
