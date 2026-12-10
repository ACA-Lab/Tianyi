# Live-Avatar

Animate portraits from speech on four A100 GPUs. The launcher downloads Wan2.2
S2V and the Live-Avatar LoRA from Hugging Face. DiT and T5 use four-way FSDP,
with VAE decoding on the last rank. The archived run used a 720 × 400 size
request, 48 frames per chunk and four Euler steps.

[Author code](https://github.com/Alibaba-Quark/LiveAvatar/tree/c3c47d031d8bf3247428333c1fe610579c71a551) · [LoRA](https://huggingface.co/Quark-Vision/Live-Avatar/tree/92cdccd12a91e8a63767a7c821b7c75e51d5a172)

Example inputs · [sample-request.json](sample-request.json) · [portrait.jpg](portrait.jpg) · [sample-speech.wav](sample-speech.wav)

```sh
GPU_ID=0,1,2,3 bash tianyi/models/live_avatar/run.sh \
    --requests /workspace/tianyi/models/live_avatar/sample-request.json --output-dir /outputs/live_avatar
GPU_ID=0,1,2,3 python3 -m evaluation.live_avatar_syncnet.evaluate
```

The request file maps output IDs to `prompt`, `image`, `audio` and
`num_clip`. Use paths visible in the container.

The 2026 StreamEval evaluation uses seven avatar-performance cases with
matched speech and seeds 42–48. The MoChaBench SyncNet scorer uses tracks
of at least 10 frames for these short clips. All seven were scorable, with
mean confidence **5.691693** and mean distance **9.016857**. This is an
exploratory lip-sync score. SyncNet validity on the animated styles in
this subset remains unverified.

[StreamEval dataset · CC BY 4.0](https://huggingface.co/datasets/StreamEval/StreamEval/tree/9cde56a10e3a5b081bff07b5d634564c8c974cd3) · [MoChaBench](https://github.com/congwei1230/MoChaBench/tree/a4508a139a12dc6149964538c9e545563983c698)
