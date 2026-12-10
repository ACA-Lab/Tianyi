# VidXTend

Continue eight input frames with eight generated frames on one A100.
The FP16 pipeline uses xFormers, 50 DDIM steps, guidance 7.5 and eta 1.
It downloads both the VidXTend model and its OpenCLIP encoder.
[Weights](https://huggingface.co/benjamin-paine/vidxtend/tree/f571250b56dac7f16606c28eb3735933f746dd52) · [Inference source](https://github.com/painebenjamin/vidxtend/tree/76b7dc6622855536baa1d9b049f63aa1b44e53d9)

Example inputs · [context-001.png](context-001.png) · [context-002.png](context-002.png) · [context-003.png](context-003.png) · [context-004.png](context-004.png) · [context-005.png](context-005.png) · [context-006.png](context-006.png) · [context-007.png](context-007.png) · [context-008.png](context-008.png)

The eight consecutive context frames come from the same illustrated scene.

```sh
bash tianyi/models/vidxtend/run.sh --frames /workspace/tianyi/models/vidxtend/context-001.png /workspace/tianyi/models/vidxtend/context-002.png /workspace/tianyi/models/vidxtend/context-003.png /workspace/tianyi/models/vidxtend/context-004.png /workspace/tianyi/models/vidxtend/context-005.png /workspace/tianyi/models/vidxtend/context-006.png /workspace/tianyi/models/vidxtend/context-007.png /workspace/tianyi/models/vidxtend/context-008.png \
  --prompt "An illustrated character waves" \
  --seed 42 --output-dir /outputs/continuation
```

[MSR-VTT continuation evaluation](../../../evaluation/msrvtt_vidxtend/)
