# VidXTend

Continue eight input frames with eight generated frames on one A100.
The FP16 pipeline uses xFormers, 50 DDIM steps, guidance 7.5 and eta 1.
It downloads both the VidXTend model and its OpenCLIP encoder.
[Weights](https://huggingface.co/benjamin-paine/vidxtend/tree/f571250b56dac7f16606c28eb3735933f746dd52) · [Inference source](https://github.com/painebenjamin/vidxtend/tree/76b7dc6622855536baa1d9b049f63aa1b44e53d9)

```sh
bash tianyi/models/vidxtend/run.sh --frames /outputs/context/{001,002,003,004,005,006,007,008}.png \
  --prompt 'a cook prepares food items in a metal bowl' \
  --seed 42 --output-dir /outputs/continuation
```

[MSR-VTT continuation evaluation](../../../evaluation/msrvtt_vidxtend/)
