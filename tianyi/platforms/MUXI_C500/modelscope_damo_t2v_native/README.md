# ModelScope DAMO Text-to-Video Synthesis on MetaX C500

This ModelScope pipeline generates a short video from text. Both platforms download the original UNet, VQGAN and OpenCLIP weights and use the native DDIM sampler with 50 steps, guidance 9 and CPU noise. It writes 16 frames at 256 × 256 and 8 fps. The C500 adapter computes 47 UNet convolutions in FP32 with FP16 inputs and outputs. [Model release](https://huggingface.co/ali-vilab/modelscope-damo-text-to-video-synthesis/tree/be1226886fc784c82239d75da687258d78cfd3bd)

## Inference

Use the [shared C500 image](../../../../dockerfiles/README.md).

```sh
bash tianyi/platforms/MUXI_C500/modelscope_damo_t2v_native/run.sh --prompt 'a red fox walking beside a mountain lake at sunrise' --seed 42 --output /outputs/modelscope_damo_t2v_native/fox.mp4
```

## Evaluation

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model modelscope_damo_t2v_native
```

The same 16-dimension VBench scorer gave 0.637230 for the C500 videos and 0.633087 for the A100 videos over 15 prompts. The original A100 score was 0.633095. [VBench protocol](../../../../evaluation/vbench_t2v/README.md)
