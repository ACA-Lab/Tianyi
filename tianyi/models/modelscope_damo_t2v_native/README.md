# ModelScope DAMO Text-to-Video Synthesis

The native ModelScope 1.4.2 pipeline downloads the original UNet, VQGAN and OpenCLIP checkpoints. The authors publish the weights under CC BY-NC 4.0. [Model release and license](https://huggingface.co/ali-vilab/modelscope-damo-text-to-video-synthesis/tree/be1226886fc784c82239d75da687258d78cfd3bd) · [ModelScope 1.4.2](https://pypi.org/project/modelscope/1.4.2/)

The recorded A100 run used the native DDIM sampler with 50 steps, guidance 9, eta 0 and an empty negative prompt. ModelScope draws the initial noise on CPU, denoises under CUDA FP16 autocast and writes 16 frames at 256 × 256 and 8 fps with its OpenCV MPEG-4 writer. [Native model configuration](https://huggingface.co/ali-vilab/modelscope-damo-text-to-video-synthesis/blob/be1226886fc784c82239d75da687258d78cfd3bd/configuration.json)

```sh
bash tianyi/models/modelscope_damo_t2v_native/run.sh --prompt 'a red fox walking beside a mountain lake at sunrise' --seed 42 --output /outputs/modelscope_damo_t2v_native/fox.mp4
```

All 15 archived clips decoded successfully. The mean over 16 VBench dimensions was **0.633095**. Run the complete evaluation from the repository root. [Frozen prompts and scoring protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model modelscope_damo_t2v_native
```
