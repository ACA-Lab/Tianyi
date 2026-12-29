# AnimeGen T2V on Ascend 910B

The runner downloads [AnimeGen](https://huggingface.co/aidealab/AnimeGen-T2V/tree/ea04305bca418d988e4924a92a1e8ff67cb29a68), [Wan2.2](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers/tree/5be7df9619b54f4e2667b2755bc6a756675b5cd7) and the [Lightning adapters](https://huggingface.co/lightx2v/Wan2.2-Lightning/tree/18bccf8884ec0a078eed79785eb4ef13ea16ce1e) from Hugging Face. The high-noise and low-noise adapters use scales of 2 and 1.

```bash
bash tianyi/platforms/Ascend_910B/animegen_t2v/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/example.mp4
```

Score the 15 [VBench prompts](../../../../evaluation/vbench_t2v/) across 16 dimensions on CPU.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model animegen_t2v
```
