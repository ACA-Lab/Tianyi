# CogVideoX 1.5 5B SAT

Example input · [reference.jpg](reference.jpg)

```sh
tianyi/models/cogvideox15_5b_sat/run.sh --image /workspace/tianyi/models/cogvideox15_5b_sat/reference.jpg --prompt "A brown bear in the water with a fish in its mouth." --output /outputs/video.mp4
python3 -m evaluation.cogvideox15_sat_vbench.evaluate
```

The native SAT run used BF16, 50 denoising steps, guidance scale 6, and guidance exponent 5. It generated 20 decoded frames at 16 fps from six latent frames. The transformer and text encoder move to CPU before VAE decoding. [Author SAT code](https://github.com/zai-org/CogVideo/tree/7a1af7154511e0ce4e4be8d62faa8c5e5a3532d2/sat) · [Published weights](https://huggingface.co/zai-org/CogVideoX1.5-5B-SAT/tree/5b0363881e1546dcbf775739a5ef94790da383cd)

The 15-video VBench I2V run scored **0.7538312708824524** on a first-16-frame proxy. The evaluation stores the original 20-frame clips alongside the scoring copies. [VBench I2V dataset and dimensions](../../../evaluation/vbench_i2v/README.md)
