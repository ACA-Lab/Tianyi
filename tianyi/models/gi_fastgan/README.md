# GI FastGAN

Run on one A100 with CUDA 12.4. The model writes 256 × 256 RGB images to the output directory and the raw fourth-channel masks to the adjacent `_masks` directory. The author’s generator and weights are fetched from Hugging Face. [Model source](https://huggingface.co/deepsynthbody/deepfake_gi_fastGAN)

```bash
tianyi/models/gi_fastgan/run.sh --seed 42 --output-dir outputs/gi_fastgan
```

```bash
python3 evaluation/clean_fid/evaluate.py --model gi_fastgan
```

The evaluation compares 100 generated RGB images with 29 CVC-ClinicDB frames, using the lowest frame ID from each sequence. The archived subset scores were FID 237.4235626950856 and KID 0.10482903821532752. CVC-ClinicDB is for research and educational use. [Original dataset](https://polyp.grand-challenge.org/CVCClinicDB/)
