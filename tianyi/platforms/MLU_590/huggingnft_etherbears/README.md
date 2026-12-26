# HuggingNFT EtherBears on MLU590

EtherBears uses a Lightweight GAN to generate 256 × 256 bear avatars from 256-dimensional noise. The MLU590 launcher loads the published FP32 generator. [Checkpoint](https://huggingface.co/huggingnft/etherbears/tree/37ef575333a144ad86a35e019010a6e11a91fccf)

```bash
bash tianyi/platforms/MLU_590/huggingnft_etherbears/run.sh --seed 42 --count 1 --output-dir /outputs/huggingnft_etherbears
```

```bash
python3 evaluation/nouns/evaluate_MLU590.py --model huggingnft_etherbears
```

The evaluation generates 10,000 images with batch size 32, then computes FID and KID against 49,859 frozen Nouns references. The archived FID was 126.2653 on MLU590 and 126.1984 on A100. [Reference data and scoring](../../../../evaluation/nouns/README.md)
