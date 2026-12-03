# Trinart Stable Diffusion CUDA successor

The indexed Trinart Stable Diffusion revision contains a model card that points to the newer releases. The A100 run used its TrinArt Characters 19.2M CUDA successor with the bundled FP16 VAE, PNDM, 50 steps, guidance 7.5, and CUDA seeds. The archived configuration specifies the negative prompt and 512 × 512 image size. [Indexed model card](https://huggingface.co/naclbit/trinart_stable_diffusion/tree/d3ecfe69d927901ac2ec48c9de61da01fec4b327) · [Tested checkpoint](https://huggingface.co/naclbit/trinart_characters_19.2m_stable_diffusion_v1/tree/8c75dc1b13814f23c5b42faee86dcd880767d26b)

```sh
bash tianyi/models/trinart_cuda_successor/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/trinart_cuda_successor/bench.png
python3 evaluation/geneval/evaluate.py --model trinart_cuda_successor
```

The archived GenEval run accepted 58 of 80 single-object images and 2 of 20 two-object images. The category mean was **0.4125**. [Evaluation](../../../evaluation/geneval)
