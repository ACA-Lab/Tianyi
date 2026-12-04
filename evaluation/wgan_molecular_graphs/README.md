# Molecular graph validity

```bash
bash scripts/run_a100.sh a100-cu124-tensorflow220 python -m evaluation.wgan_molecular_graphs.evaluate \
    --output-dir /outputs/wgan_molecular_graphs
```

The unconditional generator takes 1,000 deterministic standard-normal latent vectors, sampled with seed 1008 and rendered in batches of 128. The evaluation uses no QM9 rows. A graph contributes to validity when RDKit sanitizes it and it has at least one bond. The A100 report recorded 786 valid graphs out of 1,000, with 562 distinct canonical SMILES among the valid graphs. The evaluator also accepts `--graphs` to score saved generated graphs. [Protocol](protocol.json)
