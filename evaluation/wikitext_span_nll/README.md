# WikiText-103 span denoising

Take the first 100 raw test rows with at least eight T5 tokens after stripping whitespace. Keep up to 512 tokens per row. Mask 15% of tokens in spans with mean length three, using NumPy RandomState with seed 42 plus the zero-based sample position. Replace each span with its numbered sentinel. The target lists each sentinel and its removed tokens in order. Both sequences end with EOS. [Dataset revision](https://huggingface.co/datasets/Salesforce/wikitext/tree/3f68cd45302c7b4b532d933e71d9e6e54b1c7d5e/wikitext-103-raw-v1/test)

The primary score is the sum of teacher-forced negative log likelihoods divided by the total number of target tokens, including sentinels and EOS. Lower is better. The evaluator also writes each greedy reconstruction, token accuracy and the exponential of the mean loss.
