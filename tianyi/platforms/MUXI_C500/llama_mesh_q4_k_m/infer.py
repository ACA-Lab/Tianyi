"""Rank two continuations with LLaMA-Mesh Q4_K_M on MetaX C500."""

from functools import partial

from tianyi.models.llama_mesh_q4_k_m.infer import main
from tianyi.models.llama_mesh_q4_k_m.infer import rank as rank_choices

rank = partial(rank_choices, executable="/opt/tianyi/llama-metax/llama-perplexity")

if __name__ == "__main__":
    main(rank, __doc__)
