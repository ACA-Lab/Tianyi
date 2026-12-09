"""Run the FLUX.2 Klein 9B Blitz head swap on MLU590."""

from tianyi.models.blitz_head_swap.infer import HERE, load_workflow
from tianyi.platforms.MLU_590.bfs_head_swap.infer import run

if __name__ == "__main__":
    run(HERE, __doc__, load_workflow)
