"""Run FLUX.2 Klein 9B Blitz head swap on MetaX C500."""

from tianyi.models.bfs_head_swap.infer import run_head_swap
from tianyi.models.blitz_head_swap import infer
from tianyi.platforms.MUXI_C500.bfs_head_swap.infer import SERVER_ARGS


def load_workflow(config):
    config["server_args"].extend(SERVER_ARGS)
    return infer.load_workflow(config)


if __name__ == "__main__":
    run_head_swap(infer.HERE, __doc__, load_workflow=load_workflow)
