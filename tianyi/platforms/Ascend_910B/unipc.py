from torch.linalg import solve


def solve_unipc(matrix, rhs, **kwargs):
    # UniPC solves systems of at most three equations on each correction step.
    if matrix.device.type == "npu":
        return solve(matrix.cpu(), rhs.cpu(), **kwargs).to(matrix.device)
    return solve(matrix, rhs, **kwargs)
