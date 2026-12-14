"""Training-only navigation reversal for the Echo pass."""

import torch


def reverse_command(command, mode):
    """Return the reverse one-hot command in the selected experiment convention."""
    if mode == "archive":
        # Keep the saved experiment's flip and extra axis exactly as implemented.
        return torch.flip(command, dims=[-1]).unsqueeze(1)
    if mode != "paper":
        raise ValueError("echo_mode must be paper or archive")
    if command.shape[-1] != 3 or command.numel() != 3:
        raise ValueError("Expected one [right, left, straight] command per GPU")
    flat = command.reshape(1, 3)
    return flat[:, [1, 0, 2]]
