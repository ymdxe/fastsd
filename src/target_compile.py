"""Optional compilation of the tensor-only part of a varlen decoder layer."""
import torch


def configure_target_compile(mode, device):
    if mode == 'eager':
        return None
    if mode == 'torchair' and device.type == 'npu':
        import torchair

        backend = torchair.get_npu_backend()
    elif mode == 'inductor' and device.type == 'cuda':
        backend = 'inductor'
    else:
        raise ValueError(f'Target compile mode {mode} is unsupported on {device.type}')

    def run_mlp(mlp, states):
        return mlp(states)

    # Keep block ownership, collective scheduling and attention metadata eager.
    return torch.compile(run_mlp, backend=backend, dynamic=True, fullgraph=True)
