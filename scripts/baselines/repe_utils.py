import contextlib
from typing import Optional, Tuple

import torch


def load_repe_payload(path: str) -> dict:
    payload = torch.load(path, map_location="cpu")
    if "directions" not in payload:
        raise ValueError(f"Missing directions in {path}")
    return payload


def resolve_layers_module(model: torch.nn.Module):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "layers"):
        return model.layers
    raise ValueError("Could not locate model layers module.")


@contextlib.contextmanager
def repe_hook(
    model: torch.nn.Module,
    direction: torch.Tensor,
    layer: int,
    scale: float,
    apply_last_token_only: bool = True,
):
    layers = resolve_layers_module(model)
    if layer < 0 or layer >= len(layers):
        raise ValueError(f"Layer {layer} out of range (0-{len(layers)-1}).")
    direction = direction.detach()

    def hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if hidden is None:
            return output
        dir_local = direction.to(hidden.device, hidden.dtype)
        if apply_last_token_only:
            hidden = hidden.clone()
            hidden[:, -1, :] = hidden[:, -1, :] + scale * dir_local
        else:
            hidden = hidden + scale * dir_local
        if isinstance(output, tuple):
            return (hidden,) + output[1:]
        return hidden

    handle = layers[layer].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def select_direction(
    payload: dict,
    direction_idx: int,
    normalize: bool = True,
) -> Tuple[torch.Tensor, int]:
    directions = payload["directions"]
    if direction_idx < 0 or direction_idx >= directions.shape[0]:
        raise ValueError(
            f"direction_idx {direction_idx} out of range (0-{directions.shape[0]-1})."
        )
    direction = directions[direction_idx].clone()
    if normalize:
        direction = direction / direction.norm().clamp(min=1e-8)
    layer = payload.get("layer", None)
    return direction, layer
