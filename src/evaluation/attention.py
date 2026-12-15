"""Extract self-attention weights from a trained PyTorch Transformer encoder."""
from __future__ import annotations


def extract_transformer_attention(model, inputs, lengths):
    """Return per-layer attention arrays (batch, heads, query, key).

    The existing TransformerEncoderLayer normally requests no attention weights.
    Temporary hooks enable them for a single evaluation pass and are always
    removed, leaving normal inference behavior unchanged.
    """
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Attention extraction requires PyTorch") from exc
    if not hasattr(model, "sequence") or not hasattr(model.sequence, "layers"):
        raise TypeError("Expected a trained Transformer sequence model")
    captured = []
    handles = []

    def request_weights(_module, args, kwargs):
        kwargs = dict(kwargs)
        kwargs["need_weights"] = True
        kwargs["average_attn_weights"] = False
        return args, kwargs

    def retain_weights(_module, _args, _kwargs, output):
        if isinstance(output, tuple) and len(output) > 1 and output[1] is not None:
            captured.append(output[1].detach().cpu())

    for layer in model.sequence.layers:
        attention = layer.self_attn
        handles.append(attention.register_forward_pre_hook(request_weights, with_kwargs=True))
        handles.append(attention.register_forward_hook(retain_weights, with_kwargs=True))
    try:
        model.eval()
        with torch.no_grad():
            model.encode(inputs, lengths)
    finally:
        for handle in handles:
            handle.remove()
    if not captured:
        raise RuntimeError("Transformer attention weights were not returned by the configured PyTorch runtime")
    return captured
