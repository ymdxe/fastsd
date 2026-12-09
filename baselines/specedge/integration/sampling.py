"""Target logit selection for the adapted verifier only."""

import torch


def probabilities(logits, temperature, top_p, top_k):
    if temperature == 0:
        return torch.zeros_like(logits, dtype=torch.float32).scatter_(-1, logits.argmax(dim=-1, keepdim=True), 1)
    scores = logits.float() / temperature
    width = scores.shape[-1]
    if 0 < top_k < width:
        scores, indices = scores.topk(top_k, dim=-1)
    elif top_p < 1:
        scores, indices = scores.sort(descending=True, dim=-1)
    else:
        indices = None
    probabilities = scores.softmax(dim=-1)
    if top_p < 1:
        probabilities.masked_fill_(probabilities.cumsum(dim=-1) - probabilities >= top_p, 0)
    if indices is not None:
        probabilities = torch.zeros_like(logits, dtype=torch.float32).scatter_(-1, indices, probabilities)
    return probabilities / probabilities.sum(dim=-1, keepdim=True)


def select_tokens(logits, temperature, top_p, top_k):
    if temperature == 0:
        return logits.argmax(dim=-1)
    probs = probabilities(logits, temperature, top_p, top_k)
    return torch.multinomial(probs.reshape(-1, probs.size(-1)), 1).reshape(logits.shape[:-1])
