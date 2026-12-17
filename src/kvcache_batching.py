from collections.abc import Sequence
import torch
from .util import norm_logits, sample
from .cache_views import dynamic_cache_from_views
from .probability_window import append_rows, select_rows, crop_rows
from .attention_backend import validate_attention_backend
from .speculative_sampling import sample_with_generator

class KVCacheModel_batching():
    def __init__(self, model: torch.nn.Module, temperature: float = 1, top_k: int = 0, top_p: float = 0,
                 *, attention_backend: str = 'sdpa_per_sequence', exact_top_k: bool = False) -> None:
        self._model = model
        self._temperature = temperature
        self._top_k = top_k
        self._top_p = top_p
        self._exact_top_k = bool(exact_top_k)

        # KV cache and prob history indexed by proc_id
        self._past_key_values = {}
        self._prob_history = {}
        self.vocab_size = None
        # Legacy direct callers may inspect full history; the serving engine
        # explicitly enables bounded windows for both execution backends.
        self.bounded_probabilities = False
        self._prob_start = {}
        self.attention_backend = validate_attention_backend(attention_backend)
        self._attention_workspace = None
        self.diagnostic_timer = None
        self.attention_calls = 0

    def store_probabilities(self, pid, rows, start, *, prefill=False):
        keep = max(0, start - 1) if self.bounded_probabilities else 0
        if prefill and self.bounded_probabilities:
            keep = start + rows.shape[1] - 1
        history, offset = append_rows(
            self._prob_history.get(pid), self._prob_start.get(pid, 0), rows, start, keep
        )
        self._prob_history[pid] = history
        self._prob_start[pid] = offset

    def probability_rows(self, pid, start, end):
        return select_rows(self._prob_history.get(pid), self._prob_start.get(pid, 0), start, end)

    def cached_length(self, proc_id) -> int:
        cache = self._past_key_values.get(proc_id)
        return 0 if cache is None else int(cache.get_seq_length())

    def reset(self, proc_id):
        self._past_key_values.pop(proc_id, None)
        self._prob_history.pop(proc_id, None)
        self._prob_start.pop(proc_id, None)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        gamma: int,
        proc_ids: list[int],
        pad_token_id,
        is_prefill,
        input_lens=None,
        sample_next: bool = True,
    ) -> list[torch.Tensor]:
        """Append each uncached suffix and return the input plus the next token."""
        if input_lens is None:
            input_lens = ((input_ids != pad_token_id).sum(dim=1).tolist() if is_prefill
                          else [input_ids.shape[1]] * len(proc_ids))
        residuals = []
        for row, length, pid in zip(input_ids, input_lens, proc_ids):
            if is_prefill:
                self.reset(pid)
                cached = 0
            else:
                cached = self._past_key_values[pid].get_seq_length()
            # Legacy generate callers can ask for a token at the cached boundary.
            start = min(cached, length - 1)
            residuals.append(row[start:length])
        next_tokens = self.forward_residuals(residuals, proc_ids, pad_token_id,
                                             [is_prefill] * len(proc_ids), sample_next)
        return [torch.cat((row[:length] if is_prefill else row, token.reshape(-1)))
                for row, length, token in zip(input_ids, input_lens, next_tokens)]

    @torch.no_grad()
    def rollback(self, proc_id, end_pos: int):
        cache = self._past_key_values.get(proc_id)
        if cache is not None:
            cache.crop(end_pos)
        self._prob_history[proc_id], self._prob_start[proc_id] = crop_rows(
            self._prob_history.get(proc_id), self._prob_start.get(proc_id, 0), end_pos,
            boundary_only=self.bounded_probabilities,
        )

    @torch.no_grad()
    def forward_new_tokens(
        self,
        input_ids: torch.Tensor,
        proc_ids: list[int],
        pad_token_id,
        input_lens=None,
        reset_pids=None,
        sample_next: bool = True,
    ):
        """Append full-prefix inputs, resetting the listed sessions first."""
        reset = set(reset_pids or ())
        lengths = input_lens if input_lens is not None else [
            int((row != pad_token_id).sum()) if pid in reset else row.numel()
            for row, pid in zip(input_ids, proc_ids)
        ]
        residuals = []
        for row, length, pid in zip(input_ids, lengths, proc_ids):
            if pid in reset:
                self.reset(pid)
                start = 0
            else:
                start = min(self._past_key_values[pid].get_seq_length(), length - 1)
            residuals.append(row[start:length])
        next_tokens = self.forward_residuals(residuals, proc_ids, pad_token_id,
                                             [pid in reset for pid in proc_ids], sample_next)
        continued = [i for i, pid in enumerate(proc_ids) if pid not in reset]
        if not continued:
            return []
        return [next_tokens[i] for i in continued], [residuals[i].numel() for i in continued]

    @torch.no_grad()
    def forward_residuals(
        self,
        residuals,
        proc_ids,
        pad_token_id,
        prefill_rows,
        sample_next: bool | Sequence[bool],
        *,
        generators: Sequence[torch.Generator | None] | None = None,
    ):
        """Run one padded forward with an independent prefix and query length per row."""
        if not residuals:
            return []
        if isinstance(sample_next, bool):
            sample_flags = [sample_next] * len(proc_ids)
        else:
            sample_flags = [bool(flag) for flag in sample_next]
            if len(sample_flags) != len(proc_ids):
                raise ValueError("sample_next must match proc_ids length")
        if generators is None:
            row_generators = [None] * len(proc_ids)
        else:
            row_generators = list(generators)
            if len(row_generators) != len(proc_ids):
                raise ValueError("generators must match proc_ids length")
        inputs = torch.nn.utils.rnn.pad_sequence(
            [row.reshape(-1) for row in residuals], batch_first=True, padding_value=pad_token_id)
        lengths = [row.numel() for row in residuals]
        caches = [self._past_key_values.get(pid) for pid in proc_ids]
        cached_lens = [int(cache.get_seq_length()) if cache is not None else 0 for cache in caches]
        max_cached = max(cached_lens)
        # Layout: [cached tokens, past padding | new tokens, query padding].
        device = inputs.device
        query_pos = torch.arange(inputs.size(1), device=device)
        mask = query_pos < torch.tensor(lengths, device=device)[:, None]
        cache_args = {}
        if max_cached:
            history = [cache.to_legacy_cache() if cache is not None else () for cache in caches]
            template = next(layers for layers in history if layers)
            batched_layers = []
            for layer, (key, value) in enumerate(template):
                keys = key.new_zeros((len(proc_ids), key.size(1), max_cached, key.size(-1)))
                values = value.new_zeros((len(proc_ids), value.size(1), max_cached, value.size(-1)))
                for i, cached in enumerate(cached_lens):
                    if cached:
                        old_key, old_value = history[i][layer]
                        keys[i:i + 1, :, :cached] = old_key
                        values[i:i + 1, :, :cached] = old_value
                batched_layers.append((keys, values))
            offsets = torch.tensor(cached_lens, device=device)[:, None]
            past_mask = torch.arange(max_cached, device=device) < offsets
            mask = torch.cat((past_mask, mask), dim=1)
            cache_args = dict(past_key_values=dynamic_cache_from_views(batched_layers),
                              position_ids=query_pos + offsets)

        output = self._model(inputs, attention_mask=mask.long(), use_cache=True, **cache_args)
        next_tokens = []
        for i, (pid, length, cached, prefill) in enumerate(zip(proc_ids, lengths, cached_lens, prefill_rows)):
            layers = []
            for key, value in output.past_key_values:
                new_key = key[i:i + 1, :, max_cached:max_cached + length]
                new_value = value[i:i + 1, :, max_cached:max_cached + length]
                if cached:
                    new_key = torch.cat((key[i:i + 1, :, :cached], new_key), dim=-2)
                    new_value = torch.cat((value[i:i + 1, :, :cached], new_value), dim=-2)
                else:
                    new_key, new_value = new_key.clone(), new_value.clone()
                layers.append((new_key, new_value))
            self._past_key_values[pid] = dynamic_cache_from_views(layers)
            first = length - 1 if prefill and self.bounded_probabilities else 0
            logits = output.logits[i, first:length, :self.vocab_size].float()
            probs = norm_logits(
                logits, self._temperature, self._top_k, self._top_p,
                exact_top_k=self._exact_top_k,
            )
            self.store_probabilities(pid, probs.unsqueeze(0), cached + first, prefill=prefill)
            last = probs[-1:]
            if sample_flags[i]:
                gen = row_generators[i]
                next_tok = sample_with_generator(last, generator=gen) if gen is not None else sample(last)
            else:
                next_tok = last.argmax(dim=-1, keepdim=True)
            next_tokens.append(next_tok)
        return next_tokens
