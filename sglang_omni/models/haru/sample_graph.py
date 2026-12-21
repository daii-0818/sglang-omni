# SPDX-License-Identifier: Apache-2.0
"""Batched CUDA-graph sampling for Haru text tokens and MeanFlow audio latents."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol

import torch

from sglang_omni.platforms import current_platform
from sglang_omni.platforms.device_graph import ReplayableGraph, batch_capture

logger = logging.getLogger(__name__)

DEFAULT_SAMPLE_TOP_K_CAP = 64
DEFAULT_MAX_DRY_ENTRIES = 64
EXACT_CAPTURE_MAX_BATCH = 8
CAPTURE_BATCH_STEP = 4


class HaruSamplingParamsLike(Protocol):
    temperature: float
    top_k: int
    top_p: float
    guidance_scale: float
    speak_first: bool
    eop_bias: float


class HaruDryStateLike(Protocol):
    penalties: dict[int, float]


class HaruStateLike(Protocol):
    sampling: HaruSamplingParamsLike
    generator: torch.Generator
    dry_state: HaruDryStateLike | None
    previous_token: torch.Tensor | None


class HaruSampleModelLike(Protocol):
    config: object
    device: torch.device
    dtype: torch.dtype
    stream_weight: torch.Tensor
    head: object

    def unscale_latents(self, latents: torch.Tensor) -> torch.Tensor: ...


def capture_batch_sizes(max_sessions: int) -> tuple[int, ...]:
    """Return sorted captured batch sizes covering 1..max_sessions."""
    if max_sessions <= 0:
        return ()
    else:
        exact_limit = min(max_sessions, EXACT_CAPTURE_MAX_BATCH)
        sizes = set(range(1, exact_limit + 1))
        if max_sessions > exact_limit:
            sizes.update(
                range(
                    exact_limit + CAPTURE_BATCH_STEP,
                    max_sessions + 1,
                    CAPTURE_BATCH_STEP,
                )
            )
            sizes.add(max_sessions)
        else:
            pass
        return tuple(sorted(sizes))


def sample_step(
    model: HaruSampleModelLike,
    logits_rows: torch.Tensor,
    hidden_rows: torch.Tensor,
    noise: torch.Tensor,
    uniform_u: torch.Tensor,
    dry_token_ids: torch.Tensor,
    dry_penalties: torch.Tensor,
    eop_bias: torch.Tensor,
    ban_stream: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    guidance_scale: torch.Tensor,
    *,
    stream_ids: torch.Tensor,
    eop_index: torch.Tensor,
    banned_ids: torch.Tensor,
    top_k_cap: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-device batched Haru token sampling and MeanFlow latent generation."""
    logits = logits_rows.float()
    if dry_penalties.numel() > 0:
        logits = logits.scatter_add(1, dry_token_ids, -dry_penalties)
    else:
        pass
    stream_logits = hidden_rows.float() @ model.stream_weight.T
    logits.index_copy_(1, stream_ids, stream_logits)
    logits.index_add_(1, eop_index, eop_bias.unsqueeze(1))
    ban_mask = ban_stream.unsqueeze(1).expand(-1, banned_ids.shape[0])
    banned_values = logits.index_select(1, banned_ids)
    logits.index_copy_(
        1,
        banned_ids,
        torch.where(
            ban_mask,
            torch.full_like(banned_values, -torch.inf),
            banned_values,
        ),
    )

    greedy_tokens = logits.argmax(dim=-1)
    is_greedy = temperature <= 0.0
    safe_temperature = torch.where(is_greedy, torch.ones_like(temperature), temperature)
    scaled_logits = logits / safe_temperature.unsqueeze(1)
    k = min(top_k_cap, logits.shape[-1])
    top_values, top_indices = torch.topk(scaled_logits, k, dim=-1)
    ranks = torch.arange(k, device=logits.device).unsqueeze(0)
    clamped_top_k = top_k.clamp(min=1, max=k)
    top_values = torch.where(
        ranks < clamped_top_k.unsqueeze(1),
        top_values,
        torch.full_like(top_values, -torch.inf),
    )
    probs = torch.softmax(top_values, dim=-1)
    cumsum = probs.cumsum(dim=-1)
    use_top_p = (top_p > 0.0) & (top_p < 1.0)
    keep = (cumsum - probs) < top_p.unsqueeze(1)
    probs = torch.where(use_top_p.unsqueeze(1), probs * keep, probs)
    probs_sum = probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    cdf = probs.cumsum(dim=-1) / probs_sum
    choice = (cdf <= uniform_u).sum(dim=-1, keepdim=True).clamp(max=k - 1)
    sampled_tokens = top_indices.gather(-1, choice).squeeze(-1)
    tokens = torch.where(is_greedy, greedy_tokens, sampled_tokens)

    latents = model.unscale_latents(
        model.head.sample(hidden_rows, noise, guidance_scale)
    )
    return tokens, latents


@dataclass(kw_only=True)
class CapturedSampleGraph:
    graph: ReplayableGraph
    logits_rows: torch.Tensor
    hidden_rows: torch.Tensor
    noise: torch.Tensor
    uniform_u: torch.Tensor
    dry_token_ids: torch.Tensor
    dry_penalties: torch.Tensor
    eop_bias: torch.Tensor
    ban_stream: torch.Tensor
    temperature: torch.Tensor
    top_k: torch.Tensor
    top_p: torch.Tensor
    guidance_scale: torch.Tensor
    tokens: torch.Tensor
    latents: torch.Tensor


class HaruSampleCudaGraphRunner:
    """Capture and replay Haru batched sampling and MeanFlow head under CUDA graphs."""

    def __init__(
        self,
        model: HaruSampleModelLike,
        *,
        max_sessions: int,
        top_k_cap: int = DEFAULT_SAMPLE_TOP_K_CAP,
        max_dry_entries: int = DEFAULT_MAX_DRY_ENTRIES,
        warmup_iters: int = 2,
    ) -> None:
        self.model = model
        self.config = model.config
        self.device = model.device
        self.dtype = model.dtype
        self.vocab_size = int(self.config.lm["vocab_size"])
        self.hidden_size = int(self.config.hidden_size)
        self.latent_dim = int(self.config.latent_dim)
        self.max_sessions = max(int(max_sessions), 1)
        self.top_k_cap = min(max(int(top_k_cap), 1), self.vocab_size)
        self.max_dry_entries = max(int(max_dry_entries), 1)
        self.warmup_iters = max(int(warmup_iters), 1)

        stream_list = [self.config.pad_token_id, self.config.eop_token_id]
        banned_list = sorted(set(stream_list) | ({self.config.eos_token_id} - {None}))
        self.stream_ids = torch.tensor(
            stream_list, dtype=torch.long, device=self.device
        )
        self.eop_index = torch.tensor(
            [self.config.eop_token_id], dtype=torch.long, device=self.device
        )
        self.banned_ids = torch.tensor(
            banned_list, dtype=torch.long, device=self.device
        )

        self.batch_sizes = capture_batch_sizes(self.max_sessions)
        self.max_captured_batch = self.batch_sizes[-1] if self.batch_sizes else 0
        self.graphs: dict[int, CapturedSampleGraph] = {}

        pin = self.device.type == "cuda"
        self.host_dry_ids = torch.zeros(
            (self.max_captured_batch, self.max_dry_entries),
            dtype=torch.long,
            pin_memory=pin,
        )
        self.host_dry_penalties = torch.zeros(
            (self.max_captured_batch, self.max_dry_entries),
            dtype=torch.float32,
            pin_memory=pin,
        )
        self.host_eop_bias = torch.zeros(
            self.max_captured_batch, dtype=torch.float32, pin_memory=pin
        )
        self.host_ban_stream = torch.zeros(
            self.max_captured_batch, dtype=torch.bool, pin_memory=pin
        )
        self.host_temperature = torch.zeros(
            self.max_captured_batch, dtype=torch.float32, pin_memory=pin
        )
        self.host_top_k = torch.ones(
            self.max_captured_batch, dtype=torch.long, pin_memory=pin
        )
        self.host_top_p = torch.ones(
            self.max_captured_batch, dtype=torch.float32, pin_memory=pin
        )
        self.host_guidance = torch.ones(
            self.max_captured_batch, dtype=torch.float32, pin_memory=pin
        )
        self.tokens_host = torch.zeros(
            self.max_captured_batch, dtype=torch.long, pin_memory=pin
        )

    @property
    def is_captured(self) -> bool:
        return bool(self.graphs)

    def select_bucket(self, batch_size: int) -> int | None:
        for bucket in self.batch_sizes:
            if bucket >= batch_size and bucket in self.graphs:
                return bucket
            else:
                pass
        return None

    def can_use_graph(
        self,
        states: list[HaruStateLike],
        logits_rows: torch.Tensor | None = None,
        hidden_rows: torch.Tensor | None = None,
    ) -> bool:
        if not self.graphs or not states:
            return False
        else:
            pass
        if self.select_bucket(len(states)) is None:
            return False
        else:
            pass
        if logits_rows is not None and logits_rows.shape[-1] != self.vocab_size:
            return False
        else:
            pass
        if hidden_rows is not None and hidden_rows.shape[-1] != self.hidden_size:
            return False
        else:
            pass
        for state in states:
            sampling = state.sampling
            if sampling.temperature > 0.0 and (
                sampling.top_k <= 0 or sampling.top_k > self.top_k_cap
            ):
                return False
            else:
                pass
            if (
                state.dry_state is not None
                and len(state.dry_state.penalties) > self.max_dry_entries
            ):
                return False
            else:
                pass
        return True

    def capture(self) -> None:
        """Capture CUDA graphs for all configured batch sizes under torch.no_grad."""
        if not self.batch_sizes:
            return
        else:
            pass
        backend = current_platform.get_device_graph_backend(self.device)
        if backend is None:
            return
        else:
            pass

        # Haru runs under torch.no_grad (DynamicGradMode), not torch.inference_mode.
        with (
            torch.no_grad(),
            batch_capture(
                backend,
                device=self.device,
                thread_local_errors=True,
                freeze_gc=True,
            ) as capture_batch,
        ):
            flushed_allocator = False
            for batch_size in reversed(self.batch_sizes):
                logits_rows = torch.zeros(
                    (batch_size, self.vocab_size),
                    dtype=torch.float32,
                    device=self.device,
                )
                hidden_rows = torch.zeros(
                    (batch_size, self.hidden_size),
                    dtype=self.dtype,
                    device=self.device,
                )
                noise = torch.zeros(
                    (batch_size, self.latent_dim),
                    dtype=self.dtype,
                    device=self.device,
                )
                uniform_u = torch.full(
                    (batch_size, 1), 0.5, dtype=torch.float32, device=self.device
                )
                dry_token_ids = torch.zeros(
                    (batch_size, self.max_dry_entries),
                    dtype=torch.long,
                    device=self.device,
                )
                dry_penalties = torch.zeros(
                    (batch_size, self.max_dry_entries),
                    dtype=torch.float32,
                    device=self.device,
                )
                eop_bias = torch.zeros(
                    batch_size, dtype=torch.float32, device=self.device
                )
                ban_stream = torch.zeros(
                    batch_size, dtype=torch.bool, device=self.device
                )
                temperature = torch.full(
                    (batch_size,), 0.7, dtype=torch.float32, device=self.device
                )
                top_k = torch.full(
                    (batch_size,),
                    min(25, self.top_k_cap),
                    dtype=torch.long,
                    device=self.device,
                )
                top_p = torch.ones(batch_size, dtype=torch.float32, device=self.device)
                guidance_scale = torch.full(
                    (batch_size,), 1.5, dtype=torch.float32, device=self.device
                )

                for _ in range(self.warmup_iters):
                    sample_step(
                        self.model,
                        logits_rows,
                        hidden_rows,
                        noise,
                        uniform_u,
                        dry_token_ids,
                        dry_penalties,
                        eop_bias,
                        ban_stream,
                        temperature,
                        top_k,
                        top_p,
                        guidance_scale,
                        stream_ids=self.stream_ids,
                        eop_index=self.eop_index,
                        banned_ids=self.banned_ids,
                        top_k_cap=self.top_k_cap,
                    )

                if not flushed_allocator and not capture_batch.reclaim_memory:
                    capture_batch.flush_allocator()
                    flushed_allocator = True
                else:
                    pass

                with capture_batch.capture() as graph:
                    tokens, latents = sample_step(
                        self.model,
                        logits_rows,
                        hidden_rows,
                        noise,
                        uniform_u,
                        dry_token_ids,
                        dry_penalties,
                        eop_bias,
                        ban_stream,
                        temperature,
                        top_k,
                        top_p,
                        guidance_scale,
                        stream_ids=self.stream_ids,
                        eop_index=self.eop_index,
                        banned_ids=self.banned_ids,
                        top_k_cap=self.top_k_cap,
                    )

                self.graphs[batch_size] = CapturedSampleGraph(
                    graph=graph,
                    logits_rows=logits_rows,
                    hidden_rows=hidden_rows,
                    noise=noise,
                    uniform_u=uniform_u,
                    dry_token_ids=dry_token_ids,
                    dry_penalties=dry_penalties,
                    eop_bias=eop_bias,
                    ban_stream=ban_stream,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    guidance_scale=guidance_scale,
                    tokens=tokens,
                    latents=latents,
                )
        logger.info(
            "Captured %d Haru sample CUDA graphs for batch sizes %s",
            len(self.graphs),
            sorted(self.graphs),
        )

    def draw_rng_inputs(
        self, states: list[HaruStateLike], device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw per-session uniform and Gaussian noise preserving greedy RNG order."""
        uniform_rows: list[torch.Tensor] = []
        noise_rows: list[torch.Tensor] = []
        for state in states:
            if state.sampling.temperature > 0.0:
                uniform_rows.append(
                    torch.rand(
                        (1, 1),
                        device=device,
                        dtype=torch.float32,
                        generator=state.generator,
                    )
                )
            else:
                uniform_rows.append(
                    torch.zeros((1, 1), device=device, dtype=torch.float32)
                )
            noise_rows.append(
                torch.randn(
                    (1, self.latent_dim),
                    device=device,
                    dtype=self.dtype,
                    generator=state.generator,
                )
            )
        return torch.cat(uniform_rows, dim=0), torch.cat(noise_rows, dim=0)

    def stage_metadata(self, states: list[HaruStateLike], bucket: int) -> None:
        self.host_dry_ids[:bucket].zero_()
        self.host_dry_penalties[:bucket].zero_()
        self.host_eop_bias[:bucket].zero_()
        self.host_ban_stream[:bucket].zero_()
        self.host_temperature[:bucket].zero_()
        self.host_top_k[:bucket].fill_(1)
        self.host_top_p[:bucket].fill_(1.0)
        self.host_guidance[:bucket].fill_(1.0)

        for row, state in enumerate(states):
            sampling = state.sampling
            self.host_eop_bias[row] = float(sampling.eop_bias)
            self.host_ban_stream[row] = bool(
                state.previous_token is None and sampling.speak_first
            )
            self.host_temperature[row] = float(sampling.temperature)
            self.host_top_k[row] = int(sampling.top_k)
            self.host_top_p[row] = float(sampling.top_p)
            self.host_guidance[row] = float(sampling.guidance_scale)
            if state.dry_state is not None and state.dry_state.penalties:
                items = list(state.dry_state.penalties.items())
                count = len(items)
                self.host_dry_ids[row, :count] = torch.tensor(
                    [token_id for token_id, _ in items], dtype=torch.long
                )
                self.host_dry_penalties[row, :count] = torch.tensor(
                    [penalty for _, penalty in items], dtype=torch.float32
                )
            else:
                pass

    @torch.no_grad()
    def run(
        self,
        logits_rows: torch.Tensor,
        hidden_rows: torch.Tensor,
        states: list[HaruStateLike],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Replay a captured sample graph and return (tokens, latents, async tokens_host)."""
        batch_size = len(states)
        bucket = self.select_bucket(batch_size)
        assert bucket is not None
        captured = self.graphs[bucket]
        non_blocking = self.device.type == "cuda"

        uniform_u, noise = self.draw_rng_inputs(states, hidden_rows.device)
        self.stage_metadata(states, bucket)

        captured.logits_rows[:batch_size].copy_(logits_rows)
        captured.hidden_rows[:batch_size].copy_(hidden_rows)
        captured.noise[:batch_size].copy_(noise)
        captured.uniform_u[:batch_size].copy_(uniform_u)
        if batch_size < bucket:
            captured.logits_rows[batch_size:bucket].zero_()
            captured.hidden_rows[batch_size:bucket].zero_()
            captured.noise[batch_size:bucket].zero_()
            captured.uniform_u[batch_size:bucket].zero_()
        else:
            pass

        captured.dry_token_ids.copy_(
            self.host_dry_ids[:bucket], non_blocking=non_blocking
        )
        captured.dry_penalties.copy_(
            self.host_dry_penalties[:bucket], non_blocking=non_blocking
        )
        captured.eop_bias.copy_(self.host_eop_bias[:bucket], non_blocking=non_blocking)
        captured.ban_stream.copy_(
            self.host_ban_stream[:bucket], non_blocking=non_blocking
        )
        captured.temperature.copy_(
            self.host_temperature[:bucket], non_blocking=non_blocking
        )
        captured.top_k.copy_(self.host_top_k[:bucket], non_blocking=non_blocking)
        captured.top_p.copy_(self.host_top_p[:bucket], non_blocking=non_blocking)
        captured.guidance_scale.copy_(
            self.host_guidance[:bucket], non_blocking=non_blocking
        )

        captured.graph.replay()

        tokens = captured.tokens[:batch_size].clone()
        latents = captured.latents[:batch_size].clone()
        tokens_host = self.tokens_host[:batch_size]
        tokens_host.copy_(tokens, non_blocking=non_blocking)
        return tokens, latents, tokens_host


__all__ = [
    "CapturedSampleGraph",
    "DEFAULT_MAX_DRY_ENTRIES",
    "DEFAULT_SAMPLE_TOP_K_CAP",
    "HaruSampleCudaGraphRunner",
    "capture_batch_sizes",
    "sample_step",
]
