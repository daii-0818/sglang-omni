# SPDX-License-Identifier: Apache-2.0
"""Tests for Haru batched CUDA-graph token and MeanFlow latent sampling."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from haru.config import HeadConfig
from haru.models.meanflow_head import MeanFlowHead
from haru.sampling import DryConfig, DryState, sample_token

from sglang_omni.models.haru.config import HaruSampling
from sglang_omni.models.haru.runner import HaruModelRunner, HaruSessionState
from sglang_omni.models.haru.sample_graph import (
    HaruSampleCudaGraphRunner,
    capture_batch_sizes,
    sample_step,
)

VOCAB_SIZE = 128
HIDDEN_SIZE = 64
LATENT_DIM = 16
FRAME_SAMPLES = 16
SAMPLE_RATE = 24_000
PAD_TOKEN_ID = 100
EOP_TOKEN_ID = 101
EOS_TOKEN_ID = 102


class DummyHaruModel(torch.nn.Module):
    def __init__(self, device: torch.device, dtype: torch.dtype) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            lm={"vocab_size": VOCAB_SIZE},
            hidden_size=HIDDEN_SIZE,
            latent_dim=LATENT_DIM,
            frame_samples=FRAME_SAMPLES,
            sample_rate=SAMPLE_RATE,
            pad_token_id=PAD_TOKEN_ID,
            eop_token_id=EOP_TOKEN_ID,
            eos_token_id=EOS_TOKEN_ID,
        )
        self.head = MeanFlowHead(
            HeadConfig(
                hidden_size=HIDDEN_SIZE,
                latent_dim=LATENT_DIM,
                num_layers=2,
                ffn_ratio=2.0,
                num_steps=2,
            )
        ).to(device=device, dtype=dtype)
        self.register_buffer(
            "stream_weight",
            torch.randn((2, HIDDEN_SIZE), device=device, dtype=torch.float32) * 0.1,
        )
        self.register_buffer(
            "latent_scale", torch.tensor(0.75, device=device, dtype=torch.float32)
        )
        self.register_buffer(
            "latent_bias", torch.tensor(-0.1, device=device, dtype=torch.float32)
        )
        self.device = device
        self.dtype = dtype

    def unscale_latents(self, latents: torch.Tensor) -> torch.Tensor:
        return latents.float() * self.latent_scale + self.latent_bias


class FakeCodec:
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        # Map latent [1, 1, D] deterministically to waveform [1, FRAME_SAMPLES].
        return latents[:, 0, :FRAME_SAMPLES].float().clamp(-0.9, 0.9)


class FakeDetokenizer:
    def push(self, token_id: int) -> str:
        return f"<{token_id}>"


def make_state(
    *,
    device: torch.device,
    seed: int,
    sampling: HaruSampling,
    previous_token: torch.Tensor | None = None,
    dry_history: list[int] | None = None,
) -> HaruSessionState:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    banned = {PAD_TOKEN_ID, EOP_TOKEN_ID, EOS_TOKEN_ID}
    dry_state = DryState(DryConfig(), banned) if sampling.dry else None
    if dry_state is not None and dry_history is not None:
        for token in dry_history:
            dry_state.update(token)
    else:
        pass
    return HaruSessionState(
        sampling=sampling,
        prompt=SimpleNamespace(),  # type: ignore[arg-type]
        codec=FakeCodec(),  # type: ignore[arg-type]
        generator=generator,
        detokenizer=FakeDetokenizer(),  # type: ignore[arg-type]
        dry_state=dry_state,
        previous_token=previous_token,
    )


def make_requests(states: list[HaruSessionState]) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(data=SimpleNamespace(state=state, frame=None))
        for state in states
    ]


def run_post_prefill(
    model: DummyHaruModel,
    logits_rows: torch.Tensor,
    hidden_rows: torch.Tensor,
    states: list[HaruSessionState],
    sample_graph_runner: HaruSampleCudaGraphRunner | None,
) -> tuple[torch.Tensor, list[SimpleNamespace]]:
    runner = object.__new__(HaruModelRunner)
    runner.model = model  # type: ignore[assignment]
    runner.sample_graph_runner = sample_graph_runner
    requests = make_requests(states)
    result = SimpleNamespace(
        logits_output=SimpleNamespace(
            next_token_logits=logits_rows.clone(),
            hidden_states=hidden_rows.clone(),
        ),
        next_token_ids=None,
    )
    with torch.no_grad():
        runner.post_prefill(result, None, None, requests)  # type: ignore[arg-type]
    return result.next_token_ids, requests


def test_capture_batch_sizes_covers_small_and_large_session_counts() -> None:
    assert capture_batch_sizes(0) == ()
    assert capture_batch_sizes(1) == (1,)
    assert capture_batch_sizes(4) == (1, 2, 3, 4)
    assert capture_batch_sizes(8) == (1, 2, 3, 4, 5, 6, 7, 8)
    assert capture_batch_sizes(16) == (1, 2, 3, 4, 5, 6, 7, 8, 12, 16)
    assert capture_batch_sizes(18) == (1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 18)


def test_sample_step_matches_reference_greedy_with_dry_eop_bias_and_speak_first() -> (
    None
):
    torch.manual_seed(7)
    device = torch.device("cpu")
    model = DummyHaruModel(device=device, dtype=torch.float32).eval()
    batch_size = 3
    logits_rows = torch.randn((batch_size, VOCAB_SIZE), dtype=torch.float32)
    hidden_rows = torch.randn((batch_size, HIDDEN_SIZE), dtype=torch.float32)

    samplings = [
        HaruSampling(temperature=0.0, eop_bias=2.5, speak_first=True, dry=True),
        HaruSampling(temperature=0.0, eop_bias=-1.0, speak_first=False, dry=True),
        HaruSampling(temperature=0.0, eop_bias=0.0, speak_first=True, dry=False),
    ]
    dry_histories = [[5, 6, 7, 5, 6], [10, 11, 10], None]
    prev_tokens = [None, torch.tensor([11]), torch.tensor([3])]

    states_ref = [
        make_state(
            device=device,
            seed=100 + idx,
            sampling=samplings[idx],
            previous_token=prev_tokens[idx],
            dry_history=dry_histories[idx],
        )
        for idx in range(batch_size)
    ]
    states_batched = [
        make_state(
            device=device,
            seed=100 + idx,
            sampling=samplings[idx],
            previous_token=prev_tokens[idx],
            dry_history=dry_histories[idx],
        )
        for idx in range(batch_size)
    ]

    ref_tokens, ref_requests = run_post_prefill(
        model, logits_rows, hidden_rows, states_ref, sample_graph_runner=None
    )

    # Exercise sample_step directly on CPU using the runner's RNG and staging helpers.
    runner = HaruSampleCudaGraphRunner(model, max_sessions=4)
    uniform_u, noise = runner.draw_rng_inputs(states_batched, device)
    runner.stage_metadata(states_batched, batch_size)
    with torch.no_grad():
        got_tokens, got_latents = sample_step(
            model,
            logits_rows,
            hidden_rows,
            noise,
            uniform_u,
            runner.host_dry_ids[:batch_size],
            runner.host_dry_penalties[:batch_size],
            runner.host_eop_bias[:batch_size],
            runner.host_ban_stream[:batch_size],
            runner.host_temperature[:batch_size],
            runner.host_top_k[:batch_size],
            runner.host_top_p[:batch_size],
            runner.host_guidance[:batch_size],
            stream_ids=runner.stream_ids,
            eop_index=runner.eop_index,
            banned_ids=runner.banned_ids,
            top_k_cap=runner.top_k_cap,
        )

    assert torch.equal(got_tokens, ref_tokens)
    ref_latents = torch.cat([state.previous_latent for state in states_ref], dim=0)
    torch.testing.assert_close(got_latents, ref_latents, rtol=1e-5, atol=1e-5)
    # Greedy sampling must not draw extra RNG values from state.generator.
    for state_ref, state_batched in zip(states_ref, states_batched, strict=True):
        assert torch.equal(
            state_ref.generator.get_state(), state_batched.generator.get_state()
        )


def test_sample_step_respects_top_k_and_top_p_support() -> None:
    torch.manual_seed(13)
    device = torch.device("cpu")
    model = DummyHaruModel(device=device, dtype=torch.float32).eval()
    runner = HaruSampleCudaGraphRunner(model, max_sessions=2)

    logits = torch.full((2, VOCAB_SIZE), -100.0, dtype=torch.float32)
    # Row 0: top_k=2 should only sample from {12, 19}.
    logits[0, 12] = 5.0
    logits[0, 19] = 4.5
    logits[0, 25] = 4.0
    # Row 1: top_p=0.5 should only sample from the dominant token 42 (prob ~ 0.99).
    logits[1, 42] = 10.0
    logits[1, 43] = 5.0
    hidden = torch.zeros((2, HIDDEN_SIZE), dtype=torch.float32)

    seen_row0: set[int] = set()
    seen_row1: set[int] = set()
    for step in range(40):
        states = [
            make_state(
                device=device,
                seed=200 + step,
                sampling=HaruSampling(temperature=0.8, top_k=2, top_p=1.0, dry=False),
            ),
            make_state(
                device=device,
                seed=400 + step,
                sampling=HaruSampling(temperature=1.0, top_k=10, top_p=0.5, dry=False),
            ),
        ]
        uniform_u, noise = runner.draw_rng_inputs(states, device)
        runner.stage_metadata(states, 2)
        with torch.no_grad():
            tokens, _ = sample_step(
                model,
                logits,
                hidden,
                noise,
                uniform_u,
                runner.host_dry_ids[:2],
                runner.host_dry_penalties[:2],
                runner.host_eop_bias[:2],
                runner.host_ban_stream[:2],
                runner.host_temperature[:2],
                runner.host_top_k[:2],
                runner.host_top_p[:2],
                runner.host_guidance[:2],
                stream_ids=runner.stream_ids,
                eop_index=runner.eop_index,
                banned_ids=runner.banned_ids,
                top_k_cap=runner.top_k_cap,
            )
        seen_row0.add(int(tokens[0]))
        seen_row1.add(int(tokens[1]))

    assert seen_row0 <= {12, 19} and len(seen_row0) == 2
    assert seen_row1 == {42}


def test_can_use_graph_falls_back_on_top_k_and_dry_overflow() -> None:
    device = torch.device("cpu")
    model = DummyHaruModel(device=device, dtype=torch.float32).eval()
    runner = HaruSampleCudaGraphRunner(
        model, max_sessions=2, top_k_cap=16, max_dry_entries=2
    )
    runner.graphs[1] = SimpleNamespace()  # type: ignore[assignment]
    runner.graphs[2] = SimpleNamespace()  # type: ignore[assignment]

    ok_state = make_state(
        device=device,
        seed=1,
        sampling=HaruSampling(temperature=0.7, top_k=16, dry=True),
    )
    assert runner.can_use_graph([ok_state])

    high_topk = make_state(
        device=device,
        seed=2,
        sampling=HaruSampling(temperature=0.7, top_k=32, dry=False),
    )
    assert not runner.can_use_graph([high_topk])

    # Greedy ignores top_k, so high top_k is still graph-eligible when temperature == 0.
    greedy_high_topk = make_state(
        device=device,
        seed=3,
        sampling=HaruSampling(temperature=0.0, top_k=100, dry=False),
    )
    assert runner.can_use_graph([greedy_high_topk])

    overflow_dry = make_state(
        device=device,
        seed=4,
        sampling=HaruSampling(temperature=0.0, dry=True),
    )
    assert overflow_dry.dry_state is not None
    overflow_dry.dry_state.penalties = {1: 1.0, 2: 1.5, 3: 2.0}
    assert not runner.can_use_graph([overflow_dry])

    # Exceeds max_sessions
    assert not runner.can_use_graph([ok_state, ok_state, ok_state])


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_haru_sample_cuda_graph_matches_eager_and_preserves_replay_isolation() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda:0")
    model = DummyHaruModel(device=device, dtype=torch.bfloat16).eval()
    graph_runner = HaruSampleCudaGraphRunner(model, max_sessions=4)
    graph_runner.capture()
    assert graph_runner.is_captured
    assert set(graph_runner.graphs) == {1, 2, 3, 4}

    saved_tokens: list[tuple[torch.Tensor, torch.Tensor]] = []
    saved_latents: list[tuple[torch.Tensor, torch.Tensor]] = []

    for step, batch_size in enumerate((1, 4, 2, 3, 1)):
        logits_rows = torch.randn(
            (batch_size, VOCAB_SIZE), device=device, dtype=torch.bfloat16
        )
        hidden_rows = torch.randn(
            (batch_size, HIDDEN_SIZE), device=device, dtype=torch.bfloat16
        )
        samplings = [
            HaruSampling(
                temperature=0.0,
                eop_bias=0.5 * idx,
                speak_first=(idx % 2 == 0),
                guidance_scale=1.0 + 0.2 * idx,
                dry=True,
            )
            for idx in range(batch_size)
        ]
        histories = [[4 + idx, 5 + idx, 4 + idx] for idx in range(batch_size)]
        prevs = [
            None if idx == 0 else torch.tensor([5 + idx], device=device)
            for idx in range(batch_size)
        ]
        states_ref = [
            make_state(
                device=device,
                seed=1000 + step * 10 + idx,
                sampling=samplings[idx],
                previous_token=prevs[idx],
                dry_history=histories[idx],
            )
            for idx in range(batch_size)
        ]
        states_graph = [
            make_state(
                device=device,
                seed=1000 + step * 10 + idx,
                sampling=samplings[idx],
                previous_token=prevs[idx],
                dry_history=histories[idx],
            )
            for idx in range(batch_size)
        ]

        ref_tokens, ref_reqs = run_post_prefill(
            model, logits_rows, hidden_rows, states_ref, sample_graph_runner=None
        )
        got_tokens, got_reqs = run_post_prefill(
            model,
            logits_rows,
            hidden_rows,
            states_graph,
            sample_graph_runner=graph_runner,
        )

        assert torch.equal(got_tokens, ref_tokens)
        for ref_req, got_req, s_ref, s_got in zip(
            ref_reqs, got_reqs, states_ref, states_graph, strict=True
        ):
            assert (
                got_req.data.frame.payload["text"] == ref_req.data.frame.payload["text"]
            )
            assert (
                got_req.data.frame.payload["pcm"] == ref_req.data.frame.payload["pcm"]
            )
            assert s_got.previous_token.shape == (1,)
            assert s_got.previous_latent.shape == (1, LATENT_DIM)
            assert torch.equal(s_got.previous_token, s_ref.previous_token)
            torch.testing.assert_close(
                s_got.previous_latent, s_ref.previous_latent, rtol=1e-3, atol=1e-3
            )
            assert s_got.dry_state.penalties == s_ref.dry_state.penalties
            saved_tokens.append((s_got.previous_token, s_ref.previous_token))
            saved_latents.append((s_got.previous_latent, s_ref.previous_latent))

    # Earlier returned tensors must stay intact after later replays of the same graph.
    for got_tok, ref_tok in saved_tokens:
        assert torch.equal(got_tok, ref_tok)
    for got_lat, ref_lat in saved_latents:
        torch.testing.assert_close(got_lat, ref_lat, rtol=1e-3, atol=1e-3)


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_haru_sample_cuda_graph_handles_padded_buckets_and_mixed_stochastic_batch() -> (
    None
):
    torch.manual_seed(99)
    device = torch.device("cuda:0")
    model = DummyHaruModel(device=device, dtype=torch.bfloat16).eval()
    # max_sessions=12 captures {1..8, 12}; batch_size=10 exercises padded bucket 12.
    graph_runner = HaruSampleCudaGraphRunner(model, max_sessions=12)
    graph_runner.capture()
    assert 12 in graph_runner.graphs and 10 not in graph_runner.graphs

    batch_size = 10
    logits_rows = torch.randn(
        (batch_size, VOCAB_SIZE), device=device, dtype=torch.bfloat16
    )
    hidden_rows = torch.randn(
        (batch_size, HIDDEN_SIZE), device=device, dtype=torch.bfloat16
    )
    states = [
        make_state(
            device=device,
            seed=500 + idx,
            sampling=HaruSampling(
                temperature=0.0 if idx % 2 == 0 else 0.7,
                top_k=10,
                top_p=0.9 if idx % 3 == 0 else 1.0,
                guidance_scale=1.5,
                dry=True,
            ),
        )
        for idx in range(batch_size)
    ]
    tokens, requests = run_post_prefill(
        model, logits_rows, hidden_rows, states, sample_graph_runner=graph_runner
    )
    assert tokens.shape == (batch_size,)
    assert all(0 <= int(tok) < VOCAB_SIZE for tok in tokens)
    assert all(req.data.frame is not None for req in requests)
    # Reference check: sample_token is used for greedy rows even inside mixed batches.
    for idx in range(0, batch_size, 2):
        logits = logits_rows[idx].float().clone()
        logits[[PAD_TOKEN_ID, EOP_TOKEN_ID]] = (
            hidden_rows[idx].float() @ model.stream_weight.T
        )
        expected = sample_token(logits.unsqueeze(0), temperature=0.0)
        assert int(tokens[idx]) == int(expected)
