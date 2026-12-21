# SPDX-License-Identifier: Apache-2.0
"""Tests for NixlRelay paged KV transfer and CommEngine NIXL transport integration."""

from __future__ import annotations

import asyncio
import ctypes
from unittest.mock import Mock
from uuid import uuid4

import pytest
import torch

from sglang_omni.comm.data_ref import TransportKind
from sglang_omni.comm.engine import CommEngine
from sglang_omni.comm.kv_transfer import KVBufferRegion, KVPageDestination, KVPool
from sglang_omni.comm.router import CommRouter
from sglang_omni.proto import KVTransferPrepareMessage
from sglang_omni.relay.nixl import NIXL_AVAILABLE, NixlRelay, coalesce_page_runs


class FakeNixlAgent:
    """In-process deterministic NIXL agent backed by ctypes.memmove on host memory."""

    def __init__(
        self,
        name: str,
        *,
        xfer_state: str = "DONE",
        pending_polls: int = 0,
    ) -> None:
        self.name = name
        self.xfer_state = xfer_state
        self.pending_polls = pending_polls
        self.registered: dict[int, tuple[list[tuple[int, int, int, str]], str]] = {}
        self.deregistered: list[int] = []
        self.remote_agents: dict[bytes, str] = {}
        self.dlists: dict[int, list[tuple[int, int, int]]] = {}
        self.released_dlists: list[int] = []
        self.xfers: dict[int, dict[str, object]] = {}
        self.released_xfers: list[int] = []
        self.descriptor_counts: list[int] = []
        self.next_id = 1

    def alloc_id(self) -> int:
        handle = self.next_id
        self.next_id += 1
        return handle

    def get_agent_metadata(self) -> bytes:
        return f"meta:{self.name}".encode()

    def add_remote_agent(self, remote_meta: bytes) -> str:
        agent_name = remote_meta.decode()
        self.remote_agents[remote_meta] = agent_name
        return agent_name

    def register_memory(
        self, reg_list: list[tuple[int, int, int, str]], mem_type: str
    ) -> int:
        handle = self.alloc_id()
        self.registered[handle] = (list(reg_list), mem_type)
        return handle

    def deregister_memory(self, handle: int) -> None:
        self.deregistered.append(handle)
        self.registered.pop(handle, None)

    def get_xfer_descs(
        self, desc_list: list[tuple[int, int, int]], mem_type: str
    ) -> list[tuple[int, int, int]]:
        del mem_type
        return list(desc_list)

    def prep_xfer_dlist(
        self, agent_name: str, descs: list[tuple[int, int, int]]
    ) -> int:
        del agent_name
        handle = self.alloc_id()
        self.dlists[handle] = list(descs)
        return handle

    def release_dlist_handle(self, handle: int) -> None:
        self.released_dlists.append(handle)
        self.dlists.pop(handle, None)

    def make_prepped_xfer(
        self,
        op: str,
        local_handle: int,
        local_indices: object,
        remote_handle: int,
        remote_indices: object,
        notif_msg: bytes | None = None,
    ) -> int:
        del local_indices, remote_indices, notif_msg
        assert op == "READ"
        handle = self.alloc_id()
        local_descs = self.dlists[local_handle]
        remote_descs = self.dlists[remote_handle]
        self.descriptor_counts.append(len(local_descs))
        self.xfers[handle] = {
            "local_descs": local_descs,
            "remote_descs": remote_descs,
            "polls": 0,
        }
        return handle

    def transfer(self, xfer_handle: int) -> None:
        xfer = self.xfers[xfer_handle]
        if self.xfer_state == "DONE":
            for (dst_ptr, dst_len, _), (src_ptr, src_len, _) in zip(
                xfer["local_descs"], xfer["remote_descs"], strict=True
            ):
                assert dst_len == src_len
                ctypes.memmove(dst_ptr, src_ptr, dst_len)
        else:
            pass

    def check_xfer_state(self, xfer_handle: int) -> str:
        xfer = self.xfers[xfer_handle]
        polls = int(xfer["polls"])
        xfer["polls"] = polls + 1
        if polls < self.pending_polls:
            return "PROC"
        else:
            return self.xfer_state

    def release_xfer_handle(self, xfer_handle: int) -> None:
        self.released_xfers.append(xfer_handle)
        self.xfers.pop(xfer_handle, None)


class SimpleKVReceiver:
    def __init__(self, page_indices: tuple[int, ...]) -> None:
        self.page_indices = page_indices
        self.committed: list[str] = []
        self.aborted: list[tuple[str, BaseException]] = []

    def reserve(self, request: KVTransferPrepareMessage) -> KVPageDestination:
        return KVPageDestination(
            pool_id=request.target_pool_id,
            page_indices=self.page_indices,
        )

    def commit(
        self,
        request: KVTransferPrepareMessage,
        destination: KVPageDestination,
    ) -> None:
        del destination
        self.committed.append(request.request_id)

    def abort(
        self,
        request: KVTransferPrepareMessage,
        destination: KVPageDestination | None,
        error: BaseException,
    ) -> None:
        del destination
        self.aborted.append((request.request_id, error))


def make_host_pool(
    pool_id: str,
    *,
    num_pages: int = 8,
    fill_offset: int = 0,
) -> tuple[KVPool, torch.Tensor, torch.Tensor]:
    k_tensor = torch.arange(
        fill_offset, fill_offset + num_pages * 4, dtype=torch.int32
    ).reshape(num_pages, 4)
    v_tensor = (k_tensor * 10 + 1).contiguous()
    pool = KVPool(
        pool_id=pool_id,
        layout_id="paged-kv-v1",
        page_size=4,
        buffers=(
            KVBufferRegion(name="k_cache", tensor=k_tensor, bytes_per_page=16),
            KVBufferRegion(name="v_cache", tensor=v_tensor, bytes_per_page=16),
        ),
    )
    return pool, k_tensor, v_tensor


def test_coalesce_page_runs_merges_contiguous_pairs() -> None:
    assert coalesce_page_runs((), ()) == ()
    assert coalesce_page_runs((3,), (7,)) == ((3, 7, 1),)
    assert coalesce_page_runs((1, 2, 3, 6, 7), (4, 5, 6, 0, 1)) == (
        (1, 4, 3),
        (6, 0, 2),
    )
    # Source contiguous but destination non-contiguous must split runs.
    assert coalesce_page_runs((1, 2, 3), (4, 5, 9)) == ((1, 4, 2), (3, 9, 1))


def test_nixl_relay_paged_kv_transfer_coalesces_and_copies_exact_bytes() -> None:
    async def run() -> None:
        src_agent = FakeNixlAgent("prefill")
        dst_agent = FakeNixlAgent("decode")
        src_relay = NixlRelay(
            engine_id="prefill",
            slot_size_mb=1,
            credits=1,
            device="cpu",
            nixl_agent=src_agent,
        )
        dst_relay = NixlRelay(
            engine_id="decode",
            slot_size_mb=1,
            credits=1,
            device="cpu",
            nixl_agent=dst_agent,
        )
        try:
            src_pool, src_k, src_v = make_host_pool(
                "src_kv", num_pages=8, fill_offset=1
            )
            dst_pool, dst_k, dst_v = make_host_pool(
                "dst_kv", num_pages=8, fill_offset=0
            )
            dst_k.zero_()
            dst_v.zero_()

            # Idempotent registration: second call with identical pool does not re-register.
            src_relay.register_kv_pool(src_pool)
            reg_count_after_first = len(src_agent.registered)
            src_relay.register_kv_pool(src_pool)
            assert len(src_agent.registered) == reg_count_after_first

            dst_relay.register_kv_pool(dst_pool)
            dest_ref = dst_relay.prepare_kv_destination("dst_kv")
            assert dest_ref["pool_id"] == "dst_kv"

            # 4 pages forming 2 contiguous runs: (1,2,3)->(4,5,6) and (6)->(0).
            src_pages = (1, 2, 3, 6)
            dst_pages = (4, 5, 6, 0)
            put_op = await src_relay.put_kv_pages(
                source_pool_id="src_kv",
                source_page_indices=src_pages,
                destination_ref=dest_ref,
                transfer_id="xfer-1",
            )
            assert put_op.metadata is not None
            assert put_op.metadata["transfer_info"]["size"] == 4 * 16 * 2

            get_op = await dst_relay.get_kv_pages(
                put_op.metadata,
                destination_pool_id="dst_kv",
                source_page_indices=src_pages,
                destination_page_indices=dst_pages,
                transfer_id="xfer-1",
            )
            await get_op.wait_for_completion(timeout=5.0)
            put_op.mark_receiver_done()
            await put_op.wait_for_completion(timeout=5.0)

            # 2 contiguous runs x 2 buffers = 4 coalesced RDMA descriptors (instead of 8).
            assert dst_agent.descriptor_counts == [4]
            assert len(dst_agent.released_xfers) == 1
            assert len(dst_agent.released_dlists) == 2

            for src_idx, dst_idx in zip(src_pages, dst_pages, strict=True):
                assert torch.equal(dst_k[dst_idx], src_k[src_idx])
                assert torch.equal(dst_v[dst_idx], src_v[src_idx])
            # Untouched destination pages remain zero.
            assert torch.equal(dst_k[2], torch.zeros_like(dst_k[2]))
            assert torch.equal(dst_v[7], torch.zeros_like(dst_v[7]))
        finally:
            src_relay.close()
            dst_relay.close()
            assert len(src_agent.deregistered) == 2
            assert len(dst_agent.deregistered) == 2

    asyncio.run(run())


def test_nixl_relay_reregister_deregisters_previous_pool_and_handles_errors() -> None:
    async def run() -> None:
        agent = FakeNixlAgent("node", xfer_state="ERR")
        relay = NixlRelay(
            engine_id="node",
            slot_size_mb=1,
            credits=1,
            device="cpu",
            nixl_agent=agent,
        )
        try:
            pool_v1, _, _ = make_host_pool("kv", num_pages=4, fill_offset=1)
            pool_v2, _, _ = make_host_pool("kv", num_pages=4, fill_offset=100)
            relay.register_kv_pool(pool_v1)
            first_handle = relay.kv_pools["kv"].reg_handle
            relay.register_kv_pool(pool_v2)
            assert first_handle in agent.deregistered

            put_op = await relay.put_kv_pages(
                source_pool_id="kv",
                source_page_indices=(0, 1),
                transfer_id="xfer-err",
            )
            get_op = await relay.get_kv_pages(
                put_op.metadata,
                destination_pool_id="kv",
                source_page_indices=(0, 1),
                destination_page_indices=(2, 3),
                transfer_id="xfer-err",
            )
            with pytest.raises(RuntimeError, match="NIXL paged KV transfer failed"):
                await get_op.wait_for_completion(timeout=1.0)
            assert len(agent.released_xfers) == 1
            assert len(agent.released_dlists) == 2

            # PutOperation propagates receiver failure and enforces timeout.
            put_op.mark_receiver_failed(RuntimeError("decode failed"))
            with pytest.raises(RuntimeError, match="decode failed"):
                await put_op.wait_for_completion(timeout=1.0)

            timeout_put = await relay.put_kv_pages(
                source_pool_id="kv",
                source_page_indices=(0,),
                transfer_id="xfer-timeout",
            )
            with pytest.raises(TimeoutError, match="timed out"):
                await timeout_put.wait_for_completion(timeout=0.02)
        finally:
            relay.close()

    asyncio.run(run())


def test_nixl_kv_get_operation_enforces_timeout_and_releases_handles() -> None:
    async def run() -> None:
        agent = FakeNixlAgent("slow", xfer_state="PROC", pending_polls=10_000)
        relay = NixlRelay(
            engine_id="slow",
            slot_size_mb=1,
            credits=1,
            device="cpu",
            nixl_agent=agent,
        )
        try:
            pool, _, _ = make_host_pool("kv", num_pages=4)
            relay.register_kv_pool(pool)
            put_op = await relay.put_kv_pages(
                source_pool_id="kv",
                source_page_indices=(0,),
                transfer_id="xfer-slow",
            )
            get_op = await relay.get_kv_pages(
                put_op.metadata,
                destination_pool_id="kv",
                source_page_indices=(0,),
                destination_page_indices=(1,),
                transfer_id="xfer-slow",
            )
            with pytest.raises(TimeoutError, match="timed out"):
                await get_op.wait_for_completion(timeout=0.02)
            assert len(agent.released_xfers) == 1
            assert len(agent.released_dlists) == 2
        finally:
            relay.close()

    asyncio.run(run())


def test_comm_engine_end_to_end_paged_kv_transfer_over_nixl() -> None:
    async def run() -> None:
        prefill_relay = NixlRelay(
            engine_id="prefill",
            slot_size_mb=1,
            credits=1,
            device="cpu",
            nixl_agent=FakeNixlAgent("prefill"),
        )
        decode_relay = NixlRelay(
            engine_id="decode",
            slot_size_mb=1,
            credits=1,
            device="cpu",
            nixl_agent=FakeNixlAgent("decode"),
        )
        suffix = uuid4().hex
        endpoints = {
            "prefill": (f"inproc://nixl-prefill-{suffix}",),
            "decode": (f"inproc://nixl-decode-{suffix}",),
        }
        prefill = CommEngine(
            CommRouter(
                stage_name="prefill",
                gpu_id=None,
                same_process_targets=set(),
                gpu_stage_names=set(),
                remote_stage_names={"decode"},
                comm_config={"remote_transport": "nixl"},
                injected_relay=prefill_relay,
            ),
            rank_endpoints=endpoints,
            tp_rank=0,
            tp_size=1,
        )
        decode = CommEngine(
            CommRouter(
                stage_name="decode",
                gpu_id=None,
                same_process_targets=set(),
                gpu_stage_names=set(),
                remote_stage_names={"prefill"},
                comm_config={"remote_transport": "nixl"},
                injected_relay=decode_relay,
            ),
            rank_endpoints=endpoints,
            tp_rank=0,
            tp_size=1,
        )
        await prefill.start()
        await decode.start()
        try:
            src_pool, src_k, src_v = make_host_pool(
                "prefill_kv", num_pages=6, fill_offset=10
            )
            dst_pool, dst_k, dst_v = make_host_pool(
                "decode_kv", num_pages=6, fill_offset=0
            )
            dst_k.zero_()
            dst_v.zero_()
            prefill.register_kv_pool(src_pool)
            decode.register_kv_pool(dst_pool)
            receiver = SimpleKVReceiver((2, 3, 5))
            decode.register_kv_receiver("decode_kv", receiver)
            lease = Mock()

            data_ref = await prefill.send_kv_pages(
                request_id="req-nixl-1",
                transfer_id="xfer-nixl-1",
                source_pool_id="prefill_kv",
                source_page_indices=(0, 1, 4),
                target_pool_id="decode_kv",
                to_stage="decode",
                lease=lease,
            )
            assert data_ref.transport is TransportKind.NIXL
            assert receiver.committed == ["req-nixl-1"]
            assert receiver.aborted == []
            lease.release.assert_called_once_with()
            for src_idx, dst_idx in ((0, 2), (1, 3), (4, 5)):
                assert torch.equal(dst_k[dst_idx], src_k[src_idx])
                assert torch.equal(dst_v[dst_idx], src_v[src_idx])
        finally:
            await prefill.close()
            await decode.close()

    asyncio.run(run())


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_nixl_relay_cuda_kv_pool_registration_and_metadata() -> None:
    agent = FakeNixlAgent("cuda-nixl-test")
    relay = NixlRelay(
        engine_id="cuda-nixl-test",
        slot_size_mb=1,
        credits=1,
        device="cuda:0",
        nixl_agent=agent,
    )
    try:
        k_tensor = torch.arange(32, dtype=torch.float16, device="cuda:0").reshape(4, 8)
        v_tensor = (k_tensor + 1.0).contiguous()
        pool = KVPool(
            pool_id="cuda_kv",
            layout_id="paged-kv-v1",
            page_size=8,
            buffers=(
                KVBufferRegion(name="k", tensor=k_tensor, bytes_per_page=16),
                KVBufferRegion(name="v", tensor=v_tensor, bytes_per_page=16),
            ),
        )
        relay.register_kv_pool(pool)
        # Idempotent second registration on CUDA.
        reg_count = len(agent.registered)
        relay.register_kv_pool(pool)
        assert len(agent.registered) == reg_count

        dest_ref = relay.prepare_kv_destination("cuda_kv")
        assert dest_ref["mem_type"] == "VRAM"
        assert dest_ref["device_id"] == 0
        assert dest_ref["transfer_info"]["size"] == 128

        put_op = asyncio.run(
            relay.put_kv_pages(
                source_pool_id="cuda_kv",
                source_page_indices=(0, 2),
                destination_ref=dest_ref,
                transfer_id="cuda-xfer-1",
            )
        )
        assert put_op.metadata is not None
        assert put_op.metadata["mem_type"] == "VRAM"
        assert put_op.metadata["transfer_info"]["size"] == 64

        # CPU KV pool must be rejected on a CUDA NixlRelay.
        cpu_pool, _, _ = make_host_pool("cpu_kv", num_pages=2)
        with pytest.raises(ValueError, match="expected device type 'cuda'"):
            relay.register_kv_pool(cpu_pool)
    finally:
        relay.close()


@pytest.mark.accelerator
@pytest.mark.skipif(
    not (torch.cuda.is_available() and NIXL_AVAILABLE),
    reason="requires CUDA and nixl",
)
def test_nixl_relay_real_agent_cuda_kv_registration() -> None:
    try:
        relay = NixlRelay(
            engine_id="cuda-real-nixl",
            slot_size_mb=1,
            credits=1,
            device="cuda:0",
        )
    except Exception as exc:
        pytest.skip(f"NIXL backend unavailable in this environment: {exc}")
    try:
        k_tensor = torch.zeros((4, 8), dtype=torch.float16, device="cuda:0")
        pool = KVPool(
            pool_id="real_cuda_kv",
            layout_id="paged-kv-v1",
            page_size=8,
            buffers=(KVBufferRegion(name="k", tensor=k_tensor, bytes_per_page=16),),
        )
        relay.register_kv_pool(pool)
        dest_ref = relay.prepare_kv_destination("real_cuda_kv")
        assert dest_ref["mem_type"] == "VRAM"
    finally:
        relay.close()
