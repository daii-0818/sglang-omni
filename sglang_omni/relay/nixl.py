# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from sglang.srt.utils.aiter import pin_aiter_hip_runtime

from sglang_omni.comm.kv_transfer import KVPool

from .base import CreditAllocator, Relay, RelayOperation, register_relay

logger = logging.getLogger(__name__)

# ==========================================
# Dependency Check
# ==========================================
try:
    from nixl._api import nixl_agent as NixlAgent
    from nixl._api import nixl_agent_config

    NIXL_AVAILABLE = True
except ImportError as e:
    logger.error(f"Failed to import nixl: {e}. NixlRelay will not work.")
    NIXL_AVAILABLE = False


def coalesce_page_runs(
    source_page_indices: tuple[int, ...],
    destination_page_indices: tuple[int, ...],
) -> tuple[tuple[int, int, int], ...]:
    """Merge adjacent (src, dst) page pairs into contiguous (src_start, dst_start, length) runs."""
    if len(source_page_indices) != len(destination_page_indices):
        raise ValueError(
            "source_page_indices and destination_page_indices must have equal length"
        )
    else:
        pass
    if not source_page_indices:
        return ()
    else:
        pass
    runs: list[tuple[int, int, int]] = []
    run_src = source_page_indices[0]
    run_dst = destination_page_indices[0]
    run_len = 1
    for src_page, dst_page in zip(
        source_page_indices[1:], destination_page_indices[1:], strict=True
    ):
        if src_page == run_src + run_len and dst_page == run_dst + run_len:
            run_len += 1
        else:
            runs.append((run_src, run_dst, run_len))
            run_src = src_page
            run_dst = dst_page
            run_len = 1
    runs.append((run_src, run_dst, run_len))
    return tuple(runs)


@dataclass(frozen=True)
class RegisteredNixlKVPool:
    pool: KVPool
    device_id: int
    mem_type: str
    reg_handle: object
    buffer_signatures: tuple[tuple[str, int, int], ...]


class Connection:
    def __init__(
        self,
        engine_id: str,
        num_threads: int = 2,
        nixl_agent: object | None = None,
    ) -> None:
        self.name = engine_id
        if nixl_agent is not None:
            self.nixl = nixl_agent
        else:
            config = nixl_agent_config(num_threads=num_threads)
            pin_aiter_hip_runtime()
            self.nixl = NixlAgent(str(uuid.uuid4()), config)
        self.remote_agents: dict[str, str] = {}

    def get_agent_metadata(self) -> bytes:
        return self.nixl.get_agent_metadata()

    def ensure_remote_agent(
        self, remote_engine_id: str, remote_meta_bytes: bytes
    ) -> str:
        if remote_engine_id not in self.remote_agents:
            agent_name = self.nixl.add_remote_agent(remote_meta_bytes)
            self.remote_agents[remote_engine_id] = agent_name
        else:
            pass
        return self.remote_agents[remote_engine_id]


class NixlOperation(RelayOperation):
    """Base class for async operations."""

    def __init__(
        self, connection: Connection, metadata: dict[str, object] | None = None
    ) -> None:
        self.conn = connection
        self._metadata = metadata  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        self.completed = False

    @property
    def metadata(self) -> dict[str, object] | None:
        return (
            self._metadata
        )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken


class PutOperation(NixlOperation):
    """
    Handle for a Put operation.
    Waits for a notification from the receiver indicating they have finished reading.
    Releases the sender's credit upon completion.
    """

    def __init__(
        self,
        connection: Connection,
        metadata: dict[str, object],
        expected_notification: bytes,
        on_completion_cb: Callable[[], None],
    ) -> None:
        super().__init__(connection, metadata)
        self.expected_notification = expected_notification
        self.on_completion_cb = on_completion_cb

    async def wait_for_completion(self, timeout: float = 30.0) -> None:
        if self.completed:
            return
        else:
            pass

        start = time.time()
        try:
            while True:
                notifs = self.conn.nixl.get_new_notifs()
                found = False
                for msgs in notifs.values():
                    if self.expected_notification in msgs:
                        found = True
                        break
                    else:
                        pass

                if found:
                    break
                else:
                    pass

                if time.time() - start > timeout:
                    raise TimeoutError(
                        f"PutOperation timed out waiting for {self.expected_notification}"
                    )
                else:
                    pass

                # Non-blocking wait
                await asyncio.sleep(0.0001)
        finally:
            # Regardless of success or timeout, we mark complete.
            # In a real system, you might want distinct handling for timeout vs success.
            self.completed = True
            # Release the credit so new puts can happen
            self.on_completion_cb()


class GetOperation(NixlOperation):
    """
    Handle for a Get operation.
    Waits for the RDMA transfer handle to complete.
    Upon completion, copies data from Pool to Dest Tensor, then releases local credit.
    """

    def __init__(
        self,
        connection: Connection,
        handle: int,
        src_pool_tensor: torch.Tensor,
        dest_tensor: torch.Tensor,
        copy_size: int,
        on_completion_cb: Callable[[], None],
    ) -> None:
        super().__init__(
            connection, metadata=None
        )  # Get usually doesn't return metadata
        self.handle = handle
        self.src_pool_tensor = src_pool_tensor
        self.dest_tensor = dest_tensor
        self.copy_size = copy_size
        self.on_completion_cb = on_completion_cb

    async def wait_for_completion(self, timeout: float = 30.0) -> None:
        if self.completed:
            return
        else:
            pass

        deadline = time.monotonic() + timeout
        try:
            # 1. Wait for RDMA Transfer
            while True:
                state = self.conn.nixl.check_xfer_state(self.handle)
                if state == "DONE":
                    break
                elif state != "PROC":
                    raise RuntimeError(f"Transfer failed with state: {state}")
                else:
                    pass
                if time.monotonic() > deadline:
                    raise TimeoutError("NIXL GetOperation timed out")
                else:
                    pass

                await asyncio.sleep(0.00001)

            # 2. Cleanup Handle
            self.conn.nixl.release_xfer_handle(self.handle)
            self.handle = None

            # 3. Perform Copy (Pool -> Dest)
            # This ensures data is valid before the user gets control back
            # Note: This is a GPU-GPU copy (fast), but conceptually blocking the stream.
            src_view = self.src_pool_tensor[: self.copy_size]
            dest_view = self.dest_tensor.view(torch.uint8).reshape(-1)
            dest_view.copy_(src_view)

        finally:
            if self.handle is not None:
                with suppress(Exception):
                    self.conn.nixl.release_xfer_handle(self.handle)
                self.handle = None
            else:
                pass
            self.completed = True
            # 4. Release Local Credit (Buffer is now free)
            self.on_completion_cb()


class NixlKvPutOperation(NixlOperation):
    """Sender-side paged KV transfer handle resolved by CommEngine terminal ACK."""

    def __init__(
        self,
        connection: Connection,
        metadata: dict[str, object],
        transfer_id: str | None = None,
    ) -> None:
        super().__init__(connection, metadata)
        self.transfer_id = transfer_id
        self.ack_event = asyncio.Event()
        self.receiver_error: BaseException | None = None
        self.cancelled_error: BaseException | None = None

    def mark_receiver_done(self) -> None:
        if self.completed:
            return
        else:
            pass
        self.completed = True
        self.ack_event.set()

    def mark_receiver_failed(self, exc: BaseException) -> None:
        if self.completed:
            return
        else:
            pass
        self.receiver_error = exc
        self.completed = True
        self.ack_event.set()

    def record_sender_cancellation(self, error: BaseException) -> None:
        if self.cancelled_error is None:
            self.cancelled_error = error
        else:
            pass

    async def wait_for_completion(self, timeout: float = 30.0) -> None:
        if not self.ack_event.is_set():
            try:
                await asyncio.wait_for(self.ack_event.wait(), timeout=timeout)
            except asyncio.TimeoutError as exc:
                raise TimeoutError(
                    f"NixlKvPutOperation timed out waiting for receiver ack "
                    f"({self.transfer_id})"
                ) from exc
        else:
            pass
        if self.receiver_error is not None:
            raise self.receiver_error
        else:
            pass


class NixlKvGetOperation(NixlOperation):
    """Receiver-side batched RDMA READ handle for paged KV transfer."""

    def __init__(
        self,
        connection: Connection,
        handle: object,
        local_handle: object,
        remote_handle: object,
    ) -> None:
        super().__init__(connection, metadata=None)
        self.handle = handle
        self.local_handle = local_handle
        self.remote_handle = remote_handle

    async def wait_for_completion(self, timeout: float = 30.0) -> None:
        if self.completed:
            return
        else:
            pass

        deadline = time.monotonic() + timeout
        try:
            while True:
                state = self.conn.nixl.check_xfer_state(self.handle)
                if state == "DONE":
                    break
                elif state != "PROC":
                    raise RuntimeError(f"NIXL paged KV transfer failed: {state}")
                else:
                    pass
                if time.monotonic() > deadline:
                    raise TimeoutError("NIXL paged KV transfer timed out")
                else:
                    pass
                await asyncio.sleep(0.00001)
        finally:
            if self.handle is not None:
                with suppress(Exception):
                    self.conn.nixl.release_xfer_handle(self.handle)
                self.handle = None
            else:
                pass
            release_dlist = getattr(self.conn.nixl, "release_dlist_handle", None)
            if release_dlist is not None:
                if self.local_handle is not None:
                    with suppress(Exception):
                        release_dlist(self.local_handle)
                    self.local_handle = None
                else:
                    pass
                if self.remote_handle is not None:
                    with suppress(Exception):
                        release_dlist(self.remote_handle)
                    self.remote_handle = None
                else:
                    pass
            else:
                pass
            self.completed = True


# ==========================================
# NixlRelay (Async Only)
# ==========================================


@register_relay("nixl")
class NixlRelay(Relay):
    def __init__(
        self,
        engine_id: str,
        slot_size_mb: int = 64,
        credits: int = 2,
        device: str = "cuda",
        nixl_agent: object | None = None,
    ) -> None:
        self.engine_id = engine_id
        self.device = device
        self.has_nixl_agent = nixl_agent is not None or NIXL_AVAILABLE
        self.connection = Connection(engine_id, nixl_agent=nixl_agent)

        # 1. Parse Device ID
        self.device_id = 0
        if "cuda" in device and ":" in device:
            try:
                self.device_id = int(device.split(":")[1])
            except ValueError:
                self.device_id = 0
        else:
            pass

        # 2. Initialize memory pool
        slot_bytes = slot_size_mb * 1024 * 1024
        total_pool_bytes = slot_bytes * credits

        self.pool_tensor = torch.zeros(
            total_pool_bytes, dtype=torch.uint8, device=device
        )
        self.pool_ptr = self.pool_tensor.data_ptr()

        self.allocator = CreditAllocator(
            credits=credits, slot_size=slot_bytes, base_ptr=self.pool_ptr
        )
        self.kv_pools: dict[str, RegisteredNixlKVPool] = {}

        # 3. Register memory pool
        logger.info(
            f"[{engine_id}] Registering Pool ({total_pool_bytes / 1024**2:.2f} MB) on {device}..."
        )
        if self.has_nixl_agent:
            mem_type = "VRAM" if "cuda" in device else "DRAM"
            reg_list = [(self.pool_ptr, total_pool_bytes, self.device_id, mem_type)]
            self.pool_handle = self.connection.nixl.register_memory(reg_list, mem_type)
        else:
            self.pool_handle = 1

    def kv_pool_signatures(self, pool: KVPool) -> tuple[tuple[str, int, int], ...]:
        return tuple(
            (
                buffer.name,
                buffer.byte_view().data_ptr(),
                buffer.byte_view().numel(),
            )
            for buffer in pool.buffers
        )

    def register_kv_pool(self, pool: KVPool) -> None:
        """Register long-lived KV pool buffers once with NIXL (idempotent)."""
        expected_type = "cuda" if "cuda" in self.device else "cpu"
        if pool.device.type != expected_type:
            raise ValueError(
                f"KV pool {pool.pool_id!r} lives on {pool.device}, "
                f"expected device type {expected_type!r}"
            )
        else:
            pass
        pool_device_id = (
            0
            if pool.device.type != "cuda"
            else (0 if pool.device.index is None else int(pool.device.index))
        )
        if pool.device.type == "cuda" and pool_device_id != self.device_id:
            raise ValueError(
                f"KV pool {pool.pool_id!r} lives on cuda:{pool_device_id}, "
                f"expected cuda:{self.device_id}"
            )
        else:
            pass

        signatures = self.kv_pool_signatures(pool)
        existing = self.kv_pools.get(pool.pool_id)
        if existing is not None:
            if existing.buffer_signatures == signatures:
                return
            else:
                if self.has_nixl_agent and existing.reg_handle is not None:
                    with suppress(Exception):
                        self.connection.nixl.deregister_memory(existing.reg_handle)
                else:
                    pass
        else:
            pass

        mem_type = "VRAM" if pool.device.type == "cuda" else "DRAM"
        reg_list = [
            (ptr, nbytes, pool_device_id, mem_type) for _, ptr, nbytes in signatures
        ]
        if self.has_nixl_agent:
            reg_handle = self.connection.nixl.register_memory(reg_list, mem_type)
        else:
            reg_handle = None
        self.kv_pools[pool.pool_id] = RegisteredNixlKVPool(
            pool=pool,
            device_id=pool_device_id,
            mem_type=mem_type,
            reg_handle=reg_handle,
            buffer_signatures=signatures,
        )

    def prepare_kv_destination(self, destination_pool_id: str) -> dict[str, object]:
        """Return serializable metadata describing a registered KV destination pool."""
        registered = self.kv_pools.get(destination_pool_id)
        if registered is None:
            raise KeyError(
                f"destination KV pool {destination_pool_id!r} is not registered"
            )
        else:
            pass
        total_bytes = sum(nbytes for _, _, nbytes in registered.buffer_signatures)
        return {
            "engine_id": self.engine_id,
            "agent_meta": self.connection.get_agent_metadata(),
            "pool_id": destination_pool_id,
            "mem_type": registered.mem_type,
            "device_id": registered.device_id,
            "transfer_info": {"size": total_bytes},
        }

    async def put_kv_pages(
        self,
        *,
        source_pool_id: str,
        source_page_indices: tuple[int, ...],
        destination_ref: Mapping[str, object] | None = None,
        transfer_id: str | None = None,
    ) -> NixlKvPutOperation:
        """Expose registered source KV pages for one-sided NIXL RDMA READ."""
        del destination_ref
        registered = self.kv_pools.get(source_pool_id)
        if registered is None:
            raise KeyError(f"source KV pool {source_pool_id!r} is not registered")
        else:
            pass
        registered.pool.validate_page_indices(source_page_indices)
        if registered.pool.device.type == "cuda":
            torch.cuda.current_stream(registered.pool.device).synchronize()
        else:
            pass

        num_pages = len(source_page_indices)
        total_bytes = sum(
            buffer.bytes_per_page * num_pages for buffer in registered.pool.buffers
        )
        buffers_meta = [
            {
                "name": buffer.name,
                "ptr": buffer.byte_view().data_ptr(),
                "bytes_per_page": buffer.bytes_per_page,
                "page_count": buffer.page_count,
            }
            for buffer in registered.pool.buffers
        ]
        payload: dict[str, object] = {
            "engine_id": self.engine_id,
            "agent_meta": self.connection.get_agent_metadata(),
            "mem_type": registered.mem_type,
            "device_id": registered.device_id,
            "source_pool_id": source_pool_id,
            "buffers": buffers_meta,
            "transfer_info": {
                "size": total_bytes,
                "num_pages": num_pages,
            },
        }
        return NixlKvPutOperation(
            connection=self.connection,
            metadata=payload,
            transfer_id=transfer_id,
        )

    async def get_kv_pages(
        self,
        metadata: Mapping[str, object],
        *,
        destination_pool_id: str,
        source_page_indices: tuple[int, ...],
        destination_page_indices: tuple[int, ...],
        request_id: str | None = None,
        transfer_id: str | None = None,
    ) -> NixlKvGetOperation:
        """Read remote KV pages into a registered destination pool via batched NIXL READ."""
        del request_id, transfer_id
        registered = self.kv_pools.get(destination_pool_id)
        if registered is None:
            raise KeyError(
                f"destination KV pool {destination_pool_id!r} is not registered"
            )
        else:
            pass
        if len(source_page_indices) != len(destination_page_indices):
            raise ValueError(
                "source_page_indices and destination_page_indices must have equal length"
            )
        else:
            pass
        registered.pool.validate_page_indices(destination_page_indices)

        remote_engine_id = str(metadata["engine_id"])
        remote_agent_meta = metadata["agent_meta"]
        remote_mem_type = str(metadata.get("mem_type", registered.mem_type))
        remote_device_id = int(metadata.get("device_id", 0))
        remote_buffers = metadata["buffers"]
        if len(remote_buffers) != len(registered.pool.buffers):
            raise ValueError(
                "source and destination KV pool buffer counts do not match"
            )
        else:
            pass

        runs = coalesce_page_runs(source_page_indices, destination_page_indices)
        local_desc_tuples: list[tuple[int, int, int]] = []
        remote_desc_tuples: list[tuple[int, int, int]] = []

        for local_buf, remote_buf in zip(
            registered.pool.buffers, remote_buffers, strict=True
        ):
            if (
                remote_buf["name"] != local_buf.name
                or int(remote_buf["bytes_per_page"]) != local_buf.bytes_per_page
            ):
                raise ValueError(
                    f"KV buffer mismatch for {local_buf.name!r} vs {remote_buf['name']!r}"
                )
            else:
                pass
            bytes_per_page = local_buf.bytes_per_page
            local_base_ptr = local_buf.byte_view().data_ptr()
            remote_base_ptr = int(remote_buf["ptr"])
            for src_start, dst_start, run_len in runs:
                nbytes = run_len * bytes_per_page
                local_desc_tuples.append(
                    (
                        local_base_ptr + dst_start * bytes_per_page,
                        nbytes,
                        registered.device_id,
                    )
                )
                remote_desc_tuples.append(
                    (
                        remote_base_ptr + src_start * bytes_per_page,
                        nbytes,
                        remote_device_id,
                    )
                )

        remote_agent_name = self.connection.ensure_remote_agent(
            remote_engine_id, remote_agent_meta
        )
        local_descs = self.connection.nixl.get_xfer_descs(
            local_desc_tuples, registered.mem_type
        )
        local_handle = self.connection.nixl.prep_xfer_dlist(
            "NIXL_INIT_AGENT", local_descs
        )
        remote_descs = self.connection.nixl.get_xfer_descs(
            remote_desc_tuples, remote_mem_type
        )
        remote_handle = self.connection.nixl.prep_xfer_dlist(
            remote_agent_name, remote_descs
        )
        indices = np.arange(len(local_desc_tuples), dtype=np.int64)
        xfer_handle = self.connection.nixl.make_prepped_xfer(
            "READ",
            local_handle,
            indices,
            remote_handle,
            indices,
        )
        self.connection.nixl.transfer(xfer_handle)
        return NixlKvGetOperation(
            connection=self.connection,
            handle=xfer_handle,
            local_handle=local_handle,
            remote_handle=remote_handle,
        )

    async def put_async(
        self,
        tensor: torch.Tensor,
        request_id: str | None = None,
        dst_rank: int | None = None,
        receiver_id: str | None = None,
    ) -> PutOperation:
        """
        Asynchronously put tensor. Returns a PutOperation.
        """
        size_bytes = tensor.numel() * tensor.element_size()
        if size_bytes > self.allocator.slot_size:
            raise ValueError(f"Tensor size {size_bytes} exceeds slot size")
        else:
            pass

        # 1. Async Wait for Credit
        offset = await self.allocator.acquire_async()

        try:
            # 2. Copy Data to Pool
            pool_slice = self.pool_tensor[offset : offset + size_bytes]
            tensor_view = tensor.view(torch.uint8).reshape(-1)
            pool_slice.copy_(tensor_view)

            # 3. Prepare Metadata
            mem_type = "VRAM" if "cuda" in self.device else "DRAM"
            payload: dict[str, object] = {
                "engine_id": self.engine_id,
                "agent_meta": self.connection.get_agent_metadata(),
                "mem_type": mem_type,
                "transfer_info": {
                    "offset": offset,
                    "size": size_bytes,
                    "ptr": self.pool_ptr + offset,
                    "device_id": self.device_id,
                },
            }

            # 4. Create Operation
            # Credit will be released when PutOperation.wait() completes
            return PutOperation(
                connection=self.connection,
                metadata=payload,
                expected_notification=b"done",
                on_completion_cb=lambda: self.allocator.release(offset),
            )

        except Exception as e:
            # If creating the op fails, release immediately
            self.allocator.release(offset)
            raise e

    async def get_async(
        self,
        metadata: Mapping[str, object],
        dest_tensor: torch.Tensor,
        request_id: str | None = None,
    ) -> GetOperation:
        """
        Asynchronously get tensor. Returns a GetOperation.
        """
        # Parse Metadata
        remote_engine_id = metadata["engine_id"]
        remote_agent_meta = metadata["agent_meta"]

        if "transfer_info" in metadata:
            xfer_info = metadata["transfer_info"]
            remote_ptr = xfer_info["ptr"]
            data_size = xfer_info["size"]
            remote_device_id = xfer_info.get("device_id", 0)
        else:
            raise ValueError("Invalid metadata format")

        if data_size > self.allocator.slot_size:
            raise ValueError("Data size exceeds local slot size")
        else:
            pass

        # 1. Async Wait for Local Credit (Buffer)
        local_offset = await self.allocator.acquire_async()

        try:
            remote_agent_name = self.connection.ensure_remote_agent(
                remote_engine_id, remote_agent_meta
            )
            mem_type = "VRAM" if "cuda" in self.device else "DRAM"
            remote_mem_type = metadata.get("mem_type", mem_type)

            # 2. Prepare RDMA
            local_phys_addr = self.pool_ptr + local_offset
            local_descs = self.connection.nixl.get_xfer_descs(
                [(local_phys_addr, data_size, self.device_id)], mem_type
            )
            local_handle = self.connection.nixl.prep_xfer_dlist(
                "NIXL_INIT_AGENT", local_descs
            )

            remote_descs = self.connection.nixl.get_xfer_descs(
                [(remote_ptr, data_size, remote_device_id)], remote_mem_type
            )
            remote_handle = self.connection.nixl.prep_xfer_dlist(
                remote_agent_name, remote_descs
            )

            # 3. Trigger Transfer
            indices = np.arange(1, dtype=np.int64)
            xfer_handle = self.connection.nixl.make_prepped_xfer(
                "READ",
                local_handle,
                indices,
                remote_handle,
                indices,
                notif_msg=b"done",
            )
            self.connection.nixl.transfer(xfer_handle)

            # 4. Create Operation
            # Pass the pool slice (buffer) so the Operation can copy it out later
            pool_slice = self.pool_tensor[local_offset : local_offset + data_size]

            return GetOperation(
                connection=self.connection,
                handle=xfer_handle,
                src_pool_tensor=pool_slice,
                dest_tensor=dest_tensor,
                copy_size=data_size,
                on_completion_cb=lambda: self.allocator.release(local_offset),
            )

        except Exception as e:
            self.allocator.release(local_offset)
            raise e

    def cleanup(self, request_id: str):
        pass

    def close(self):
        if self.has_nixl_agent:
            for registered in list(self.kv_pools.values()):
                if registered.reg_handle is not None:
                    try:
                        self.connection.nixl.deregister_memory(registered.reg_handle)
                    except Exception:
                        logger.exception("Failed to deregister NIXL KV pool")
                else:
                    pass
            self.kv_pools.clear()
            try:
                self.connection.nixl.deregister_memory(self.pool_handle)
            except Exception:
                logger.exception("Failed to deregister NIXL memory pool")
        else:
            self.kv_pools.clear()
