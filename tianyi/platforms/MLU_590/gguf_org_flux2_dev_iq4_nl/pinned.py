"""Keep CPU weights pinned until their asynchronous MLU copies finish."""

from contextlib import contextmanager
from dataclasses import dataclass
from threading import RLock


def charge_for(nbytes):
    # The host allocator rounds each block up to a power of two.
    return 1 << (nbytes - 1).bit_length() if nbytes else 0


@dataclass
class Backing:
    origin: object
    tensor: object
    geometry: tuple
    charge: int
    stream: object = None
    done: object = None


def geometry(tensor):
    return (
        tensor.untyped_storage()._cdata,
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
        tensor.nbytes,
    )


class PinnedBacking:
    def __init__(self, allocate, reserved, empty_unused, new_event):
        self.allocate = allocate
        self.reserved = reserved
        self.empty_unused = empty_unused
        self.new_event = new_event
        self.slots = {}
        self.lock = RLock()
        self.held_bytes = 0

    def register(self, origin, limit):
        with self.lock:
            pointer = origin.data_ptr()
            spec = geometry(origin)
            existing = self.slots.get(pointer)
            if existing is not None:
                if existing.geometry != spec:
                    raise RuntimeError(
                        "pinned pointer aliases with incompatible shape or stride"
                    )
                return 0
            charge = charge_for(origin.nbytes)
            if charge == 0:
                return 0
            if self.reserved() + charge > limit:
                self.empty_unused()
            if self.reserved() + charge > limit or self.held_bytes + charge > limit:
                raise RuntimeError(
                    "MLU pinned backing would exceed original Comfy host pin cap"
                )
            tensor = self.allocate(origin)
            if (
                tensor.data_ptr() == pointer
                or not tensor.is_pinned("mlu")
                or tensor.device.type != "cpu"
                or tensor.dtype != origin.dtype
                or tensor.shape != origin.shape
                or tensor.stride() != origin.stride()
            ):
                raise RuntimeError(
                    "vendor pinned backing is not a distinct same-layout CPU allocation"
                )
            if self.reserved() > limit:
                del tensor
                self.empty_unused()
                raise RuntimeError(
                    "vendor reserved pinned memory exceeded original Comfy host pin cap"
                )
            self.slots[pointer] = Backing(origin, tensor, spec, charge)
            self.held_bytes += charge
            return charge

    @staticmethod
    def settle(backing):
        if backing.done is not None:
            if not backing.done.query():
                backing.done.synchronize()
        elif backing.stream is not None:
            # Copy or event record may have failed after enqueue.
            backing.stream.synchronize()
        backing.done = backing.stream = None

    @contextmanager
    def source(self, origin, stream, non_blocking):
        with self.lock:
            backing = self.slots.get(origin.data_ptr())
            if backing is None:
                yield origin
                return
            if backing.geometry != geometry(origin):
                raise RuntimeError("pinned source geometry or storage changed")
            self.settle(backing)
            # The original CPU parameter remains authoritative even if it was
            # changed in place or aliases file-backed storage.
            backing.tensor.copy_(origin, non_blocking=False)
            if not non_blocking or stream is None:
                yield backing.tensor
                return
            backing.stream = stream
            yield backing.tensor
            event = self.new_event()
            event.record(stream)
            backing.done = event

    def unregister(self, origin):
        with self.lock:
            pointer = origin.data_ptr()
            backing = self.slots.get(pointer)
            if backing is None or backing.geometry != geometry(origin):
                raise RuntimeError(
                    "original pinned CPU storage changed before unregister"
                )
            self.settle(backing)
            charge = backing.charge
            del self.slots[pointer]
            del backing
            self.held_bytes -= charge
            if not self.slots:
                self.empty_unused()
            return charge
