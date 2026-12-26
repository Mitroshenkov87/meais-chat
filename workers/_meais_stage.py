import ctypes
import gc
import os
import sys
import threading
from contextlib import contextmanager

GIB = 1024 ** 3
HOST_RAM_PIN_RESERVE = GIB
PINNED_POOL_DEFAULT_MAX_BYTES = 2 * GIB

_COMPONENT_NAMES = (
    "text_encoder",
    "text_encoder_2",
    "text_encoder_3",
    "transformer",
    "unet",
    "vae",
    "image_encoder",
)


def available_ram_bytes():
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/meminfo", encoding="ascii") as meminfo:
                for line in meminfo:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024
        except (OSError, TypeError, ValueError, IndexError):
            pass
    try:
        if hasattr(os, "sysconf"):
            pages = os.sysconf("SC_AVPHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return int(pages) * int(page_size)
    except (OSError, TypeError, ValueError):
        pass
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("memory_load", ctypes.c_ulong),
                ("total_physical", ctypes.c_ulonglong),
                ("available_physical", ctypes.c_ulonglong),
                ("total_page_file", ctypes.c_ulonglong),
                ("available_page_file", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong),
                ("available_virtual", ctypes.c_ulonglong),
                ("available_extended_virtual", ctypes.c_ulonglong),
            ]

        try:
            status = MemoryStatus()
            status.length = ctypes.sizeof(MemoryStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.available_physical)
        except (AttributeError, OSError, ValueError):
            pass
    return None


def _named_tensors(component, kind):
    named = getattr(component, "named_" + kind, None)
    if callable(named):
        try:
            return list(named(recurse=True))
        except TypeError:
            return list(named())
    plain = getattr(component, kind, None)
    if callable(plain):
        return [(str(index), value) for index, value in enumerate(plain())]
    return []


def component_tensors(component):
    return _named_tensors(component, "parameters") + _named_tensors(component, "buffers")


def tensor_nbytes(tensor):
    value = getattr(tensor, "nbytes", None)
    if callable(value):
        value = value()
    if value is not None:
        try:
            return int(value)
        except (TypeError, ValueError):
            pass
    try:
        return int(tensor.numel()) * int(tensor.element_size())
    except (AttributeError, TypeError, ValueError):
        return 0


def pipeline_weight_bytes(pipe):
    return sum(component_nbytes(component) for component in pipeline_components(pipe).values())


def component_nbytes(component):
    return sum(tensor_nbytes(tensor) for _name, tensor in component_tensors(component))


def pipeline_components(pipe):
    components = {}
    candidates = getattr(pipe, "components", None)
    if isinstance(candidates, dict):
        for name, component in candidates.items():
            if component is not None and (callable(getattr(component, "parameters", None)) or callable(getattr(component, "to", None))):
                components[name] = component
    for name in _COMPONENT_NAMES:
        component = getattr(pipe, name, None)
        if component is not None:
            components[name] = component
    return components


def denoiser_name(pipe):
    if getattr(pipe, "transformer", None) is not None:
        return "transformer"
    if getattr(pipe, "unet", None) is not None:
        return "unet"
    return None


def text_encoder_names(pipe):
    return [name for name in pipeline_components(pipe) if name.startswith("text_encoder")]


RESIDENT_MIN_TOTAL_VRAM = 20 * GIB


def select_staging_mode(total_vram, weight_bytes, override=None, free_vram=None):
    override = (override or os.environ.get("MEAIS_IMAGE_STAGING", "auto")).strip().lower()
    if override == "resident":
        return "resident"
    if override != "auto":
        return "staged"
    if not total_vram or not weight_bytes or weight_bytes <= 0:
        return "staged"
    if total_vram < RESIDENT_MIN_TOTAL_VRAM:
        return "staged"
    available = free_vram if free_vram is not None and free_vram > 0 else total_vram
    headroom = max(2 * GIB, int(total_vram * 0.2))
    return "resident" if weight_bytes + headroom <= available else "staged"


def total_vram_bytes(torch):
    try:
        return int(torch.cuda.get_device_properties(0).total_memory)
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return None


def free_vram_bytes(torch):
    try:
        free, _total = torch.cuda.mem_get_info()
        return int(free)
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return None


def _cuda_available(torch):
    try:
        return bool(torch.cuda.is_available())
    except (AttributeError, RuntimeError):
        return False


def _is_pinned(tensor):
    check = getattr(tensor, "is_pinned", None)
    if not callable(check):
        return False
    try:
        return bool(check())
    except (AttributeError, RuntimeError):
        return False


def _empty_cache(torch):
    try:
        torch.cuda.empty_cache()
    except (AttributeError, RuntimeError):
        pass


class PinnedBufferPool:
    def __init__(self, max_bytes=PINNED_POOL_DEFAULT_MAX_BYTES, max_buffers=512, max_idle_per_key=16):
        self.max_bytes = max(0, int(max_bytes))
        self.max_buffers = max(1, int(max_buffers))
        self.max_idle_per_key = max(0, int(max_idle_per_key))
        self._lock = threading.Lock()
        self._idle = {}
        self._leased = {}
        self._sizes = {}
        self._keys = {}
        self.allocated_bytes = 0
        self.allocated_count = 0
        self.reuse_count = 0

    @staticmethod
    def _key(tensor):
        shape = tuple(int(dim) for dim in getattr(tensor, "shape", ()) or ())
        return (shape, tensor_nbytes(tensor), str(getattr(tensor, "dtype", None)))

    def _forget_locked(self, key_id):
        size = self._sizes.pop(key_id, 0)
        self._keys.pop(key_id, None)
        self.allocated_bytes = max(0, self.allocated_bytes - size)

    def acquire(self, source_tensor):
        size = tensor_nbytes(source_tensor)
        if size <= 0:
            return None
        key = self._key(source_tensor)
        copy_into = None
        with self._lock:
            bucket = self._idle.get(key)
            if bucket:
                buffer = bucket.pop()
                copy_into = buffer
                self._leased[id(buffer)] = buffer
            else:
                if len(self._sizes) >= self.max_buffers or self.allocated_bytes + size > self.max_bytes:
                    return None
                buffer = source_tensor.pin_memory()
                buffer_size = tensor_nbytes(buffer) or size
                if buffer_size > size and self.allocated_bytes + buffer_size > self.max_bytes:
                    return None
                self._sizes[id(buffer)] = buffer_size
                self._keys[id(buffer)] = key
                self.allocated_bytes += buffer_size
                self.allocated_count += 1
                self._leased[id(buffer)] = buffer
        if copy_into is not None:
            copy = getattr(copy_into, "copy_", None)
            if not callable(copy):
                self.release(copy_into, reuse=False)
                return self.acquire_fresh(source_tensor)
            try:
                copy(source_tensor)
            except Exception:
                self.release(copy_into, reuse=False)
                raise
            self.reuse_count += 1
        return buffer

    def acquire_fresh(self, source_tensor):
        return self._allocate_tracked(source_tensor)

    def _allocate_tracked(self, source_tensor):
        size = tensor_nbytes(source_tensor)
        with self._lock:
            if len(self._sizes) >= self.max_buffers or self.allocated_bytes + size > self.max_bytes:
                return None
            buffer = source_tensor.pin_memory()
            buffer_size = tensor_nbytes(buffer) or size
            self._sizes[id(buffer)] = buffer_size
            self._keys[id(buffer)] = self._key(source_tensor)
            self.allocated_bytes += buffer_size
            self.allocated_count += 1
            self._leased[id(buffer)] = buffer
            return buffer

    def release(self, buffer, reuse=True):
        if buffer is None:
            return
        key_id = id(buffer)
        with self._lock:
            if self._leased.pop(key_id, None) is None:
                return
            key = self._keys.get(key_id)
            if reuse and key is not None:
                bucket = self._idle.setdefault(key, [])
                if len(bucket) < self.max_idle_per_key:
                    bucket.append(buffer)
                    return
            self._forget_locked(key_id)

    def clear(self):
        with self._lock:
            self._idle.clear()
            self._leased.clear()
            self._sizes.clear()
            self._keys.clear()
            self.allocated_bytes = 0


_DEFAULT_PINNED_POOL = PinnedBufferPool()


def pinned_buffer_pool():
    return _DEFAULT_PINNED_POOL


def flush_pinned_pool(torch=None):
    _DEFAULT_PINNED_POOL.clear()
    if torch is not None:
        _empty_cache(torch)


class ModelStaging:
    def __init__(self, pipe, torch, mode=None, generation=True, pool=None):
        self.pipe = pipe
        self.torch = torch
        self.pool = PinnedBufferPool() if pool is None else pool
        self.generation = generation
        self.components = pipeline_components(pipe)
        self.weight_bytes = sum(component_nbytes(component) for component in self.components.values())
        self.mode = mode or select_staging_mode(
            total_vram_bytes(torch),
            self.weight_bytes,
            free_vram=free_vram_bytes(torch),
        )
        self._gpu = set()
        self._handles = []
        self._wrappers = []
        self._reasons = []
        self._pinned = set()
        self._prepared = set()
        self._leases = {}
        self._active = False
        self._closing = False
        self._original_class = None
        self._info = {
            "mode": self.mode,
            "memory": "pinned",
            "reason": None,
            "disk_reloads": 0,
            "weight_bytes": self.weight_bytes,
        }

    def __enter__(self):
        self._active = True
        try:
            self.prepare()
            if self.mode == "resident":
                self.stage(*self.components)
            else:
                self._force_cuda_execution_device()
                if self.generation:
                    self._install_generation_hooks()
            return self
        except Exception:
            self.close()
            raise

    def __exit__(self, _kind, _value, _traceback):
        self.close()

    def staging_info(self):
        self._update_memory_info()
        info = dict(self._info)
        info["pinned_components"] = sorted(self._pinned)
        info["pageable_components"] = sorted(set(self.components) - self._pinned)
        return info

    def prepare(self):
        if self.mode == "resident":
            for name in self.components:
                self._pin_component(name)
        self._update_memory_info()

    def prefetch(self, *names):
        for name in names:
            if name in self.components and name not in self._gpu:
                self._pin_component(name)
        self._update_memory_info()

    def stage(self, *names):
        wanted = {name for name in names if name in self.components}
        if self.mode == "resident" and self.generation:
            wanted = set(self.components)
        offloaded = self._gpu - wanted
        released = False
        for name in list(offloaded):
            released = self._move(name, "cpu") or released
        if released and self.mode != "resident" and self._under_memory_pressure():
            self._sync_and_clear_cache()
        for name in names:
            if name in wanted:
                self._move(name, "cuda")

    def offload(self, *names):
        targets = set(names) if names else set(self._gpu)
        released = False
        for name in list(targets):
            released = self._move(name, "cpu") or released
        if released and self.mode != "resident" and self._under_memory_pressure():
            self._sync_and_clear_cache()

    def _under_memory_pressure(self):
        free = free_vram_bytes(self.torch)
        if free is None:
            return False
        total = total_vram_bytes(self.torch) or self.weight_bytes or GIB
        threshold = max(512 * 1024 * 1024, int(total * 0.05))
        return free < threshold

    def _sync_and_clear_cache(self):
        cuda = getattr(self.torch, "cuda", None)
        synchronize = getattr(cuda, "synchronize", None)
        if callable(synchronize):
            try:
                synchronize()
            except (AttributeError, RuntimeError):
                pass
        gc.collect()
        _empty_cache(self.torch)

    def flush_cache(self):
        self._release_all_leases()
        _empty_cache(self.torch)

    def _release_leases(self, name):
        if self.pool is None:
            self._leases.pop(name, None)
            return
        for buffer in self._leases.pop(name, []):
            self.pool.release(buffer)

    def _release_all_leases(self):
        for name in list(self._leases):
            self._release_leases(name)

    def close(self):
        self._closing = True
        for handle in reversed(self._handles):
            try:
                handle.remove()
            except (AttributeError, RuntimeError):
                pass
        self._handles.clear()
        for owner, name, original, instance_value in reversed(self._wrappers):
            try:
                if instance_value is _MISSING:
                    delattr(owner, name)
                else:
                    setattr(owner, name, instance_value)
            except (AttributeError, TypeError):
                if original is not None:
                    setattr(owner, name, original)
        self._wrappers.clear()
        if self._original_class is not None:
            self.pipe.__class__ = self._original_class
            self._original_class = None
        if self.mode != "resident":
            for name in list(self.components):
                self._move(name, "cpu", force=True)
        self._release_all_leases()
        if self.mode != "resident":
            self._sync_and_clear_cache()
        self._active = False

    def _move(self, name, device, force=False):
        component = self.components.get(name)
        if component is None:
            return False
        if not force and device == "cuda" and name in self._gpu:
            return False
        if not force and device == "cpu" and name not in self._gpu:
            return False
        if device == "cuda":
            self._pin_component(name)
        moved = component.to(device, non_blocking=True)
        if moved is not None and moved is not component:
            self.components[name] = moved
            setattr(self.pipe, name, moved)
        if device == "cuda":
            self._gpu.add(name)
            self._release_leases(name)
        else:
            self._gpu.discard(name)
            self._pinned.discard(name)
            self._release_leases(name)
            if self._active and not self._closing:
                self._update_memory_info()
        return True

    def pin_tensor(self, tensor, name):
        if not _cuda_available(self.torch):
            self._reason("CUDA is unavailable; cached training tensors use pageable RAM")
            return tensor
        if _is_pinned(tensor):
            return tensor
        size = tensor_nbytes(tensor)
        available = available_ram_bytes()
        if size and available is not None and available < size + HOST_RAM_PIN_RESERVE:
            self._reason(f"host RAM is insufficient to pin {name} while preserving {HOST_RAM_PIN_RESERVE // GIB} GiB available; the cached tensor remains in pageable RAM")
            return tensor
        pin = getattr(tensor, "pin_memory", None)
        if not callable(pin):
            self._reason(f"{name} cannot be pinned; the cached tensor remains in pageable RAM")
            return tensor
        try:
            return pin()
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as error:
            self._reason(f"pinning failed for {name}: {error}; the cached tensor remains in pageable RAM")
            return tensor

    def _pin_component(self, name):
        if not _cuda_available(self.torch):
            self._reason("CUDA is unavailable; host weights use pageable RAM")
            return
        self._prepared.add(name)
        tensors = component_tensors(self.components[name])
        complete = bool(tensors)
        if not tensors:
            self._reason(f"{name} has no pinnable parameters or buffers; it remains in pageable RAM")
        for tensor_name, tensor in tensors:
            data = getattr(tensor, "data", tensor)
            if _is_pinned(data):
                continue
            size = tensor_nbytes(data)
            available = available_ram_bytes()
            if size and available is not None and available < size + HOST_RAM_PIN_RESERVE:
                complete = False
                self._reason(f"host RAM is insufficient to pin {name}.{tensor_name} while preserving {HOST_RAM_PIN_RESERVE // GIB} GiB available; weights remain resident in pageable RAM")
                continue
            pin = getattr(data, "pin_memory", None)
            if not callable(pin):
                complete = False
                self._reason(f"{name}.{tensor_name} cannot be pinned; weights remain resident in pageable RAM")
                continue
            try:
                pooled = self.pool.acquire(data) if self.pool is not None else None
                if pooled is not None:
                    try:
                        tensor.data = pooled
                    except Exception:
                        self.pool.release(pooled, reuse=False)
                        raise
                    self._leases.setdefault(name, []).append(pooled)
                else:
                    tensor.data = pin()
            except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as error:
                complete = False
                self._reason(f"pinning failed for {name}.{tensor_name}: {error}; weights remain resident in pageable RAM")
        if complete:
            self._pinned.add(name)
        else:
            self._pinned.discard(name)

    def _force_cuda_execution_device(self):
        original = self.pipe.__class__
        torch = self.torch
        staged_class = type(
            f"{original.__name__}MeaisStaged",
            (original,),
            {"_execution_device": property(lambda _pipe: torch.device("cuda"))},
        )
        self._original_class = original
        try:
            self.pipe.__class__ = staged_class
        except Exception:
            self._original_class = None
            raise

    def _reason(self, reason):
        if reason not in self._reasons:
            self._reasons.append(reason)

    def _update_memory_info(self):
        if self._reasons:
            self._info["memory"] = "pageable"
        elif self.mode == "staged":
            self._info["memory"] = "on_demand"
        else:
            self._info["memory"] = "pageable" if set(self.components) - self._pinned else "pinned"
        self._info["reason"] = "; ".join(self._reasons) or None

    def _install_generation_hooks(self):
        encoders = text_encoder_names(self.pipe)
        denoiser = denoiser_name(self.pipe)
        if encoders:
            self._wrap(self.pipe, "encode_prompt", self._encode_prompt)
            for name in encoders:
                component = self.components[name]
                self._hook(component, "register_forward_pre_hook", lambda *_args, names=tuple(encoders): self._before_encode(names))
        if denoiser:
            component = self.components[denoiser]
            self._hook(component, "register_forward_pre_hook", lambda *_args: self._before_denoise(denoiser))
        vae = self.components.get("vae")
        if vae is not None:
            self._wrap(vae, "encode", self._vae_encode)
            self._wrap(vae, "decode", self._vae_decode)
            self._hook(getattr(vae, "encoder", None), "register_forward_pre_hook", lambda *_args: self.stage("vae"))
            self._hook(getattr(vae, "decoder", None), "register_forward_pre_hook", lambda *_args: self._before_decode())
            self._hook(getattr(vae, "decoder", None), "register_forward_hook", lambda *_args: self.offload("vae"))

    def _before_encode(self, names):
        self.stage(*names)

    def _encode_prompt(self, original, *args, **kwargs):
        names = tuple(text_encoder_names(self.pipe))
        self._before_encode(names)
        try:
            return original(*args, **kwargs)
        finally:
            self.offload(*names)
            denoiser = denoiser_name(self.pipe)
            if denoiser and self.mode != "resident":
                self.prefetch(denoiser)

    def _before_denoise(self, name):
        self.stage(name)

    def _vae_encode(self, original, *args, **kwargs):
        self.stage("vae")
        try:
            return original(*args, **kwargs)
        finally:
            self.offload("vae")
            denoiser = denoiser_name(self.pipe)
            if denoiser and self.mode != "resident":
                self.prefetch(denoiser)

    def _before_decode(self):
        self.stage("vae")

    def _vae_decode(self, original, *args, **kwargs):
        self._before_decode()
        try:
            return original(*args, **kwargs)
        finally:
            self.offload("vae")

    def _hook(self, component, method, callback):
        register = getattr(component, method, None) if component is not None else None
        if callable(register):
            self._handles.append(register(callback))

    def _wrap(self, owner, name, factory):
        original = getattr(owner, name, None)
        if not callable(original):
            return
        instance_values = getattr(owner, "__dict__", {})
        instance_value = instance_values.get(name, _MISSING)

        def wrapped(*args, **kwargs):
            return factory(original, *args, **kwargs)

        setattr(owner, name, wrapped)
        self._wrappers.append((owner, name, original, instance_value))


_MISSING = object()


@contextmanager
def staged_pipeline(pipe, torch, mode=None, generation=True):
    with ModelStaging(pipe, torch, mode=mode, generation=generation) as staging:
        yield staging
