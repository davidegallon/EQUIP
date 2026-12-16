"""Sample whole-device GPU occupancy during synchronized reconstruction runs."""
from contextlib import ExitStack
import ctypes
import math
import os
import threading


class MemoryLimitExceeded(RuntimeError):
    """The device memory budget was exceeded."""


def _pci_bus_id(index):
    """Resolve the CUDA-visible ordinal, which can differ from the NVML ordinal."""
    driver = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
    device = ctypes.c_int()
    bus = ctypes.create_string_buffer(32)
    for name, args in (("cuInit", (0,)),
                       ("cuDeviceGet", (ctypes.byref(device), index)),
                       ("cuDeviceGetPCIBusId", (bus, len(bus), device))):
        code = getattr(driver, name)(*args)
        if code:
            raise RuntimeError(f"CUDA {name} failed for device {index} with status {code}")
    return bus.value.decode("ascii")


class DeviceMemory:
    """Track total NVML used bytes, including contexts, warmup and other users.

    A CUDA device also gets a PyTorch allocator limit. An explicit GPU UUID
    supports external solvers that use their own allocator. In either case
    over-budget samples disqualify the measurement. Sampling can miss brief
    spikes between observations.
    """

    def __init__(self, device, limit_bytes, sample_interval_s=0.01):
        if not isinstance(limit_bytes, int) or limit_bytes <= 0:
            raise ValueError("The device memory limit must be a positive integer in bytes")
        if not math.isfinite(sample_interval_s) or sample_interval_s <= 0:
            raise ValueError("The memory sampling interval must be positive and finite")
        self.device = device
        self.limit_bytes = limit_bytes
        self.sample_interval_s = sample_interval_s
        self.uuid = None
        self.peak_bytes = 0
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._error = None

    def _activate(self, resources):
        if isinstance(self.device, str) and self.device.startswith("GPU-"):
            self._handle = self._nvml.nvmlDeviceGetHandleByUUID(self.device)
            return
        import torch
        device = (torch.device("cuda", self.device) if isinstance(self.device, int)
                  else torch.device(self.device))
        if device.type != "cuda":
            raise ValueError("Monitoring requires a CUDA device or a GPU UUID")
        index = torch.cuda.current_device() if device.index is None else device.index
        torch.cuda.synchronize(index)
        self._handle = self._nvml.nvmlDeviceGetHandleByPciBusId(_pci_bus_id(index))

        # Already reserved allocator blocks are included in NVML used bytes.
        # Charge only occupancy outside the allocator against its allowance.
        occupied = self.sample()
        outside = max(0, occupied - torch.cuda.memory_reserved(index))
        allowance = self.limit_bytes - outside
        if allowance <= 0:
            raise MemoryLimitExceeded("No room left for the CUDA allocator")
        total = torch.cuda.get_device_properties(index).total_memory
        get_fraction = getattr(torch.cuda, "get_per_process_memory_fraction", None)
        previous = get_fraction(index) if get_fraction else 1.0
        fraction = allowance / total
        if fraction < previous:
            torch.cuda.set_per_process_memory_fraction(fraction, index)
            resources.callback(torch.cuda.set_per_process_memory_fraction, previous, index)

    def sample(self):
        """Check occupancy synchronously, including any polling error."""
        with self._lock:
            if self._error is not None:
                raise self._error
            info = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
            used = int(info.used)
            if not 0 <= used <= int(info.total):
                raise RuntimeError("NVML returned invalid device occupancy")
            self.peak_bytes = max(self.peak_bytes, used)
            if self.peak_bytes > self.limit_bytes:
                raise MemoryLimitExceeded(f"Sampled {self.peak_bytes} bytes, limit {self.limit_bytes}")
            return used

    def _poll(self):
        while not self._stop.wait(self.sample_interval_s):
            try:
                self.sample()
            except Exception as exc:
                self._error = exc
                return

    def __enter__(self):
        if hasattr(self, "_thread"):
            raise RuntimeError("Use a fresh device memory monitor for each trial")
        try:
            import pynvml
        except ImportError as exc:
            raise RuntimeError("CUDA timing requires the nvidia-ml-py package") from exc
        self._nvml = pynvml
        with ExitStack() as resources:
            try:
                pynvml.nvmlInit()
            except pynvml.NVMLError as exc:
                raise RuntimeError("Cannot initialize the NVIDIA management library (NVML)") from exc
            resources.callback(pynvml.nvmlShutdown)
            self._activate(resources)
            uuid = pynvml.nvmlDeviceGetUUID(self._handle)
            self.uuid = uuid.decode("ascii") if isinstance(uuid, bytes) else uuid
            self.sample()
            self._thread = threading.Thread(target=self._poll, daemon=True)
            self._thread.start()
            self._resources = resources.pop_all()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            self._stop.set()
            self._thread.join()
            if exc_type is None:
                self.sample()
        finally:
            self._resources.close()
