"""CPU-only checks of GPU accounting and cleanup."""
import ctypes
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import torch

from benchmarks.memory import DeviceMemory, MemoryLimitExceeded, _pci_bus_id


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.info = SimpleNamespace(used=350, total=1000)
        self.nvml = Mock()
        self.nvml.NVMLError = RuntimeError
        self.nvml.nvmlDeviceGetMemoryInfo.return_value = self.info
        self.nvml.nvmlDeviceGetUUID.return_value = b"GPU-example"
        self.modules = patch.dict(sys.modules, {"pynvml": self.nvml})
        self.modules.start()
        self.addCleanup(self.modules.stop)

    def test_cuda_pci_bus_lookup(self):
        def get_device(dest, index):
            self.assertEqual(index, 1)
            ctypes.cast(dest, ctypes.POINTER(ctypes.c_int))[0] = 4
            return 0

        def get_bus(buffer, length, device):
            self.assertEqual(device.value, 4)
            buffer.value = b"0000:83:00.0"
            return 0

        driver = Mock()
        driver.cuInit.return_value = 0
        driver.cuDeviceGet.side_effect = get_device
        driver.cuDeviceGetPCIBusId.side_effect = get_bus
        with patch("benchmarks.memory.os") as platform, patch("ctypes.CDLL", return_value=driver):
            platform.name = "posix"
            self.assertEqual(_pci_bus_id(1), "0000:83:00.0")

    def test_remapped_device_and_allocator_budget(self):
        with patch("torch.cuda") as cuda, patch("benchmarks.memory._pci_bus_id") as pci:
            pci.return_value = "0000:83:00.0"
            cuda.current_device.return_value = 1
            cuda.get_device_properties.return_value.total_memory = 1000
            cuda.get_per_process_memory_fraction.return_value = 0.9
            cuda.memory_reserved.return_value = 200
            with DeviceMemory("cuda", limit_bytes=950) as monitor:
                pci.assert_called_once_with(1)
                self.nvml.nvmlDeviceGetHandleByPciBusId.assert_called_once_with("0000:83:00.0")
                self.assertEqual(monitor.uuid, "GPU-example")
                # 150 bytes in use outside the allocator leaves 800 available.
                cuda.set_per_process_memory_fraction.assert_called_once_with(0.8, 1)
                self.info.used = 930
                monitor.sample()
                self.info.used = 400
            self.assertEqual(monitor.peak_bytes, 930)
            self.assertEqual(cuda.set_per_process_memory_fraction.call_args_list,
                             [call(0.8, 1), call(0.9, 1)])
            self.nvml.nvmlShutdown.assert_called_once()

    def test_initial_and_final_limits(self):
        with self.assertRaises(MemoryLimitExceeded):
            with DeviceMemory("GPU-example", 300):
                self.fail("Over-budget card should be rejected on entry")
        self.nvml.nvmlDeviceGetHandleByUUID.assert_called_once_with("GPU-example")
        with self.assertRaises(MemoryLimitExceeded):
            with DeviceMemory("GPU-example", 500) as monitor:
                self.info.used = 501
        self.assertEqual(monitor.peak_bytes, 501)
        self.assertEqual(self.nvml.nvmlShutdown.call_count, 2)

    def test_sampler_error_reaches_caller(self):
        background = threading.Event()

        def read(handle):
            if threading.current_thread() is not threading.main_thread():
                background.set()
                raise RuntimeError("Lost NVML access")
            return self.info

        self.nvml.nvmlDeviceGetMemoryInfo.side_effect = read
        with self.assertRaisesRegex(RuntimeError, "Lost NVML access"):
            with DeviceMemory("GPU-example", 500, sample_interval_s=.001):
                self.assertTrue(background.wait(2))
        self.nvml.nvmlShutdown.assert_called_once()

    def test_out_of_memory_cleanup(self):
        with self.assertRaises(torch.cuda.OutOfMemoryError):
            with DeviceMemory("GPU-example", 500) as monitor:
                raise torch.cuda.OutOfMemoryError()
        self.assertFalse(monitor._thread.is_alive())
        self.nvml.nvmlShutdown.assert_called_once()

    def test_nvml_required(self):
        with patch.dict(sys.modules, {"pynvml": None}):
            with self.assertRaisesRegex(RuntimeError, "nvidia-ml-py"):
                with DeviceMemory("GPU-example", 500):
                    self.fail("NVML should be mandatory for timing")
