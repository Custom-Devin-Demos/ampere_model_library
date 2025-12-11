# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2024, Ampere Computing LLC
import os
import unittest
import torch
import torch.nn as nn
from unittest.mock import patch


class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 5)

    def forward(self, x):
        return self.linear(x)


class ModelWithMethod(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 5)
        self.bias = nn.Parameter(torch.zeros(5))

    def forward(self, x):
        return self.linear(x)

    @torch.jit.export
    def generate(self, idx, max_new_tokens: int, temperature: float = 1.0):
        output = self.linear(idx.float())
        return output


class ModelWithUnsupportedFeature(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 5)

    def forward(self, x):
        return self.linear(x)

    def generate(self, idx, max_new_tokens: int, temperature: float = 1.0):
        result = []
        for i in range(max_new_tokens):
            result.append(self.linear(idx.float()))
        return torch.stack(result)


class TestPyTorchRunnerJIT(unittest.TestCase):
    def setUp(self):
        os.environ["AIO_NUM_THREADS"] = "4"
        os.environ.pop("TORCH_COMPILE", None)
        os.environ.pop("IPEX_OPTIMIZE", None)
        os.environ.pop("ENABLE_BF16_X86", None)
        os.environ.pop("ENABLE_AUTOCAST_GPU", None)

    def test_jit_script_success(self):
        from utils.pytorch import PyTorchRunner
        model = SimpleModel()
        example_inputs = torch.randn(1, 10)
        runner = PyTorchRunner(model, disable_jit_freeze=False, example_inputs=example_inputs)
        self.assertIsNotNone(runner._frozen_script)

    def test_jit_fallback_when_tracing_fails(self):
        from utils.pytorch import PyTorchRunner
        model = ModelWithMethod()
        example_inputs = (torch.zeros(1, 10, dtype=torch.long), 5, 1.0)
        with patch('utils.misc.print_warning_message') as mock_warning:
            runner = PyTorchRunner(model, disable_jit_freeze=False, func="generate", example_inputs=example_inputs,
                                   skip_script=True)
            self.assertIsNone(runner._frozen_script)
            warning_calls = [str(call) for call in mock_warning.call_args_list]
            self.assertTrue(any("JIT tracing also failed" in str(call) for call in warning_calls))

    def test_jit_fallback_with_skip_script(self):
        from utils.pytorch import PyTorchRunner
        model = SimpleModel()
        example_inputs = torch.randn(1, 10)
        runner = PyTorchRunner(model, disable_jit_freeze=False, example_inputs=example_inputs, skip_script=True)
        self.assertIsNotNone(runner._frozen_script)

    def test_jit_disabled(self):
        from utils.pytorch import PyTorchRunner
        model = SimpleModel()
        runner = PyTorchRunner(model, disable_jit_freeze=True)
        self.assertIsNone(runner._frozen_script)

    def test_jit_fallback_no_example_inputs(self):
        from utils.pytorch import PyTorchRunner
        model = ModelWithUnsupportedFeature()
        with patch('utils.misc.print_warning_message') as mock_warning:
            runner = PyTorchRunner(model, disable_jit_freeze=False, func="generate", skip_script=True)
            self.assertIsNone(runner._frozen_script)
            warning_calls = [str(call) for call in mock_warning.call_args_list]
            self.assertTrue(any("JIT compilation skipped" in str(call) for call in warning_calls))

    def test_runner_run_without_jit(self):
        from utils.pytorch import PyTorchRunner
        model = SimpleModel()
        runner = PyTorchRunner(model, disable_jit_freeze=True)
        input_tensor = torch.randn(1, 10)
        output = runner.run(1, input_tensor)
        self.assertEqual(output.shape, torch.Size([1, 5]))

    def test_runner_run_with_jit(self):
        from utils.pytorch import PyTorchRunner
        model = SimpleModel()
        example_inputs = torch.randn(1, 10)
        runner = PyTorchRunner(model, disable_jit_freeze=False, example_inputs=example_inputs)
        input_tensor = torch.randn(1, 10)
        output = runner.run(1, input_tensor)
        self.assertEqual(output.shape, torch.Size([1, 5]))

    def test_runner_with_method_func(self):
        from utils.pytorch import PyTorchRunner
        model = ModelWithMethod()
        runner = PyTorchRunner(model, disable_jit_freeze=True, func="generate")
        output = runner.run(1, torch.zeros(1, 10, dtype=torch.long), 5, 1.0)
        self.assertIsNotNone(output)


if __name__ == "__main__":
    unittest.main()
