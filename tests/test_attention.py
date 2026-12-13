import unittest
from copy import deepcopy
from unittest.mock import patch

import torch
from torch import Tensor
from torch.nn import functional as F

from twinlitenetng.model import CAAM


def reference_attention(query: Tensor, key: Tensor, value: Tensor, **_kwargs: float) -> Tensor:
    logits = torch.matmul(query, key.transpose(-2, -1))
    return torch.matmul(F.softmax(logits, dim=-1), value)


class AttentionTests(unittest.TestCase):
    def test_caam_matches_reference_forward_and_backward(self) -> None:
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old_threads)

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            caam = CAAM(16, 5, (2, 4)).double().eval()
            reference_caam = deepcopy(caam)
            inputs = torch.randn(2, 16, 6, 8, dtype=torch.float64, requires_grad=True)
            reference_inputs = inputs.detach().clone().requires_grad_()

            output = caam(inputs)
            with patch("twinlitenetng.model.F.scaled_dot_product_attention", side_effect=reference_attention) as attention:
                reference_output = reference_caam(reference_inputs)
            attention.assert_called_once()
            torch.testing.assert_close(output, reference_output)

            grad_output = torch.randn_like(output)
            output.backward(grad_output)
            reference_output.backward(grad_output)

        torch.testing.assert_close(inputs.grad, reference_inputs.grad)
        for (name, param), reference_param in zip(caam.named_parameters(), reference_caam.parameters(), strict=True):
            with self.subTest(parameter=name):
                self.assertIsNotNone(param.grad)
                torch.testing.assert_close(param.grad, reference_param.grad)
