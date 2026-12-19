"""CUDA ABI and fixed-shape workspace. All views are borrowed until the next launch."""
import ctypes as ct
from math import prod
from pathlib import Path

import torch

from .plan import Plan


class Workspace:
    def __init__(self, path, net, batch, training, *, shared=None, input_grad=False, fused=True):
        self.device = next(net.parameters()).device
        if self.device.type != 'cuda' or not 1 <= batch <= 64:
            raise ValueError('--mega requires CUDA and a batch size between 1 and 64')
        if any(p.dtype != torch.float32 for p in net.parameters()):
            raise ValueError('--mega requires FP32 weights')
        self.training = training
        self.lib = ct.CDLL(str(Path(path).resolve()))
        self.lib.launch.argtypes = [ct.c_void_p]*6 + [ct.c_int, ct.c_int, ct.c_float, ct.c_void_p, ct.POINTER(ct.c_int)]
        self.lib.launch.restype = ct.c_int
        self.lib.error_text.argtypes = [ct.c_int]
        self.lib.error_text.restype = ct.c_char_p
        self.plan = p = Plan(net, batch, compact=not training, fused=fused,
                             advanced=hasattr(self.lib, 'wide_mixer'))
        if training and hasattr(self.lib, 'packed_gradients'):
            p.backward_plan(input_grad)
        if p.num_params != 11680 or any(flag and (r*c > 1225 or min(r,c) > 35) for _,r,c,flag in p.meta):
            raise ValueError('Only the original Wide-8 Nano parameter layout is supported')
        if shared is None:
            self.mem = torch.empty(p.size, device=self.device, dtype=torch.float32)
            self.grad = self.mem.new_empty(p.grad_size) if training else self.mem
            self.state = self.mem.new_zeros(2*p.num_params+34+2*(2*len(p.ops)+3))
            self.mem[:p.num_params].copy_(torch.nn.utils.parameters_to_vector(net.parameters()).detach())
        else:
            # A short last batch uses its own tape but the same weights and optimizer.
            self.mem, self.grad, self.state = shared.mem, shared.grad, shared.state
            if (self.mem.numel() < p.size or (training and self.grad.numel() < p.grad_size)
                    or training != shared.training or self.device != shared.device or p.meta != shared.plan.meta):
                raise ValueError('Incompatible shared --mega workspace')
        self.loss = self.state[2*p.num_params]
        self.buffers = [torch.tensor(t, dtype=torch.int32, device=self.device) for t in (p.config,p.ops,p.meta)]
        self.buffers += [self.mem, self.grad, self.state]
        self.ptrs = [t.data_ptr() for t in self.buffers]
        self.blocks = ct.c_int()
        self.params = self.mem[:p.num_params]
        self.grads = self.grad[:p.num_params] if training else None
        self.outputs = tuple(self.view(t) for t in p.outputs)

    def load_batch(self, images, targets=()):
        batch = self.plan.x.shape[0]
        if images.shape != (batch, 3, 384, 640):
            raise ValueError(f'--mega expects Bx3x384x640 after padding, got {tuple(images.shape)}')
        if len(targets) != (2 if self.training else 0) or any(t.shape != (batch, 2, 360, 640) for t in targets):
            raise ValueError('--mega training requires two Bx2x360x640 targets')
        if images.dtype == torch.uint8:
            x = self.view(self.plan.x)
            x.copy_(images.detach()).div_(255)
        elif images.dtype == torch.float32:
            # Inference receives prepare_input's [0,1] floats; training receives raw uint8.
            self.view(self.plan.x).copy_(images.detach())
        else:
            raise ValueError('--mega expects uint8 images or normalized FP32 images')
        for dst, src in zip(self.plan.targets, targets):
            self.view(dst).copy_(src.detach())

    def view(self, t, grad=False):
        buf = self.grad if grad else self.mem
        pos = self.plan.input_grad if grad and t == self.plan.x else t.offset
        if grad and (t != self.plan.x or pos is None):
            raise ValueError('Only requested input gradients are retained')
        return buf[pos:pos+prod(t.shape)].view(t.shape).movedim(-1,1)

    def launch(self, mode=0, lr=.0005, cut=0):
        if (mode and not self.training) or mode not in range(4) or not 0 <= cut <= len(self.plan.ops) or (cut and mode):
            raise ValueError('Invalid launch mode, workspace, or stop index')
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream().cuda_stream
            err = self.lib.launch(*self.ptrs, mode, cut, lr, stream, ct.byref(self.blocks))
        if err:
            raise RuntimeError(self.lib.error_text(err).decode())
        return self.outputs
