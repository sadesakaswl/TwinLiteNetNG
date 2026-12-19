"""Opt-in single-launch CUDA backend for dual-head Nano."""
import torch
from torch import nn

from ..settings import Hyperparameters
from .build import build_kernel
from .runtime import Workspace


def validate(config, task, device, *, compile=False, half=False, fuse=False, hyp=None):
    if device.type != 'cuda' or config != 'nano' or task != 'both':
        raise ValueError('--mega requires CUDA, --config nano and --task both')
    if compile or half or fuse:
        raise ValueError('--mega cannot be combined with --compile, --half or --fuse')
    if hyp is not None:
        default = Hyperparameters()
        fixed = ('alpha1', 'alpha2', 'alpha3', 'gamma1', 'gamma2', 'gamma3',
                 'weight_decay', 'momentum', 'muon_momentum', 'eps')
        changed = [key for key in fixed if getattr(hyp, key) != getattr(default, key)]
        if changed:
            raise ValueError('--mega requires default values for: ' + ', '.join(changed))


class MegaInference(nn.Module):
    """Single-CUDA-stream inference; rebuilds its workspace if weights or batch change."""
    def __init__(self, model, *, library=None):
        super().__init__()
        self.model = model
        self.library = library or build_kernel(next(model.parameters()).device)
        self.workspace = None
        self.signature = None
        self.eval()

    def _signature(self):
        return tuple((id(p), p._version, p.data_ptr(), p.dtype, p.device) for p in self.model.parameters())

    @torch.inference_mode()
    def forward(self, images):
        if images.shape[1:] != (3, 384, 640):
            raise ValueError(f'--mega requires 384x640 padded input, got {tuple(images.shape[-2:])}; '
                             'omit --mega for other aspect ratios or sizes')
        batch = len(images)
        signature = self._signature()
        if (self.workspace is None or self.workspace.plan.x.shape[0] != batch
                or signature != self.signature):
            self.workspace = None
            self.workspace = Workspace(self.library, self.model, batch, training=False)
            self.signature = signature
        self.workspace.load_batch(images)
        return tuple(t.clone() for t in self.workspace.launch())


def _clone(value):
    if torch.is_tensor(value):
        return value.detach().clone()
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_clone(item) for item in value)
    from copy import deepcopy
    return deepcopy(value)


class MegaTrainer:
    """Run the fused step; expose its state through the existing PyTorch optimizers."""
    def __init__(self, model, batch, optimizers):
        self.model = model
        self.optimizers = optimizers
        self.library = build_kernel(next(model.parameters()).device)
        self.full = w = Workspace(self.library, model, batch, training=True)
        self.workspaces = {batch: w}
        self.parameters = list(model.parameters())
        self.weights = [view.view_as(p) for view, p in zip(
            w.params.split([p.numel() for p in self.parameters]), self.parameters, strict=True
        )]
        # MatrixMuon may own 2D aliases instead of the original Conv parameters.
        offsets = {p.data_ptr(): w.plan.params[id(p)].offset for p in self.parameters}
        self.groups = {}
        self.steps = []
        for name, optimizer in optimizers.items():
            group, = optimizer.param_groups
            required = {'weight_decay': .0005}
            if name == 'muon':
                required.update(momentum=.95, nesterov=True, ns_steps=5, eps=1e-7,
                                adjust_lr_fn='match_rms_adamw', ns_coefficients=(3.4445, -4.775, 2.0315))
            else:
                required.update(betas=(.9, .999), eps=1e-8, amsgrad=False, maximize=False)
            if any(group.get(k) != value for k, value in required.items()):
                raise ValueError(f'--mega requires the default {name} optimizer settings, including on resume')
            self.groups[name] = group['params']
            for param in group['params']:
                pos = offsets[param.data_ptr()]
                state = optimizer.state[param]
                if name == 'adamw':
                    self.steps.append(state.setdefault('step', torch.tensor(0.)))
                keys = ('momentum_buffer',) if name == 'muon' else ('exp_avg', 'exp_avg_sq')
                for i, key in enumerate(keys):
                    start = i*w.plan.num_params + pos
                    view = w.state[start:start+param.numel()].view_as(param)
                    if key in state:
                        # Checkpoints loaded on CPU may still hold CPU copies.
                        saved = state[key].to(device=w.state.device, dtype=w.state.dtype)
                        view.copy_(saved)
                    state[key] = view
        steps = {int(step) for step in self.steps}
        if len(steps) != 1:
            raise ValueError('--mega requires a common AdamW step counter')
        self.step = steps.pop()
        w.state[2*w.plan.num_params+1] = self.step
        self.offsets = offsets

    @torch.no_grad()
    def train_batch(self, images, targets, lr, monitor=None):
        batch = len(images)
        if batch not in self.workspaces:
            self.workspaces[batch] = Workspace(self.library, self.model, batch, training=True, shared=self.full)
        w = self.workspaces[batch]
        w.load_batch(images, targets)
        w.launch(mode=3, lr=lr)
        self.step += 1
        self._sync_steps()
        # The model still contains pre-update weights here. Only expose gradients
        # for sampled logging steps; no PyTorch optimizer.step or scaler runs.
        if monitor is not None and monitor.sample_update:
            for params in self.groups.values():
                for p in params:
                    start = self.offsets[p.data_ptr()]
                    p.grad = w.grads[start:start+p.numel()].view_as(p)
            monitor.before_update(self.groups['muon'], self.groups['adamw'])
        torch._foreach_copy_(self.parameters, self.weights)
        loss = w.state[2*w.plan.num_params:]
        return loss[18], loss[19], loss[0]

    def _sync_steps(self):
        for step in self.steps:
            step.fill_(self.step)

    def finish_epoch(self):
        self._sync_steps()

    @torch.no_grad()
    def state_dicts(self):
        """Independent CPU/GPU tensors for torch.save, not views of the workspace."""
        self._sync_steps()
        return {name: _clone(optimizer.state_dict()) for name, optimizer in self.optimizers.items()}
