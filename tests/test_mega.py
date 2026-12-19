import shutil
import sys
import unittest
from copy import deepcopy
from dataclasses import replace

import torch

from twinlitenetng.cli import build_parser
from twinlitenetng.losses import SegmentationLoss
from twinlitenetng.mega import MegaInference, MegaTrainer, validate
from twinlitenetng.model import TwinLiteNetPlus
from twinlitenetng.settings import Hyperparameters
from twinlitenetng.training import MatrixMuon, split_parameters


class MegaOptionsTests(unittest.TestCase):
    def test_explicit_opt_in(self):
        parser = build_parser()
        for args in (['train'], ['eval', '--weight', 'x'], ['infer', '--weight', 'x', '--source', 'y']):
            self.assertFalse(parser.parse_args(args).mega)
            self.assertTrue(parser.parse_args([*args, '--mega']).mega)

    def test_reject_incompatible_settings(self):
        cuda = torch.device('cuda')
        validate('nano', 'both', cuda, hyp=replace(Hyperparameters(), lr=.001, prob_flip=0.))
        for config, task, device in [('nano', 'DA', cuda), ('small', 'both', cuda), ('nano', 'both', torch.device('cpu'))]:
            with self.assertRaisesRegex(ValueError, '--mega'):
                validate(config, task, device)
        for kwargs in [dict(compile=True), dict(half=True), dict(fuse=True), dict(hyp=replace(Hyperparameters(), gamma2=1.5))]:
            with self.assertRaisesRegex(ValueError, '--mega'):
                validate('nano', 'both', cuda, **kwargs)


def optimizers(model):
    matrices, others = split_parameters(model)
    return {
        'muon': MatrixMuon(matrices, lr=.0005, momentum=.95, weight_decay=.0005, adjust_lr_fn='match_rms_adamw'),
        'adamw': torch.optim.AdamW(others, lr=.0005, weight_decay=.0005),
    }


@unittest.skipUnless(sys.platform == 'linux' and shutil.which('nvcc') and torch.cuda.is_available()
                     and torch.cuda.get_device_capability() >= (8, 0), 'requires Linux, nvcc and CUDA SM80+')
class MegaCUDATests(unittest.TestCase):
    def test_inference_training_tail_and_resume(self):
        torch.manual_seed(29)
        model = TwinLiteNetPlus('nano').cuda().eval()
        images = torch.randint(256, (2, 3, 384, 640), device='cuda', dtype=torch.uint8)
        mask = torch.rand(2, 360, 640, device='cuda') > .7
        targets = tuple(torch.stack((~m, m), dim=1).float() for m in (mask, torch.zeros_like(mask)))
        infer = MegaInference(model)
        with torch.no_grad(), torch.backends.cudnn.flags(allow_tf32=False):
            expected = model(images.float() / 255)
            actual = infer(images.float() / 255)
            torch.testing.assert_close(actual, expected, rtol=.001, atol=.001)
            # Reloaded weights invalidate the cached kernel workspace.
            next(model.parameters()).add_(.05)
            expected = model(images.float() / 255)
            torch.testing.assert_close(infer(images.float() / 255), expected, rtol=.001, atol=.001)
            focal, tversky = SegmentationLoss(Hyperparameters(), 'both')(expected, targets)
        with self.assertRaisesRegex(ValueError, '384x640'):
            infer(images[:, :, :320])

        opts = optimizers(model)
        trainer = MegaTrainer(model.train(), 2, opts)
        before = torch.nn.utils.parameters_to_vector(model.parameters()).detach()
        losses = trainer.train_batch(images, targets, .0005)
        torch.testing.assert_close(losses, (focal, tversky, focal + tversky), atol=1e-5, rtol=1e-5)
        self.assertFalse(torch.equal(before, trainer.full.params))
        self.assertTrue(all(int(step) == 1 for step in trainer.steps))
        saved = trainer.state_dicts()
        for opt_state in saved.values():
            for state in opt_state['state'].values():
                for value in state.values():
                    if torch.is_tensor(value):
                        self.assertNotEqual(value.untyped_storage().data_ptr(),
                                            trainer.full.state.untyped_storage().data_ptr())
        clone = deepcopy(model)
        restored = optimizers(clone)
        for key, opt in restored.items():
            opt.load_state_dict(deepcopy(saved[key]))
        resumed = MegaTrainer(clone, 1, restored)
        n = trainer.full.plan.num_params
        torch.testing.assert_close(trainer.full.state[:2*n], resumed.full.state[:2*n])
        self.assertEqual(resumed.step, 1)
        for runner in (trainer, resumed):
            runner.train_batch(images[:1], tuple(t[:1] for t in targets), .00025)
            runner.finish_epoch()
            self.assertTrue(all(int(step) == 2 for step in runner.steps))
            torch.testing.assert_close(torch.nn.utils.parameters_to_vector(runner.model.parameters()), runner.full.params)
        # Atomic reductions and BF16 may round differently between two launches.
        torch.testing.assert_close(trainer.full.params, resumed.full.params, atol=.0005, rtol=.001)
