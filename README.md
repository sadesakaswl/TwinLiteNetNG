
<h1> TwinLiteNet+: An Enhanced Multi-Task Segmentation Model for Autonomous Driving
 </h1>



[![Generic badge](https://img.shields.io/badge/License-MIT-<COLOR>.svg?style=for-the-badge)](https://github.com/chequanghuy/TwinLiteNetPlus/main/LICENSE) 
[![PyTorch](https://img.shields.io/badge/PyTorch-torch-red?style=for-the-badge&logo=pytorch)](https://pytorch.org/)
[![Python - Version](https://img.shields.io/badge/Python-3.14-blue?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/downloads/)
<br>

  [Quang-Huy Che](https://scholar.google.com/citations?user=k7lUdFAAAAAJ&hl=vi&authuser=2), [Duc-Tri Le](https://github.com/DucTriCE?tab=repositories), Minh-Quan Pham, Vinh-Tiep Nguyen, Duc-Khai Lam
</div>




## 📢 Publication

We are pleased to announce that our paper has been **accepted for publication** in the journal *Computers and Electrical Engineering* (Elsevier).

<details>
  <summary>
  <font size="+1">Abstract</font>
  </summary>
Semantic segmentation is crucial for autonomous driving, particularly for Drivable Area and Lane Segmentation, ensuring safety and navigation. To address the high computational costs of current state-of-the-art (SOTA) models, this paper introduces TwinLiteNetPlus (TwinLiteNet+), a model adept at balancing efficiency and accuracy. TwinLiteNet+ incorporates standard and depth-wise separable dilated convolutions, reducing complexity while maintaining high accuracy. It is available in four configurations, from the robust 1.94 million-parameter TwinLiteNetPlus_Large to the ultra-compact 34K-parameter TwinLiteNetPlus_nano. Notably, TwinLiteNetPlus_Large attains a 92.9% mIoU for Drivable Area Segmentation and a 34.2% IoU for Lane Segmentation. These results notably outperform those of current SOTA models while requiring a computational cost that is approximately 11 times lower in terms of Floating Point Operations (FLOPs) compared to the existing SOTA model. Extensively tested on various embedded devices, TwinLiteNet+ demonstrates promising latency and power efficiency, underscoring its suitability for real-world autonomous vehicle applications.
</details>


<p align="center">
  <img src="https://github.com/user-attachments/assets/33418dc9-50a6-4c4b-8206-b1725d2f034e" width=90%> <br>

</p>

## Main Results

These published results refer to the original architectures, not the current Muon models.

<p align="left">
  <img src="https://github.com/user-attachments/assets/fd17c313-ff9a-4044-a9c5-8c15b482606b" width=50%> <br>
  Comparison of evaluation metrics mIoU (Drivable Area Segmentation) - IoU (Lane Segmentation) - GFLOPs of various models on the BDD100K dataset.
</p>





| Model | Drivable Area mIoU (%) ↑ | Lane Accuracy (%) ↑ | Lane IoU (%) ↑ | FLOPS ↓ | #Params ↓ |
|--------|----------------|----------------|--------------|----------------|----------------|
| DeepLabV3+ | 90.9 | -- | 29.8 | 30.7G | 15.4M |
| SegForme | 92.3 | -- | 31.7 | 12.1G | 7.2M |
| R-CNNP | 90.2 | -- | 24.0 | -- | -- |
| YOLOP | 91.6 | -- | 26.5 | 8.11G | 5.53M |
| IALaneNet (ResNet-18) | 90.54 | -- | 30.39 | 89.83G | 17.05M |
| IALaneNet (ResNet-34) | 90.61 | -- | 30.46 | 139.46G | 27.16M |
| IALaneNet (ConvNeXt-tiny) | 91.29 | -- | 31.48 | 96.52G | 18.35M |
| IALaneNet (ConvNeXt-small) | 91.72 | -- | 32.53 | 200.07G | 39.97M |
| YOLOv8 (multi) | 84.2 | 81.7 | 24.3 | -- | -- |
| Sparse U-PDP | 91.5 | -- | 31.2 | -- | -- |
| TwinLiteNet | 91.3 | 77.8 | 31.1 | 3.9G | 0.44M |
| **TwinLiteNet+ Nano** | 87.3 | 70.2 | 23.3 | **0.57G** | **0.03M** |
| **TwinLiteNet+ Small** | 90.6 | 75.8 | 29.3 | 1.40G | 0.12M |
| **TwinLiteNet+ Medium** | 92.0 | 79.1 | 32.3 | 4.63G | 0.48M |
| **TwinLiteNet+ Large** | **92.9** | **81.9** | **34.2** | 17.58G | 1.94M |

**Notes:**
- ↑ indicates higher values are better.
- ↓ indicates lower values are better.
- "--" indicates unavailable values.


## Setup

Install [uv](https://docs.astral.sh/uv/), then run from the project directory:

```sh
uv sync --locked
uv run twinlitenetng --help
```

The project targets Python 3.14 and uses PyTorch, torchvision, TensorBoard, and tqdm. The CLI uses CUDA when available and otherwise runs on CPU. To override this, pass `--device cpu`, `--device cuda`, or `--device cuda:0` to a subcommand.


## Model weights

All four sizes now use the Muon architecture. The [original pretrained weights](https://drive.google.com/drive/folders/1EqBzUw0b17aEumZmWYrGZmbx_XJqU-vz?usp=sharing) and other pre-Muon checkpoints are incompatible. Use matching Muon weights or train from scratch. To run the removed baseline architectures, use revision `fc4e38e`.


## Dataset
For BDD100K: [imgs](https://bdd-data.berkeley.edu/), [drivable_area_annotations](https://drive.google.com/file/d/1xy_DhUZRHR8yrZG3OwTQAHhYTnXn7URv/view?usp=sharing), [lane_line_annotations](https://drive.google.com/file/d/1lDNTPIQj_YLNZVkksKM25CvCHuquJ8AP/view?usp=sharing)

We recommend the dataset directory structure to be the following:

```
# The id represent the correspondence relation
├─bdd100k
│ ├─images
│ │ ├─train
│ │ ├─val
│ ├─drivable_area_annotations
│ │ ├─train
│ │ ├─val
│ ├─lane_line_annotations
│ │ ├─train
│ │ ├─val
```

Pass the dataset path with `--data-root` (default: `../bdd100k`). Each photo and its paired PNG annotations must share a filename stem. Single-task runs require only the selected annotations. During training, road-surface augmentation can also read the other mask for placement, but it is never used as a target.

## Training

```sh
uv run twinlitenetng train --data-root /path/to/bdd100k --config nano
uv run twinlitenetng train --data-root /path/to/bdd100k --config nano --task LL
```

Training uses the BDD100K train and validation splits for every task. The default `--task both` requires both sets of annotations.

Use `--task DA` for drivable area only, `--task LL` for lane lines only, or omit it to train both. Choose `nano` (default), `small`, `medium`, or `large` with `--config`. To override hyperparameters, pass `--hyp path/to/overrides.toml`; omitted keys retain their defaults. See [the TOML example](src/twinlitenetng/hyperparameters/twinlitev2_hyper.toml) for all settings. Legacy YAML files are no longer read.

Training-only road-surface augmentation adds tire marks, bare asphalt cracks, shallow potholes, flat asphalt patches, and bituminous crack seals. It changes RGB only inside the drivable-area mask and leaves a feathered margin at its boundary. When a lane mask is available, a clear gap is left around the paint. Lane-only training uses the matching DA annotation for placement if present; for samples without it, road-surface effects are skipped. Validation is unchanged.

| Effect | Setting | Appearance |
| --- | --- | --- |
| Tire marks | `prob_tire_mark` | Light or dark, single or paired tracks that can fade or break. |
| Bare asphalt cracks | `prob_asphalt_crack` | Thin, jagged fissures with varying width, tapered forks, and occasional light edge flecks. |
| Shallow potholes | `prob_pothole` | Small depressions with a shaded interior and an irregular rim. |
| Asphalt patches | `prob_asphalt_patch` | Flat repair areas with a different tone and texture from the surrounding asphalt. |
| Bituminous crack seals | `prob_crack_seal` | Wider ribbons with tapered ends and variable width; fresh seals are darker and smoother, weathered ones lighter and grainier. |

Each effect has an independent **30%** chance of being attempted per eligible training image. This gives a `1 − 0.7⁵ ≈ 83%` chance of at least one road-surface effect being attempted, not a guarantee of visible changes: the placement masks can partially or fully suppress an effect.

`prob_road_surface_guidance` (default **60% per attempt**) mixes targeted shapes with the original 360° random poses. Guided tire marks and seals run longer roughly along the road perspective and stay near, but off, lane paint; guided cracks remain thin and have more angle variation. Guided potholes are wider on the drivable interior, while guided patches can follow a nearby drivable-area boundary. Line effects can shift toward a suitable background spot near a lane, but they leave roughly 10 pixels clear around annotated paint on the `360×640` canvas. Darkening is capped on already-dark asphalt. Light tire marks and weathered seals adapt their contrast to local illumination estimated from the original road, excluding lane paint and off-road pixels. Use `--hyp` to override these settings alongside the other augmentations in the [hyperparameter example](src/twinlitenetng/hyperparameters/twinlitev2_hyper.toml); `0` disables an effect and `1` always attempts it.

Three additional training-only effects reduce road and lane visibility. They run after the surface wear pass, before padding; targets and standard validation stay unchanged.

| Effect | Probability | Strength | Placement |
| --- | ---: | ---: | --- |
| Cast shadows (`prob_road_shadow`) | 30% | `road_shadow_strength = 0.75` | Soft-edged shadows can cross both lane paint and the road boundary. |
| Wet asphalt (`prob_wet_road`) | 30% | `wet_road_strength = 0.75` | Darkens the drivable area and adds soft, blurred reflections from the same scene. Skipped without a DA mask. |
| Partial lane fading (`prob_faded_lane`) | 30% | `faded_lane_strength = 0.75` | Blends short sections of annotated paint toward nearby asphalt while preserving residual contrast and intact sections. Skipped without an LL mask. |

Use the existing `--hyp` settings to adjust probabilities and strengths independently, from `0` to `1`. A missing placement-only mask does not change the required training targets.

Training enables EMA and TensorBoard by default. CUDA training also enables `torch.compile` and GPU preprocessing automatically. CPU training stays eager; explicitly requesting `--compile` requires CUDA. Disable the features independently, for example:

```bash
uv run twinlitenetng train --data-root /path/to/bdd100k --config nano --no-compile --no-ema --no-tensorboard
```

In compiled training, workers read and decode images and masks on CPU. The main process transfers pinned samples before resizing, augmentation, padding, and target construction. Warp, HSV, bilateral and Gaussian filtering run as separate dynamic-shape `@torch.compile` CUDA kernels. Sampled values are tensor inputs rather than Python constants, so changing gains or blur radii does not require a separate graph. Flip, crop, resizing, padding and label construction stay eager on CUDA. Random choices, file decoding, optimizer orchestration, logging and checkpoint I/O still use the host.

All compiled paths use `mode="max-autotune"`. The training objective covers normalization, the network, focal/Tversky losses, and their AOTAutograd backward. The native Muon update is compiled separately. AdamW uses its fused CUDA implementation. With `--ema`, a separate full graph updates the CUDA step counter, decay schedule and floating-point shadow weights, including normalization parameters. The checkpoint still stores an integer update count. Validation metrics stay on device. Training still saves the original model keys and can resume with or without `--compile`.

Compilation costs time and memory. The training objective and Muon update each require a full graph (`fullgraph=True`). A short final batch runs the objective and backward eagerly on CUDA instead of specializing another graph, padding, or dropping samples. If the entire dataset is smaller than the requested batch, its actual size is the compiled size. The first training batch runs the objective eagerly to allocate reusable gradient buffers outside CUDA graph storage. A new run (including resume) creates a new native Muon optimizer and can compile its step again. Full-resolution transfers can increase pinned memory use; reduce `--num-workers` or `--batch-size` if needed. Avoid `--verbose` when timing because scalar logging synchronizes CUDA. Run `TWIN_TEST_COMPILE=1 uv run python -m unittest discover -s tests` to include the CUDA training/resume integration test.

All configurations use `torch.optim.Muon` for linear, convolutional (including depthwise and ECA convolutions) and gate slope weights. Kernels keep their original model shapes; the optimizer uses shared-storage `[weight.shape[0], -1]` matrices and reshapes gradients before unscaling. This gives one row per filter for standard and depthwise convolutions and a column vector for `gate_scale`. AdamW handles normalization parameters, residual LayerScale and all biases. Both optimizers use the same epoch-based cosine decay schedule with no warmup. `lr` in the hyperparameter TOML sets the first epoch's rate (default `0.0005`), and the rate reaches exactly zero on the last epoch specified by `--max-epochs`. A single-epoch run uses the initial rate. Resume uses the next epoch's position on the cosine curve; changing `--max-epochs` when resuming changes the curve.

### TensorBoard

Each new training run gets a separate `runs/<config>-<task>-<id>` directory. Override it with `--tensorboard DIR` or disable logging with `--no-tensorboard`. For example:

```bash
uv run twinlitenetng train --data-root /path/to/bdd100k --config large --batch-size 6

# In a second terminal:
uv run tensorboard --logdir runs
```

`--log-interval` defaults to 100 training steps. Compare windowed total, focal and Tversky loss with validation DA mIoU and LL IoU rather than judging individual noisy batches. Gradient and update statistics are sampled, not averaged over every step. Timing includes data loading and initial compilation, so use later windows to compare throughput. Leave `--verbose` off to avoid synchronizing loss values every batch.

Each epoch logs BDD100K validation loss, metrics, and examples, using EMA weights when enabled. `Validation/Loss` and `Validation/BDD100K_Loss` both report the loss for the selected task(s). Lane-line IoU is pixel-level. `--resume` restores the automatic run ID and step counter. If using a custom directory, pass the same `--tensorboard DIR` again. For older checkpoints the initial step is estimated from completed epochs and the current loader length.

### Muon architecture

The Wide-8 encoder splits channels across an identity path and three depthwise 3×3 filters with matching padding. Dilations are (1, 2, 4) at 1/4 resolution and (1, 4, 8) at 1/8 resolution for all sizes. Weights from the previous (1, 2, 3) mixers still load, but the sampling pattern changes. Use revision `eb85012` to reproduce their original predictions, or retrain/fine-tune for Wide-8. This is not checkpoint-compatible with the former 1×7 and 7×1 branches. RMSNorm and a per-pixel SwiGLU mix channels using a hidden width equal to the channel width (1×), with learned LayerScale on the residual branch. Changing the SwiGLU hidden width is also not checkpoint-compatible with checkpoints trained using the former 4/3× width. Each stage ends with efficient channel attention (ECA). Stochastic depth increases from 0 to 0.1 within multi-block stages and is disabled for single-block stages.

`SpatialLinear` downsamples with successive depthwise 7×1 and 1×7 filters, each striding along one axis. Encoder fusions use depthwise 3×3 filters. Both paths apply a per-pixel linear projection, channel-wise RMSNorm and SiLU after spatial filtering. CAAM uses linear projections along the channel or node axis, followed by a per-pixel Linear → LayerNorm → SiLU projection instead of a dense 3×3 convolution.

All sizes use hybrid normalization: the stem, encoder spatial projections, CAAM output and post-CAAM linear projection use per-pixel RMSNorm with a learned offset. Each decoder refinement uses two-group GroupRMSNorm over spatial positions and channels within each group, with learned per-channel scale and bias. These layers do not track batch statistics. Older LayerNorm and GroupNorm weights have matching keys but produce different predictions; retrain rather than resuming those checkpoints.

The encoder runs once and its coarse 1/4-resolution skip projection is shared between heads. Dual-task models use independent learned 1/2-resolution fine skip projections for the drivable-area and lane decoders, both fed by the same encoder fine features; single-task models keep one fine projection. At 1/4 resolution each head predicts a gate from both decoder and skip features and applies it to a linear projection of the skip. At 1/2 resolution a cheaper channel-wise gate avoids a second high-resolution linear fusion. The final depthwise refinement uses a 3×3 kernel for drivable area and a 5×3 kernel for lane lines, preserving vertical shape bias while adding horizontal neighbors with matching `(2, 1)` padding. The final per-pixel `nn.Linear` is equivalent to a 1×1 convolution. Muon updates its weight and AdamW updates its bias. CAAM uses PyTorch SDPA with `scale=1.0` to preserve the original attention formula across all variants.

The lane head learns its final 2× upsampling: its classifier predicts `2 × 4` subpixel logits at half resolution and `PixelShuffle(2)` rearranges them, cropping the extra row or column for odd input dimensions. This changes the lane classifier weight shape and is not checkpoint-compatible with the former bilinear-upsampled lane classifier. The drivable-area head keeps the half-resolution classifier followed by bilinear upsampling.

Use the same model size and task for resume, evaluation, and inference. Only weights matching the current hybrid normalization, linear classifiers, lane PixelShuffle decoder, 5×3 lane refinement kernel, and independent dual-head fine skip projections are supported. Older BatchNorm, convolutional classifier, pre-PixelShuffle lane, 5×1 lane refinement, and pre-split dual-head checkpoints are not converted. In particular, older dual-head checkpoints store one shared `skip_projection.fine` weight, whereas dual-head models now expect `skip_projection.fine_da` and `skip_projection.fine_ll`; the shared `skip_projection.coarse` key is unchanged. Single-task checkpoints keep the `skip_projection.fine` key.

Training saves `model_<epoch>.pth` weights and a `checkpoint.pth.tar` in `--save-dir` (default: `testv3`). Use `--resume path/to/checkpoint.pth.tar` with the same model configuration and task to continue training. Resume requires both Muon and AdamW optimizer states.

## Evaluation and photo inference

```sh
uv run twinlitenetng eval --data-root /path/to/bdd100k --config nano --weight path/to/model.pth
uv run twinlitenetng infer --config nano --weight path/to/model.pth --source inference/images
```

`eval` reports BDD100K validation scores for the selected task(s).

For repeated inference with stable input shapes, `--compile` wraps only the model forward in `@torch.compile(mode="max-autotune", fullgraph=True, dynamic=True)`. It works with `eval` and `infer`. Compilation is lazy: the first call can take seconds and new shapes may trigger recompilation. Leave it off for one-off photos. For example:

```bash
uv run twinlitenetng infer --config nano --weight path/to/model.pth --source inference/images --device cuda --half --compile
```

Use the same `--config` and `--task` as the weights. With `--half`, evaluation or inference uses FP16 on CUDA. Inference accepts a photo, directory, or quoted glob and saves overlays to `inference/output` by default. Supported inputs are JPEG, PNG, WebP, and GIF (first frame). Video and webcam input are not supported without a separate video dependency.

## Tests

```sh
uv run --locked python -m unittest discover -s tests -v
```


## License

TwinLiteNetPlus is released under the [MIT Licence](LICENSE).

## Acknowledgements



* [TwinLiteNet](https://github.com/chequanghuy/TwinLiteNet)
* [Partial Class Activation Attention for Semantic Segmentation](https://github.com/lsa1997/PCAA)
* [ESPNet](https://github.com/sacmehta/ESPNet)

## Citation

```BibTeX
@article{CHE2025110694,
     title = {TwinLiteNet+: An enhanced multi-task segmentation model for autonomous driving},
     journal = {Computers and Electrical Engineering},
     volume = {128},
     pages = {110694},
     year = {2025},
     issn = {0045-7906},
     doi = {https://doi.org/10.1016/j.compeleceng.2025.110694},
     url = {https://www.sciencedirect.com/science/article/pii/S0045790625006378}
}
```

