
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

The project targets Python 3.14 and declares only PyTorch, torchvision, and tqdm as runtime dependencies. The CLI uses CUDA when available and otherwise runs on CPU. To override this, pass `--device cpu`, `--device cuda`, or `--device cuda:0` to a subcommand.


## Model weights

This version uses SiLU activations. The [original pretrained weights](https://drive.google.com/drive/folders/1EqBzUw0b17aEumZmWYrGZmbx_XJqU-vz?usp=sharing) and other checkpoints trained with PReLU are not compatible. Train this variant before running evaluation or inference.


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

Pass the dataset path with `--data-root` (default: `../bdd100k`). Each photo and its paired PNG annotations must share a filename stem. Single-task training and evaluation read only the selected annotation directory.

## Training

```sh
uv run twinlitenetng train --data-root /path/to/bdd100k --config nano --ema
uv run twinlitenetng train --data-root /path/to/bdd100k --config nano --task LL --ema
```

Use `--task DA` for drivable area only, `--task LL` for lane lines only, or omit it to train both. Choose `nano`, `small`, `medium`, or `large` with `--config`. To override hyperparameters, pass `--hyp path/to/overrides.toml`; omitted keys retain their defaults. See [the TOML example](src/twinlitenetng/hyperparameters/twinlitev2_hyper.toml) for all settings. Legacy YAML files are no longer read.

For FP32 CUDA training without the training objective's CUDA graph replay pool, use `--low-vram` (implies `--compile`):

```bash
uv run twinlitenetng train --data-root /path/to/bdd100k --config muon-nano --device cuda --compile --ema --low-vram
```

Low-memory mode uses neither BF16/FP16 autocast nor gradient scaling. Training and validation use FP32 model inputs and weights. The objective, backward, Muon, enabled EMA and compiled augmentations still run on CUDA. For full batches, AOTAutograd selectively recomputes activations during backward using a 0.5 activation budget. This is a tradeoff between saved activations and extra computation, not a cap on total VRAM. The budget is scoped to the low-memory objective via PyTorch's private `torch._functorch.config.patch` API (tested on PyTorch 2.15). Disabling objective replay can also reduce reserved memory at the cost of throughput. In both compiled modes, CUDA preprocessing stores a single boolean mask per task instead of two FP32 channels (1 vs 8 bytes per pixel). The standard loss reconstructs the channels internally. On NVIDIA CUDA, `--low-vram` uses a Triton focal/Tversky loss for FP32 logits and compact masks. It reduces both classes in tiles, then recomputes probabilities in backward rather than saving full-resolution maps. This path requires Triton with `torch.library.wrap_triton` and supports first-order gradients. Unsupported shapes, layouts and one-hot targets use the standard loss. CPU and standard training do not import the Triton kernels.

For standard CUDA training with compilation, opt in with `--compile`:

```bash
uv run twinlitenetng train --data-root /path/to/bdd100k --config muon-nano --device cuda --compile --ema
```

Workers read and decode images and masks on CPU. The main process transfers pinned samples before resizing, augmentation, padding, and target construction. Warp, HSV, bilateral and Gaussian filtering run as separate dynamic-shape `@torch.compile` CUDA kernels. Sampled values are tensor inputs rather than Python constants, so changing gains or blur radii does not require a separate graph. Flip, crop, resizing, padding and label construction stay eager on CUDA. Random choices, file decoding, optimizer orchestration, logging and checkpoint I/O still use the host.

`@torch.compile(mode="reduce-overhead")` covers normalization, the network, focal/Tversky losses, and their AOTAutograd backward. The native Muon update is compiled separately without CUDA graph replay to protect backward gradient storage. AdamW uses its fused CUDA implementation. With `--ema`, a separate full graph updates the CUDA step counter, decay schedule and floating-point shadow weights, including BatchNorm running statistics. The checkpoint still stores an integer update count. EMA and augmentation disable CUDA graph replay because they mutate persistent state or return data needed by later calls. Validation metrics stay on device. Training still saves the original model keys and can resume with or without `--compile`.

Compilation and graph capture cost time and memory. The training objective and Muon update each require a full graph (`fullgraph=True`). A short final batch runs the objective and backward eagerly on CUDA instead of specializing another graph, padding, or dropping samples. If the entire dataset is smaller than the requested batch, its actual size is the compiled size. A new training run (including resume) creates a new optimizer and may compile or capture again. Full-resolution transfers can increase pinned memory use; reduce `--num-workers` or `--batch-size` if needed. Avoid `--verbose` when timing because scalar logging synchronizes CUDA. Run `TWIN_TEST_COMPILE=1 uv run python -m unittest discover -s tests` to include the CUDA training/resume integration test.

All configurations use `torch.optim.Muon` for linear, convolutional (including depthwise, ECA and transposed convolution) and gate slope weights. Kernels keep their original model shapes; the optimizer uses shared-storage `[weight.shape[0], -1]` matrices and reshapes gradients before unscaling. This gives one row per filter for standard and depthwise convolutions, one per input channel for transposed convolution, and a column vector for `gate_scale`. AdamW handles normalization parameters, residual LayerScale and all biases. Both optimizers follow the same learning-rate schedule.

For the experimental architecture, use `--config muon-nano`, `muon-small`, `muon-medium`, or `muon-large`. At 1/4 and 1/8 resolution the encoder splits channels across an identity path and depthwise 3×3, 1×7 and 7×1 filters. RMSNorm and a per-pixel SwiGLU mix channels, with learned LayerScale on the residual branch. Each stage ends with efficient channel attention (ECA). Stochastic depth increases from 0 to 0.1 within multi-block stages and is disabled for single-block stages.

`SpatialLinear` downsamples with successive depthwise 7×1 and 1×7 filters, each striding along one axis. Encoder fusions use depthwise 3×3 filters. Both paths apply a per-pixel linear projection, channel-wise RMSNorm and SiLU after spatial filtering. CAAM uses linear projections along the channel or node axis, followed by a per-pixel Linear → LayerNorm → SiLU projection instead of a dense 3×3 convolution.

New `muon-*` models use hybrid normalization: the stem, encoder spatial projections and CAAM output use per-pixel RMSNorm with a learned offset. Each decoder refinement uses GroupNorm with the largest channel divisor up to eight groups. These layers do not track batch statistics. The original `nano`, `small`, `medium` and `large` configs retain BatchNorm. Evaluation, inference and resume automatically preserve the old BatchNorm architecture for compatible checkpoints containing stem running statistics. Train from scratch to use hybrid normalization.

The decoder shares learned skip features between heads. At 1/4 resolution each head predicts a gate from both decoder and skip features and applies it to a linear projection of the skip. At 1/2 resolution a cheaper channel-wise gate avoids a second high-resolution linear fusion. The final depthwise refinement uses a 3×3 kernel for drivable area and a vertical 5×1 kernel for lane lines. The final per-pixel `nn.Linear` is equivalent to a 1×1 convolution. Muon updates its weight and AdamW updates its bias. Compatible checkpoints with the old 1×1 classifier load automatically; resume retains optimizer states for unchanged assignments and initializes fresh Muon momentum for reassigned weights. CAAM uses PyTorch SDPA with `scale=1.0` to preserve the original attention formula across all variants.

Train from scratch and use the same `muon-*` configuration and task for resume, evaluation, and inference. Earlier `muon-*` checkpoints, including those from `d495331`, are incompatible with these encoder, attention, and decoder changes. The four baseline architectures are unchanged. Validate accuracy and latency on your target device before switching.

Training saves `model_<epoch>.pth` weights and a `checkpoint.pth.tar` in `--save-dir` (default: `testv3`). Use `--resume path/to/checkpoint.pth.tar` with the same model configuration and task to continue training. AdamW-only checkpoints from a matching SiLU model restore the model, epoch, and EMA (if enabled), but start with fresh optimizer states.

## Evaluation and photo inference

```sh
uv run twinlitenetng eval --data-root /path/to/bdd100k --config nano --weight pretrained/nano.pth
uv run twinlitenetng infer --config nano --weight pretrained/nano.pth --source inference/images
```

For `muon-*` checkpoints, add `--fuse` to `eval` or `infer` to make an inference-only copy after loading weights:

```bash
uv run twinlitenetng infer --config muon-nano --weight path/to/model.pth --source inference/images --device cuda --half --fuse
```

Fusion keeps input-dependent RMSNorm and GroupNorm intact. For legacy Muon checkpoints it folds fixed BatchNorm statistics into the stem, encoder projections and decoder kernels in FP32 before optional FP16 conversion. Decoder residuals become unit center taps in the depthwise kernels. Stacking the two SwiGLU input matrices saves a projection launch without reducing their arithmetic. Training still uses separate Muon matrices; use the original checkpoint for training or resume, not the fused state. Rounding can change logits slightly. Benchmark on your device: copying and folding add startup cost, especially for single photos.

For repeated inference with stable input shapes, `--compile` wraps only the model forward in `@torch.compile(mode="reduce-overhead")`. It works with `eval` and `infer`, independently of `--fuse`. Compilation is lazy: the first call can take seconds, new shapes may trigger recompilation, and CUDA graphs can use additional memory. Leave it off for one-off photos. For example:

```bash
uv run twinlitenetng infer --config muon-nano --weight path/to/model.pth --source inference/images --device cuda --half --fuse --compile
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

