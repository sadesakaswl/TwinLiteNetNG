# TwinLiteNetNG

A lightweight PyTorch model for drivable area (DA) and lane line (LL) segmentation, based on [TwinLiteNet+](https://github.com/chequanghuy/TwinLiteNetPlus). A shared encoder feeds two independent decoders, each with residual ConvSwiGLU after both RGB fusion stages. Train both tasks together or either one separately.

| Model | Parameters (DA + LL) |
|---|---:|
| `nano` | 34,499 |
| `small` | 123,020 |
| `medium` | 482,032 |
| `large` | 1,954,603 |

## Setup

Install [uv](https://docs.astral.sh/uv/) and run:

```sh
uv sync --locked
uv run twinlitenetng --help
```

Requires Python 3.14+. The CLI uses CUDA when available and falls back to CPU.

## Dataset

Download the BDD100K [images](https://bdd-data.berkeley.edu/), [DA masks](https://drive.google.com/file/d/1xy_DhUZRHR8yrZG3OwTQAHhYTnXn7URv/view?usp=sharing) and [LL masks](https://drive.google.com/file/d/1lDNTPIQj_YLNZVkksKM25CvCHuquJ8AP/view?usp=sharing). Match image and mask filenames, e.g. `frame.jpg` and `frame.png`.

```text
../bdd100k/
├── images/{train,val}/
├── drivable_area_annotations/{train,val}/
└── lane_line_annotations/{train,val}/
```

Use `--data-root` for a different location. Single-task training needs only the corresponding masks.

## Training

```sh
uv run twinlitenetng train --config large --batch-size 6
uv run tensorboard --logdir runs
```

Both tasks are enabled by default. Add `--task DA` or `--task LL` for a single task. See the [hyperparameters](src/twinlitenetng/hyperparameters/twinlitev2_hyper.toml) for `--hyp` overrides.

Weights are saved to `testv3/model_<epoch>.pth`. To resume, add `--resume testv3/checkpoint.pth.tar` to the training command.

## Evaluation and inference

Use the same `--config` and `--task` as training. Train from scratch: original TwinLiteNet+ and earlier NG checkpoints are incompatible with this ESP + RMSNorm architecture.

```sh
uv run twinlitenetng eval --config large --weight testv3/checkpoint.pth.tar
uv run twinlitenetng infer --config large --weight testv3/checkpoint.pth.tar --source inference/images
```

Image overlays are saved to `inference/output/`.

## Credits and license

Based on [TwinLiteNet+ (Che et al., 2025)](https://doi.org/10.1016/j.compeleceng.2025.110694), [TwinLiteNet](https://github.com/chequanghuy/TwinLiteNet), [PCAA](https://github.com/lsa1997/PCAA) and [ESPNet](https://github.com/sacmehta/ESPNet).

[MIT License](LICENSE)
