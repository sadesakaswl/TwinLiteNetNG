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

Requires Python 3.14+. The CLI automatically uses the available PyTorch accelerator or falls back to CPU.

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

### IDD road supervision (enabled by default)

```sh
uv run twinlitenetng train --config large --batch-size 6 --no-idd  # BDD only
```

Merge both IDD parts under one root, preserving sequence directories:

```text
../IDD/leftImg8bit/train/<sequence>/<frame>_leftImg8bit.{png,jpg}
../IDD/gtFine/train/<sequence>/<frame>_gtFine_polygons.json
```

With `--task both` (default) or `--task DA`, training adds one shuffled IDD image per BDD step by default (6 BDD + 1 IDD for `--batch-size 6`). Use `--idd-root PATH` instead of `../IDD`, or `--no-idd` to train without IDD. `--task LL` skips IDD automatically. `road` is DA foreground, including opposing traffic lanes. Uncovered pixels, `drivable fallback`, `unlabeled`, `out of roi`, `rectification border` and `ego vehicle` are ignored; other labeled pixels are background. IDD contributes no LL loss. Validation stays BDD-only. Repeat any `--idd-root` or `--no-idd` override on resume.

### Optional LL hard negatives

Add `--ll-negatives reviewed.csv` to `train` (LL or both) and repeat it on resume. Each step samples one extra image with replacement. Only the reviewed box contributes a background focal loss (weight 0.1); DA, Tversky and validation stay BDD-only.

```csv
image,x1,y1,x2,y2
images/road.jpg,120,210,155,300
```

Paths are relative to the CSV. Use original pixel coordinates with exclusive right/bottom edges. Review each box for visible paint before inclusion; raw RDD2022 damage boxes can overlap lane lines.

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
