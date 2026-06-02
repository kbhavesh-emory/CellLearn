# celllearn — self-learning cell-annotation system for BDSA / WSI

Turn pathologist annotations in **BDSA** (Digital Slide Archive / Girder) into
ground-truth training data that **continuously improves predictions on unseen
whole-slide images**.

```
 new annotation ─► harvest ─► dataset ─► train ─► FAISS index
                                                     │
        retrain ◄─ human review ◄─ upload ◄─ whole-slide inference
```

Every stage from the brief is implemented as a real, importable module — no
pseudocode. Heavy/gated components (UNI/CONCH/Virchow, CellViT/HoverNet) are
integrated behind a registry with graceful fallbacks to open models
(Phikon/DINOv2/ResNet-50) and a runnable blob+foundation detector.

---

## Architecture → code map

| Stage | What | Module |
|------|------|--------|
| 1 | Annotation harvesting → `annotations.csv` / `.json` | `bdsa/connector.py`, `bdsa/harvester.py` |
| 2 | ROI dataset builder (train/val/test class folders) | `data/roi_extractor.py`, `data/dataset_builder.py` |
| 3 | Augmentation (Albumentations/MONAI, stain norm + H&E perturb) | `data/augment.py` |
| 4 | Foundation-model training (UNI/CONCH/Virchow/Phikon/DINOv2) | `models/foundation.py`, `models/classifier.py`, `models/train.py` |
| 5 | Cell-detection engine (CellViT/HoverNet/StarDist/MaskRCNN/blob) | `models/detection.py` |
| 6 | Whole-slide inference (Otsu tissue → tile → infer → NMS/WBF) | `wsi/tissue.py`, `wsi/tiling.py`, `inference/` |
| 7 | FAISS similarity-based annotation matching | `similarity/faiss_index.py` |
| 8 | Active learning (low-confidence → `Review_Cell_NNN`) | `active_learning/loop.py` |
| 9 | BDSA upload (`AI_Cell_v1` circles, conf/class/version) | `bdsa/uploader.py` |
| 10 | Continuous-learning orchestration | `pipeline.py`, `cli.py` |

## Project structure

```
ROI-BDSA/
├── celllearn/
│   ├── config.py  logging_utils.py  pipeline.py  cli.py
│   ├── bdsa/        connector.py  harvester.py  uploader.py
│   ├── wsi/         reader.py  tissue.py  tiling.py
│   ├── data/        roi_extractor.py  dataset_builder.py  augment.py  torch_dataset.py
│   ├── models/      foundation.py  classifier.py  train.py  detection.py
│   ├── similarity/  faiss_index.py
│   ├── inference/   wsi_inference.py  nms.py
│   └── active_learning/  loop.py
├── configs/default.yaml
├── docker/   Dockerfile  docker-compose.yml
├── slurm/    train.sbatch  infer.sbatch
├── requirements.txt   pyproject.toml
└── draw-initial-rois.ipynb        # original interactive notebook (demo)
```

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .                       # or: pip install -r requirements.txt
# optional detectors:
pip install -e ".[stardist]"           # StarDist
pip install -e ".[hovernet]"           # HoverNet via tiatoolbox
```

System deps: `openslide-tools libopenslide0 libgl1` (already handled in Docker).

## Configure

Everything lives in `configs/default.yaml`. Put the BDSA key in the environment
(preferred over the in-file dev fallback):

```bash
export BDSA_API_KEY=********
export HF_TOKEN=********                # only for gated UNI/CONCH/Virchow
```

Set `data.gt_item_ids` (annotated slides) and `data.unknown_item_ids` (targets).

## Quickstart

```bash
celllearn run                          # Stages 1→9 end-to-end (default config)

# or step by step:
celllearn harvest                      # annotations.csv / annotations.json
celllearn dataset                      # runs/dataset/{train,val,test}/<class>/
celllearn train  --set model.encoder=phikon model.freeze_encoder=true
celllearn index                        # FAISS index of annotated cells
celllearn infer   <ITEM_ID>            # whole-slide detection
celllearn upload  <ITEM_ID>            # push AI_Cell_v1 circles to BDSA
celllearn review  <ITEM_ID>            # push Review_Cell_NNN (active learning)
celllearn similar <ITEM_ID>            # "find cells like my annotations"

# after a pathologist reviews/approves on BDSA:
celllearn retrain                      # re-harvest approved + train v+1
```

Override any key inline: `celllearn train --set model.encoder=uni model.batch_size=32 model.grad_accum=4`.

## Choosing the model

`model.encoder` priority: **uni → conch → virchow → phikon → dinov2 → resnet50**.
The loader tries your choice, then falls back down the list, so it always loads.
`model.freeze_encoder=true` = linear-probe/transfer (fast, label-efficient — best
for few annotations); `false` = full fine-tune.

`detection.engine`: `blob_foundation` (default, uses the trained classifier),
`stardist`, `hovernet`, `cellvit`, `maskrcnn`.

## Deployment

**Docker**
```bash
cd docker && BDSA_API_KEY=*** docker compose run --rm celllearn run
```

**SLURM (Tesla P100 16 GB)**
```bash
sbatch slurm/train.sbatch                                   # harvest+dataset+train+index
ITEMS="id1 id2 id3" sbatch --array=0-2 slurm/infer.sbatch   # fan-out inference
```

## Performance

Tuned for a single 16 GB GPU: fp16 **AMP** (`model.amp`), **gradient accumulation**
(`model.grad_accum`), **`torch.compile`** on the encoder, **multi-worker**
dataloaders, batched inference (`inference.batch_size`), frozen-encoder forward
under `no_grad`, and **memory-efficient WSI reading** (tiles fetched per-region at
`data.work_downsample`, never the whole slide). On P100 keep fp16 (no bf16/TF32).

## How it self-improves

1. A pathologist circles cells in BDSA.
2. `harvest` + `dataset` turn every circle into a labelled patch (+ mined negatives).
3. `train` fits a foundation-model classifier; `index` embeds the exemplars.
4. `infer` detects matching cells on unseen slides; `upload` writes `AI_*_v{n}` circles.
5. Low-confidence cells become `Review_Cell_NNN` for human confirmation (`review`).
6. Approved annotations are re-harvested by `retrain`, producing model **v{n+1}**.

More annotations ⇒ better model ⇒ better predictions — automatically.
