# Prepare nuScenes

Obtain **v1.0 trainval**, the map expansion and the CAN bus expansion from [nuScenes](https://www.nuscenes.org/download). Keep samples, sweeps and lidar files available. The model uses camera inputs, while conversion and evaluation also read lidar metadata, point files and map annotations.

```text
EchoP/
├── data/
│   ├── can_bus/
│   └── nuscenes/
│       ├── maps/
│       │   └── expansion/
│       ├── samples/
│       ├── sweeps/
│       └── v1.0-trainval/
├── projects/
└── tools/
```

A symlink from `data/nuscenes` to a dataset volume works. Run conversion from the repository root so the camera paths stored in the annotations stay valid.

```bash
python tools/data_converter/vad_nuscenes_converter.py nuscenes \
  --root-path ./data/nuscenes --out-dir ./data/nuscenes \
  --extra-tag vad_nuscenes --version v1.0 --canbus ./data
```

The [converter](../tools/data_converter/vad_nuscenes_converter.py) generates `vad_nuscenes_infos_temporal_train.pkl` and `vad_nuscenes_infos_temporal_val.pkl` under `data/nuscenes/`. It writes these names on each run. Use a new output directory to keep existing annotations. The optional `--include-test` flag additionally requires the official test split.

The validation pipeline expects temporal ego commands, future trajectories, masks and scene metadata. Standard detection-only annotation files lack these fields. Evaluation can generate `nuscenes_map_anns_val.json` in the dataset directory, so allow write access there. Use only trusted pickle files and checkpoints.

Return to [training and evaluation](../README.md#train-and-evaluate-on-nuscenes).
