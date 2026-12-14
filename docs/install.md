# Environment setup

The archived training log records Python 3.8, PyTorch 1.9.1, CUDA 11.1, MMCV 1.4.0 and MMDetection3D 0.17.1. Use a Linux machine with an NVIDIA GPU, a CUDA 11.1 development toolkit and a compatible C++ compiler. The compiled operators require a matching PyTorch and CUDA build.

## Create the environment

```bash
git clone https://github.com/JT-Sun/EchoP.git
cd EchoP
conda create -n echop python=3.8 -y
conda activate echop
python -m pip install 'pip<24.1' setuptools==61.2.0 wheel 'Cython<3' numpy==1.19.5
python -m pip install torch==1.9.1+cu111 torchvision==0.10.1+cu111 \
  -f https://download.pytorch.org/whl/torch_stable.html
python -m pip install mmcv-full==1.4.0 \
  -f https://download.openmmlab.com/mmcv/dist/cu111/torch1.9.0/index.html
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation \
  'git+https://github.com/open-mmlab/mmdetection3d.git@v0.17.1'
```

The [requirements](../requirements.txt) select the training dependencies from the archived environment. Install the full CUDA build of MMCV only once. A separate checkout of SSR is unnecessary.

## Verify the plugin

```bash
python -m pip check
python - <<'PY'
import torch, mmcv, mmdet, mmdet3d
import projects.mmdet3d_plugin
from mmdet.models import DETECTORS
assert torch.cuda.is_available()
assert DETECTORS.get('SSR') is not None
print(torch.__version__, mmcv.__version__, mmdet.__version__, mmdet3d.__version__)
PY
python -m unittest discover -s tests -v
```

The unit tests need only CPU PyTorch and the standard library. They check command reversal, configuration values and route validation. The plugin import additionally exercises CUDA extension loading. Continue with [nuScenes preparation](prepare_dataset.md).
