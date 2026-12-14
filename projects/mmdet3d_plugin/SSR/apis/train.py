# Modified for EchoP. See NOTICE for provenance.
from .mmdet_train import custom_train_detector


def custom_train_model(model, dataset, cfg, distributed=False, validate=False,
                       timestamp=None, eval_model=None, meta=None):
    """Start the detector runner with EchoP's dataset and hook registries."""
    custom_train_detector(
        model, dataset, cfg, distributed=distributed, validate=validate,
        timestamp=timestamp, eval_model=eval_model, meta=meta)
