#!/usr/bin/env python3
"""
Single-GPU (or CPU) training script for interactive smoke testing.
Equivalent to scripts/train.py but:
  - uses 1 device instead of 8
  - drops the SLURM requeue plugin
  - NUGRAPH_RUN_DIR defaults to a tmp path if not set
"""
import torch
torch.multiprocessing.set_sharing_strategy('file_system')

import os
import sys
import argparse
import pathlib
import warnings
import pytorch_lightning as pl
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
import nugraph as ng

torch.set_num_threads(4)
torch.set_float32_matmul_precision('high')
warnings.filterwarnings('ignore', '.*TypedStorage is deprecated.*')

Data = ng.data.H5DataModule

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

def configure():
    ng2 = '--nugraph2' in sys.argv
    Model = ng.models.NuGraph2 if ng2 else ng.models.NuGraph3

    parser = argparse.ArgumentParser(description="Single-GPU smoke-test trainer")
    parser.add_argument('--nugraph2', action='store_true', default=False,
                        help='Use NuGraph2 instead of NuGraph3')
    parser.add_argument('--device', type=int, default=None,
                        help='GPU device index (omit for CPU)')
    parser.add_argument('--logger', type=str, default="tensorboard",
                        choices=("wandb", "tensorboard"))
    parser.add_argument('--name', type=str, default="smoke-test")
    parser.add_argument('--version', type=str, default="v0")
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--precision', type=str, default='32',
                        choices=('32', 'bf16-mixed'))
    parser = Data.add_data_args(parser)
    parser = Model.add_model_args(parser)
    return parser.parse_args(), Model


def train(args, Model):
    torch.manual_seed(1)

    run_dir = pathlib.Path(
        os.environ.get("NUGRAPH_RUN_DIR",
                       f"/tmp/nugraph-smoke/{args.name}/{args.version}")
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    # build transform kwargs from parsed flags
    transform_kwargs = {}
    if hasattr(args, 'use_pmt_pmt_edges'):
        transform_kwargs['use_pmt_pmt_edges'] = args.use_pmt_pmt_edges
    if hasattr(args, 'use_pmt_sp_edges'):
        transform_kwargs['use_pmt_sp_edges'] = args.use_pmt_sp_edges

    # only pass transform_kwargs if set, since older DataModules don't accept it
    extra = {'transform_kwargs': transform_kwargs} if transform_kwargs else {}
    nudata = Data(args.data_path, batch_size=args.batch_size,
                  model=Model, shuffle=args.shuffle,
                  balance_frac=args.balance_frac, num_workers=args.num_workers,
                  featext=args.featext, **extra)

    if args.resume:
        model = Model.load_from_checkpoint(args.resume)
    else:
        model = Model.from_args(args, nudata)

    logdir = os.environ.get("NUGRAPH_LOG", str(run_dir / "logs"))
    logger = pl.loggers.TensorBoardLogger(
        save_dir=logdir,
        name=args.name,
        version=args.version,
        default_hp_metric=False,
    )

    accelerator, devices = ng.util.configure_device(args.device)

    trainer = pl.Trainer(
        accelerator=accelerator,
        devices=1,          # single device for interactive use
        num_nodes=1,
        default_root_dir=str(run_dir),
        max_epochs=args.epochs,
        limit_train_batches=args.limit_train_batches,
        limit_val_batches=args.limit_val_batches,
        logger=logger,
        enable_progress_bar=True,
        enable_checkpointing=False,  # skip checkpointing for speed
    )

    trainer.fit(model, datamodule=nudata, ckpt_path=args.resume)


if __name__ == '__main__':
    args, Model = configure()
    train(args, Model)
