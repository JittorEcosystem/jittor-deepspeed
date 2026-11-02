"""Small official DeepSpeed Engine example; configure the Jittor frontend first."""
import argparse
import os
from pathlib import Path
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--steps', type=int, default=3)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error('--steps must be positive')
    if os.environ.get("DS_ACCELERATOR", args.device) != args.device:
        raise RuntimeError("DS_ACCELERATOR differs from --device")
    os.environ["DS_ACCELERATOR"] = args.device
    import torch
    import jittor as jt
    if not issubclass(torch.Tensor, jt.Var):
        raise RuntimeError('Activate the Jittor Torch frontend before this example')
    if args.device == 'cuda' and (getattr(torch.version, 'hip', None) or jt.capability.accelerator('cuda').evidence.get('build_backend') != 'cuda'):
        raise RuntimeError('CUDA request requires an actual NVIDIA CUDA backend')
    from jittor_deepspeed import arm
    arm()
    import deepspeed
    with tempfile.TemporaryDirectory() as temporary, jt.runtime.scope(use_cuda=int(args.device == 'cuda'), backend_fallback='error'):
        before = int(jt.core.backend_fallback_count())
        deepspeed.init_distributed(dist_backend='nccl' if args.device == 'cuda' else 'gloo',
            auto_mpi_discovery=False, rank=0, world_size=1,
            init_method=(Path(temporary) / 'rendezvous').as_uri())
        try:
            torch.manual_seed(7)
            model = torch.nn.Linear(16, 4).to(args.device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)
            engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer,
                config={'train_batch_size': 8, 'train_micro_batch_size_per_gpu': 8,
                        'zero_optimization': {'stage': 0}, 'fp16': {'enabled': False}},
                dist_init_required=False)
            inputs = torch.randn(8, 16, device=args.device)
            targets = torch.randn(8, 4, device=args.device)
            for step in range(args.steps):
                loss = torch.nn.functional.mse_loss(engine(inputs), targets)
                engine.backward(loss)
                engine.step()
                print('step', step, 'loss', loss.item())
            jt.sync_all()
            if int(jt.core.backend_fallback_count()) != before:
                raise RuntimeError('Device fallback occurred')
        finally:
            torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
