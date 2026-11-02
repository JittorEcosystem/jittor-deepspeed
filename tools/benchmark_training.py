"""Synchronized single-rank DeepSpeed training microbenchmarks using its official Engine."""
import argparse
from contextlib import ExitStack
import math
from pathlib import Path
import statistics
import tempfile
import time
from runtime_support import execution, finish, prepare_output, synchronize, write_record

SCENARIOS = {'basic': {'zero_stage': 0, 'accumulation': 1},
             'accumulation': {'zero_stage': 0, 'accumulation': 4},
             'zero2': {'zero_stage': 2, 'accumulation': 1}}


def validate_args(args):
    for key in ('steps', 'batch_size', 'hidden_size'):
        if getattr(args, key) <= 0:
            raise ValueError(key + ' must be positive')
    if args.warmup < 0:
        raise ValueError('warmup cannot be negative')


def config_for(scenario, batch_size):
    selected = SCENARIOS[scenario]
    return {'train_micro_batch_size_per_gpu': batch_size,
            'gradient_accumulation_steps': selected['accumulation'],
            'train_batch_size': batch_size * selected['accumulation'],
            'zero_optimization': {'stage': selected['zero_stage']},
            'zero_allow_untested_optimizer': True,
            'fp16': {'enabled': False}, 'bf16': {'enabled': False},
            'steps_per_print': 1000000}


def summarize(durations, samples_per_step):
    if not durations or any(not math.isfinite(t) or t <= 0 for t in durations):
        raise ValueError('Invalid synchronized durations')
    return {'step_latency_median_seconds': statistics.median(durations),
            'step_latency_mean_seconds': statistics.mean(durations),
            'samples_per_second': samples_per_step * len(durations) / sum(durations),
            'optimizer_updates': len(durations)}


def run(args):
    validate_args(args)
    output = prepare_output(args.output)
    config = config_for(args.scenario, args.batch_size)
    record = {'kind': 'training_benchmark', 'scope': 'single-rank synthetic MLP microbenchmark; not production model end-to-end performance', 'scenario': args.scenario, 'exit_code': 1,
              'config': config, 'dimensions': {'batch_size': args.batch_size, 'hidden_size': args.hidden_size},
              'precision': 'float32', 'seed': args.seed, 'warmup_updates': args.warmup,
              'measured_updates': args.steps, 'world_size': 1, 'timing_scope': 'forward/backward/step plus scalar loss read; synchronization at update boundaries',
              'durations_seconds': [], 'losses': []}
    try:
        with ExitStack() as stack:
            torch, jt, deepspeed = execution(args.backend, args.device, stack, record)
            if torch.distributed.is_initialized():
                raise RuntimeError('Benchmark requires its own single-rank process group')
            scratch = stack.enter_context(tempfile.TemporaryDirectory(dir=output.parent))
            deepspeed.init_distributed(dist_backend='nccl' if args.device == 'cuda' else 'gloo',
                auto_mpi_discovery=False, rank=0, world_size=1,
                init_method=(Path(scratch) / 'rendezvous').as_uri())
            stack.callback(torch.distributed.destroy_process_group)
            torch.manual_seed(args.seed)
            model = torch.nn.Sequential(torch.nn.Linear(args.hidden_size, args.hidden_size),
                torch.nn.GELU(), torch.nn.Linear(args.hidden_size, args.hidden_size)).to(args.device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)
            engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer,
                model_parameters=model.parameters(), config=config, dist_init_required=False)
            engine.train()
            record['observed_zero_stage'] = engine.zero_optimization_stage()
            if record['observed_zero_stage'] != SCENARIOS[args.scenario]['zero_stage']:
                raise RuntimeError('Engine ZeRO stage differs from requested scenario')
            devices = sorted({str(p.device).split(':')[0] for p in engine.module.parameters()})
            if devices != [args.device]:
                raise RuntimeError('Model parameters are on the wrong device')
            record['parameter_devices'] = devices
            record['parameter_count'] = sum(p.numel() for p in model.parameters())
            inputs = torch.randn(args.batch_size, args.hidden_size, device=args.device)
            targets = torch.randn_like(inputs)
            accumulation = config['gradient_accumulation_steps']
            initial_updates = engine.global_steps
            for index in range(args.warmup + args.steps):
                synchronize(torch, jt, args.backend, args.device)
                started = time.perf_counter()
                for _ in range(accumulation):
                    loss = torch.nn.functional.mse_loss(engine(inputs), targets)
                    engine.backward(loss)
                    engine.step()
                    value = float(loss.item())
                    if not math.isfinite(value):
                        raise RuntimeError('Nonfinite training loss')
                synchronize(torch, jt, args.backend, args.device)
                elapsed = time.perf_counter() - started
                if index >= args.warmup:
                    record['durations_seconds'].append(elapsed)
                    record['losses'].append(value)
            if engine.global_steps - initial_updates != args.warmup + args.steps:
                raise RuntimeError('Engine optimizer-update count differs from measured steps')
            finish(torch, jt, args.backend, args.device, record)
            record['metrics'] = summarize(record['durations_seconds'], args.batch_size * accumulation)
            record['exit_code'] = 0
    except Exception as error:
        record.update(error_type=type(error).__name__, error=str(error), exit_code=1)
        record.pop('metrics', None)
        raise
    finally:
        write_record(output, record)
    print(record['metrics'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('jittor', 'torch'), required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--scenario', choices=tuple(SCENARIOS), default='basic')
    parser.add_argument('--steps', type=int, default=20)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--hidden-size', type=int, default=256)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
