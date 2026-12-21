"""Single-rank upstream Engine regression. No training data or network is needed."""

from importlib import metadata

import pytest


@pytest.fixture(scope="module")
def cpu_group(tmp_path_factory):
    # DeepSpeed caches the world group. Its lifetime must span the engines
    # created by this test module, including the optimizer's final gather.
    try:
        metadata.version("deepspeed")
    except metadata.PackageNotFoundError:
        pytest.skip("Install the upstream extra to run the single-rank Engine test")

    import jittor as jt
    import torch
    from jittor._runtime.fallback import forbid_backend_fallbacks
    from jittor_deepspeed import arm

    assert not torch.distributed.is_initialized(), "Use a fresh, single-rank CPU process"
    tmp_path = tmp_path_factory.mktemp("zero")
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("DS_ACCELERATOR", "cpu")
        for name, value in {"RANK": "0", "LOCAL_RANK": "0", "LOCAL_WORLD_SIZE": "1", "WORLD_SIZE": "1"}.items():
            monkeypatch.setenv(name, value)
        arm()
        import deepspeed

        assert deepspeed.accelerator.get_accelerator().device_name() == "cpu"
        with jt.runtime.scope(use_cuda=0), forbid_backend_fallbacks():
            deepspeed.init_distributed(
                dist_backend="gloo", auto_mpi_discovery=False, rank=0, world_size=1,
                init_method=(tmp_path / "rendezvous").as_uri())
            try:
                yield deepspeed
            finally:
                torch.distributed.destroy_process_group()


@pytest.mark.parametrize("stage", [0, 1, 2, 3])
def test_engine_step_with_real_zero_partitions(cpu_group, stage):
    import jittor as jt
    import torch
    from deepspeed.utils import safe_get_full_grad

    deepspeed = cpu_group
    zero = {"stage": stage}
    if stage:
        zero.update(reduce_bucket_size=128, allgather_bucket_size=128, overlap_comm=False)
    if stage == 3:
        zero.update(stage3_param_persistence_threshold=0, stage3_prefetch_bucket_size=0)
    config = {
        "train_batch_size": 1,
        "train_micro_batch_size_per_gpu": 1,
        "zero_optimization": zero,
        "zero_allow_untested_optimizer": True,
        "fp16": {"enabled": False},
        "bf16": {"enabled": False},
    }
    model = torch.nn.Linear(2, 1, bias=False).to("cpu")
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[2., 3.]]))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=.125, weight_decay=0., betas=(.5, .5), foreach=False, fused=False)
    engine, _, _, _ = deepspeed.initialize(
        model=model, optimizer=optimizer, config=config, dist_init_required=False)
    assert engine.zero_optimization_stage() == stage
    for step in range(2):
        x = torch.tensor([[4., 5.]], requires_grad=True)
        loss = engine(x).sum()
        assert loss.item() == 23. - 1.125 * step
        if stage == 3 and step == 0:
            assert model.weight.numel() == 0
        engine.backward(loss)
        # dL/dx is the weight before the step. dL/dW stays constant,
        # so bias-corrected AdamW subtracts 1/8 from both components.
        assert x.grad.tolist() == [[2. - .125 * step, 3. - .125 * step]]
        grad = safe_get_full_grad(model.weight)
        assert grad is not None and grad.tolist() == [[4., 5.]]
        engine.step()
        assert engine.global_steps == step + 1
        with deepspeed.zero.GatheredParameters([model.weight], enabled=stage == 3):
            assert model.weight.tolist() == [[1.875 - .125 * step, 2.875 - .125 * step]]
    jt.sync_all(True)
