"""Own ZeRO-3 layout decisions for eager, compiled and direct backward."""
from contextlib import contextmanager, nullcontext
from functools import wraps
from math import prod
from operator import index
import sys
from threading import local

from ._common import replace

# Match the core's thread-local backward and leaf resolver scopes. A missing
# engine is distinct from a present engine returning None for a particular leaf.
_active = local()
_OWNER = object()


def _logical_shape(parameter, status):
    if (getattr(parameter, "ds_id", None) is None
            or getattr(parameter, "ds_tensor", None) is None):
        return None
    state = getattr(parameter, "ds_status", None)
    if state is not status.NOT_AVAILABLE and state is not status.AVAILABLE:
        return None
    try:
        shape = tuple(map(index, parameter.ds_shape))
        count = index(parameter.ds_numel)
    except (AttributeError, TypeError):
        return None
    if not shape or any(size <= 0 for size in shape) or prod(shape) != count:
        return None
    return shape


def _full_gradient(parameter, gradient, status, shape):
    if shape is None or parameter.ds_status is not status.NOT_AVAILABLE:
        return None
    if (tuple(getattr(parameter, "shape", ())) != (0,) or not callable(getattr(parameter, "numel", None))
            or parameter.numel() != 0):
        return None
    if (tuple(getattr(gradient, "shape", ())) != shape or not callable(getattr(gradient, "numel", None))
            or gradient.numel() != parameter.ds_numel):
        return None
    if (getattr(gradient, "dtype", None) is None or gradient.dtype != getattr(parameter, "dtype", None)
            or getattr(gradient, "device", None) is None or gradient.device != getattr(parameter, "device", None)):
        return None
    # DeepSpeed partitions the actual full gradient after backward.
    return gradient


def released_gradient(parameter, gradient):
    """A direct Tensor.backward has no engine owner list. Never import DS here."""
    if not hasattr(parameter, "ds_status"):
        return None
    module = sys.modules.get("deepspeed.runtime.zero.partition_parameters")
    status = getattr(module, "ZeroParamStatus", None)
    if status is None:
        return None
    return _full_gradient(parameter, gradient, status, _logical_shape(parameter, status))


def _layout_scope(task, shape, resolve):
    combined = getattr(task, "partitioned_parameter_backward_scope", None)
    if combined is not None:
        return combined(shape, resolve)
    # The published compat pin predates checkpoint holder materialization.
    return task.leaf_gradient_layout_scope(resolve)


@contextmanager
def engine_scope(engine):
    previous = getattr(_active, "shape", None)
    if engine.zero_optimization_stage() != 3:
        # An ordinary engine owns no partitioned leaves. When nested inside
        # ZeRO-3, hide the outer checkpoint shape as well as its gradient.
        def ordinary(*_):
            return None

        scope = nullcontext()
        if previous is not None:
            from jittor.compat.torch import gradient_task
            scope = _layout_scope(gradient_task, ordinary, ordinary)
        _active.shape = ordinary
        try:
            with scope:
                yield
        finally:
            _active.shape = previous
        return

    from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
    from jittor.compat.torch import gradient_task

    owned = {id(p): p for p in engine.module.parameters()}

    def shape(parameter):
        if owned.get(id(parameter)) is not parameter:
            return None
        if previous is not None and previous(parameter) is None:
            return None
        return _logical_shape(parameter, ZeroParamStatus)

    def resolve(parameter, gradient):
        return _full_gradient(parameter, gradient, ZeroParamStatus, shape(parameter))

    _active.shape = shape
    try:
        with _layout_scope(gradient_task, shape, resolve):
            yield
    finally:
        _active.shape = previous


def install_tensor_backward(torch):
    try:
        from jittor.compat.torch.gradient_task import leaf_gradient_layout_scope
    except ModuleNotFoundError as error:
        if error.name == "jittor.compat.torch.gradient_task":
            return False
        raise

    original = torch.Tensor.backward
    if getattr(original, "_zero_layout_owner", None) is _OWNER:
        return True

    @wraps(original)
    def backward(self, *args, **kwargs):
        if getattr(_active, "shape", None) is not None:
            return original(self, *args, **kwargs)
        with leaf_gradient_layout_scope(released_gradient):
            return original(self, *args, **kwargs)

    backward._zero_layout_owner = _OWNER
    replace(torch.Tensor, "backward", backward, original)
    return True


def install_engine_backward(engine):
    """Compiled engines keep the same backward entry point as eager engines."""
    original = engine.backward
    if getattr(original, "_zero_engine_owner", None) is _OWNER:
        return

    @wraps(original)
    def backward(self, *args, **kwargs):
        with engine_scope(self):
            return original(self, *args, **kwargs)

    backward._zero_engine_owner = _OWNER
    replace(engine, "backward", backward, original)
