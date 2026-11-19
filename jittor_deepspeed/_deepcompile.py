"""Jittor-native support for the basic DeepCompile execution mode."""

from functools import wraps
import inspect


def _is_native_deepcompile_config(config):
    compile_config = getattr(config, "compile_config", None)
    if compile_config is None or not bool(getattr(compile_config, "deepcompile", False)):
        return False
    if not hasattr(compile_config, "passes") or getattr(compile_config, "passes", None):
        return False
    unsupported = (
        "free_activation",
        "offload_activation",
        "offload_opt_states",
        "offload_parameters",
        "symmetric_memory",
    )
    return not any(bool(getattr(compile_config, name, False))
                   for name in unsupported)


def _released_zero3_leaf_gradient(parameter, gradient):
    """Retain a full gradient while ZeRO-3 releases visible parameter data."""
    original_shape = getattr(parameter, "ds_shape", None)
    if getattr(parameter, "ds_id", None) is None or original_shape is None:
        return None
    if tuple(parameter.shape) == tuple(gradient.shape):
        return None
    if tuple(original_shape) != tuple(gradient.shape):
        return None
    return gradient


def install_engine(module, replace):
    engine = module.DeepSpeedEngine
    original_init = engine.__init__
    init_signature = inspect.signature(original_init)

    @wraps(original_init)
    def initialize(self, *args, **kwargs):
        bound = init_signature.bind(self, *args, **kwargs)
        config = bound.arguments.get("config_class")
        compile_config = getattr(config, "compile_config", None)
        if (compile_config is not None
                and bool(getattr(compile_config, "deepcompile", False))
                and not _is_native_deepcompile_config(config)):
            raise NotImplementedError(
                "This DeepCompile configuration requires FX passes that are unsupported on Jittor")
        if config is not None and config.elasticity_enabled:
            raise NotImplementedError("DeepSpeed elastic launch is unsupported on Jittor")
        return original_init(self, *args, **kwargs)

    replace(engine, "__init__", initialize, original_init)

    original_compile = engine.compile

    @wraps(original_compile)
    def compile_native(self, backend=None, compile_kwargs=None, schedule=None,
                       compiled_autograd_enabled=False):
        config = getattr(self, "_config", None)
        if not _is_native_deepcompile_config(config):
            call_kwargs = {}
            if backend is not None:
                call_kwargs["backend"] = backend
            if compile_kwargs is not None:
                call_kwargs["compile_kwargs"] = compile_kwargs
            if schedule is not None:
                call_kwargs["schedule"] = schedule
            call_kwargs["compiled_autograd_enabled"] = compiled_autograd_enabled
            return original_compile(self, **call_kwargs)
        if self.is_compiled:
            return None
        if schedule is not None:
            raise NotImplementedError(
                "Jittor-native DeepCompile does not accept FX pass schedules")
        if compiled_autograd_enabled:
            raise NotImplementedError(
                "Jittor-native DeepCompile does not use PyTorch compiled autograd")
        selected_backend = backend or "inductor"
        if selected_backend not in ("inductor", "eager"):
            raise NotImplementedError(
                "Jittor-native DeepCompile supports the eager and inductor API modes")
        kwargs = dict(compile_kwargs or {})
        if "backend" in kwargs:
            raise ValueError("Pass the DeepCompile backend with the backend argument")

        import torch
        compiled = torch.compile(self.module, backend=selected_backend, **kwargs)
        if compiled is not self.module:
            self.module = compiled
        self._set_deepcompile_active(False)
        self._is_compiled = True
        self._compile_kwargs = kwargs
        self._jittor_native_deepcompile = True
        return None

    replace(engine, "compile", compile_native, original_compile)

    original_backward = engine.backward

    @wraps(original_backward)
    def backward_with_released_zero3_layout(self, *args, **kwargs):
        if not getattr(self, "_jittor_native_deepcompile", False):
            return original_backward(self, *args, **kwargs)
        from jittor.compat.torch.gradient_task import leaf_gradient_layout_scope
        with leaf_gradient_layout_scope(_released_zero3_leaf_gradient):
            return original_backward(self, *args, **kwargs)

    replace(engine, "backward", backward_with_released_zero3_layout, original_backward)
