"""ONNX to VKOP Model Converter and Optimizer.

The top-level names are resolved on FIRST ACCESS (PEP 562) rather than at
import time. Importing this package used to pull in `converter` -> `optimizer`
-> onnxoptimizer and the whole pass pipeline, so even
`python -m onnx2vkop.cli --quant-scheme help` (and every test that only wants
`onnx2vkop.cli` or `onnx2vkop.quant_scheme`) paid for a converter import it
never used. `from onnx2vkop import ModelConverter` and `onnx2vkop.Node` keep
working unchanged; they just do the work when asked.
"""
import importlib

__version__ = "0.1.0"
__author__ = "Wan Junjie"
__email__ = "wan.junjie@foxmail.com"

# name -> (submodule, attribute) for the names this package re-exports.
_EXPORTS = {
    "ModelConverter": ("converter", "ModelConverter"),
    "DAGBasedModel": ("dag", "DAGBasedModel"),
    "Node": ("dag", "Node"),
    "FusionOptimizer": ("optimizer", "FusionOptimizer"),
    "InitializerMerger": ("optimizer", "InitializerMerger"),
    "ONNXOptimizer": ("optimizer", "ONNXOptimizer"),
    "Quantizer": ("optimizer", "Quantizer"),
    # The quantization resolution layer: cheap, and the CLI's argument parsing
    # needs it without the passes.
    "QuantScheme": ("quant_scheme", "QuantScheme"),
    "resolve_precision": ("quant_scheme", "resolve_precision"),
}

__all__ = [
    "ModelConverter",
    "ONNXOptimizer",
    "FusionOptimizer",
    "InitializerMerger",
    "Quantizer",
    "QuantScheme",
    "resolve_precision",
    "Node",
    "DAGBasedModel",
    "__version__",
]


def _load(spec):
    """Import `spec` ("module", "attr") from this package, falling back to the
    flat-module layout the CLI also supports."""
    submodule, attr = spec
    try:
        mod = importlib.import_module(f"{__name__}.{submodule}")
    except ImportError:  # flat-module layout (running from the package dir)
        mod = importlib.import_module(submodule)
    return getattr(mod, attr)


def __getattr__(name):
    spec = _EXPORTS.get(name)
    if spec is not None:
        value = _load(spec)
        globals()[name] = value          # cache: __getattr__ runs once
        return value
    # Any other attribute is a submodule (`onnx2vkop.dag`, `onnx2vkop.cli`, ...).
    # Importing it on access keeps `import onnx2vkop` side-effect free while
    # `onnx2vkop.dag.Node` still resolves.
    try:
        return importlib.import_module(f"{__name__}.{name}")
    except ImportError:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}") from None


def __dir__():
    return sorted(set(globals()) | set(__all__))
