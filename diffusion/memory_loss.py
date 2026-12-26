"""Compare GIDD and clean-token cross-entropy with independent Uniform noise on toy8."""
from .memory_noise import _compare_memory
from .memory_order import CHECKPOINTS, _cli


def compare_losses(checkpoint_dir=CHECKPOINTS, **options):
    """Vary only the Uniform denoising objective, keeping both memory probes."""
    return _compare_memory(checkpoint_dir, vary_loss=True, **options)


if __name__ == "__main__":
    _cli(compare_losses, __doc__)
