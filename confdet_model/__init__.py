__version__ = "0.1.0"

from .tasks import TaskType
from .utils import ConfDetVisualize


def __getattr__(name):
    if name == "ConfDetWrapper":
        from .wrapper import ConfDetWrapper

        return ConfDetWrapper
    raise AttributeError(name)


__all__ = ["ConfDetWrapper", "TaskType", "ConfDetVisualize"]
