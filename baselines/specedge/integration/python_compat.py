"""Load the pinned SpecEdge runtime on Python 3.10 and 3.11."""

import importlib.util
import logging.handlers
import multiprocessing
import sys
from functools import wraps


def _load_module(name, path, original, replacement):
    if name in sys.modules:
        return sys.modules[name]
    source = path.read_text(encoding="utf-8")
    if source.count(original) != 1:
        raise RuntimeError(f"SpecEdge compatibility patch does not match {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    code = compile(source.replace(original, replacement), str(path), "exec", dont_inherit=True)
    sys.modules[name] = module
    try:
        exec(code, module.__dict__)
    except BaseException:
        del sys.modules[name]
        raise
    return module


def _queue_handler(listener, handlers, respect_handler_level=False):
    queue = multiprocessing.Queue(maxsize=-1)
    handler = logging.handlers.QueueHandler(queue)
    destinations = [handlers[index] for index in range(len(handlers))]
    handler.listener = listener(queue, *destinations, respect_handler_level=respect_handler_level)
    return handler


def _adapt_logging(log):
    original = log.get_default_log_config

    @wraps(original)
    def get_default_log_config(*args, **kwargs):
        config = original(*args, **kwargs)
        for handler in config["handlers"].values():
            if handler.get("class") != "logging.handlers.QueueHandler":
                continue
            handler.pop("class")
            handler.pop("queue")
            handler["()"] = _queue_handler
            handler["listener"] = log.QueueListener
            handler["handlers"] = [f"cfg://handlers.{name}" for name in handler["handlers"]]
        return config

    log.get_default_log_config = get_default_log_config


def client_log_config(log, directory, name):
    """Send client records directly to their process-local log and result files."""
    config = log.get_default_log_config(directory, name)
    for logger in config["loggers"].values():
        destinations = []
        for handler_name in logger["handlers"]:
            handler = config["handlers"].pop(handler_name)
            destinations.extend(path.removeprefix("cfg://handlers.") for path in handler["handlers"])
        logger["handlers"] = destinations
    return config


def load_official_logging(source_dir):
    if sys.version_info >= (3, 12) or "log" in sys.modules:
        return
    if sys.version_info < (3, 11):
        log = _load_module(
            "log", source_dir / "log.py", "from typing import ClassVar, Optional, Self",
            "from typing import ClassVar, Optional\nfrom typing_extensions import Self",
        )
    else:
        import log

    _adapt_logging(log)


def load_official_compat(source_dir):
    if sys.version_info >= (3, 12):
        return
    load_official_logging(source_dir)
    _load_module(
        "util", source_dir / "util.py", r"result.stdout.replace('\n', '\n  ')",
        "result.stdout.replace(chr(10), chr(10) + '  ')",
    )
