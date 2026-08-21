# Copyright (c) 2026 TsingMicro Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import logging
import sys
import io

PACKAGE_LOGGER_NAME = "raisa_inductor"
DEFAULT_LOG_FILE = "raisa_compiler.log"
DEFAULT_FORMAT = "%(asctime)s: %(filename)s(%(lineno)d) - %(levelname)s: %(message)s"
DEFAULT_DATEFMT = "%Y-%m-%d %H:%M"
RAISA_HANDLER_ATTR = "_raisa_handler"


def get_logger(name: str | None = None) -> logging.Logger:
    configure_logging(name=name if name is None else PACKAGE_LOGGER_NAME)
    return logging.getLogger(name or PACKAGE_LOGGER_NAME)


def configure_logging(
    level: int = logging.DEBUG,
    log_file: str = DEFAULT_LOG_FILE,
    console: bool = True,
    file: bool = True,
    force: bool = False,
    name: str = PACKAGE_LOGGER_NAME,
) -> logging.Logger:
    package_logger = logging.getLogger(name)
    package_logger.setLevel(level)
    package_logger.propagate = False

    if force:
        for handler in list(package_logger.handlers):
            if getattr(handler, RAISA_HANDLER_ATTR, False):
                package_logger.removeHandler(handler)
                handler.close()

    if any(
        getattr(handler, RAISA_HANDLER_ATTR, False)
        for handler in package_logger.handlers
    ):
        return package_logger

    formatter = logging.Formatter(DEFAULT_FORMAT, datefmt=DEFAULT_DATEFMT)

    if file:
        file_handler = logging.FileHandler(log_file, encoding="utf-8", mode="w")
        file_handler.setFormatter(formatter)
        setattr(file_handler, RAISA_HANDLER_ATTR, True)
        package_logger.addHandler(file_handler)

    if console:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        setattr(console_handler, RAISA_HANDLER_ATTR, True)
        package_logger.addHandler(console_handler)

    return package_logger


class LoggerManager:
    def __enter__(self):
        # create memory buffer
        self.old_stdout = sys.stdout
        self.file_stdout = io.StringIO()

        # redirect stdout
        sys.stdout = self.file_stdout
        return self

    def __init__(self, info: str = ""):
        self.logger = get_logger(__name__)
        self.logger.debug(info)

    def print(self, graph):
        print("")
        graph.print_tabular()
        graph_ptr = self.file_stdout.getvalue()
        self.logger.debug(graph_ptr)

    def __exit__(self, exc_type, exc_val, exc_tb):
        # reset stdout
        sys.stdout = self.old_stdout
        return False
