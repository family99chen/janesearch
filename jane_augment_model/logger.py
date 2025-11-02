import logging
import inspect
import os
from datetime import datetime
from pathlib import Path
from typing import Optional


def get_logger(name: Optional[str] = None, level: int = logging.INFO) -> logging.Logger:
    """Return a logger that writes to a .log file in the caller's directory.

    - Log file name: <caller_module_stem>.log (e.g., mastertags.log)
    - Adds both FileHandler (utf-8) and StreamHandler (stderr)
    - Simple setup, idempotent across repeated calls
    """
    # 统一日志目录：优先环境变量 JANE_LOG_DIR，其次使用包目录下 logs/
    caller_frame = inspect.stack()[1]
    caller_file = Path(caller_frame.filename).resolve()
    base_dir = os.environ.get("JANE_LOG_DIR")
    if base_dir:
        log_dir = Path(base_dir).expanduser().resolve()
    else:
        # 默认写到 jane_augment_model/logs 下
        log_dir = Path(__file__).resolve().parent / "logs"
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
    except Exception:
        # 回退到调用文件同目录
        log_dir = caller_file.parent

    # 统一文件名：jane_augment_YYYYMMDD.log
    date_str = datetime.now().strftime("%Y%m%d")
    log_path = log_dir / f"jane_augment_{date_str}.log"

    logger_name = name or caller_file.stem
    logger = logging.getLogger(logger_name)

    if not logger.handlers:
        logger.setLevel(level)

        formatter = logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        # File handler in caller's directory
        file_handler = logging.FileHandler(str(log_path), encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        # Also log to stderr
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

        # Do not propagate to root to avoid duplicate logs
        logger.propagate = False

    return logger


__all__ = ["get_logger"]


