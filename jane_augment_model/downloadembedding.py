#!/usr/bin/env python3

import argparse
import sys
from pathlib import Path


def resolve_default_output_dir() -> Path:
    script_path = Path(__file__).resolve()
    # project root assumed as the parent of the `jane_augment_model` directory
    project_root = script_path.parents[2]
    return project_root / "models" / "bge-large-en"


def canonical_repo_id(model: str) -> str:
    normalized = model.strip().lower().replace("_", "-").replace(" ", "-")
    if normalized in {"bge-large-en", "baai/bge-large-en"}:
        return "BAAI/bge-large-en"
    return model


def download_model(repo_id: str, output_dir: Path, revision: str | None, force: bool) -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit(
            "未安装 huggingface_hub。请先运行: pip install --upgrade huggingface_hub"
        ) from exc

    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    downloaded_path = snapshot_download(
        repo_id=repo_id,
        revision=revision,
        local_dir=str(output_dir),
        local_dir_use_symlinks=False,
        resume_download=True,
        force_download=force,
    )
    return Path(downloaded_path)


def parse_args(argv: list[str]) -> argparse.Namespace:
    default_output = resolve_default_output_dir()
    parser = argparse.ArgumentParser(
        description="下载 Hugging Face 上的 BGE 嵌入模型到本地文件夹",
    )
    parser.add_argument(
        "-m",
        "--model",
        default="BAAI/bge-large-en",
        help="模型仓库ID（默认: BAAI/bge-large-en）",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=default_output,
        help=f"本地保存目录（默认: {default_output}）",
    )
    parser.add_argument(
        "-r",
        "--revision",
        default=None,
        help="可选的分支/标签/提交SHA（默认: 最新）",
    )
    parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="强制重新下载覆盖已有缓存",
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    repo_id = canonical_repo_id(args.model)

    try:
        downloaded = download_model(
            repo_id=repo_id,
            output_dir=args.output,
            revision=args.revision,
            force=args.force,
        )
    except SystemExit as e:
        print(str(e), file=sys.stderr)
        return 1
    except Exception as e:
        print(f"下载失败: {e}", file=sys.stderr)
        return 2

    num_files = sum(1 for _ in downloaded.rglob("*") if _.is_file())
    print(f"模型已下载到: {downloaded}")
    print(f"文件数: {num_files}")
    print("完成。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))


