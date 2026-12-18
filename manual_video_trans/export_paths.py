from pathlib import Path


SUPPORTED_EXPORT_EXTENSIONS = frozenset({".mp4", ".mkv", ".mov"})


def next_processed_export_path(video_path: str) -> Path:
    source = Path(video_path)
    extension = source.suffix.lower()
    if extension not in SUPPORTED_EXPORT_EXTENSIONS:
        extension = ".mp4"
    index = 0
    while True:
        process_suffix = " Process" if index == 0 else f" Process{index}"
        output = source.with_name(
            f"{source.stem}{process_suffix}{extension}"
        )
        ass_output = output.with_name(
            f"{output.stem}_original.ass"
        )
        if not output.exists() and not ass_output.exists():
            return output
        index += 1
