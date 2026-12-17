"""Convert PNG heatmaps into a new, separate JPEG directory."""
import argparse
from pathlib import Path
from PIL import Image
from src.analysis.report_publication import new_report


def compress_image(png_path: Path, base_dir: Path, out_base: Path, *, max_size=2000, quality=85) -> Path:
    rel = png_path.relative_to(base_dir)
    out = out_base / rel.with_suffix('.jpg')
    out.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(png_path) as source:
        img = source.convert('RGB')
    img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    with out.open('xb') as stream:
        img.save(stream, format='JPEG', quality=quality, optimize=True, progressive=True)
    return out


def compress_tree(base_dir: Path, out: Path, *, max_size=2000, quality=85) -> int:
    if out.is_symlink():
        raise ValueError("Redirected output directory")
    base_dir, out = base_dir.resolve(), out.resolve()
    if not base_dir.is_dir():
        raise ValueError('Missing source directory')
    if out.is_relative_to(base_dir) or base_dir.is_relative_to(out):
        raise ValueError('Input and output trees must not overlap')
    if type(max_size) is not int or max_size < 1 or type(quality) is not int or not 1 <= quality <= 100:
        raise ValueError('Invalid size or quality')
    files = sorted(p for p in base_dir.rglob('*.png') if p.is_file())
    if not files:
        raise ValueError('No PNG files found')
    with new_report(out) as stage:
        for path in files:
            if path.resolve() != path:
                raise ValueError(f'Redirected input: {path}')
            compress_image(path, base_dir, stage, max_size=max_size, quality=quality)
    return len(files)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--max-size', type=int, default=2000)
    parser.add_argument('--quality', type=int, default=85)
    args = parser.parse_args(argv)
    print(f'Compressed {compress_tree(args.root, args.out, max_size=args.max_size, quality=args.quality)} PNG files')


if __name__ == '__main__':
    main()
