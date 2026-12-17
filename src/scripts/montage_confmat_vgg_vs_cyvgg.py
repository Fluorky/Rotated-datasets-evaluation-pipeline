"""Compose two supplied confusion-matrix images; no machine-local defaults."""
import argparse
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def load_resize_to_same_height(path, target_h=None):
    with Image.open(path) as source:
        im = source.convert('RGB')
    if target_h is None:
        return im
    if target_h <= 0:
        raise ValueError('Height must be positive')
    return im.resize((max(1, int(im.width * target_h / im.height)), target_h), Image.Resampling.LANCZOS)


def montage(left_path: Path, right_path: Path, out: Path, *,
            left_title='VGG19-log', right_title='CyVGG19-log') -> Path:
    if out.resolve() in {left_path.resolve(), right_path.resolve()}:
        raise ValueError('Output must not overwrite an input image')
    left, right = load_resize_to_same_height(left_path), load_resize_to_same_height(right_path)
    height = min(left.height, right.height)
    def resize(im):
        return im.resize((max(1, int(im.width * height / im.height)), height), Image.Resampling.LANCZOS)
    left, right = resize(left), resize(right)
    pad, title_h = 16, 48
    canvas = Image.new('RGB', (left.width + right.width + 3*pad, height + title_h + 2*pad), 'white')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((pad, pad), left_title, fill='black', font=font)
    draw.text((left.width + 2*pad, pad), right_title, fill='black', font=font)
    canvas.paste(left, (pad, pad + title_h - 8))
    canvas.paste(right, (left.width + 2*pad, pad + title_h - 8))
    out.parent.mkdir(parents=True, exist_ok=True)
    # Explicit, new file only. Do not silently overwrite a figure.
    with out.open('xb') as stream:
        try:
            canvas.save(stream, format=Image.registered_extensions()[out.suffix.lower()], quality=95)
        except BaseException:
            stream.close()
            out.unlink(missing_ok=True)
            raise
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--left', type=Path, required=True)
    parser.add_argument('--right', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--left-title', default='VGG19-log')
    parser.add_argument('--right-title', default='CyVGG19-log')
    args = parser.parse_args(argv)
    print(montage(args.left, args.right, args.out, left_title=args.left_title, right_title=args.right_title))


if __name__ == '__main__':
    main()
