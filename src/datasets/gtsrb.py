import os
import shutil
import zipfile
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path
import matplotlib.pyplot as plt
from src.analysis.report_publication import new_report
from src.utils.path_safety import portable_relative, ordinary_path
from src.datasets.image_sources import class_entries, confined_image, write_images, ImageEvidence


def download_dataset(destination="dataset/GTSRB_raw"):
    """Download the GTSRB dataset from Kaggle."""
    os.makedirs(destination, exist_ok=True)
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    print("📥 Downloading GTSRB dataset from Kaggle...")
    api.dataset_download_files(
        "meowmeowmeowmeowmeow/gtsrb-german-traffic-sign",
        path=destination,
        unzip=True
    )
    print(f"✅ Downloaded to {destination}")


def extract_archives(raw_dir):
    """Extract expected ZIPs without traversal or incomplete output directories."""
    import stat
    raw_dir = ordinary_path(Path(raw_dir))
    for split in ('Train','Test'):
        archive = ordinary_path(raw_dir/f'{split}.zip')
        target = ordinary_path(raw_dir/split)
        if target.is_dir():
            continue
        if not archive.is_file():
            raise FileNotFoundError(archive)
        with zipfile.ZipFile(archive) as z, new_report(target) as stage:
            entries = []
            seen = set()
            aliases = {}
            kinds = {}
            for info in z.infolist():
                name = info.orig_filename.replace('\\','/')
                directory = info.is_dir()
                rel = portable_relative(name[:-1] if directory else name)
                mode = stat.S_IFMT(info.external_attr >> 16)
                if mode not in (0, stat.S_IFDIR if directory else stat.S_IFREG):
                    raise ValueError(f'Unsafe archive member type: {name}')
                key = rel.as_posix().casefold()
                if key in seen:
                    raise ValueError(f'Duplicate archive member: {name}')
                seen.add(key)
                for part in reversed((rel, *rel.parents)):
                    if part.as_posix() == '.':
                        continue
                    spelling = part.as_posix()
                    alias = spelling.casefold()
                    kind = 'directory' if part != rel or directory else 'file'
                    if aliases.setdefault(alias, spelling) != spelling or kinds.setdefault(alias, kind) != kind:
                        raise ValueError(f'Colliding archive member: {name}')
                entries.append((info, rel, directory))
            for info, rel, directory in entries:
                dest = stage / rel
                if directory:
                    dest.mkdir(parents=True, exist_ok=True)
                else:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(info) as src, dest.open('xb') as out:
                        shutil.copyfileobj(src, out)


def prepare_split(csv_path, raw_dir, target_dir):
    """Prepare every declared sample; reject missing, invalid or colliding rows."""
    df = pd.read_csv(csv_path)
    if df.empty or not {'ClassId','Path'} <= set(df):
        raise ValueError('Missing GTSRB CSV data')
    numeric = pd.to_numeric(df.ClassId,errors='raise').to_numpy(float)
    if not np.isfinite(numeric).all() or not ((numeric>=0)&(numeric<43)&(numeric==np.floor(numeric))).all():
        raise ValueError('Invalid GTSRB class index')
    entries = [(name,int(label)) for name,label in zip(df.Path,numeric)]
    evidence = ImageEvidence(raw_dir,entries,max_label=42)
    destinations = set()
    for path,label in evidence.selected:
        key = (label,path.stem.casefold())
        if key in destinations:
            raise ValueError(f'Colliding GTSRB output name: {path}')
        destinations.add(key)
    with new_report(target_dir) as stage:
        for path,label in evidence.selected:
            folder = stage/f'{label:05d}'
            folder.mkdir(exist_ok=True)
            with Image.open(path) as img:
                img.resize((32,32),Image.Resampling.LANCZOS).save(folder/(path.stem+'.png'))
        evidence.check()


def prepare_gtsrb_dataset(raw_dir="dataset/GTSRB_raw", output_dir="dataset/GTSRB_32x32"):
    extract_archives(raw_dir)
    with new_report(output_dir) as stage:
        for split in ('train','test'):
            prepare_split(Path(raw_dir)/f'{split.title()}.csv',raw_dir,stage/split)


def save_as_idx(image_dir, output_prefix, *, overwrite=False):
    """Stream grayscale PNGs to a verified IDX pair."""
    write_images(class_entries(image_dir),image_dir,output_prefix,
                 size=(32,32),mode='L',max_label=42,overwrite=overwrite)


def clean_up(paths):
    for path in paths:
        try:
            shutil.rmtree(path)
            print(f"🧹 Removed {path}")
        except FileNotFoundError:
            continue
        except Exception as e:
            print(f"❌ Failed to remove {path}: {e}")


def check_dataset(image_root="dataset/GTSRB_raw", *, show=False):
    image_root = Path(image_root)

    # Stats
    min_width = float("inf")
    min_height = float("inf")
    max_width = float("-inf")
    max_height = float("-inf")
    total_width = 0
    total_height = 0
    image_count = 0
    small_count = 0

    # Keep track of which images are smallest and largest
    smallest_image = None
    largest_image = None

    # For histograms
    widths = []
    heights = []

    # Supported formats
    image_extensions = [".png", ".jpg", ".jpeg"]

    for img_path in image_root.rglob("*"):
        if img_path.suffix.lower() in image_extensions:
            try:
                with Image.open(img_path) as img:
                    width, height = img.size
                    image_count += 1
                    total_width += width
                    total_height += height
                    widths.append(width)
                    heights.append(height)

                    if width < 32 or height < 32:
                        small_count += 1

                    if width <= min_width and height <= min_height:
                        min_width = width
                        min_height = height
                        smallest_image = img_path

                    if width >= max_width and height >= max_height:
                        max_width = width
                        max_height = height
                        largest_image = img_path

            except Exception as e:
                print(f"❌ Failed to process {img_path}: {e}")

    # Compute averages
    avg_width = total_width / image_count if image_count else 0
    avg_height = total_height / image_count if image_count else 0

    # Output stats
    print(f"📊 Total images processed: {image_count}")
    print(f"📏 Min size:     {min_width} x {min_height} px → {smallest_image}")
    print(f"📐 Max size:     {max_width} x {max_height} px → {largest_image}")
    print(f"📉 Avg. size:    {avg_width:.2f} x {avg_height:.2f} px")
    print(f"⚠️ Images smaller than 32x32: {small_count}")

    if not show:
        return {"count":image_count,"small_count":small_count,"mean_width":avg_width,"mean_height":avg_height}
    # Plot histogram only on explicit request.
    plt.figure(figsize=(10, 6))
    plt.hist(widths, bins=30, alpha=0.6, label="Width")
    plt.hist(heights, bins=30, alpha=0.6, label="Height")
    plt.axvline(32, color='red', linestyle='--', label="32 px threshold")
    plt.legend()
    plt.title("Image Size Distribution")
    plt.xlabel("Pixels")
    plt.ylabel("Frequency")
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    plt.close()


def main():
    download_dataset()
    import tempfile
    with tempfile.TemporaryDirectory(prefix='gtsrb-prepared-') as tmp:
        prepared = Path(tmp)/'images'
        prepare_gtsrb_dataset(output_dir=prepared)
        with new_report('dataset/GTSRB/dataset_GTSRB_non_rotated') as stage:
            for split in ('train','test'):
                save_as_idx(prepared/split,stage/split)
    # Preserve source and intermediate data; cleanup is an explicit operation.
