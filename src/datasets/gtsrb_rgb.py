"""GTSRB RGB conversion, with explicit opt-in legacy image exclusions."""
from src.datasets.image_sources import class_entries, write_images

IMAGE_SIZE = (32, 32)
IMAGE_PATTERN = "*.png"


def save_as_idx(image_dir, output_prefix, *, allow_corrupt=False, overwrite=False):
    write_images(class_entries(image_dir),image_dir,output_prefix,
                 size=IMAGE_SIZE,mode='RGB',max_label=42,
                 allow_corrupt=allow_corrupt,overwrite=overwrite)


def main():
    from pathlib import Path
    import tempfile
    from src.datasets.gtsrb import download_dataset, prepare_gtsrb_dataset
    from src.analysis.report_publication import new_report

    download_dataset()
    with tempfile.TemporaryDirectory(prefix='gtsrb-rgb-prepared-') as tmp:
        prepared = Path(tmp)/'images'
        prepare_gtsrb_dataset(output_dir=prepared)
        with new_report('dataset/GTSRB_RGB/dataset_GTSRB_RGB_non_rotated') as stage:
            for split in ('train','test'):
                save_as_idx(prepared/split,stage/split)


if __name__ == "__main__":
    main()
