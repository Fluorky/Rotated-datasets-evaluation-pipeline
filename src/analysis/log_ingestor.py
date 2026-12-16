from pathlib import Path
import os
import re
import matplotlib.pyplot as plt

from src.utils.db_handler import init_database, insert_training_logs, insert_test_logs, insert_training_run
from src.utils.wsl_handler import sync_wsl_logs

import ast
import math
from src.analysis.epoch_metrics import accuracy as parse_accuracy, EPOCH


_FLOAT_RE = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_TRAIN_RE = re.compile(rf"\[Epoch\s+(\d+)\]\s+Train Loss:\s+({_FLOAT_RE})")
_VAL_RE = re.compile(rf"Validation loss:\s+({_FLOAT_RE}),\s+Accuracy:\s+(\d+)/(\d+)\s+\(({_FLOAT_RE})%\)")
_TEST_RE = re.compile(rf"Test loss:\s+({_FLOAT_RE}),\s+Accuracy:\s+(\d+)/(\d+)\s+\(({_FLOAT_RE})%\)")
_ELAPSED_RE = re.compile(
    rf"(?:Elapsed|Epoch)\s+time:\s+({_FLOAT_RE})\s*(?:sec|s)\b",
    re.IGNORECASE,
)


def extract_config(line):
    if not isinstance(line, str):
        return {}
    match = re.search(r"configuration:\s+({.*})", line)
    if not match:
        return {}
    try:
        value = ast.literal_eval(match.group(1))
        return value if isinstance(value, dict) else {}
    except (SyntaxError, ValueError):
        return {}


def parse_filename(filename):
    name = os.path.basename(filename).replace('_train.txt', '').replace('.txt', '')
    if "_test_on_" in name:
        train_part, test_part = name.split("_test_on_", maxsplit=1)
        return train_part, test_part
    return name, ''


def _read_log_lines(filepath):
    with open(filepath, "r", encoding="utf-8-sig") as f:
        return f.readlines()


def _base_log_metadata(filepath, lines):
    config_line = next((line for line in lines if line.startswith("configuration:")), None)
    config = extract_config(config_line)
    dataset, augmentation = parse_filename(filepath)

    return {
        'model_id': config.get('model', ''),
        'log_file': os.path.basename(filepath),
        'dataset': dataset,
        'augmentation_info': augmentation,
        'transform': config.get('polar_transform', ''),
        'batch_size': config.get('batch_size', None),
        'lr': config.get('lr', None),
    }


def parse_log_file(filepath):
    """
    Parse a training log without assuming that validation and elapsed-time lines
    are located at fixed offsets after the epoch line.

    Expected fragments can appear with extra logging between them, for example:
      [Epoch 1] Train Loss: ...
      ... optional extra lines ...
      Validation loss: ..., Accuracy: ...
      ... optional extra lines ...
      Elapsed time: ... sec
    """
    return _parse_training(filepath, _read_log_lines(filepath))


def _parse_training(filepath, lines):
    configs = [line for line in lines if line.startswith("configuration:")]
    if not configs:
        return []
    metadata = _base_log_metadata(filepath, lines)
    errors = set()
    if len(configs) != 1:
        errors.add("multiple configurations")
    rows = []
    tag = re.compile(r"\b(?:Elapsed|Epoch)\s+time\s*:", re.I)
    for line in lines:
        headers = list(_TRAIN_RE.finditer(line))
        if headers:
            epoch = int(headers[0][1])
            if len(headers) != 1 or (rows and epoch != rows[-1]["epoch"] + 1):
                errors.add("duplicate, gap or restart")
            if not rows and epoch not in (0, 1):
                errors.add("ambiguous initial epoch")
            rows.append(dict(metadata, epoch=epoch, train_loss=float(headers[0][2]),
                             val_loss=None, accuracy=None, elapsed_time=None))
        elif re.search(r"\[Epoch.*?\]\s+Train Loss:", line):
            errors.add("malformed epoch")
        val = _VAL_RE.search(line)
        if val:
            tags = list(EPOCH.finditer(line[:val.start()]))
            if (not rows or len(tags) > 1 or
                    (tags and int(tags[0][1]) != rows[-1]['epoch'])):
                raise ValueError('Validation record does not identify current training epoch')
            if rows[-1]['val_loss'] is not None or len(list(_VAL_RE.finditer(line))) != 1:
                raise ValueError('Duplicate validation record')
            fraction, correct, total = parse_accuracy(f"{val[2]}/{val[3]} ({val[4]}%)")
            # V5.2 compatibility field is in percent. Keep lossless evidence too.
            rows[-1].update(val_loss=float(val[1]), accuracy=float(val[4]),
                            val_correct=correct, val_total=total, val_acc=fraction)
        for marker in tag.finditer(line):
            if not rows or (headers and marker.start() < headers[0].start()):
                errors.add("orphan timing")
                continue
            match = _ELAPSED_RE.match(line, marker.start())
            seconds = float(match[1]) if match else math.nan
            if rows[-1]["elapsed_time"] is not None:
                errors.add("duplicate timing")
            elif not math.isfinite(seconds) or seconds <= 0:
                errors.add("invalid timing")
            else:
                rows[-1]["elapsed_time"] = seconds
    if any(r["elapsed_time"] is None for r in rows):
        errors.add("missing timing")
    total = None
    if not errors:
        try:
            total = math.fsum(r["elapsed_time"] for r in rows)
        except OverflowError:
            errors.add("duration overflow")
    for row in rows:
        row.update(total_train_time=total, timing_error=", ".join(sorted(errors)) or None)
    return rows


def parse_test_log_file(filepath):
    lines = _read_log_lines(filepath)

    metadata = _base_log_metadata(filepath, lines)

    test_line = next((line for line in lines if line.startswith("Test loss:")), None)
    if not test_line:
        return []

    match = _TEST_RE.search(test_line)
    if not match:
        return []

    parse_accuracy(f"{match[2]}/{match[3]} ({match[4]}%)")
    return [{
        **metadata,
        'test_loss': float(match.group(1)),
        'accuracy': float(match.group(4)),
        'total': int(match.group(3)),
        'correct': int(match.group(2))
    }]


def plot_metrics(data, file_path=None):
    epochs = [d['epoch'] for d in data]
    train_loss = [d['train_loss'] for d in data]
    val_loss = [d['val_loss'] for d in data]
    accuracy = [d['accuracy'] for d in data]

    plt.figure(figsize=(12, 6))
    plt.subplot(2, 1, 1)
    plt.plot(epochs, train_loss, label='Train Loss')
    plt.plot(epochs, val_loss, label='Validation Loss')
    plt.legend()
    plt.title('Loss over Epochs')

    plt.subplot(2, 1, 2)
    plt.plot(epochs, accuracy, label='Accuracy (%)')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend()
    plt.title('Validation Accuracy over Epochs')

    plt.tight_layout()

    if file_path:
        filename = Path(file_path).with_suffix(".png").name
        dataset_prefix = filename.split("-")[0].lower()  # e.g., "mnist" from "mnist-custom-..."
        out_dir = Path("results/plots") / dataset_prefix
        out_dir.mkdir(parents=True, exist_ok=True)
        save_path = out_dir / filename
        plt.savefig(save_path)
        print(f"🖼️ Saved plot to: {save_path}")

    plt.close()


def collect_log_files(log_path):
    return [
        os.path.join(root, file)
        for root, _, files in os.walk(log_path)
        if "launcher_" not in root
        for file in files
        if file.endswith(".txt") and not file.startswith("launcher_")
    ]


def ingest_logs(
        wsl_source: str,
        local_logs_path: str,
        db_path: str,
        overwrite_logs=False,
        overwrite_db=False
):
    """Compatibility dispatcher for unscoped legacy diagnostics only."""
    for folder in (wsl_source, local_logs_path):
        if any(Path(folder).rglob('*_train.txt')):
            raise ValueError("Select an explicit source panel with ingest_panel")
    print("🔄 Syncing logs from WSL...")
    sync_wsl_logs(wsl_source, local_logs_path, overwrite=overwrite_logs)

    if not os.path.exists(db_path):
        print("🗂️ Creating database...")
        init_database(db_path)

    log_files = collect_log_files(local_logs_path)
    log_files = [p for p in log_files if "robocopy" not in p.lower()]

    for file_path in log_files:
        print(f"\n📂 Processing: {file_path}")
        parsed_data = parse_log_file(file_path)

        if parsed_data:
            plot_metrics(parsed_data, file_path)
            insert_training_logs(parsed_data, db_path, overwrite=overwrite_db)
            insert_training_run(parsed_data, db_path, overwrite=overwrite_db)
        else:
            test_data = parse_test_log_file(file_path)
            if test_data:
                insert_test_logs(test_data, db_path, overwrite=overwrite_db)
            else:
                print("⚠️ No data found in file.")


def _configuration(lines):
    configs = [extract_config(s) for s in lines if s.startswith('configuration:')]
    return configs[0] if len(configs) == 1 else {}


def _checkpoint(value):
    from pathlib import PurePosixPath
    if not value:
        return None
    path = PurePosixPath(str(value).replace('\\', '/'))
    return str(path) if path.name and '..' not in path.parts else None


def ingest_panel(root, db_path, dataset, panel, metric, *, replace=False, expected_panel=None):
    """Build a complete in-memory inventory before opening the destination."""
    import hashlib
    import io
    import json
    import numpy as np
    from src.analysis import matrix_analyzer as ma
    from src.analysis.confusion_validation import validate_counts
    from src.analysis.rotation_metrics import canonical_scenario, rotation_names_for_eval
    from src.utils.db_handler import store_snapshot
    from src.analysis.comparisons import dataset_of
    from src.analysis.provenance import derivation_fingerprint
    from src.analysis.inventory import load_expected, require_complete, pair_key, model_dataset

    if dataset not in ('MNIST', 'LEGO', 'GTSRB', 'GTSRB_RGB') or metric not in ('micro', 'macro'):
        raise ValueError('Unsupported dataset or metric')
    if panel not in ('publication', 'ryzen') or (panel == 'ryzen' and not dataset.startswith('GTSRB')):
        raise ValueError('Select an explicit source panel')
    root = Path(root).resolve()
    base = root / ('json_' + dataset + ('_ryzen' if panel == 'ryzen' else ''))
    if base.resolve() != base or not (base / 'train').is_dir():
        raise ValueError('Missing or redirected panel')
    sources, runs, epochs, quality = [], [], [], []

    def read(path, kind):
        if path.resolve() != path:
            raise ValueError(f'Redirected input: {path}')
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        sources.append((kind, path.relative_to(root).as_posix(), digest))
        return data, digest

    def check_dataset(model, cfg, *scenarios):
        labels = [model, *scenarios]
        if 'dataset' in cfg:
            declared = cfg['dataset']
            if not isinstance(declared, str) or declared.lower().replace('-', '_') not in {dataset.lower(), dataset.lower() + '_custom'}:
                raise ValueError(f'Wrong dataset metadata: {model}: {declared!r}')
        if model_dataset(model) != dataset or dataset_of(*labels) != dataset:
            raise ValueError(f'Wrong dataset: {model}')

    seen = {}
    configs = {}
    for path in sorted((base / 'train').rglob('*_train.txt')):
        model = path.name[:-len('_train.txt')]
        data, digest = read(path, 'train')
        if model in seen:
            if seen[model] != digest:
                raise ValueError(f'Run conflict for {panel}/{dataset}/{model}: {seen[model]} vs {digest}')
            continue
        seen[model] = digest
        lines = data.decode('utf-8-sig').splitlines()
        cfg = configs[model] = _configuration(lines)
        check_dataset(model, cfg)
        rows = _parse_training(path, lines)
        hardware = [s for s in lines if re.search(r'(?i)using device|devices available|GPU:|NVIDIA|hardware:', s)]
        error = rows[0]['timing_error'] if rows else 'no epochs'
        checkpoint = _checkpoint(cfg.get('model_save_path'))
        if not checkpoint or Path(checkpoint).stem != model:
            error = error or 'unverified checkpoint path'
        runs.append((model, digest, json.dumps(cfg, sort_keys=True), json.dumps(hardware),
                     cfg.get('run_id'), cfg.get('checkpoint_id'), checkpoint,
                     None if error else rows[0]['total_train_time'], error))
        epochs.extend((model, i, r['epoch'], r['elapsed_time'], r['train_loss'],
                       r['val_loss'], r['accuracy']) for i, r in enumerate(rows))

    pairs = set()
    shapes = set()
    accuracy = ma._micro_acc_from_cm if metric == 'micro' else ma._macro_acc_from_cm
    for path in sorted((base / 'confusion_matrices').glob('*/*/confusion_matrix.npy')):
        model, case = path.parts[-3:-1]
        if not ma._model_belongs_to_dataset(model, dataset):
            raise ValueError(f'Wrong dataset: {model}')
        train_scenario, test = rotation_names_for_eval(model, case)
        check_dataset(model, {}, train_scenario, test)
        key = pair_key(dataset, model, case)
        if key in pairs:
            raise ValueError(f'Duplicate pair: {key}')
        pairs.add(key)
        cm = validate_counts(np.load(io.BytesIO(read(path, 'matrix')[0]), allow_pickle=False))
        shapes.add(cm.shape)
        log = base / 'test' / model / f'{model}_test_on_{test}.txt'
        proof = None
        if log.is_file():
            lines = read(log, 'test')[0].decode('utf-8-sig').splitlines()
            cfg = _configuration(lines)
            train = configs.get(model, {})
            check_dataset(model, cfg, train_scenario, test)
            output = str(cfg.get('output_dir', '')).replace('\\', '/').rstrip('/')
            # Dataset aliases have already been checked against the declared scope.
            fields = ('model', 'polar_transform', 'run_id', 'checkpoint_id')
            explicit = ('run_id', 'checkpoint_id', 'checkpoint_sha256')
            if (output.endswith(f'/confusion_matrices/{model}/{case}')
                    and all(cfg[k] == train[k] for k in fields if k in cfg and k in train)
                    and all((k not in cfg and k not in train) or
                            (cfg.get(k) is not None and cfg.get(k) == train.get(k))
                            for k in explicit)):
                proof = _checkpoint(cfg.get('model_path'))
        quality.append((model, case, accuracy(cm), proof))
    if len(shapes) != 1:
        raise ValueError('Missing or inconsistent confusion matrices')
    expected_hash = None
    if expected_panel is not None:
        expected, classes = load_expected(expected_panel, dataset, panel)
        require_complete(pairs, expected)
        if shapes != {(classes, classes)}:
            raise ValueError('Unexpected class count for declared panel')
        expected_hash = hashlib.sha256(Path(expected_panel).read_bytes()).hexdigest()
    scope = dataset, panel, metric
    payload = json.dumps(['5.4', derivation_fingerprint(), expected_hash, scope, sorted(sources)], separators=(',', ':'))
    snapshot = hashlib.sha256(payload.encode()).hexdigest()
    return store_snapshot(db_path, scope, snapshot,
                          dict(sources=sources, runs=runs, epochs=epochs, quality=quality), replace)
