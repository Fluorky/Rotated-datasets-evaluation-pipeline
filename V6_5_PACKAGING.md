# V6.5 — Local packaging and portability

V6.5 is a **local distribution candidate**. No PyPI account, upload, publish
workflow, new repository visibility, or redistribution of research data is
required. The distribution name is `rotated-datasets-evaluation-pipeline`;
this is a local metadata identifier, not a claim that the name is available on PyPI.

## Install and use

Supported package interpreter range is Python 3.12–3.13. Source imports retain
the existing `src` namespace and `python main.py` / `python -m src` commands.
The generic `src` name can collide with another installed distribution; use a
project-specific virtual environment. No incompatible namespace migration is
attempted in this release.

From the source checkout, in an activated virtual environment:

```powershell
python -m pip install -e .
rdep --version
rdep --help
```

For the previously verified Windows environment, avoid changing dependencies.
If setuptools from the build-system range is already installed, use:

```powershell
python -m pip install --no-deps --no-build-isolation -e .
python -m pip check
```

For a new environment you can use `python -m pip install -c requirements.txt -e .`
if the pinned versions are compatible with your interpreter and platform.
`pyproject.toml` declares bounded direct runtime dependency ranges, not a lockfile.
`requirements.txt` is the earlier pinned environment record; it is not a
verified multi-platform hash lock. Installing unconstrained compatible versions
can change rendering or floating-point results. Save `python -m pip freeze`
for each new experiment and use manifest environment information. The `download`
extra adds Kaggle support for the optional downloader; `test`, `build`, and
`quality` extras separate developer dependencies. Installing the quality extra
does not mean those tools have run or passed. Kaggle downloads remain explicit.

## Build and move between machines

```powershell
python -m pip install "build>=1.2,<2"
python -m build --outdir dist
```

This produces an sdist and a pure Python wheel. Its dependencies still need
platform-specific distributions. The wheel contains only Python source,
packaged configuration resources, metadata, and the original license. The sdist
also includes tests, tools, documentation and source configuration. Neither
contains datasets, matrices, logs, checkpoints, results, databases, or the thesis.
No command in this procedure publishes either file to a package index.

For a fresh, isolated runtime on Windows:

```powershell
python -m venv D:\MasterThesis\rdep65_runtime
$wheel = (Get-ChildItem .\dist\*.whl | Select-Object -First 1).FullName
& D:\MasterThesis\rdep65_runtime\Scripts\python.exe -m pip install $wheel
& D:\MasterThesis\rdep65_runtime\Scripts\python.exe -m pip check
& D:\MasterThesis\rdep65_runtime\Scripts\rdep.exe --version
```

On Linux/WSL use `python -m venv ~/rdep65_runtime` and the executable paths
`~/rdep65_runtime/bin/python` and `~/rdep65_runtime/bin/rdep`.
Dependency resolution may access the configured package index, but the project
wheel is installed from the local file. For an offline runtime, first obtain a
wheelhouse for that platform and interpreter, then use `--no-index --find-links`.

## Resources and workspace

```powershell
rdep init-workspace --out D:\Research\rdep-workspace
rdep --config D:\Research\rdep-workspace\workspace.toml --help
rdep publication-run --root D:\Archive --out D:\Research\publication
rdep publication-verify --out D:\Research\publication
```

The initialization destination must be new. It copies editable configuration
and scenario templates into the workspace, never writing into package resources.
It does not download data or create generated datasets. By default publication
uses the bundled frozen historical panel, byte-identical to the V6.4 reference
(hash `5dadc73ca056260dd89c408ba05866260bbf7fc6b331e69eb8cee4bbcb914f13`).
Use `--expected-panel` explicitly to select a different experimental panel.
The copies in `configs/` remain for source compatibility; tests check their
content against the embedded resources. Git does not translate embedded
resource bytes. The scientific formulas and SQLite schema are unchanged.
The source fingerprint changes because packaging entry points and resources
support changed, so new snapshot IDs are expected. Source and installed-wheel
Python file inventories are checked for exact agreement.

## Distribution validation

```powershell
$wheel = (Get-ChildItem .\dist\*.whl | Select-Object -First 1).FullName
$sdist = (Get-ChildItem .\dist\*.tar.gz | Select-Object -First 1).FullName
python tools/check_distribution.py --wheel $wheel --sdist $sdist `
    --python D:\MasterThesis\rdep65_runtime\Scripts\python.exe `
    --synthetic --out D:\MasterThesis\packaging-evidence.json
```

This checks the wheel's complete file inventory, RECORD hashes, entry point,
source distribution contents, installed source bytes, frozen panel, and a
synthetic complete reproduction from a working directory outside the checkout.
Use `--publication <verified-publication>` to test installed historical
verification. CI includes separate Windows/Linux Python 3.12/3.13 jobs that
build from the sdist and resolve dependencies in clean virtual environments.
CI stores validation reports only; no publication workflow is configured.

Local validation in the restricted build environment used setuptools directly,
then pip built the wheel from the extracted sdist without build isolation.
A clean package-only venv was used to verify package installation and metadata;
functional runtime smoke tests used a separate venv with a .pth reference to
already available host scientific dependencies. A fully independent dependency installation, Windows
runtime verification, external quality and dependency security checks remain
acceptance tasks, not claims of completed work.
