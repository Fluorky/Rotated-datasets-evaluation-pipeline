"""Read-only package resources and explicit workspace initialization.

The supported installations are unpacked wheels and editable/source checkouts.
The resource directory is never a destination for generated data.
"""
from pathlib import Path
import shutil

from src.analysis.report_publication import new_report

RESOURCE_ROOT = Path(__file__).resolve().with_name('_resources')
DEFAULT_EXPECTED = RESOURCE_ROOT / 'historical_panel_v53.json'
SCENARIO_NAMES = (
    'train_test_scenarios_GTSRB_RGB_non_rotated.json',
    'train_test_scenarios_GTSRB_non_rotated.json',
    'train_test_scenarios_LEGO_non_rotated.json',
    'train_test_scenarios_mnist_non_rotated.json',
)


def init_workspace(destination: Path) -> Path:
    """Copy defaults into a new workspace without modifying existing directories."""
    destination = Path(destination).absolute()
    with new_report(destination) as stage:
        shutil.copyfile(RESOURCE_ROOT / 'workspace.example.toml', stage / 'workspace.toml')
        configs = stage / 'configs'
        scenarios = configs / 'scenarios'
        scenarios.mkdir(parents=True)
        shutil.copyfile(DEFAULT_EXPECTED, configs / DEFAULT_EXPECTED.name)
        for name in SCENARIO_NAMES:
            shutil.copyfile(RESOURCE_ROOT / 'scenarios' / name, scenarios / name)
    return destination
