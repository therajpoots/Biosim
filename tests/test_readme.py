"""The examples of the README run, show their output and figures, and cover every public function."""
import importlib.util
import inspect
from pathlib import Path

import pytest

from biosignal_simulator.core.base import SignalRegistry

ROOT = Path(__file__).resolve().parent.parent
TOOL_PATH = ROOT / 'docs' / 'update_readme.py'
if not TOOL_PATH.exists():
    pytest.skip("The README tool is only part of the repository", allow_module_level=True)

specification = importlib.util.spec_from_file_location('update_readme', TOOL_PATH)
tool = importlib.util.module_from_spec(specification)
specification.loader.exec_module(tool)

TEXT = (ROOT / 'README.md').read_text(encoding='utf-8')
BLOCKS = tool.parse(TEXT)
CHAPTERS = tool.chapters(BLOCKS)


@pytest.fixture(autouse=True)
def only_built_in_generators():
    """Generators register themselves, those of other tests as well as those of the examples."""
    registered = dict(SignalRegistry._registry)
    for name, generator in registered.items():
        if not generator.__module__.startswith('biosignal_simulator.'):
            del SignalRegistry._registry[name]
    yield
    SignalRegistry._registry.clear()
    SignalRegistry._registry.update(registered)


@pytest.mark.parametrize("heading", CHAPTERS)
def test_examples_of_the_readme_run(heading):
    def handle(block, output, printed, images, figures):
        place = f"README.md:{block.first_line}"
        if block.language == 'python':
            assert (output is not None) == any(printed), f"{place}: output and text block do not match"
        assert len(figures) == len(images), f"{place}: figures and images do not match"
        for name in images:
            assert (tool.IMAGES / f"{name}.png").exists(), f"{place}: run docs/update_readme.py"

    tool.run_tutorial(CHAPTERS[heading], handle)


def test_the_readme_shows_every_public_function():
    used = tool.used_names(BLOCKS)
    missing = []
    for module, items in tool.public_api().items():
        for name, item in items:
            methods = tool.public_methods(item) if inspect.isclass(item) and module != 'cli' else []
            missing += [f"{module}.{name}"] * (name not in used)
            missing += [f"{module}.{name}.{method}" for method in methods if method not in used]
    assert not missing


def test_the_function_index_and_the_links_are_current():
    assert tool.refresh_index(TEXT) == TEXT, "Run docs/update_readme.py"
    assert not tool.broken_links(BLOCKS)
