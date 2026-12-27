"""
Run the tutorial of README.md and refresh everything it shows.

    python docs/update_readme.py            rewrite the outputs, the figures and the function index
    python docs/update_readme.py --check    run the tutorial and report what is out of date

* Every ```python block runs in the order of the text, and so does every `biosignal-sim` line of a
  ```bash block. Each chapter ("## ...") starts in an empty folder with the names of the Setup block.
* A ```yaml block that starts with a file name in a comment is written to this file.
* The ```text block below a code block holds what the code printed.
* The figures of a code block are saved under the names of the images that follow it.
* The function index is built from the docstrings of the package.
"""
import argparse
import contextlib
import dataclasses
import enum
import importlib
import inspect
import io
import os
import re
import shlex
import sys
import tempfile
import warnings
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
IMAGES = ROOT / "docs" / "images" / "tutorial"
IMAGE_LINK = re.compile(r"!\[[^\]]*\]\(\S*/docs/images/tutorial/([\w-]+)\.png\)")
INDEX_START = "<!-- function index: start -->"
INDEX_END = "<!-- function index: end -->"

# Modules of the function index with their titles
MODULES = [
    ("signals.ecg", "ECG"),
    ("signals.eeg", "EEG"),
    ("signals.emg", "EMG"),
    ("signals.ppg", "PPG"),
    ("signals.eda", "EDA"),
    ("signals.resp", "Respiration"),
    ("core.base", "Base classes, registry and errors"),
    ("core.config", "Settings, presets and benchmarks"),
    ("noise", "Noise and artifacts"),
    ("composer.mixer", "Mixing"),
    ("composer.scheduler", "Schedules"),
    ("composer.snr_controller", "SNR control"),
    ("composer.injector", "Artifacts at chosen times"),
    ("core.record", "Records"),
    ("io.exporters", "Files"),
    ("metrics.snr", "SNR metrics"),
    ("metrics.distortion", "Distortion metrics"),
    ("metrics.spectral", "Spectral metrics"),
    ("utils.validation", "Signal checks"),
    ("utils.visualization", "Plots"),
    ("core.math_utils", "Signal-processing tools"),
    ("cli", "Command line"),
]


class Block:
    """A piece of the README: prose, or a fenced block with its language."""

    def __init__(self, language, lines, first_line):
        self.language = language      # None for prose
        self.lines = lines            # Without the fences
        self.first_line = first_line  # Line number in the file

    @property
    def text(self):
        return "\n".join(self.lines)

    def render(self):
        if self.language is None:
            return self.lines
        return [f"```{self.language}", *self.lines, "```"]


def parse(text):
    """Split the README into prose and fenced blocks; a chapter heading starts a new block as well."""
    blocks = []
    prose, fence = [], None
    for number, line in enumerate(text.split("\n"), start=1):
        if fence is None and prose and line.startswith(("```", "## ")):
            blocks.append(Block(None, prose, number - len(prose)))
            prose = []
        if fence is None and line.startswith("```"):
            fence = Block(line[3:].strip(), [], number + 1)
        elif fence is not None and line.startswith("```"):
            blocks.append(fence)
            fence = None
        elif fence is not None:
            fence.lines.append(line)
        else:
            prose.append(line)
    if fence is not None:
        raise ValueError(f"The block of line {fence.first_line} is not closed")
    if prose:
        blocks.append(Block(None, prose, 0))
    return blocks


def _headings(block):
    return [line for line in block.lines if re.match(r"#{2,4} ", line)] if block.language is None else []


def _following(blocks, position):
    """The text block that belongs to a code block, and the names of the images that follow it."""
    output, images = None, []
    for block in blocks[position + 1:]:
        if block.language in ("python", "bash"):
            break
        if block.language == "text" and output is None and not images:
            output = block
        elif block.language is None:
            for line in block.lines:
                if re.match(r"#{2,4} ", line):
                    return output, images
                images += IMAGE_LINK.findall(line)
    return output, images


def chapters(blocks):
    """Return {heading: blocks} for every chapter with code, each with the Setup block in front."""
    setup = next(block for block in blocks if block.language == "python" and "def show(" in block.text)
    result, heading = {}, None
    for block in blocks:
        titles = [line for line in _headings(block) if line.startswith("## ")]
        if titles:
            heading = titles[-1]
        if heading:
            result.setdefault(heading, [setup]).append(block)
    return {
        heading: chapter for heading, chapter in result.items()
        if any(block.language in ("python", "bash") and block is not setup for block in chapter)
    }


def _run_python(block, namespace):
    code = compile("\n" * (block.first_line - 1) + block.text + "\n", "README.md", "exec")
    exec(code, namespace)


def _run_commands(block):
    """
    Run the `biosignal-sim` lines of a shell block and print them with their output.

    The banner is left out, and so is the wizard, which waits for input.
    """
    from biosignal_simulator import cli
    commands = [shlex.split(line, comments=True) for line in block.text.replace("\\\n", " ").split("\n")]
    commands = [words for words in commands if words[:1] == ["biosignal-sim"] and words[1:] != ["interactive"]]
    with mock.patch.object(cli, "print_banner"):
        for words in commands:
            if len(commands) > 1:
                print(f"$ {' '.join(words[:2])}")
            with contextlib.suppress(SystemExit):
                cli.main(words[1:])


def run_tutorial(blocks, handle):
    """
    Run all code blocks and call `handle(block, output, printed, images, figures)` after each.

    `output` is the ```text block below the code or None, `printed` what the code printed, `images`
    the names of the following images and `figures` the open Matplotlib figures.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.close("all")

    setup, namespace = {}, {}
    previous_folder = os.getcwd()
    with tempfile.TemporaryDirectory() as folder, warnings.catch_warnings(), matplotlib.rc_context():
        warnings.filterwarnings("ignore", message=".*non-interactive.*")
        chapter = 0
        try:
            for position, block in enumerate(blocks):
                headings = _headings(block)
                if any(heading.startswith("## ") for heading in headings):
                    chapter += 1
                    namespace = dict(setup)
                    os.makedirs(os.path.join(folder, str(chapter)))
                    os.chdir(os.path.join(folder, str(chapter)))
                file_name = re.match(r"# ([\w.-]+\.ya?ml)$", block.lines[0]) if block.language == "yaml" else None
                if file_name:
                    Path(file_name.group(1)).write_text(block.text, encoding="utf-8")
                if block.language not in ("python", "bash"):
                    continue
                output, images = _following(blocks, position)
                printed = io.StringIO()
                with contextlib.redirect_stdout(printed):
                    if block.language == "python":
                        namespace.setdefault("__name__", "__main__")
                        _run_python(block, namespace)
                    else:
                        _run_commands(block)
                figures = [plt.figure(number) for number in plt.get_fignums()]
                if not setup and "def show(" in block.text:
                    setup = dict(namespace)
                handle(block, output, printed.getvalue().rstrip().split("\n"), images, figures)
                plt.close("all")
        finally:
            os.chdir(previous_folder)


def _signature(item):
    """Parameters of a function or class with their defaults, without the annotations."""
    if inspect.isclass(item) and issubclass(item, Exception):
        return ""
    function = item.__init__ if inspect.isclass(item) else item
    parameters = list(inspect.signature(function).parameters.values())[inspect.isclass(item):]
    factories = {}
    if dataclasses.is_dataclass(item):
        for field in dataclasses.fields(item):
            if field.default_factory is not dataclasses.MISSING:
                # A new value for every object, such as a time stamp, is shown as "..."
                values = [field.default_factory(), field.default_factory()]
                factories[field.name] = values[0] if repr(values[0]) == repr(values[1]) else ...
    parts = []
    for parameter in parameters:
        prefix = {parameter.VAR_POSITIONAL: "*", parameter.VAR_KEYWORD: "**"}.get(parameter.kind, "")
        text = prefix + parameter.name
        if parameter.default is not parameter.empty:
            default = factories.get(parameter.name, parameter.default)
            if isinstance(default, enum.Enum):
                default = default.value
            if default is ...:
                text += "=..."
            else:
                text += f"={'array' if hasattr(default, 'shape') else repr(default)}"
        parts.append(text)
    return f"({', '.join(parts)})"


def _summary(item):
    """First sentence of a docstring."""
    paragraph = " ".join((inspect.getdoc(item) or "").split("\n\n")[0].split())
    return paragraph.replace("|", "\\|")


def public_api():
    """Return {module: [(name, object)]} with the public classes and functions of every module."""
    api = {}
    for module_name, _ in MODULES:
        module = importlib.import_module(f"biosignal_simulator.{module_name}")
        names = {}
        for name, item in vars(module).items():
            owner = getattr(item, "__module__", "") or ""
            is_code = inspect.isclass(item) or inspect.isfunction(item)
            if name.startswith("_") or not is_code:
                continue
            if owner == module.__name__ or (module_name == "noise" and owner.startswith(module.__name__)):
                names[name] = item
        api[module_name] = list(names.items())
    return api


def public_methods(item):
    """Names of the public methods and properties that a class defines or inherits from the package."""
    if issubclass(item, (enum.Enum, Exception)):
        return []
    names = []
    for base in reversed(item.__mro__):
        if not base.__module__.startswith("biosignal_simulator"):
            continue
        for name, member in vars(base).items():
            is_method = inspect.isfunction(member) or isinstance(member, (staticmethod, classmethod, property))
            if not name.startswith("_") and is_method and name not in names:
                names.append(name)
    return names


def anchor(heading):
    """Anchor that GitHub and PyPI give to a heading."""
    return re.sub(r"[^\w\- ]", "", heading.lstrip("#").strip().lower()).replace(" ", "-")


def used_names(blocks):
    """Return {identifier: heading of the first numbered section whose code uses it}."""
    places, heading = {}, ""
    for block in blocks:
        heading = next(iter(reversed(_headings(block))), heading)
        if re.match(r"#+ \d", heading) and block.language in ("python", "bash"):
            for name in re.findall(r"[A-Za-z_]\w*", block.text):
                places.setdefault(name, heading)
    # Parts of the command line tool that no example calls by their name
    for name, item in public_api()["cli"]:
        if "biosignal" in places:
            places.setdefault(name, places["biosignal"])
    return places


def broken_links(blocks):
    """Return the links to sections that do not exist, and headings that occur twice."""
    anchors = [anchor(heading) for block in blocks for heading in _headings(block)]
    links = [link for block in blocks if block.language is None for link in re.findall(r"\]\(#([^)]+)\)", block.text)]
    twice = {name for name in anchors if anchors.count(name) > 1}
    return sorted({f"#{link}" for link in links if link not in anchors} | {f"#{name} (twice)" for name in twice})


def build_index(blocks):
    """Write the function index: one table per module."""
    places = used_names(blocks)

    def example(name):
        if not places.get(name):
            return ""
        number = re.match(r"#+ ([\d.]*\d)", places[name]).group(1)
        return f"[{number}](#{anchor(places[name])})"

    lines = [INDEX_START, ""]
    for (module_name, title), items in zip(MODULES, public_api().values()):
        lines += [
            "<details>",
            f"<summary><b>{title}</b>: <code>biosignal_simulator.{module_name}</code>"
            f" ({len(items)} {'entry' if len(items) == 1 else 'entries'})</summary>",
            "",
            "| Name | Purpose | Shown in |",
            "| :--- | :--- | :--- |",
        ]
        for name, item in items:
            if inspect.isclass(item) and issubclass(item, enum.Enum):
                options = ", ".join(f"`{member.value}`" for member in item)
                lines.append(f"| `{name}` | {_summary(item)} Values: {options} | {example(name)} |")
                continue
            text = _summary(item)
            if inspect.isclass(item):
                own = [method for method in public_methods(item) if method in vars(item)]
                parts = [
                    f"`{method}`" if isinstance(vars(item)[method], property) else f"`{method}()`" for method in own
                ]
                if parts:
                    text += f"<br/>Methods: {', '.join(parts)}"
            signature = "" if isinstance(item, type) and issubclass(item, type) else _signature(item)
            lines.append(f"| `{name}{signature}` | {text} | {example(name)} |")
        lines += ["", "</details>", ""]
    return [*lines, INDEX_END]


def refresh_index(text):
    """Return the README with a current function index."""
    if INDEX_START not in text:
        return text
    before, rest = text.split(INDEX_START, 1)
    _, after = rest.split(INDEX_END, 1)
    return before + "\n".join(build_index(parse(text))) + after


def save_figure(figure, path):
    """Save a figure as a PNG file with a palette of 256 colours, which is much smaller."""
    from PIL import Image
    buffer = io.BytesIO()
    figure.savefig(buffer, dpi=130, bbox_inches="tight", pad_inches=0.08)
    Image.open(buffer).convert("RGB").quantize(256, dither=Image.Dither.NONE).save(path, optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="report outdated parts without changing files")
    parser.add_argument("--readme", type=Path, default=README, help="file to run (default: README.md)")
    parser.add_argument("--images", type=Path, default=IMAGES, help="folder of the figures")
    options = parser.parse_args()
    readme, image_folder = options.readme.resolve(), options.images.resolve()

    sys.path.insert(0, str(ROOT))
    text = readme.read_text(encoding="utf-8")
    blocks = parse(text)
    problems, saved = [], set()
    image_folder.mkdir(parents=True, exist_ok=True)

    def handle(block, output, printed, images, figures):
        place = f"{readme.name}:{block.first_line}"
        if any(printed) and output is None and block.language == "python":
            problems.append(f"{place}: the output is not shown:\n    " + "\n    ".join(printed[:12]))
        elif output is not None and output.lines != printed:
            problems.append(f"{place}: the output has changed")
            output.lines = printed
        if len(figures) != len(images):
            problems.append(f"{place}: {len(figures)} figures but {len(images)} images")
        for figure, name in zip(figures, images):
            saved.add(name)
            path = image_folder / f"{name}.png"
            if not options.check:
                save_figure(figure, path)
            elif not path.exists():
                problems.append(f"{place}: {path} is missing")

    run_tutorial(blocks, handle)
    for path in image_folder.glob("*.png"):
        if path.stem not in saved:
            problems.append(f"{path} is not used")

    updated = refresh_index("\n".join(line for block in blocks for line in block.render()))
    problems += [f"Broken link: {link}" for link in broken_links(parse(updated))]
    if options.check:
        if updated != text:
            problems.append("The README is out of date")
    else:
        readme.write_text(updated, encoding="utf-8", newline="\n")
    print("\n".join(problems) or "The README is up to date")
    return 1 if options.check and problems else 0


if __name__ == "__main__":
    sys.exit(main())
