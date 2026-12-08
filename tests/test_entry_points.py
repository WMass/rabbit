"""Every console script installed by pip runs the bin/ script of the same name.

pyproject.toml maps each command to `bin.<module>:main`. A wrong module name
installs a command that fails with ModuleNotFoundError on first use, which
nothing in CI notices: CI runs the scripts from bin/ on PATH, never the
installed commands. Read as text, not with tomllib, so this also runs on
Python < 3.11.
"""

import ast
import os
import re

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _console_scripts():
    with open(os.path.join(REPO, "pyproject.toml")) as f:
        text = f.read()
    block = re.search(r"^\[project\.scripts\]\n(.*?)(?=^\[|\Z)", text, re.M | re.S)
    assert block, "no [project.scripts] table in pyproject.toml"
    return re.findall(r'^(\S+)\s*=\s*"([^"]+)"', block.group(1), re.M)


SCRIPTS = _console_scripts()


def test_there_are_console_scripts():
    assert len(SCRIPTS) > 0


@pytest.mark.parametrize("command,target", SCRIPTS, ids=[c for c, _ in SCRIPTS])
def test_console_script_runs_its_bin_script(command, target):
    module, _, func = target.partition(":")
    package, _, name = module.partition(".")
    assert package == "bin", target
    # the command installed by pip is the script's name without '.py', so the
    # same name works from a checkout (bin/ on PATH) and from an install
    assert name == command, f"{command} runs {module}"

    path = os.path.join(REPO, "bin", f"{name}.py")
    assert os.path.isfile(path), f"{command}: {path} does not exist"
    with open(path) as f:
        tree = ast.parse(f.read())
    functions = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert func in functions, f"{command}: bin/{name}.py has no {func}()"
