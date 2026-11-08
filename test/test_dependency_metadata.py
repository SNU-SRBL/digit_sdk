"""Keep DIGIT's NumPy and Python dependency floors consistent."""

import ast
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_NUMPY_REQUIREMENT = "numpy>=2.5.4,<3"


def test_numpy_requirement_matches_setup_and_requirements_file():
    setup_tree = ast.parse((PACKAGE_ROOT / "setup.py").read_text())
    setup_call = next(
        node.value
        for node in setup_tree.body
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "setup"
    )
    install_requires = next(
        ast.literal_eval(keyword.value)
        for keyword in setup_call.keywords
        if keyword.arg == "install_requires"
    )
    setup_numpy = [
        requirement
        for requirement in install_requires
        if requirement.lower().startswith("numpy")
    ]
    requirements_numpy = [
        line.strip()
        for line in (PACKAGE_ROOT / "requirements.txt").read_text().splitlines()
        if line.strip().lower().startswith("numpy")
    ]
    python_requirement = next(
        ast.literal_eval(keyword.value)
        for keyword in setup_call.keywords
        if keyword.arg == "python_requires"
    )

    assert setup_numpy == [EXPECTED_NUMPY_REQUIREMENT]
    assert requirements_numpy == [EXPECTED_NUMPY_REQUIREMENT]
    assert python_requirement == ">=3.12"
