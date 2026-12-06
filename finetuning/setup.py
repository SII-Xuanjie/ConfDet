import pathlib

from setuptools import find_packages, setup


def read_requirements():
    requirements_dir = pathlib.Path(__file__).resolve().parent.parent / "requirements"
    return [
        line.strip()
        for name in ("core.txt", "train.txt", "grpo.txt")
        for line in (requirements_dir / name).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


setup(
    name="confdet-finetuning",
    version="0.0.1",
    description="ConfDet finetuning utilities",
    packages=find_packages(where="..", include=("finetuning", "finetuning.*")),
    package_dir={"": ".."},
    include_package_data=True,
    install_requires=read_requirements(),
    python_requires=">=3.10",
)
