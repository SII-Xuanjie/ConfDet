from pathlib import Path

from setuptools import find_namespace_packages, setup

ROOT = Path(__file__).parent
requirements = (ROOT / "requirements/core.txt").read_text().splitlines()

setup(
    name="confdet",
    version="0.1.0",
    description="Confidence learning for multimodal object detection",
    long_description=(ROOT / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    packages=find_namespace_packages(include=[
        "confdet_model*", "finetuning*", "tools*", "evaluation*", "calibration*",
    ]),
    package_data={
        "finetuning": ["verl/configs/*.yaml", "verl/configs/*.jinja", "scripts/*.json"],
    },
    python_requires=">=3.10",
    install_requires=[line for line in requirements if line and not line.startswith("#")],
    license="IDEA License 1.0 (non-commercial research)",
    license_files=["LICENSE", "NOTICE", "licenses/*.txt"],
)
