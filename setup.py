
from setuptools import find_packages, setup
from typing import List

HYPHEN_E_DOT = "-e ."


def get_requirements(file_path: str) -> List[str]:
    """
    Read dependencies from requirements.txt.
    """
    with open(file_path, "r") as file:
        requirements = [
            requirement.strip()
            for requirement in file.readlines()
            if requirement.strip()
        ]

    if HYPHEN_E_DOT in requirements:
        requirements.remove(HYPHEN_E_DOT)

    return requirements


setup(
    name="Major-project",
    version="0.0.1",
    author="Abhishek",
    packages=find_packages(),
    install_requires=get_requirements("requirements.txt")
)
