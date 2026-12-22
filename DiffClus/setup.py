from setuptools import setup, find_packages

setup(
    name="diffclus",
    version="0.1.0",
    description="DiffClus: Diffusion-Consensus Guided Deep Graph Clustering",
    packages=find_packages(include=["diffclus", "diffclus.*"]),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0",
        "torch-geometric>=2.3",
        "scikit-learn>=1.2",
        "scipy>=1.10",
        "numpy>=1.24",
        "pandas>=1.5",
    ],
)
