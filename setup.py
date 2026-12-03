"""Setup script for CarbonSched-FL."""

from setuptools import setup, find_packages

setup(
    name="carbonsched-fl",
    version="0.1.0",
    description=(
        "CarbonSched-FL: Carbon-Aware Kubernetes-Orchestrated "
        "Federated Learning extending CAMA with real container scheduling"
    ),
    author="CarbonSched-FL Research Team",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.3.0",
        "torchvision>=0.18.0",
        "numpy>=1.24.0",
        "scipy>=1.11.0",
        "grpcio>=1.62.0",
        "grpcio-tools>=1.62.0",
        "codecarbon>=2.3.0",
        "requests>=2.31.0",
        "fastapi>=0.110.0",
        "uvicorn[standard]>=0.27.0",
        "kubernetes>=29.0.0",
        "pyyaml>=6.0.1",
        "click>=8.1.0",
        "tqdm>=4.66.0",
        "matplotlib>=3.8.0",
        "seaborn>=0.13.0",
        "pandas>=2.1.0",
        "loguru>=0.7.0",
    ],
    extras_require={
        "dev": ["pytest>=8.0.0", "pytest-cov>=4.1.0"],
    },
)
