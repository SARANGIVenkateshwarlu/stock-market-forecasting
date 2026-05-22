"""Enterprise Stock Market Forecasting System - Setup Configuration."""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="stock-forecast",
    version="2.0.0",
    author="AI Research Team",
    author_email="research@company.com",
    description="Enterprise Stock Market Forecasting System with Deep Learning",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-org/stock-forecast",
    packages=find_packages(where="stock_forecast/src"),
    package_dir={"": "stock_forecast/src"},
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Financial and Insurance Industry",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Office/Business :: Financial :: Investment",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.10",
    install_requires=requirements,
    extras_require={
        "dev": ["pytest>=7.0", "pytest-cov>=4.0", "black>=23.0", "flake8>=6.0", "mypy>=1.0"],
        "gpu": ["tensorflow[and-cuda]>=2.15.0"],
        "api": ["fastapi>=0.104.0", "uvicorn[standard]>=0.24.0", "prometheus-client>=0.19.0"],
    },
    entry_points={
        "console_scripts": [
            "stock-forecast=stock_forecast.src.cli.main:main",
        ],
    },
    include_package_data=True,
    zip_safe=False,
)
