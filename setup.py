from setuptools import setup, find_packages

setup(
    name="house-price-mlops",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "numpy>=1.24.3",
        "pandas>=2.0.3",
        "scikit-learn>=1.3.0",
        "xgboost>=1.7.6",
        "lightgbm>=4.0.0",
        "matplotlib>=3.7.2",
        "seaborn>=0.12.2",
        "fastapi>=0.103.0",
        "uvicorn>=0.23.2",
        "pydantic>=2.3.0",
        "pytest>=7.4.0",
        "pytest-cov>=4.1.0",
        "mlflow>=2.6.0",
        "dvc>=3.20.0",
        "pyyaml>=6.0.1",
        "joblib>=1.3.2",
        "python-multipart>=0.0.6",
        "httpx>=0.24.1"
    ],
    python_requires=">=3.8",
)
