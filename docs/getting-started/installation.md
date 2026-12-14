# Installation

Install from GitHub:

```bash
pip install git+https://github.com/Automate-Capture/task-exchangeable-inference.git
```

Requires Python 3.10 or later. The distribution is named `task-exchangeable-inference`; the package you import is `task_exchangeable_inference`. Dependencies are `numpy`, `scipy`, `scikit-learn` and `pandas`.

### Development install

```bash
git clone https://github.com/Automate-Capture/task-exchangeable-inference.git
cd task-exchangeable-inference
pip install -e ".[dev]"
pytest -q
```

> Not published to PyPI; install from source as shown above.
