# Kaggle Data Exploration

This repository is a workspace for Kaggle competitions and data science explorations. All projects share a single virtual environment managed with `uv`.

## Tech Stack

- **[marimo](https://marimo.io/)** - Reactive Python notebooks that run as scripts or interactive apps
- **[uv](https://github.com/astral-sh/uv)** - Fast Python package manager
- **scikit-learn, pandas, numpy** - Core ML and data science libraries

## Getting Started

### Prerequisites

- Python 3.11+
- [uv](https://github.com/astral-sh/uv) installed

### Installation

1. Clone the repository:
```bash
git clone <your-repo-url>
cd kaggle
```

2. Install dependencies:
```bash
uv sync
```

### Running a Notebook

To open and run a marimo notebook interactively:

```bash
uv run marimo edit "housing-prices/housing-prices-initial-exploration.py"
```

Or run it as a script:

```bash
uv run marimo run "housing-prices/housing-prices-initial-exploration.py"
```

## Project Structure

Each competition or exploration lives in its own folder:

```
kaggle/
├── housing-prices/
│   ├── housing-prices-initial-exploration.py
│   ├── train.csv
│   ├── test.csv
│   └── submission.csv
├── other-projects/
│   └── etc.csv
├── pyproject.toml  # Shared dependencies
└── README.md
```

## Adding a New Project

1. Create a new folder for project
2. Add marimo notebook and data files to the folder
3. Use relative paths in code to reference data files (see existing projects for examples)
4. If you need new dependencies, add them with `uv add <package-name>`