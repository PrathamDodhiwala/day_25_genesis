# Day 25 — GENESIS: Evolutionary Intelligence Lab

An interactive genetic-algorithm optimization research app with a custom dark scientific UI, interactive fitness landscape, convergence diagnostics, and exports.

## Run (Windows / Python 3.10)

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

## Features
- Four optimization functions: Rastrigin, Ackley, Rosenbrock, Sphere
- Genuine NumPy genetic algorithm with selection, crossover, mutation and elitism
- Reproducible experiments with configurable random seed
- Interactive 2D contour and 3D fitness landscape with population overlay
- Generation-by-generation best/median fitness and population diversity
- CSV/JSON downloads

## Caveats
This is a synthetic optimization benchmark, not an operational AI decision system. Genetic algorithms do not guarantee the global optimum. Streamlit may not open a browser automatically on every system; use http://localhost:8501 if necessary.
