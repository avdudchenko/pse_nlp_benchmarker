# PSE NLP Benchmarker

Benchmarks NLP solvers on real process models from [WaterTAP](https://github.com/watertap-org/watertap)
and [PrOMMiS](https://github.com/prommis/prommis).

## Solvers

The ground truth is `ipopt-watertap`. The other solvers are:

- Ipopt through the new Pyomo interface
- [Pounce](https://github.com/jkitchin/pounce)
- [Uno](https://github.com/cvanaret/Uno)

These run with and without linear presolve.

## Problems

Problems are solved in three forms:

- square simulations
- optimizations
- easy-to-hard steps in a key design parameter (for example, water recovery)

## Publishing

Results are meant to be published as a website that a monthly GitHub workflow updates.

## Status

This is an early stage (milestone M0). The design and milestones are in [PLAN.md](PLAN.md).

## Development

Requires Python 3.10 or newer.

```bash
pip install -e ".[test]"
pytest
```

Pass `-m unit` to run only the fast tests that need no solver:

```bash
pytest -m unit
```

## Layout

```
src/pse_nlp_benchmarker/
└── state/    # ModelState: capture/restore initialized model state (see PLAN.md §3)
```
