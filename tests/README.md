# Tests

Release checks run on CPU without downloading feature checkpoints:

```bash
python scripts/generate_experiment_catalog.py --check
python -m unittest discover -s tests/test_scripts -v
python -m unittest discover -s tests/test_release -v
```

The SD3 test instantiates the full AutoencoderKL and needs several GB of RAM.
The remaining folders retain the upstream BasicSR tests; some require CUDA or external test data.
