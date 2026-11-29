# Acceptance tests (BDD)

`garment_3d_model.feature` (TS02) is executed with [pytest-bdd](https://pytest-bdd.readthedocs.io/)
by `tests/test_garment_3d_model_bdd.py`. It reuses the doubles of `test_http_api.py`, so no GPU is needed.

```powershell
pip install pytest pytest-bdd
pytest tests/test_garment_3d_model_bdd.py -v
```
