```powershell
py -3.12 -m venv .venv
pip install --upgrade pip
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
pip install ultralytics -r dataset_notebooks/requirements.txt -r manual_notebooks/requirements-rfdetr.txt -r manual_notebooks/scripts/benchmark/requirements.txt
pip check
```
