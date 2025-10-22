## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Run
```bash
python3 test_qnn_kfold_config_noisy.py --dataset_dir data/synthetic/spirals --d 0 --config_file configs/config_joint.json --no-save_model --verbose
```