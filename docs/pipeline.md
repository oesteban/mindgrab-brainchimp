# steps

## download data
- download raw rmi
    - https://fcon_1000.projects.nitrc.org/indi/PRIMEdownloads.html

- download the full sample description (csv)
    - put it in the site directory named as `dataset_infos.csv`

## pull models
```python
python -m brainchimp.fetch data/
```

## save img paths and metadata
```python
python -m brainchimp.save
```

## compute masks
1. compute masks
    ```python
    python -m brainchimp.masks
    ```

2. move bad masks to another directory
    ```bash
    mkdir data/masks_bad
    ```

## compute scale
```python
python -m brainchimp.prepare
```

## finetune
1. validate hyperparameter through crossvalidation
    ```bash
    ./scripts/cv_launcher.sh
    ```

2. finetuning
    ```bash
    sbatch scripts/finetune.sh
    ```

## evaluate
```python
python -m brainchimp.evaluate
```
