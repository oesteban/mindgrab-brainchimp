# Pipeline
This tutorial walks through the full pipeline, from downloading the raw MRIs to evaluating a finetuned model.

## 0. Clone the project in your home directory on Carnaval
```bash
cd ~ && git clone https://github.com/val-mon/mindgrab-brainchimp.git
```
see [carnaval.md#login](carnaval.md#login) to connect to Carnaval.

## 1. Download MRIs and their metadata
> **Note:** these steps must be repeated **for each site**. The example below covers a single site.

### 1.1 Download the MRI data
1. Go to the [PRIME-DE Download Portal](https://fcon_1000.projects.nitrc.org/indi/PRIMEdownloads.html).
2. Click on the site name to download it.
    - On your first download, you will need to create a [NITRC](https://www.nitrc.org/) account.
3. Unzip the archive into `data/dataset/`.

### 1.2 Download the metadata
1. Go to the [PRIME-DE Data Collections](https://fcon_1000.projects.nitrc.org/indi/indiPRIME.html) page.
2. Click on the site name in the table to open the site details page.
3. At the end of the "Sample Description" section, click the button to download the full sample description (`.csv`).
4. Move it to the corresponding site directory, `data/dataset/site-X/`, and rename it `dataset_infos.csv`.

### Expected structure example
```text
data/dataset
├── site-bordeaux
│   ├── dataset_infos.csv
│   ├── sub-01
│   ├── ...
│   └── sub-09
├── site-ion
│   ├── dataset_infos.csv
│   ├── sub-032198
│   ├── ...
│   └── sub-032205
├── ...
└── site-sbri
    ├── dataset_infos.csv
    ├── sub-032290
    ├── ...
    └── sub-032311
```

### Possible improvements
There are many inconsistencies between sites and datasets (naming conventions, file structure, metadata formats, etc.). Not all sites will work with the steps described above. Downloading all the sites, analyzing these inconsistencies, and updating [save.py](../src/brainchimp/save.py) to handle them would be very valuable, especially when the time comes to finetune the model on all sites.


## 2. Pull mingrab and the macaque template ([fetch.py](../src/brainchimp/fetch.py))
```bash
python -m brainchimp.fetch data/
```

## 3. Save image paths and metadata to a first parquet ([save.py](../src/brainchimp/save.py))
```bash
python -m brainchimp.save
```

## 4. Compute the masks ([masks.py](../src/brainchimp/masks.py))
### Commands
1. Compute the masks:
    ```bash
    python -m brainchimp.masks
    ```

2. Inspect the masks, then move the bad ones to a separate directory:
    ```bash
    mkdir data/masks_bad
    ```

### Possible improvements
Instead of computing every mask again when adding new data, it could be more efficient to check which image already has a mask, but only if the computation method doesn’t change, in this case every mask should be computed.

## 5. Prepare conformed image and mask for training ([prepare.py](../src/brainchimp/prepare.py))
```bash
python -m brainchimp.prepare
```

## 6. Finetune ([scripts](../scripts/))
1. Run the site cross-validation for hyperparameter search:
    ```bash
    ./scripts/cv_launcher.sh
    ```

2. Run the finetuning:
    ```bash
    sbatch scripts/finetune.sh
    ```

## 7. Evaluate a model ([evaluate.py](../src/brainchimp/evaluate.py))
```bash
python -m brainchimp.evaluate
```
