import csv
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data/dataset"
OUTPUT = ROOT / "data/dataset.parquet"


def normalize_subject_id(value):
    value = str(value or "").strip().lower()
    value = re.sub(r"^sub-", "", value, flags=re.IGNORECASE)
    value = value.zfill(6)

    return value if value else ""


def normalize_species(value):
    value = str(value or "").strip().lower()

    match value:
        case value if "mulatta" in value:
            return "mulatta"
        case value if "fascicularis" in value:
            return "fascicularis"
        case _:
            return None


def save():
    # check datasets
    sites_folder = sorted((INPUT).glob("site-*"))
    if not sites_folder:
        raise FileNotFoundError(f"No sites in {INPUT.resolve()}")

    subjects = []
    metadata_per_sub = {}

    # explore all sites
    for site_folder in sites_folder:
        site = site_folder.name.removeprefix("site-")
        metadata_path = site_folder / "dataset_infos.csv"

        # check species infos for each subject
        with metadata_path.open() as file:
            for row in csv.DictReader(file):
                subject_id = normalize_subject_id(row.get("Subject ID") or row.get("SubID"))
                species = normalize_species(row.get("Species") or row.get("species"))

                if subject_id:
                    metadata_per_sub[(site, subject_id)] = {"species": species}

        # explore all subjects
        for subject_folder in sorted(site_folder.glob("sub-*")):
            scans = sorted(subject_folder.rglob("*T1w.nii.gz"))

            if not scans:
                continue

            # pick only the first one
            img_path = scans[0]
            subject_id = normalize_subject_id(subject_folder.name)
            metadata = metadata_per_sub.get((site, subject_id), {})

            subjects.append(
                {
                    "subject_id": int(subject_id),
                    "site": site,
                    "species": metadata.get("species"),
                    "img_path": str(img_path.relative_to(ROOT)),
                    "mask_path": None,
                }
            )

    # save to parquet
    subjects.sort(key=lambda row: (row["site"], row["subject_id"]))
    pd.DataFrame(
        subjects,
        columns=["subject_id", "site", "species", "img_path", "mask_path"],
    ).to_parquet(OUTPUT, index=False)

    print(f"saved {len(subjects)} subjects to {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    save()
