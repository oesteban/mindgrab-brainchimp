import argparse
import csv
import os
import random
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader

import brainchimp
from brainchimp.dataset import MacaqueDataset
from brainchimp.meshnet import MeshNet
from brainchimp.metrics import dice

ROOT = Path(brainchimp.__file__).resolve().parents[2]
os.chdir(ROOT)

torch.manual_seed(0)
np.random.seed(0)
random.seed(0)

device = (
    torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"  # type: ignore
)
amp = device != "cpu"


def init_model(lr, decay, frozens):
    # load the model
    model = MeshNet(1, 2, 15, "data/mindgrab/model.json")
    state = torch.load(
        "data/mindgrab/model.pth",
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(state, strict=True)
    model = model.to(device)

    # freeze first layers
    for name, param in model.named_parameters():
        layer_number = int(name.split(".")[1])
        if layer_number < frozens:
            param.requires_grad = False

    # define optimizer
    optimizer = torch.optim.Adam(
        filter(lambda param: param.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=decay,
    )
    scaler = torch.amp.GradScaler(device, enabled=amp)

    return model, optimizer, scaler


def params_check(model):
    """
    Verify the proportion of frozen parameters
    """
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    print("trainable params : ", trainable)
    total = sum(param.numel() for param in model.parameters())
    print("total params     : ", total)

    print("proportion       : ", round(trainable / total, 2))


def dice_loss(logits, y, smooth=1.0):
    p = logits.softmax(dim=1)
    loss = 0.0
    length = p.shape[1]

    for c in range(length):
        t = (y == c).float()
        inter = (p[:, c] * t).sum(dim=(1, 2, 3))
        loss += 1 - (2 * inter + smooth) / ((p[:, c] + t).sum(dim=(1, 2, 3)) + smooth)

    return loss / length


def train(dataloader, model, optimizer, scheduler, scaler):
    model.train()
    train_loss = 0.0

    for X, y in dataloader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
            logits = model(X)

        loss = dice_loss(logits.float(), y).mean()
        train_loss += loss.item()

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

    return train_loss / len(dataloader)


def test(dataloader, model):
    model.eval()
    test_loss = 0.0
    dice_scores = []

    with torch.inference_mode():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)

            with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
                logits = model(X)

            loss = dice_loss(logits.float(), y).mean()
            test_loss += loss.item()

            for pred, truth in zip(logits.argmax(dim=1).cpu().numpy(), y.cpu().numpy()):
                dice_scores.append(dice(pred == 1, truth == 1))

    return float(test_loss / len(dataloader)), float(np.mean(dice_scores))


def save_training_plot(
    path,
    train_losses,
    validation_losses,
    train_std=None,
    validation_std=None,
):
    fig, ax = plt.subplots()
    epochs = np.arange(1, len(train_losses) + 1)

    ax.plot(epochs, train_losses, label="Train loss")
    if train_std is not None:
        ax.fill_between(
            epochs,
            np.asarray(train_losses) - train_std,
            np.asarray(train_losses) + train_std,
            alpha=0.2,
        )

    ax.plot(epochs, validation_losses, label="Validation loss")
    if validation_std is not None:
        ax.fill_between(
            epochs,
            np.asarray(validation_losses) - validation_std,
            np.asarray(validation_losses) + validation_std,
            alpha=0.2,
        )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Loss over time")
    ax.legend()
    ax.grid(True)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_valdice_plot(path, dice_histories):
    values = np.asarray(dice_histories, dtype=float)

    # add one dim to the start to match 1 curve only
    if values.ndim == 1:
        values = values[np.newaxis, :]

    epochs = np.arange(1, values.shape[1] + 1)
    mean_dice = values.mean(axis=0)
    std_dice = values.std(axis=0)

    fig, ax = plt.subplots()
    ax.plot(epochs, mean_dice, label="Validation Dice", color="green")

    if values.shape[0] > 1:
        ax.fill_between(
            epochs,
            mean_dice - std_dice,
            mean_dice + std_dice,
            alpha=0.2,
            color="green",
        )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Dice")
    ax.set_title("Validation Dice over time")
    ax.legend()
    ax.grid(True)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_cross_validation_plots(out_path, histories):
    train_values = np.asarray(histories["train_loss"], dtype=float)
    validation_values = np.asarray(histories["validation_loss"], dtype=float)

    save_training_plot(
        out_path / "cross_validation_loss.png",
        train_values.mean(axis=0),
        validation_values.mean(axis=0),
        train_std=train_values.std(axis=0),
        validation_std=validation_values.std(axis=0),
    )

    save_valdice_plot(
        out_path / "cross_validation_dice.png",
        histories["val_dice"],
    )


def validate_hyperparameters(
    out,
    df,
    batch_size,
    crop,
    epochs,
    frozens,
    lr,
    decay,
):
    out_path = ROOT / out
    out_path.mkdir(parents=True, exist_ok=True)

    sites = df["site"].unique().to_list()
    nb_sites = len(sites)
    best_dices = {}
    histories = {
        "train_loss": [],
        "validation_loss": [],
        "val_dice": [],
    }

    for i, site in enumerate(sites):
        print(f"site {i + 1}/{nb_sites} ({site})", flush=True)

        model, optimizer, scaler = init_model(lr, decay, frozens)

        df_train = df.filter(pl.col("site") != site)
        train_dataloader = DataLoader(
            MacaqueDataset(df_train, crop),
            batch_size=batch_size,
            shuffle=True,
        )

        df_validation = df.filter(pl.col("site") == site)
        validation_dataloader = DataLoader(
            MacaqueDataset(df_validation),
            batch_size=batch_size,
            shuffle=False,
        )

        total_steps = epochs * len(train_dataloader)
        pct_start = min(0.9, max(0.1, 1.1 / total_steps))
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=lr,
            epochs=epochs,
            steps_per_epoch=len(train_dataloader),
            div_factor=100,
            pct_start=pct_start,
        )

        site_dir = out_path / str(site)
        site_dir.mkdir(parents=True, exist_ok=True)

        best_dice = float("-inf")
        train_losses = []
        validation_losses = []
        validation_dices = []
        data = []

        # training loop
        for epoch in range(epochs):
            print("\t", f"epoch {epoch + 1}/{epochs}", flush=True)
            epoch_lr = optimizer.param_groups[0]["lr"]

            train_loss = train(train_dataloader, model, optimizer, scheduler, scaler)
            validation_loss, val_dice = test(validation_dataloader, model)

            if val_dice > best_dice:
                best_dice = val_dice
                torch.save(model.state_dict(), site_dir / "best.pth")

            train_losses.append(train_loss)
            validation_losses.append(validation_loss)
            validation_dices.append(val_dice)
            data.append(
                {
                    "epoch": epoch + 1,
                    "lr": epoch_lr,
                    "train_loss": train_loss,
                    "validation_loss": validation_loss,
                    "val_dice": val_dice,
                }
            )

        best_dices[site] = best_dice

        with open(site_dir / "log.csv", "w", newline="") as csvfile:
            fieldnames = ["epoch", "lr", "train_loss", "validation_loss", "val_dice"]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(data)

        save_training_plot(site_dir / "training.png", train_losses, validation_losses)

        histories["train_loss"].append(train_losses)
        histories["validation_loss"].append(validation_losses)
        histories["val_dice"].append(validation_dices)

    save_cross_validation_plots(out_path, histories)

    stats = np.asarray(list(best_dices.values()), dtype=float)
    with open(out_path / "stats.txt", "w") as f:
        f.write("best validation_dice: \n")
        f.write(f"\tavg       : {stats.mean()}\n")
        f.write(f"\tstd       : {stats.std()}\n")
        f.write(f"\tper site  : {best_dices}\n")


def fine_tune_mindgrab(
    out,
    df,
    validation_site,
    batch_size,
    crop,
    epochs,
    frozens,
    lr,
    decay,
):
    """Fine tune the model with all the sites execpt the validation one"""
    out_path = ROOT / out
    out_path.mkdir(parents=True, exist_ok=True)

    df_train = df.filter(pl.col("site") != validation_site)
    df_validation = df.filter(pl.col("site") == validation_site)

    model, optimizer, scaler = init_model(lr, decay, frozens)

    train_dataloader = DataLoader(
        MacaqueDataset(df_train, crop),
        batch_size=batch_size,
        shuffle=True,
    )
    validation_dataloader = DataLoader(
        MacaqueDataset(df_validation),
        batch_size=batch_size,
        shuffle=False,
    )

    total_steps = epochs * len(train_dataloader)
    pct_start = min(0.9, max(0.1, 1.1 / total_steps))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        epochs=epochs,
        steps_per_epoch=len(train_dataloader),
        div_factor=100,
        pct_start=pct_start,
    )

    best_dice = float("-inf")
    train_losses = []
    validation_losses = []
    validation_dices = []
    data = []

    for epoch in range(epochs):
        print(f"epoch {epoch + 1}/{epochs}", flush=True)
        epoch_lr = optimizer.param_groups[0]["lr"]

        train_loss = train(train_dataloader, model, optimizer, scheduler, scaler)
        validation_loss, val_dice = test(validation_dataloader, model)

        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(model.state_dict(), out_path / "best.pth")

        train_losses.append(train_loss)
        validation_losses.append(validation_loss)
        validation_dices.append(val_dice)
        data.append(
            {
                "epoch": epoch + 1,
                "lr": epoch_lr,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "val_dice": val_dice,
            }
        )

    with open(out_path / "log.csv", "w", newline="") as csvfile:
        fieldnames = ["epoch", "lr", "train_loss", "validation_loss", "val_dice"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(data)

    # save training plots
    save_training_plot(out_path / "training_loss.png", train_losses, validation_losses)
    save_valdice_plot(out_path / "validation_dice.png", validation_dices)

    # save final model too
    torch.save(model.state_dict(), out_path / "final.pth")


if __name__ == "__main__":
    """
    usage:
        cv test     : `python -m brainchimp.train`
        finetune    : `python -m brainchimp.train --finetune --valsite mcgill`
        cv out      : `python -m brainchimp.train --out data/data/mindgrab_finetuned/01-crop128_e10_f10_lr1e-3_dc1e-4`
    """

    print(f"[INFO](main): starting, device = {device}", flush=True)
    parser = argparse.ArgumentParser()

    # constants
    parser.add_argument("--finetune", action="store_true")
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--table", type=str, default="data/train.parquet")
    parser.add_argument("--testsite", type=str, default="ion")
    parser.add_argument("--valsite", type=str, default=None)

    # hyperparameters
    parser.add_argument("--batchsize", type=int, default=1)
    parser.add_argument("--crop", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--frozens", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--decay", type=float, default=1e-4)

    args = parser.parse_args()
    df = pl.read_parquet(args.table)
    df_without_testsite = df.filter(df["site"] != args.testsite)

    if args.finetune:
        print("[INFO](main): choice = finetuning", flush=True)

        if args.valsite is None:
            parser.error("--valsite required for finetuning")

        if args.out is None:
            out = "data/mindgrab_finetuned/final_model"
            outpath = ROOT / out
            if outpath.exists():
                shutil.rmtree(outpath)
        else:
            out = args.out

        fine_tune_mindgrab(
            out=out,
            df=df_without_testsite,
            validation_site=args.valsite,
            batch_size=args.batchsize,
            crop=args.crop,
            epochs=args.epochs,
            frozens=args.frozens,
            lr=args.lr,
            decay=args.decay,
        )
    else:
        print("[INFO](main): choice = crossvalidation", flush=True)

        if args.out is None:
            out = "data/mindgrab_finetuned/test"
            outpath = ROOT / out
            if outpath.exists():
                shutil.rmtree(outpath)
        else:
            out = args.out

        validate_hyperparameters(
            out=out,
            df=df_without_testsite,
            batch_size=args.batchsize,
            crop=args.crop,
            epochs=args.epochs,
            frozens=args.frozens,
            lr=args.lr,
            decay=args.decay,
        )

    print("[INFO](main): ending", flush=True)
