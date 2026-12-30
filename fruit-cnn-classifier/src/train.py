"""CNNni o'qitish, validation bo'yicha eng yaxshi modelni saqlash va test bahosi."""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.data import build_loaders
from src.model import FruitCNN


def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum = correct = total = 0
    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss_sum += criterion(logits, labels).item() * labels.size(0)
            predictions = logits.argmax(1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(predictions.cpu().tolist())
    return loss_sum / max(total, 1), correct / max(total, 1), y_true, y_pred


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/raw", help="ImageFolder formatidagi dataset")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=5)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, test_loader, classes = build_loaders(args.data, args.batch_size, args.seed)
    model = FruitCNN(len(classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=2, factor=0.5)
    model_path = Path("models/fruit_cnn.pth")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    history = []
    best_loss, best_epoch, stale = float("inf"), 0, 0

    print(f"Qurilma: {device} | sinflar: {classes} | train: {len(train_loader.dataset)} | val: {len(val_loader.dataset)}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = total = correct = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        row = {"epoch": epoch, "train_loss": total_loss / max(total, 1), "train_accuracy": correct / max(total, 1),
               "val_loss": val_loss, "val_accuracy": val_acc}
        history.append(row)
        print(f"Epoch {epoch:02d}/{args.epochs} | train loss {row['train_loss']:.4f} acc {row['train_accuracy']:.1%} | val loss {val_loss:.4f} acc {val_acc:.1%}")
        if val_loss < best_loss:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            torch.save({"state_dict": model.state_dict(), "classes": classes, "image_size": 128,
                        "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}, model_path)
        else:
            stale += 1
            if stale >= args.patience:
                print(f"Early stopping: {args.patience} epoch davomida yaxshilanish bo'lmadi.")
                break

    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    test_loss, test_acc, y_true, y_pred = evaluate(model, test_loader, criterion, device)
    confusion = [[0 for _ in classes] for _ in classes]
    for truth, prediction in zip(y_true, y_pred):
        confusion[truth][prediction] += 1
    per_class = {}
    for index, name in enumerate(classes):
        tp = confusion[index][index]
        support = sum(confusion[index])
        predicted = sum(row[index] for row in confusion)
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {"precision": precision, "recall": recall, "f1": f1, "support": support}
    report = {"classes": classes, "device": str(device), "best_epoch": best_epoch,
              "test_loss": test_loss, "test_accuracy": test_acc,
              "per_class": per_class, "confusion_matrix": confusion, "history": history}
    report_path = Path("reports/metrics.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    prediction_path = Path("reports/test_predictions.csv")
    with prediction_path.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.writer(output)
        writer.writerow(["image", "true_class", "predicted_class", "correct"])
        for sample_index, (truth, prediction) in zip(test_loader.dataset.indices, zip(y_true, y_pred)):
            image_path = test_loader.dataset.dataset.samples[sample_index][0]
            writer.writerow([image_path, classes[truth], classes[prediction], truth == prediction])
    print(f"\nYakuniy test accuracy: {test_acc:.1%} | test loss: {test_loss:.4f}")
    print("Har sinf bo'yicha F1: " + ", ".join(f"{name}={values['f1']:.1%}" for name, values in per_class.items()))
    print(f"Model: {model_path} | hisobot: {report_path} | bashoratlar: {prediction_path}")


if __name__ == "__main__":
    main()
