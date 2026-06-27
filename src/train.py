import os, argparse, torch, torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, random_split, WeightedRandomSampler
from torchvision import datasets, transforms
from collections import Counter
from model import CaDTNet

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])
    full_ds = datasets.ImageFolder(args.data_dir, transform=train_tf)
    val_size = int(0.2 * len(full_ds))
    train_ds, val_ds = random_split(full_ds, [len(full_ds)-val_size, val_size])
    val_ds.dataset.transform = val_tf
    train_targets = [full_ds.targets[i] for i in train_ds.indices]
    counts = Counter(train_targets)
    weights = [1.0/counts[t] for t in train_targets]
    sampler = WeightedRandomSampler(weights, len(weights))
    train_loader = DataLoader(train_ds, batch_size=32, sampler=sampler, num_workers=4)
    val_loader   = DataLoader(val_ds,   batch_size=32, num_workers=4)
    model = CaDTNet(num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    best_acc = 0
    os.makedirs(args.output_dir, exist_ok=True)
    for epoch in range(1, args.epochs+1):
        model.train()
        tl, tc, tt = 0, 0, 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tl += loss.item()*imgs.size(0); tc += (out.argmax(1)==labels).sum().item(); tt += imgs.size(0)
        model.eval()
        vl, vc, vt = 0, 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                out = model(imgs); loss = criterion(out, labels)
                vl += loss.item()*imgs.size(0); vc += (out.argmax(1)==labels).sum().item(); vt += imgs.size(0)
        scheduler.step()
        va_acc = vc/vt
        print(f"Epoch {epoch:02d} | Train {tl/tt:.4f}/{tc/tt:.4f} | Val {vl/vt:.4f}/{va_acc:.4f}")
        if va_acc > best_acc:
            best_acc = va_acc
            torch.save(model.state_dict(), os.path.join(args.output_dir, "best_model.pth"))
    print(f"Best Val Accuracy: {best_acc:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/breast_cancer")
    parser.add_argument("--output_dir", default="results")
    parser.add_argument("--epochs", type=int, default=30)
    main(parser.parse_args())
