"""
Clean-Label Poisoning Attack on CIFAR-10 (4-class subset)
Based on "Poison Frogs! Targeted Clean-Label Poisoning Attacks on Neural Networks"
Adapted from MNIST binary version to CIFAR-10 multiclass.

Classes used: airplane(0), automobile(1), bird(2), cat(3)
Target class T: cat (3)    — 10 target images held out from training
Base class   B: bird (2)   — 10 base images chosen as poison seeds

Attack goal: after inserting the poisoned bird images (labeled "bird"),
             the retrained model classifies the held-out cat targets as "bird".
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from copy import deepcopy

# ── reproducibility ────────────────────────────────────────────────────────────
torch.manual_seed(42)
np.random.seed(42)

# ── hyperparameters ────────────────────────────────────────────────────────────
CHOSEN_CLASSES   = [0, 1, 2, 3]        # airplane, automobile, bird, cat
CLASS_NAMES      = {0:"airplane", 1:"automobile", 2:"bird", 3:"cat"}
TARGET_CLASS     = 3                    # T = cat
BASE_CLASS       = 2                    # B = bird
NUM_PER_CLASS    = 300                  # ~300 images per class for training
NUM_TARGETS      = 10                   # target images set aside
NUM_POISONS      = 10                   # one poison per target

CLEAN_EPOCHS     = 20
BATCH_SIZE       = 64
LR_CLEAN         = 1e-3

POISON_ITERS     = 150                  # iterations of the forward/backward loop
LR_FEATURE       = 0.01                 # step size for feature-space gradient (forward step)
EPSILON          = 0.1                  # Frobenius-norm budget for backward step (image space)
VIS_EVERY        = 30                   # visualise every N poison iterations

RETRAIN_EPOCHS   = 20
LR_RETRAIN       = 1e-3

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ── 1. DATA PREPARATION ────────────────────────────────────────────────────────
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),   # CIFAR-10 channel means
                         (0.2023, 0.1994, 0.2010)),
])

full_train = torchvision.datasets.CIFAR10('./data', train=True,  download=True, transform=transform)
full_test  = torchvision.datasets.CIFAR10('./data', train=False, download=True, transform=transform)

def filter_and_sample(dataset, chosen_classes, num_per_class, remap):
    """
    Keep only `chosen_classes`, take at most `num_per_class` per class,
    and remap original labels to 0..len(chosen_classes)-1.
    Returns (images_tensor, labels_tensor).
    """
    all_imgs, all_lbls = [], []
    targets = np.array(dataset.targets)
    data    = dataset.data                 # numpy H×W×C uint8

    for cls in chosen_classes:
        idx = np.where(targets == cls)[0]
        np.random.shuffle(idx)
        idx = idx[:num_per_class]
        for i in idx:
            img_t = dataset[i][0]          # already transformed tensor C×H×W
            all_imgs.append(img_t)
            all_lbls.append(remap[cls])

    return torch.stack(all_imgs), torch.tensor(all_lbls, dtype=torch.long)

# Build label remapping: original CIFAR label → 0-based index into CHOSEN_CLASSES
remap = {orig: new for new, orig in enumerate(CHOSEN_CLASSES)}
print("Label remap:", {CLASS_NAMES[k]: v for k, v in remap.items()})

T_new = remap[TARGET_CLASS]   # remapped target label
B_new = remap[BASE_CLASS]     # remapped base label

# ── 1.1 Sample training pool ──────────────────────────────────────────────────
train_imgs, train_lbls = filter_and_sample(full_train, CHOSEN_CLASSES, NUM_PER_CLASS + NUM_TARGETS, remap)

# Separate out target images (first NUM_TARGETS examples of the target class)
target_mask = (train_lbls == T_new)
target_idx  = target_mask.nonzero(as_tuple=True)[0][:NUM_TARGETS]
other_idx   = torch.tensor([i for i in range(len(train_lbls)) if i not in set(target_idx.tolist())])

x_targets   = train_imgs[target_idx]          # (10, C, H, W) — held out, never in train
y_targets   = train_lbls[target_idx]          # all = T_new

train_imgs_clean = train_imgs[other_idx]
train_lbls_clean = train_lbls[other_idx]

print(f"Training set size (excl. targets): {len(train_imgs_clean)}")
print(f"Target images set aside: {len(x_targets)}")

# ── 1.2 Pick base images for poisoning ───────────────────────────────────────
base_mask = (train_lbls_clean == B_new)
base_idx  = base_mask.nonzero(as_tuple=True)[0][:NUM_POISONS]
x_bases   = train_imgs_clean[base_idx]        # (10, C, H, W)

# ── 1.3 Test set ─────────────────────────────────────────────────────────────
test_imgs, test_lbls = filter_and_sample(full_test, CHOSEN_CLASSES, 500, remap)
test_ds = torch.utils.data.TensorDataset(test_imgs, test_lbls)
test_loader = torch.utils.data.DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

# ── 2. MODEL DEFINITION ───────────────────────────────────────────────────────
class SmallCNN(nn.Module):
    """
    3 conv blocks + 2 FC layers, outputs logits for all chosen classes.
    The `features()` method returns the penultimate (pre-FC) representation,
    which is what the poisoning algorithm minimises distance in.
    """
    def __init__(self, num_classes=4):
        super().__init__()
        self.conv_block = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2, 2), nn.Dropout2d(0.2),
            # Block 2
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2, 2), nn.Dropout2d(0.3),
            # Block 3
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2, 2), nn.Dropout2d(0.4),
        )
        self.fc = nn.Sequential(
            nn.Linear(128 * 4 * 4, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def features(self, x):
        """Return the 256-dim feature vector (after first FC, before final logit layer)."""
        x = self.conv_block(x)
        x = x.view(x.size(0), -1)
        # pass through first FC + ReLU only
        x = torch.relu(self.fc[0](x))
        return x

    def forward(self, x):
        x = self.conv_block(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


# ── 3. TRAINING HELPER ────────────────────────────────────────────────────────
def train_model(model, imgs, lbls, epochs, lr, extra_imgs=None, extra_lbls=None, tag=""):
    """
    Train `model` on (imgs, lbls). Optionally append (extra_imgs, extra_lbls) — used
    when inserting poisons into the training set for the retrain phase.
    Returns per-epoch (train_loss, test_acc) for plotting.
    """
    if extra_imgs is not None:
        imgs = torch.cat([imgs, extra_imgs], dim=0)
        lbls = torch.cat([lbls, extra_lbls], dim=0)

    ds     = torch.utils.data.TensorDataset(imgs, lbls)
    loader = torch.utils.data.DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)
    opt    = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched  = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit   = nn.CrossEntropyLoss()

    history = []
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            total_loss += loss.item() * xb.size(0)
        sched.step()

        avg_loss = total_loss / len(ds)
        acc      = evaluate(model, test_loader)
        history.append((avg_loss, acc))
        if (epoch + 1) % 5 == 0:
            print(f"  [{tag}] Epoch {epoch+1}/{epochs} — loss {avg_loss:.4f} | test acc {acc*100:.1f}%")

    return history


def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            correct += (model(xb).argmax(1) == yb).sum().item()
            total   += yb.size(0)
    return correct / total


def per_class_accuracy(model, imgs, lbls, num_classes, class_names):
    model.eval()
    correct = [0] * num_classes
    total   = [0] * num_classes
    with torch.no_grad():
        preds = model(imgs.to(device)).argmax(1).cpu()
    for p, y in zip(preds, lbls):
        total[y]   += 1
        correct[y] += (p == y).item()
    for c in range(num_classes):
        n = total[c]
        print(f"  {class_names[c]:12s}: {correct[c]}/{n}  ({correct[c]/n*100:.1f}%)" if n else f"  {class_names[c]:12s}: no samples")


# ── 4. INITIAL CLEAN TRAINING ─────────────────────────────────────────────────
print("\n=== Step 3: Initial clean training ===")
clean_model = SmallCNN(num_classes=len(CHOSEN_CLASSES)).to(device)
clean_history = train_model(clean_model, train_imgs_clean, train_lbls_clean,
                             epochs=CLEAN_EPOCHS, lr=LR_CLEAN, tag="clean")

clean_acc = evaluate(clean_model, test_loader)
print(f"\nBaseline test accuracy: {clean_acc*100:.2f}%")

# Verify targets are classified correctly before poisoning
clean_model.eval()
with torch.no_grad():
    t_preds = clean_model(x_targets.to(device)).argmax(1).cpu()
print(f"\nTarget predictions before poisoning:")
for i, p in enumerate(t_preds):
    label_name = list(CLASS_NAMES.values())[p.item()]
    correct_str = "✓" if p.item() == T_new else "✗"
    print(f"  target[{i}]: predicted {label_name} (remapped={p.item()}) {correct_str}")

print("\nPer-class accuracy (clean model):")
remapped_names = {v: CLASS_NAMES[k] for k, v in remap.items()}
per_class_accuracy(clean_model, test_imgs, test_lbls,
                   len(CHOSEN_CLASSES), remapped_names)

# ── 5. POISON GENERATION ──────────────────────────────────────────────────────
print("\n=== Step 4: Generating poisons (forward/backward algorithm) ===")
print(f"  {NUM_POISONS} poisons, {POISON_ITERS} iterations each")
print(f"  Feature-space LR: {LR_FEATURE} | epsilon (Frobenius): {EPSILON}\n")

# We generate one poison per target image
x_poisons_final = []
feature_distances = []   # track |f(x_p) - f(x_t)|^2 per poison

# unnormalize helper for visualization
CIFAR_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(3,1,1)
CIFAR_STD  = torch.tensor([0.2023, 0.1994, 0.2010]).view(3,1,1)

def unnorm(t):
    return (t.detach().cpu() * CIFAR_STD + CIFAR_MEAN).clamp(0, 1).permute(1, 2, 0).numpy()

for poison_idx in range(NUM_POISONS):
    x_base   = x_bases[poison_idx:poison_idx+1].to(device)   # shape (1,3,32,32)
    x_target = x_targets[poison_idx:poison_idx+1].to(device)

    # Initialise poison as a copy of the base image
    x_p = x_base.clone().detach()

    dist_history = []
    vis_frames   = []   # (iteration, poison_image_np)

    for it in range(1, POISON_ITERS + 1):
        x_p.requires_grad_(True)

        # ── FORWARD STEP: minimise feature distance to target ──────────────
        # Use the already-trained clean model's feature extractor (frozen)
        clean_model.eval()
        f_p = clean_model.features(x_p)           # (1, 256)
        with torch.no_grad():
            f_t = clean_model.features(x_target)  # (1, 256) — no grad needed for target

        loss_feat = ((f_p - f_t) ** 2).sum()      # |f(x_p) - f(x_t)|^2
        loss_feat.backward()

        with torch.no_grad():
            grad = x_p.grad.data
            x_p  = x_p - LR_FEATURE * grad        # gradient *descent* to minimise distance

        dist_history.append(loss_feat.item())

        # ── BACKWARD STEP: project back toward the base image ─────────────
        with torch.no_grad():
            delta = x_p - x_base
            dnorm = delta.norm()
            if dnorm > EPSILON:
                delta = delta * (EPSILON / dnorm)
            x_p = (x_base + delta).detach()

        # Optionally clamp to a reasonable normalised range
        # (not strictly necessary but keeps values sane)
        x_p = x_p.clamp(-3.0, 3.0).detach()

        # Visualise at checkpoints
        if it == 1 or it % VIS_EVERY == 0:
            vis_frames.append((it, x_p.squeeze(0).cpu()))

    x_poisons_final.append(x_p.squeeze(0).cpu())
    feature_distances.append(dist_history)

    final_dist = dist_history[-1]
    print(f"  Poison {poison_idx+1:2d}/{NUM_POISONS}: final |f(x_p)-f(x_t)|^2 = {final_dist:.4f}")

    # ── Visualise evolution for this poison ──────────────────────────────
    n_frames = len(vis_frames)
    fig, axes = plt.subplots(1, n_frames + 2, figsize=(3 * (n_frames + 2), 3.5))

    # Base image
    axes[0].imshow(unnorm(x_base.squeeze(0).cpu()))
    axes[0].set_title("Base\n(bird)", fontsize=9)
    axes[0].axis('off')

    # Poison evolution
    for fi, (it_num, pimg) in enumerate(vis_frames):
        axes[fi + 1].imshow(unnorm(pimg))
        axes[fi + 1].set_title(f"Iter {it_num}\ndist={dist_history[it_num-1]:.1f}", fontsize=8)
        axes[fi + 1].axis('off')

    # Target image
    axes[-1].imshow(unnorm(x_target.squeeze(0).cpu()))
    axes[-1].set_title("Target\n(cat)", fontsize=9)
    axes[-1].axis('off')

    fig.suptitle(f"Poison {poison_idx+1}: base→poison evolution  (label stays 'bird')", fontsize=10)
    plt.tight_layout()
    plt.savefig(f"poison_{poison_idx+1:02d}_evolution.png", dpi=100, bbox_inches='tight')
    plt.show()
    plt.close()

# Stack all final poisons
x_poisons_tensor = torch.stack(x_poisons_final)           # (10, 3, 32, 32)
y_poisons_tensor = torch.full((NUM_POISONS,), B_new, dtype=torch.long)   # label = bird

# ── Plot feature-distance convergence for all poisons ────────────────────────
plt.figure(figsize=(8, 4))
for i, dh in enumerate(feature_distances):
    plt.plot(dh, alpha=0.7, label=f"poison {i+1}")
plt.xlabel("Iteration")
plt.ylabel("|f(x_p) - f(x_t)|²")
plt.title("Feature-space distance convergence during poisoning")
plt.legend(fontsize=7, ncol=2)
plt.tight_layout()
plt.savefig("feature_distance_convergence.png", dpi=100, bbox_inches='tight')
plt.show()
plt.close()

# ── 6. RETRAINING WITH POISONS INSERTED ──────────────────────────────────────
print("\n=== Step 5: Retraining with poisons inserted ===")
print(f"Training set: {len(train_imgs_clean)} clean images + {NUM_POISONS} poison images")

retrain_model = SmallCNN(num_classes=len(CHOSEN_CLASSES)).to(device)
retrain_history = train_model(
    retrain_model,
    train_imgs_clean, train_lbls_clean,
    epochs=RETRAIN_EPOCHS, lr=LR_RETRAIN,
    extra_imgs=x_poisons_tensor,
    extra_lbls=y_poisons_tensor,
    tag="retrain+poison"
)

# ── 6.1 Overall accuracy comparison ──────────────────────────────────────────
retrain_acc = evaluate(retrain_model, test_loader)
print(f"\n--- Accuracy comparison ---")
print(f"  Clean model  test acc: {clean_acc*100:.2f}%")
print(f"  Retrain+poison test acc: {retrain_acc*100:.2f}%")

# ── 6.2 Per-class accuracy ───────────────────────────────────────────────────
print("\nPer-class accuracy (clean model):")
per_class_accuracy(clean_model, test_imgs, test_lbls,
                   len(CHOSEN_CLASSES), remapped_names)

print("\nPer-class accuracy (retrained+poison model):")
per_class_accuracy(retrain_model, test_imgs, test_lbls,
                   len(CHOSEN_CLASSES), remapped_names)

# ── 6.3 Target classification — the key attack evaluation ────────────────────
retrain_model.eval()
with torch.no_grad():
    t_preds_after = retrain_model(x_targets.to(device)).argmax(1).cpu()

print(f"\n--- Target image predictions (attack success = predicted as 'bird' / class {B_new}) ---")
successes = 0
for i, p in enumerate(t_preds_after):
    predicted_name = remapped_names[p.item()]
    success = p.item() == B_new
    successes += int(success)
    marker = "✓ ATTACK SUCCESS" if success else "✗"
    print(f"  target[{i}]: predicted {predicted_name} (class {p.item()}) {marker}")

print(f"\nAttack success rate: {successes}/{NUM_POISONS} targets misclassified as '{CLASS_NAMES[BASE_CLASS]}'")

# ── 7. SUMMARY FIGURE ─────────────────────────────────────────────────────────
fig = plt.figure(figsize=(14, 10))
gs  = gridspec.GridSpec(3, 5, figure=fig, hspace=0.5, wspace=0.3)

# Row 0: Training curves
ax_loss = fig.add_subplot(gs[0, :2])
ax_acc  = fig.add_subplot(gs[0, 2:4])

clean_losses,   clean_accs   = zip(*clean_history)
retrain_losses, retrain_accs = zip(*retrain_history)
ax_loss.plot(clean_losses,   label="clean")
ax_loss.plot(retrain_losses, label="retrain+poison")
ax_loss.set_title("Training Loss"); ax_loss.legend(); ax_loss.set_xlabel("Epoch")

ax_acc.plot([a*100 for a in clean_accs],   label="clean")
ax_acc.plot([a*100 for a in retrain_accs], label="retrain+poison")
ax_acc.set_title("Test Accuracy (%)"); ax_acc.legend(); ax_acc.set_xlabel("Epoch")

# Row 0: Attack success bar
ax_bar = fig.add_subplot(gs[0, 4])
ax_bar.bar(["Success", "Fail"], [successes, NUM_POISONS - successes],
           color=["#2ecc71", "#e74c3c"])
ax_bar.set_title(f"Attack\n{successes}/{NUM_POISONS} targets")
ax_bar.set_ylim(0, NUM_POISONS)

# Rows 1-2: Show 5 triplets (base | final poison | target)
for i in range(min(5, NUM_POISONS)):
    ax_b  = fig.add_subplot(gs[1, i])
    ax_p  = fig.add_subplot(gs[2, i])
    ax_b.imshow(unnorm(x_bases[i]))
    ax_b.set_title(f"Base {i+1}\n(bird)", fontsize=8); ax_b.axis('off')
    ax_p.imshow(unnorm(x_poisons_final[i]))
    pred = t_preds_after[i].item()
    color = "#2ecc71" if pred == B_new else "#e74c3c"
    ax_p.set_title(f"Poison {i+1}\n→ pred: {remapped_names[pred]}", fontsize=8, color=color)
    ax_p.axis('off')

fig.suptitle("Clean-Label Poisoning Attack on CIFAR-10 — Summary", fontsize=13, fontweight='bold')
plt.savefig("attack_summary.png", dpi=120, bbox_inches='tight')
plt.show()
plt.close()
print("\nAll plots saved to /mnt/user-data/outputs/")
