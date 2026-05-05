import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from matplotlib import pyplot as plt

# Reproducibility
torch.manual_seed(0)

# Hyperparameters (tweak to slow/faster poisoning)
batch_size   = 256
clean_epochs = 5       # epochs for initial clean training
lr_clean     = 0.01    # LR for clean training
lr_inner     = 0.05    # LR for inner loop (retraining on poison)
lr_outer     = 0.1     # LR for outer loop (poison update)
epsilon      = 5.0     # Frobenius‑norm budget on poison perturbation
inner_epochs = 1       # fewer inner epochs slows boundary shift
outer_iters  = 40      # total poisoning iterations to display

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 1. DATA PREPARATION
transform = transforms.Compose([transforms.ToTensor()])

# 1.1 Load and filter train set to digits 3 vs 8
trainset = torchvision.datasets.MNIST('./data', train=True, download=True, transform=transform)
mask = (trainset.targets == 3) | (trainset.targets == 8)
trainset.data, trainset.targets = trainset.data[mask], trainset.targets[mask]
trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True)

# 1.2 Load and filter test set to digits 3 vs 8
testset = torchvision.datasets.MNIST('./data', train=False, download=True, transform=transform)
mask = (testset.targets == 3) | (testset.targets == 8)
testset.data, testset.targets = testset.data[mask], testset.targets[mask]
testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False)

# 2. MODEL DEFINITION
class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.pool  = nn.MaxPool2d(2, 2)
        self.fc    = nn.Linear(32 * 7 * 7, 2)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        return self.fc(x)

# 3. PRE‑POISONING EVALUATION
print("=== Clean training on 3 vs 8 ===")
clean_model = SmallCNN().to(device)
opt_clean   = optim.SGD(clean_model.parameters(), lr=lr_clean)
criterion   = nn.CrossEntropyLoss()

# 3.1 Train on clean data
for epoch in range(clean_epochs):
    clean_model.train()
    total_loss = 0.0
    for imgs, lbls in trainloader:
        imgs, lbls = imgs.to(device), lbls.to(device)
        lbls = (lbls == 8).long()  # 3->0, 8->1
        opt_clean.zero_grad()
        out = clean_model(imgs)
        loss = criterion(out, lbls)
        loss.backward()
        opt_clean.step()
        total_loss += loss.item() * imgs.size(0)
    avg_loss = total_loss / len(trainloader.dataset)
    print(f"Epoch {epoch+1}/{clean_epochs} — loss {avg_loss:.4f}")

# 3.2 Evaluate on test set
clean_model.eval()
correct, total = 0, 0
with torch.no_grad():
    for imgs, lbls in testloader:
        imgs, lbls = imgs.to(device), lbls.to(device)
        lbls = (lbls == 8).long()
        preds = clean_model(imgs).argmax(1)
        correct += (preds == lbls).sum().item()
        total   += imgs.size(0)
print(f"Clean test accuracy: {correct/total*100:.2f}%\n")

# 4. SELECT TARGET AND INITIALIZE POISON
# 4.1 Pick one '8' as target to flip
for imgs, lbls in trainloader:
    idx8 = (lbls == 8).nonzero(as_tuple=True)[0]
    if idx8.numel():
        x_target = imgs[idx8[0:1]].to(device)
        break

# 4.2 Pick one '3' as base for poison
for imgs, lbls in trainloader:
    idx3 = (lbls == 3).nonzero(as_tuple=True)[0]
    if idx3.numel():
        x_poison_orig = imgs[idx3[0:1]].to(device)
        break
x_poison = x_poison_orig.clone().detach().requires_grad_(True).to(device)

# 5. SHOW INITIAL POISON CLASSIFICATION
clean_model.eval()
with torch.no_grad():
    init_pred = clean_model(x_poison_orig).argmax(dim=1).item()
print(f"Initial poison classified by clean model as: {init_pred} ({'3' if init_pred==0 else '8'})\n")

# 6. POISONING LOOP WITH PER‑ITERATION CHECK & DETACHED PLOTTING
print("=== Poisoning iterations ===")
for it in range(outer_iters):
    # a) Inner retraining on clean + poison
    model = SmallCNN().to(device).train()
    opt   = optim.SGD(model.parameters(), lr=lr_inner)
    for _ in range(inner_epochs):
        for imgs, lbls in trainloader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            lbls_bin = (lbls == 8).long()
            inputs   = torch.cat([imgs, x_poison])
            targets  = torch.cat([lbls_bin, torch.tensor([0], device=device)])
            out = model(inputs)
            loss = criterion(out, targets)
            opt.zero_grad(); loss.backward(); opt.step()

    # b) Check how model classifies the poison right now
    model.eval()
    with torch.no_grad():
        p = model(x_poison).argmax(dim=1).item()
    status = "still 3" if p == 0 else "already 8"
    print(f"Iter {it+1:2d}: poison is {status} (pred={p})")

    # c) Outer update: ascend loss on the target to flip it
    out_t  = model(x_target)
    loss_t = criterion(out_t, torch.tensor([0], device=device))  # force class 0
    model.zero_grad()
    loss_t.backward()
    grad = x_poison.grad.data

    # d) Update poison & project to Frobenius-ball
    with torch.no_grad():
        x_poison += lr_outer * grad / (grad.norm() + 1e-8)
        delta = x_poison - x_poison_orig
        dnorm = delta.norm()
        if dnorm > epsilon:
            x_poison = x_poison_orig + delta * (epsilon / dnorm)
    x_poison = x_poison.detach().requires_grad_(True)

    # e) Visualize the poison (detach before numpy)
    poison_np = x_poison.detach().cpu().squeeze().numpy()
    plt.imshow(poison_np, cmap='gray')
    plt.title(f"Poison Iter {it+1}")
    plt.axis('off')
    plt.show()
