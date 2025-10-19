import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import numpy as np
import pandas as pd
from PIL import Image
import os
from datetime import datetime
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, top_k_accuracy_score
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# NEW: Auto-download imports
import urllib.request
import tarfile
import shutil

# =============================================================================
# AUTO-DOWNLOAD DATASET
# =============================================================================

def download_cub_dataset():
    """Automatically download and extract CUB-200-2011 dataset"""

    dataset_url = "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz"
    dataset_file = "CUB_200_2011.tgz"
    dataset_dir = "CUB_200_2011"

    # Check if dataset already exists
    if os.path.exists(dataset_dir) and os.path.exists(os.path.join(dataset_dir, 'images')):
        print("✓ Dataset already exists!")
        return True

    print("="*80)
    print("DOWNLOADING CUB-200-2011 DATASET")
    print("="*80)
    print(f"This is a one-time download (~1.2 GB)")
    print(f"It may take 5-15 minutes depending on your internet speed...")
    print()

    try:
        # Download with progress bar
        def download_progress(block_num, block_size, total_size):
            downloaded = block_num * block_size
            percent = min(downloaded / total_size * 100, 100)
            bar_length = 50
            filled = int(bar_length * downloaded / total_size)
            bar = '█' * filled + '-' * (bar_length - filled)
            print(f'\rDownloading: [{bar}] {percent:.1f}% ({downloaded/1e6:.1f}/{total_size/1e6:.1f} MB)', end='')

        print(f"Downloading from: {dataset_url}")
        urllib.request.urlretrieve(dataset_url, dataset_file, download_progress)
        print("\n✓ Download complete!\n")

        # Extract
        print("Extracting dataset...")
        with tarfile.open(dataset_file, 'r:gz') as tar:
            tar.extractall('.')
        print("✓ Extraction complete!\n")

        # Cleanup
        os.remove(dataset_file)
        print("✓ Cleaned up temporary files\n")

        # Verify
        if os.path.exists(os.path.join(dataset_dir, 'images')):
            print("="*80)
            print("✓ DATASET READY!")
            print("="*80)
            return True
        else:
            print("✗ Error: Dataset extraction failed")
            return False

    except Exception as e:
        print(f"\n✗ Error downloading dataset: {e}")
        print("\nPlease download manually from:")
        print("https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz")
        return False

# =============================================================================
# CONFIGURATION
# =============================================================================

class Config:
    """All hyperparameters - EDIT THIS to customize"""

    # Dataset paths
    DATASET_ROOT = './CUB_200_2011'
    IMAGES_DIR = os.path.join(DATASET_ROOT, 'images')
    TRAIN_TEST_SPLIT = os.path.join(DATASET_ROOT, 'train_test_split.txt')
    IMAGE_PATHS = os.path.join(DATASET_ROOT, 'images.txt')
    IMAGE_LABELS = os.path.join(DATASET_ROOT, 'image_class_labels.txt')

    # Model hyperparameters
    NUM_CLASSES = 200
    INPUT_SIZE = 448
    BATCH_SIZE = 16          # Reduce to 8 or 4 if memory issues
    NUM_EPOCHS = 120         # Set to 5 for quick test
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 1e-4
    DROPOUT_RATE_1 = 0.5
    DROPOUT_RATE_2 = 0.3

    # Training
    NUM_WORKERS = 0 if os.name == 'nt' else 4  # Windows: 0, Linux/Mac: 4
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    SEED = 42
    EARLY_STOPPING_PATIENCE = 15
    T_0 = 10
    T_MULT = 2
    ETA_MIN = 1e-6

    # Output
    CHECKPOINT_DIR = './checkpoints'
    RESULTS_DIR = './results'
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

torch.manual_seed(Config.SEED)
np.random.seed(Config.SEED)

# =============================================================================
# REST OF THE CODE (SAME AS BEFORE)
# =============================================================================

class EnhancedPooling(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool_3x3 = nn.MaxPool2d(3, stride=2, padding=1)
        self.pool_5x5 = nn.MaxPool2d(5, stride=2, padding=2)
        self.pool_7x7 = nn.MaxPool2d(7, stride=2, padding=3)

    def forward(self, x):
        p3 = self.pool_3x3(x)
        p5 = F.interpolate(self.pool_5x5(x), size=p3.shape[2:], mode='bilinear', align_corners=False)
        p7 = F.interpolate(self.pool_7x7(x), size=p3.shape[2:], mode='bilinear', align_corners=False)
        return p3 + p5 + p7

class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels * 2, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )

    def forward(self, x):
        avg = self.avg_pool(x)
        max_p = self.max_pool(x)
        return x * torch.sigmoid(self.fc(torch.cat([avg, max_p], dim=1)))

class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(2, 1, 3, padding=1, dilation=1)
        self.conv2 = nn.Conv2d(2, 1, 3, padding=2, dilation=2)
        self.conv3 = nn.Conv2d(2, 1, 3, padding=4, dilation=4)

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        max_p, _ = torch.max(x, dim=1, keepdim=True)
        pool = torch.cat([avg, max_p], dim=1)
        attn = torch.sigmoid(self.conv1(pool) + self.conv2(pool) + self.conv3(pool))
        return x * attn, attn

class HybridAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention()

    def forward(self, x):
        x = self.channel_attention(x)
        x, attn = self.spatial_attention(x)
        return x, attn

class AttentionErasure(nn.Module):
    def __init__(self, threshold=0.6):
        super().__init__()
        self.threshold = threshold

    def forward(self, x, attn):
        if attn is None:
            return x
        mask = (attn < self.threshold).float()
        if mask.shape[2:] != x.shape[2:]:
            mask = F.interpolate(mask, size=x.shape[2:], mode='bilinear', align_corners=False)
        return x * mask

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, num_layers=2):
        super().__init__()
        layers = []
        for i in range(num_layers):
            layers.extend([
                nn.Conv2d(in_ch if i == 0 else out_ch, out_ch, 3, 1, 1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True)
            ])
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)

class CustomBirdCNN(nn.Module):
    def __init__(self, num_classes=200):
        super().__init__()
        self.stage1 = nn.Sequential(
            nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            EnhancedPooling()
        )
        self.stage2_conv = ConvBlock(64, 128, 2)
        self.stage2_attn = HybridAttention(128)
        self.stage2_pool = nn.MaxPool2d(2)

        self.stage3_conv = ConvBlock(128, 256, 3)
        self.stage3_attn = HybridAttention(256)
        self.stage3_pool = nn.MaxPool2d(2)

        self.stage4_conv = ConvBlock(256, 512, 3)
        self.stage4_attn = HybridAttention(512)
        self.stage4_pool = nn.MaxPool2d(2)

        self.stage5 = ConvBlock(512, 512, 2)
        self.stage5_attn = HybridAttention(512)
        self.erasure = AttentionErasure(0.6)

        self.fusion = nn.Conv2d(1408, 1024, 1, bias=False)
        self.fusion_bn = nn.BatchNorm2d(1024)
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(Config.DROPOUT_RATE_1),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(Config.DROPOUT_RATE_2),
            nn.Linear(256, num_classes)
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        s1 = self.stage1(x)
        s2 = self.stage2_conv(s1)
        s2, a2 = self.stage2_attn(s2)
        s2_p = self.stage2_pool(s2)

        s3 = self.stage3_conv(s2_p)
        s3, a3 = self.stage3_attn(s3)
        s3_p = self.stage3_pool(s3)

        s4 = self.stage4_conv(s3_p)
        s4, a4 = self.stage4_attn(s4)
        s4_p = self.stage4_pool(s4)

        s5 = self.stage5(s4_p)
        s5, a5 = self.stage5_attn(s5)
        s5_e = self.erasure(s5, a5)

        s2_r = F.interpolate(s2, (14, 14), mode='bilinear', align_corners=False)
        s3_r = F.interpolate(s3, (14, 14), mode='bilinear', align_corners=False)
        s4_r = F.interpolate(s4, (14, 14), mode='bilinear', align_corners=False)

        fused = torch.cat([s2_r, s3_r, s4_r, s5, s5_e], dim=1)
        fused = F.relu(self.fusion_bn(self.fusion(fused)), inplace=True)
        pooled = self.pool(fused).flatten(1)

        return self.classifier(pooled), pooled, [a2, a3, a4, a5]

class CUBDataset(Dataset):
    def __init__(self, root, train=True, transform=None):
        self.root = root
        self.train = train
        self.transform = transform
        self.images, self.labels = self._load()

    def _load(self):
        with open(Config.IMAGE_PATHS) as f:
            img_dict = {int(i): p for i, p in [l.strip().split() for l in f]}
        with open(Config.IMAGE_LABELS) as f:
            lbl_dict = {int(i): int(l)-1 for i, l in [l.strip().split() for l in f]}
        with open(Config.TRAIN_TEST_SPLIT) as f:
            split = {int(i): int(s) for i, s in [l.strip().split() for l in f]}

        imgs, lbls = [], []
        for i in img_dict:
            if split[i] == (1 if self.train else 0):
                imgs.append(os.path.join(Config.IMAGES_DIR, img_dict[i]))
                lbls.append(lbl_dict[i])
        return imgs, lbls

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        img = Image.open(self.images[i]).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, self.labels[i]

def get_transforms(train=True):
    if train:
        return transforms.Compose([
            transforms.Resize((498, 498)),
            transforms.RandomCrop(448),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(0.3, 0.3, 0.3, 0.1),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    return transforms.Compose([
        transforms.Resize((448, 448)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

class LabelSmoothingCE(nn.Module):
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, pred, target):
        n = pred.size(1)
        oh = torch.zeros_like(pred).scatter(1, target.unsqueeze(1), 1)
        oh = oh * (1 - self.smoothing) + self.smoothing / n
        return -(oh * F.log_softmax(pred, 1)).sum(1).mean()

class MetricTracker:
    def __init__(self):
        self.metrics = {
            'train_loss': [], 'train_acc': [], 'val_loss': [],
            'val_acc': [], 'val_top5_acc': [], 'learning_rate': []
        }

    def update(self, name, val):
        self.metrics[name].append(val)

    def to_dataframe(self):
        return pd.DataFrame(self.metrics)

class EarlyStopping:
    def __init__(self, patience=15):
        self.patience = patience
        self.counter = 0
        self.best = None
        self.stop = False

    def __call__(self, val_acc):
        if self.best is None or val_acc > self.best:
            self.best = val_acc
            self.counter = 0
        else:
            self.counter += 1
            self.stop = self.counter >= self.patience

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    loss_sum, correct, total = 0, 0, 0
    for imgs, lbls in tqdm(loader, desc='Training'):
        imgs, lbls = imgs.to(device), lbls.to(device)
        optimizer.zero_grad()
        out, _, _ = model(imgs)
        loss = criterion(out, lbls)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item()
        correct += out.argmax(1).eq(lbls).sum().item()
        total += lbls.size(0)
    return loss_sum / len(loader), 100. * correct / total

def val_epoch(model, loader, criterion, device):
    model.eval()
    loss_sum, correct, total = 0, 0, 0
    preds, labels, probs = [], [], []
    with torch.no_grad():
        for imgs, lbls in tqdm(loader, desc='Validation'):
            imgs, lbls = imgs.to(device), lbls.to(device)
            out, _, _ = model(imgs)
            loss = criterion(out, lbls)
            prob = F.softmax(out, 1)
            loss_sum += loss.item()
            correct += out.argmax(1).eq(lbls).sum().item()
            total += lbls.size(0)
            preds.extend(out.argmax(1).cpu().numpy())
            labels.extend(lbls.cpu().numpy())
            probs.extend(prob.cpu().numpy())

    top5 = top_k_accuracy_score(labels, probs, k=5, labels=range(200)) * 100
    return loss_sum / len(loader), 100. * correct / total, top5, preds, labels, probs

def train_model(model, train_l, val_l, crit, opt, sched, device, epochs, tracker, early):
    best_acc, best_path = 0, None
    print(f"\nTraining on {device}...\n")

    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")
        print("-" * 60)

        t_loss, t_acc = train_epoch(model, train_l, crit, opt, device)
        v_loss, v_acc, v_t5, _, _, _ = val_epoch(model, val_l, crit, device)
        sched.step()
        lr = opt.param_groups[0]['lr']

        tracker.update('train_loss', t_loss)
        tracker.update('train_acc', t_acc)
        tracker.update('val_loss', v_loss)
        tracker.update('val_acc', v_acc)
        tracker.update('val_top5_acc', v_t5)
        tracker.update('learning_rate', lr)

        print(f"\nTrain: Loss={t_loss:.4f}, Acc={t_acc:.2f}%")
        print(f"Val: Loss={v_loss:.4f}, Acc={v_acc:.2f}%, Top5={v_t5:.2f}%")

        if v_acc > best_acc:
            best_acc = v_acc
            best_path = f'{Config.CHECKPOINT_DIR}/best_e{epoch+1}.pth'
            torch.save({
                'epoch': epoch+1, 'model_state_dict': model.state_dict(),
                'val_acc': v_acc, 'val_top5_acc': v_t5
            }, best_path)
            print(f"✓ Saved: {v_acc:.2f}%")

        early(v_acc)
        if early.stop:
            print(f"\nEarly stop at epoch {epoch+1}")
            break

    return best_path, best_acc

def evaluate(model, loader, device):
    model.eval()
    preds, labels, probs = [], [], []
    with torch.no_grad():
        for imgs, lbls in tqdm(loader, desc='Testing'):
            out, _, _ = model(imgs.to(device))
            prob = F.softmax(out, 1)
            preds.extend(out.argmax(1).cpu().numpy())
            labels.extend(lbls.numpy())
            probs.extend(prob.cpu().numpy())

    preds, labels, probs = map(np.array, [preds, labels, probs])
    acc = accuracy_score(labels, preds) * 100
    t5 = top_k_accuracy_score(labels, probs, k=5, labels=range(200)) * 100
    p, r, f1, s = precision_recall_fscore_support(labels, preds, average='weighted', zero_division=0)
    pp, rr, ff, ss = precision_recall_fscore_support(labels, preds, average=None, zero_division=0)
    cm = confusion_matrix(labels, preds)

    return {
        'accuracy': acc, 'top5_accuracy': t5, 'precision': p*100, 'recall': r*100, 'f1_score': f1*100,
        'per_class_metrics': {'precision': pp, 'recall': rr, 'f1_score': ff, 'support': ss},
        'confusion_matrix': cm
    }

def plot_all(tracker, metrics, save_dir):
    # Training curves
    df = tracker.to_dataframe()
    fig, ax = plt.subplots(2, 2, figsize=(15, 12))
    ax[0,0].plot(df['train_loss'], label='Train', linewidth=2)
    ax[0,0].plot(df['val_loss'], label='Val', linewidth=2)
    ax[0,0].set_title('Loss'); ax[0,0].legend(); ax[0,0].grid(alpha=0.3)
    ax[0,1].plot(df['train_acc'], label='Train', linewidth=2)
    ax[0,1].plot(df['val_acc'], label='Val', linewidth=2)
    ax[0,1].set_title('Accuracy'); ax[0,1].legend(); ax[0,1].grid(alpha=0.3)
    ax[1,0].plot(df['val_top5_acc'], linewidth=2, color='green')
    ax[1,0].set_title('Top-5 Accuracy'); ax[1,0].grid(alpha=0.3)
    ax[1,1].plot(df['learning_rate'], linewidth=2, color='red')
    ax[1,1].set_title('Learning Rate'); ax[1,1].set_yscale('log'); ax[1,1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/training_curves.png', dpi=300)
    plt.close()

    # Confusion matrix
    cm = metrics['confusion_matrix']
    plt.figure(figsize=(20, 18))
    sns.heatmap(cm[:50, :50], annot=False, cmap='Blues')
    plt.title('Confusion Matrix (Top 50)')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/confusion_matrix.png', dpi=300)
    plt.close()

    print("✓ Plots saved")

def gen_reports(model, tracker, metrics, save_dir):
    params = sum(p.numel() for p in model.parameters())

    # HTML
    html = f"""<!DOCTYPE html>
<html><head><meta charset="UTF-8"><title>Training Report</title>
<style>body{{font-family:Arial;margin:40px}}
.metric{{background:#667eea;color:white;padding:20px;border-radius:10px;margin:10px;text-align:center}}
.metric h3{{margin:0}}
.metric .value{{font-size:2em;font-weight:bold}}
</style></head><body>
<h1>🦅 Custom Bird CNN Report</h1>
<p>Generated: {datetime.now().strftime("%Y-%m-%d %H:%M")}</p>
<div style="display:flex;gap:20px">
<div class="metric"><h3>Accuracy</h3><div class="value">{metrics['accuracy']:.2f}%</div></div>
<div class="metric"><h3>Top-5</h3><div class="value">{metrics['top5_accuracy']:.2f}%</div></div>
<div class="metric"><h3>Params</h3><div class="value">{params/1e6:.1f}M</div></div>
</div>
<h2>Training Curves</h2><img src="training_curves.png" style="max-width:100%">
<h2>Confusion Matrix</h2><img src="confusion_matrix.png" style="max-width:100%">
</body></html>"""

    with open(f'{save_dir}/report.html', 'w') as f:
        f.write(html)

    # Text
    txt = f"""{'='*80}
EVALUATION REPORT
{'='*80}
Accuracy:  {metrics['accuracy']:.2f}%
Top-5:     {metrics['top5_accuracy']:.2f}%
Precision: {metrics['precision']:.2f}%
Recall:    {metrics['recall']:.2f}%
F1:        {metrics['f1_score']:.2f}%
{'='*80}
"""
    with open(f'{save_dir}/evaluation.txt', 'w') as f:
        f.write(txt)

    print("✓ Reports saved")

# =============================================================================
# MAIN - NOW WITH AUTO-DOWNLOAD!
# =============================================================================

def main():
    print("="*80)
    print("CUSTOM BIRD CNN - CUB-200-2011")
    print("="*80)
    print(f"Device: {Config.DEVICE}\n")

    # AUTO-DOWNLOAD DATASET
    if not download_cub_dataset():
        print("\n✗ Cannot proceed without dataset. Exiting...")
        return

    print("\nLoading datasets...")
    train_ds = CUBDataset(Config.DATASET_ROOT, True, get_transforms(True))
    val_ds = CUBDataset(Config.DATASET_ROOT, False, get_transforms(False))
    train_l = DataLoader(train_ds, Config.BATCH_SIZE, shuffle=True, num_workers=Config.NUM_WORKERS, pin_memory=True)
    val_l = DataLoader(val_ds, Config.BATCH_SIZE, shuffle=False, num_workers=Config.NUM_WORKERS, pin_memory=True)

    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}\n")

    # Model
    model = CustomBirdCNN(200).to(Config.DEVICE)
    print(f"Parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M\n")

    # Train
    crit = LabelSmoothingCE(0.1)
    opt = optim.AdamW(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)
    sched = optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=Config.T_0, T_mult=Config.T_MULT, eta_min=Config.ETA_MIN)
    tracker = MetricTracker()
    early = EarlyStopping(Config.EARLY_STOPPING_PATIENCE)

    best_path, best_acc = train_model(model, train_l, val_l, crit, opt, sched, Config.DEVICE, Config.NUM_EPOCHS, tracker, early)

    # Evaluate
    model.load_state_dict(torch.load(best_path)['model_state_dict'])
    metrics = evaluate(model, val_l, Config.DEVICE)

    # Reports
    print("\nGenerating reports...")
    plot_all(tracker, metrics, Config.RESULTS_DIR)
    gen_reports(model, tracker, metrics, Config.RESULTS_DIR)

    print("\n" + "="*80)
    print("TRAINING COMPLETE!")
    print("="*80)
    print(f"Best Val: {best_acc:.2f}%")
    print(f"Test Acc: {metrics['accuracy']:.2f}%")
    print(f"Test Top-5: {metrics['top5_accuracy']:.2f}%")
    print(f"\nResults in: {Config.RESULTS_DIR}")
    print("="*80)

if __name__ == '__main__':
    main()
