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

# =============================================================================
# CONFIGURATION
# =============================================================================

class Config:
    """All hyperparameters in one place - EDIT THIS to customize training"""

    # Dataset paths
    DATASET_ROOT = './CUB_200_2011'
    IMAGES_DIR = os.path.join(DATASET_ROOT, 'images')
    TRAIN_TEST_SPLIT = os.path.join(DATASET_ROOT, 'train_test_split.txt')
    IMAGE_PATHS = os.path.join(DATASET_ROOT, 'images.txt')
    IMAGE_LABELS = os.path.join(DATASET_ROOT, 'image_class_labels.txt')

    # Model hyperparameters
    NUM_CLASSES = 200
    INPUT_SIZE = 448
    BATCH_SIZE = 16          # Reduce to 8 if GPU memory issues
    NUM_EPOCHS = 120         # Set to 5 for quick test
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 1e-4
    DROPOUT_RATE_1 = 0.5
    DROPOUT_RATE_2 = 0.3

    # Training parameters
    NUM_WORKERS = 4
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    SEED = 42
    EARLY_STOPPING_PATIENCE = 15
    T_0 = 10
    T_MULT = 2
    ETA_MIN = 1e-6

    # Output directories
    CHECKPOINT_DIR = './checkpoints'
    RESULTS_DIR = './results'
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

# Set seeds
torch.manual_seed(Config.SEED)
np.random.seed(Config.SEED)

# =============================================================================
# ARCHITECTURE COMPONENTS
# =============================================================================

class EnhancedPooling(nn.Module):
    """Multi-scale pooling (3x3, 5x5, 7x7)"""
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
    """Channel attention - WHAT features matter"""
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
    """Spatial attention - WHERE to focus"""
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
    """Channel + Spatial attention combined"""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention()

    def forward(self, x):
        x = self.channel_attention(x)
        x, attn = self.spatial_attention(x)
        return x, attn

class AttentionErasure(nn.Module):
    """Force model to learn complementary features"""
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
    """Conv + BatchNorm + ReLU block"""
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

# =============================================================================
# MAIN CNN ARCHITECTURE
# =============================================================================

class CustomBirdCNN(nn.Module):
    """
    Custom CNN for CUB-200-2011 bird classification
    Input: [B, 3, 448, 448] → Output: [B, 200]
    Total params: ~30-40M
    """
    def __init__(self, num_classes=200):
        super().__init__()

        # Stage 1: Low-level (64 filters)
        self.stage1 = nn.Sequential(
            nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            EnhancedPooling()
        )

        # Stage 2: Texture (128 filters)
        self.stage2_conv = ConvBlock(64, 128, 2)
        self.stage2_attn = HybridAttention(128)
        self.stage2_pool = nn.MaxPool2d(2)

        # Stage 3: Parts (256 filters)
        self.stage3_conv = ConvBlock(128, 256, 3)
        self.stage3_attn = HybridAttention(256)
        self.stage3_pool = nn.MaxPool2d(2)

        # Stage 4: High-level (512 filters)
        self.stage4_conv = ConvBlock(256, 512, 3)
        self.stage4_attn = HybridAttention(512)
        self.stage4_pool = nn.MaxPool2d(2)

        # Stage 5: Discriminative (512 filters)
        self.stage5 = ConvBlock(512, 512, 2)
        self.stage5_attn = HybridAttention(512)
        self.erasure = AttentionErasure(0.6)

        # Multi-scale fusion (128+256+512+512=1408 → 1024)
        self.fusion = nn.Conv2d(1408, 1024, 1, bias=False)
        self.fusion_bn = nn.BatchNorm2d(1024)
        self.pool = nn.AdaptiveAvgPool2d(1)

        # Classifier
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

        # Multi-scale fusion
        s2_r = F.interpolate(s2, (14, 14), mode='bilinear', align_corners=False)
        s3_r = F.interpolate(s3, (14, 14), mode='bilinear', align_corners=False)
        s4_r = F.interpolate(s4, (14, 14), mode='bilinear', align_corners=False)

        fused = torch.cat([s2_r, s3_r, s4_r, s5, s5_e], dim=1)
        fused = F.relu(self.fusion_bn(self.fusion(fused)), inplace=True)
        pooled = self.pool(fused).flatten(1)

        return self.classifier(pooled), pooled, [a2, a3, a4, a5]

# =============================================================================
# DATASET
# =============================================================================

class CUBDataset(Dataset):
    """CUB-200-2011 Dataset Loader"""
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

# =============================================================================
# TRAINING UTILITIES
# =============================================================================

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
            print(f"✓ Saved best model: {v_acc:.2f}%")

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
        'confusion_matrix': cm, 'predictions': preds, 'labels': labels, 'probabilities': probs
    }

# =============================================================================
# VISUALIZATION & REPORTING
# =============================================================================

def plot_curves(tracker, save_dir):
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

def plot_cm(cm, save_dir):
    plt.figure(figsize=(20, 18))
    sns.heatmap(cm[:50, :50], annot=False, cmap='Blues')
    plt.title('Confusion Matrix (Top 50)')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/confusion_matrix_top50.png', dpi=300)
    plt.close()

def plot_per_class(metrics, save_dir):
    f1 = metrics['per_class_metrics']['f1_score']
    top, bot = np.argsort(f1)[-30:], np.argsort(f1)[:30]

    fig, ax = plt.subplots(1, 2, figsize=(20, 8))
    ax[0].barh(range(30), f1[top]*100, color='green', alpha=0.8)
    ax[0].set_title('Top 30 Classes')
    ax[1].barh(range(30), f1[bot]*100, color='red', alpha=0.8)
    ax[1].set_title('Bottom 30 Classes')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/per_class_f1_scores.png', dpi=300)
    plt.close()

def plot_dist(metrics, save_dir):
    pc = metrics['per_class_metrics']
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))

    ax[0].hist(pc['precision']*100, bins=30, color='blue', alpha=0.7)
    ax[0].axvline(metrics['precision'], color='red', linestyle='--', linewidth=2)
    ax[0].set_title('Precision')

    ax[1].hist(pc['recall']*100, bins=30, color='green', alpha=0.7)
    ax[1].axvline(metrics['recall'], color='red', linestyle='--', linewidth=2)
    ax[1].set_title('Recall')

    ax[2].hist(pc['f1_score']*100, bins=30, color='orange', alpha=0.7)
    ax[2].axvline(metrics['f1_score'], color='red', linestyle='--', linewidth=2)
    ax[2].set_title('F1 Score')

    plt.tight_layout()
    plt.savefig(f'{save_dir}/metrics_distribution.png', dpi=300)
    plt.close()

def gen_html(model, tracker, metrics, save_dir):
    params = sum(p.numel() for p in model.parameters())
    html = f"""<!DOCTYPE html>
<html><head><meta charset="UTF-8"><title>Training Report</title>
<style>
body{{font-family:Arial;margin:40px;background:#667eea;padding:20px}}
.container{{max-width:1400px;margin:auto;background:white;border-radius:15px;padding:40px}}
h1{{color:#2c3e50;border-bottom:3px solid #3498db;padding-bottom:15px}}
.metric-card{{background:linear-gradient(135deg,#667eea,#764ba2);color:white;padding:25px;
border-radius:10px;text-align:center;margin:10px}}
.metric-card .value{{font-size:2.5em;font-weight:bold}}
img{{max-width:100%;border-radius:8px;margin:20px 0}}
</style></head><body><div class="container">
<h1>🦅 Bird Classification Report</h1>
<p>Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>
<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:20px;margin:30px 0">
<div class="metric-card"><h3>Test Accuracy</h3><div class="value">{metrics['accuracy']:.2f}%</div></div>
<div class="metric-card"><h3>Top-5 Accuracy</h3><div class="value">{metrics['top5_accuracy']:.2f}%</div></div>
<div class="metric-card"><h3>Parameters</h3><div class="value">{params/1e6:.1f}M</div></div>
</div>
<h2>Training Curves</h2><img src="training_curves.png">
<h2>Confusion Matrix</h2><img src="confusion_matrix_top50.png">
<h2>Per-Class Performance</h2><img src="per_class_f1_scores.png">
<h2>Metrics Distribution</h2><img src="metrics_distribution.png">
</div></body></html>"""

    with open(f'{save_dir}/training_report.html', 'w') as f:
        f.write(html)

def gen_txt(metrics, save_dir):
    pc = metrics['per_class_metrics']
    txt = f"""{'='*80}
BIRD CLASSIFICATION - EVALUATION REPORT
{'='*80}
Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

OVERALL METRICS
{'-'*80}
Test Accuracy:     {metrics['accuracy']:.4f}%
Top-5 Accuracy:    {metrics['top5_accuracy']:.4f}%
Precision:         {metrics['precision']:.4f}%
Recall:            {metrics['recall']:.4f}%
F1 Score:          {metrics['f1_score']:.4f}%

PER-CLASS STATISTICS
{'-'*80}
F1 Mean:           {np.mean(pc['f1_score'])*100:.4f}%
F1 Std:            {np.std(pc['f1_score'])*100:.4f}%
F1 Min:            {np.min(pc['f1_score'])*100:.4f}%
F1 Max:            {np.max(pc['f1_score'])*100:.4f}%

TOP 10 CLASSES
{'-'*80}
"""
    for i, idx in enumerate(np.argsort(pc['f1_score'])[-10:][::-1], 1):
        txt += f"{i:2d}. Class {idx:3d} | F1: {pc['f1_score'][idx]*100:6.2f}%\n"

    txt += f"\n{'='*80}"

    with open(f'{save_dir}/evaluation_report.txt', 'w') as f:
        f.write(txt)

# =============================================================================
# MAIN
# =============================================================================

def main():
    print("="*80)
    print("CUSTOM BIRD CNN - CUB-200-2011")
    print("="*80)
    print(f"Device: {Config.DEVICE}\n")

    # Data
    train_ds = CUBDataset(Config.DATASET_ROOT, True, get_transforms(True))
    val_ds = CUBDataset(Config.DATASET_ROOT, False, get_transforms(False))
    train_l = DataLoader(train_ds, Config.BATCH_SIZE, shuffle=True, num_workers=Config.NUM_WORKERS, pin_memory=True)
    val_l = DataLoader(val_ds, Config.BATCH_SIZE, shuffle=False, num_workers=Config.NUM_WORKERS, pin_memory=True)

    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}\n")

    # Model
    model = CustomBirdCNN(200).to(Config.DEVICE)
    print(f"Parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M\n")

    # Training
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
    plot_curves(tracker, Config.RESULTS_DIR)
    plot_cm(metrics['confusion_matrix'], Config.RESULTS_DIR)
    plot_per_class(metrics, Config.RESULTS_DIR)
    plot_dist(metrics, Config.RESULTS_DIR)
    gen_html(model, tracker, metrics, Config.RESULTS_DIR)
    gen_txt(metrics, Config.RESULTS_DIR)

    print("\n" + "="*80)
    print("TRAINING COMPLETE!")
    print("="*80)
    print(f"Best Val Acc: {best_acc:.2f}%")
    print(f"Test Acc: {metrics['accuracy']:.2f}%")
    print(f"Test Top-5: {metrics['top5_accuracy']:.2f}%")
    print(f"\nReports in: {Config.RESULTS_DIR}")
    print("="*80)

if __name__ == '__main__':
    main()
