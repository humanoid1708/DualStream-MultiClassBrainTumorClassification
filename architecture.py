import torch
import torch.nn as nn
import timm
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import torch.optim as optim
from tqdm import tqdm

# ==========================================
# 1. THE DUAL-STREAM ARCHITECTURE
# ==========================================
class DualStreamTumorModel(nn.Module):
    def __init__(self, num_classes=4, dropout_p=0.3, freeze_backbone=True):
        super(DualStreamTumorModel, self).__init__()
        
        # Stream A: EfficientNetV2-S
        self.effnet = timm.create_model('tf_efficientnetv2_s', pretrained=True, num_classes=0)
        
        # Stream B: ViT with correct input handling
        self.vit = timm.create_model(
            'vit_base_patch16_224',
            pretrained=True,
            num_classes=0,
            img_size=512
        )
        
        # Freeze backbone initially (Transfer Learning Best Practice)
        if freeze_backbone:
            for param in self.effnet.parameters():
                param.requires_grad = False
            for param in self.vit.parameters():
                param.requires_grad = False
        
        # Fusion Layer
        self.fusion = nn.Sequential(
            nn.Linear(1280 + 768, 512),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout_p)
        )
        
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        f_a = self.effnet(x)
        f_b = self.vit(x)
        
        combined = torch.cat((f_a, f_b), dim=1)
        fused = self.fusion(combined)
        return self.classifier(fused)

# ==========================================
# 2. DATA LOADING & SPLITTING
# ==========================================
def prepare_data(data_dir, batch_size=16):
    
    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    
    full_dataset = datasets.ImageFolder(data_dir, transform=transform)
    
    total = len(full_dataset)
    train_size = int(0.8 * total)
    val_size = int(0.1 * total)
    test_size = total - train_size - val_size
    
    train_ds, val_ds, test_ds = random_split(
        full_dataset, [train_size, val_size, test_size]
    )
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader

# ==========================================
# 3. TRAINING ENGINE
# ==========================================
def train_model(model, train_loader, val_loader, epochs=30, device='cuda'):
    
    criterion = nn.CrossEntropyLoss()
    
    # training unfrozen parameters
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                            lr=1e-4, weight_decay=1e-2)
    
    best_acc = 0.0
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        
        for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            imgs, labels = imgs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        # Validation
        model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        val_acc = 100 * correct / total
        
        print(f"Epoch {epoch+1} | Loss: {train_loss/len(train_loader):.4f} | Val Acc: {val_acc:.2f}%")
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), 'best_dual_stream_model.pth')

# ==========================================
# 4. TEST EVALUATION
# ==========================================
def test_model(model, test_loader, device='cuda'):
    model.eval()
    
    correct = 0
    total = 0
    
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            _, predicted = torch.max(outputs, 1)
            
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    test_acc = 100 * correct / total
    print(f"\nTest Accuracy: {test_acc:.2f}%")

# ==========================================
# EXECUTION - WRAP THIS PART!
# ==========================================
if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print("Using device:", device)

    train_loader, val_loader, test_loader = prepare_data(
        r'E:\DualStream-MultiClassBrainTumorClassification\DARA_512_Data'
    )

    model = DualStreamTumorModel(num_classes=4).to(device)

    train_model(model, train_loader, val_loader)

    model.load_state_dict(torch.load('best_dual_stream_model.pth'))
    test_model(model, test_loader)