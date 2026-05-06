import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from scipy.stats import spearmanr
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from architecture import DualStreamTumorModel


# ================== DATA LOADER (FIXED) ==================
def get_test_loader(data_dir, batch_size=16):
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

    # FIXED SPLIT (same every time)
    generator = torch.Generator().manual_seed(42)

    _, _, test_dataset = random_split(
        full_dataset,
        [train_size, val_size, test_size],
        generator=generator
    )

    print(f" Total dataset: {total}")
    print(f" Test dataset size: {len(test_dataset)} (should be ~590)\n")

    loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    return loader


# ================== BAYESIAN EVALUATION ==================
def evaluate_bayesian(model, test_loader, T=20, device='cuda'):
    model.eval()

    # Enable MC Dropout
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()

    all_labels, all_preds, all_variances, all_confidences = [], [], [], []

    print(f"\n Running Bayesian Inference with T={T} passes...\n")

    with torch.no_grad():
        for imgs, labels in tqdm(test_loader, desc="Processing Test Batches"):

            imgs = imgs.to(device, non_blocking=True)

            t_results = []

            for _ in range(T):
                outputs = model(imgs)
                probs = torch.softmax(outputs, dim=1)
                t_results.append(probs.cpu().numpy())

            t_results = np.array(t_results)

            mu_hat = np.mean(t_results, axis=0)
            final_pred = np.argmax(mu_hat, axis=1)
            confidence = np.max(mu_hat, axis=1)

            variance_all = np.var(t_results, axis=0)
            sigma_sq = variance_all[np.arange(len(final_pred)), final_pred]

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(final_pred)
            all_variances.extend(sigma_sq)
            all_confidences.extend(confidence)

    # Convert
    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_variances = np.array(all_variances)
    all_confidences = np.array(all_confidences)

    class_names = ['Glioma', 'Meningioma', 'Pituitary', 'No Tumor']

    print("\n================== OVERALL REPORT ==================\n")
    print(classification_report(all_labels, all_preds, target_names=class_names))

    print("\n================== CONFUSION MATRIX ==================\n")
    print(confusion_matrix(all_labels, all_preds))

    # ================== UNCERTAINTY ==================
    correct_mask = (all_preds == all_labels)

    print("\n================== UNCERTAINTY ==================\n")
    print(f"Avg Variance (Correct):   {np.mean(all_variances[correct_mask]):.6f}")
    print(f"Avg Variance (Incorrect): {np.mean(all_variances[~correct_mask]):.6f}")

    print(f"Avg Confidence (Correct):   {np.mean(all_confidences[correct_mask]):.6f}")
    print(f"Avg Confidence (Incorrect): {np.mean(all_confidences[~correct_mask]):.6f}")

    # Correlation
    if len(np.unique(correct_mask)) > 1:
        corr, _ = spearmanr(all_variances, correct_mask.astype(int))
    else:
        corr = 0.0

    print(f"\nSpearman Correlation (Uncertainty vs Accuracy): {corr:.4f}")

    # ================== CLASS-WISE ==================
    print("\n================== CLASS-WISE ANALYSIS ==================\n")

    for i, class_name in enumerate(class_names):
        mask = (all_labels == i)

        if np.sum(mask) == 0:
            continue

        class_correct = correct_mask[mask]

        print(f"\n--- {class_name} ---")
        print(f"Samples: {np.sum(mask)}")
        print(f"Accuracy: {np.mean(class_correct):.4f}")
        print(f"Avg Variance: {np.mean(all_variances[mask]):.6f}")
        print(f"Avg Confidence: {np.mean(all_confidences[mask]):.6f}")

        if np.sum(class_correct) > 0:
            print(f"Variance (Correct): {np.mean(all_variances[mask][class_correct]):.6f}")

        if np.sum(~class_correct) > 0:
            print(f"Variance (Incorrect): {np.mean(all_variances[mask][~class_correct]):.6f}")

    print("\n================== END ==================\n")


# ================== MAIN ==================
if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f" Using device: {device}")

    test_data_path = r'E:\DualStream-MultiClassBrainTumorClassification\DARA_512_Data'

    test_loader = get_test_loader(test_data_path)

    model = DualStreamTumorModel(num_classes=4).to(device)

    model.load_state_dict(
        torch.load('best_dual_stream_model.pth', map_location=device, weights_only=True)
    )

    print(" Model loaded successfully.\n")

    evaluate_bayesian(model, test_loader, T=20, device=device)