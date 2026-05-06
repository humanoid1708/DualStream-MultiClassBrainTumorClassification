import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
from PIL import Image  # NEW
from architecture import DualStreamTumorModel

def imshow_tensor(img_tensor):
    img = img_tensor.cpu().numpy().transpose((1, 2, 0))
    
    # Denormalize
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = std * img + mean
    
    img = np.clip(img, 0, 1)
    return img

def perform_bayesian_analysis(model_path, image_path, num_passes=20, device='cuda'):  # CHANGED param
    model = DualStreamTumorModel(num_classes=4)
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.to(device)
    model.train()

    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                             std=[0.229, 0.224, 0.225])
    ])
    
    # ==========================
    # LOAD SINGLE IMAGE
    # ==========================
    image_pil = Image.open(image_path).convert('RGB')
    image = transform(image_pil).unsqueeze(0).to(device)

    # Dummy label (since no folder structure)
    classes = ['glioma', 'meningioma', 'no_tumor', 'pituitary']  # keep same order as training
    label = torch.tensor([0])  # placeholder

    # ==========================
    # SHOW INPUT IMAGE
    # ==========================
    plt.figure(figsize=(5,5))
    plt.imshow(imshow_tensor(image[0]))
    plt.title(f"Input Image")
    plt.axis('off')
    plt.show()

    print(f"--- Running Bayesian Inference (T={num_passes} passes) ---")
    all_pass_probs = []

    with torch.no_grad():
        for t in range(num_passes):
            outputs = model(image)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            all_pass_probs.append(probs.cpu().numpy())

    all_pass_probs = np.vstack(all_pass_probs)

    predictive_mean = np.mean(all_pass_probs, axis=0)
    predictive_variance = np.var(all_pass_probs, axis=0)
    
    predicted_class_idx = np.argmax(predictive_mean)
    confidence = predictive_mean[predicted_class_idx] * 100
    uncertainty = predictive_variance[predicted_class_idx]

    print("\n" + "="*40)
    print("BAYESIAN DIAGNOSTIC REPORT")
    print("="*40)
    print(f"Model Prediction:  {classes[predicted_class_idx].upper()}")
    print(f"Confidence:       {confidence:.2f}%")
    print(f"Uncertainty (σ²):  {uncertainty:.6f}")
    
    if uncertainty > 0.005:
        print("ALERT: High predictive variance. Clinical review suggested.")
    else:
        print("STATUS: High-stability prediction.")
    print("="*40)

    # ==========================
    # PROBABILITY GRAPH
    # ==========================
    plt.figure(figsize=(12, 6))  # bigger figure

    std_dev = np.sqrt(predictive_variance)

    plt.bar(classes, predictive_mean, yerr=std_dev, capsize=7)

    # Increase font sizes
    plt.title(f"Bayesian Class Probabilities (T={num_passes} passes)", fontsize=16)
    plt.ylabel("Probability", fontsize=14)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)

    plt.ylim(0, 1.1)
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    # ==========================
    # ADD TEXT BOX (REPORT)
    # ==========================
    report_text = (
        "BAYESIAN DIAGNOSTIC REPORT\n"
        "----------------------------------------\n"
        f"Prediction: {classes[predicted_class_idx].upper()}\n"
        f"Confidence: {confidence:.2f}%\n"
        f"Uncertainty (σ²): {uncertainty:.6f}\n"
        f"{'ALERT: High variance' if uncertainty > 0.005 else 'STATUS: High-stability'}"
    )

    plt.gcf().text(
        0.65, 0.5, report_text, fontsize=12,
        bbox=dict(facecolor='white', alpha=0.8, edgecolor='black')
    )

    plt.show()

if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    model_weight_path = 'best_dual_stream_model.pth'
    test_image_path = r"Location\of\image\on\local\system"  # Change this
    
    perform_bayesian_analysis(model_weight_path, test_image_path, num_passes=20, device=device)