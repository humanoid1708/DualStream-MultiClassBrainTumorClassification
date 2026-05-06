import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
from torchvision import transforms
from PIL import Image

from pytorch_grad_cam import GradCAMPlusPlus
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

from architecture import DualStreamTumorModel


def generate_pathology_heatmap(model_path, image_path, device='cuda'):
    
    # 1. Load Model
    model = DualStreamTumorModel(num_classes=4)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    # Target last conv layer
    target_layers = [model.effnet.conv_head]

    # 2. TRANSFORMS
    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor()
    ])

    norm_transform = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

    # =====================================
    # 3. LOAD YOUR CUSTOM IMAGE
    # =====================================
    image = Image.open(image_path).convert('RGB')   # ensure 3 channels
    image_tensor = transform(image)

    input_tensor = norm_transform(image_tensor).unsqueeze(0).to(device)
    input_tensor.requires_grad = True

    # 4. GRAD-CAM++
    cam = GradCAMPlusPlus(model=model, target_layers=target_layers)

    output = model(input_tensor)
    target_category = torch.argmax(output, dim=1).item()
    targets = [ClassifierOutputTarget(target_category)]

    grayscale_cam = cam(
        input_tensor=input_tensor,
        targets=targets,
        eigen_smooth=True
    )[0]

    # 5. PATHOLOGY FILTER
    grayscale_cam[grayscale_cam < 0.4] = 0

    if grayscale_cam.max() > 0:
        grayscale_cam = (grayscale_cam - grayscale_cam.min()) / (grayscale_cam.max() + 1e-8)

    # 6. VISUALIZATION
    rgb_img = image_tensor.permute(1, 2, 0).cpu().numpy()
    rgb_img = (rgb_img - rgb_img.min()) / (rgb_img.max() + 1e-8)

    visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

    class_names = ['glioma', 'meningioma', 'pituitary', 'no_tumor']

    plt.figure(figsize=(14, 7))

    plt.subplot(1, 2, 1)
    plt.imshow(rgb_img)
    plt.title("INPUT IMAGE")
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.imshow(visualization)
    plt.title(f"PREDICTION: {class_names[target_category].upper()}")
    plt.axis('off')

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model_weight_path = 'best_dual_stream_model.pth'

    input_image_path = r"Location\of\image\on\local\system" # Change this
    generate_pathology_heatmap(model_weight_path, input_image_path, device=device)