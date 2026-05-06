import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
from torchvision import transforms
from PIL import Image

from pytorch_grad_cam import GradCAMPlusPlus
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

from architecture import DualStreamTumorModel


def generate_combined_clinical_report(
    model_path: str,
    image_path: str,
    num_passes: int = 20,
    device: str = 'cuda',
    save_path: str = None
):
    CLASS_NAMES = ['glioma', 'meningioma', 'no_tumor', 'pituitary']

    # ── 1. Load model ──────────────────────────────────────────────
    model = DualStreamTumorModel(num_classes=4)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)

    # ── 2. Transforms ──────────────────────────────────────────────
    base_transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor()
    ])
    norm_transform = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std =[0.229, 0.224, 0.225]
    )

    # ── 3. Load image ──────────────────────────────────────────────
    pil_image    = Image.open(image_path).convert('RGB')
    image_tensor = base_transform(pil_image)
    input_tensor = norm_transform(image_tensor).unsqueeze(0).to(device)
    input_tensor.requires_grad = True

    rgb_img = image_tensor.permute(1, 2, 0).cpu().numpy()
    rgb_img = (rgb_img - rgb_img.min()) / (rgb_img.max() + 1e-8)

    # ── 4. Grad-CAM++ ──────────────────────────────────────────────
    model.eval()
    target_layers = [model.effnet.conv_head]
    cam = GradCAMPlusPlus(model=model, target_layers=target_layers)

    with torch.enable_grad():
        output          = model(input_tensor)
        target_category = torch.argmax(output, dim=1).item()
        targets         = [ClassifierOutputTarget(target_category)]
        grayscale_cam   = cam(input_tensor=input_tensor, targets=targets, eigen_smooth=True)[0]

    grayscale_cam[grayscale_cam < 0.4] = 0
    if grayscale_cam.max() > 0:
        grayscale_cam = (grayscale_cam - grayscale_cam.min()) / (grayscale_cam.max() + 1e-8)

    heatmap_overlay = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

    # ── 5. Bayesian MC-Dropout ─────────────────────────────────────
    model.train()
    all_probs = []
    with torch.no_grad():
        for _ in range(num_passes):
            out   = model(input_tensor)
            probs = torch.nn.functional.softmax(out, dim=1)
            all_probs.append(probs.cpu().numpy())

    all_probs        = np.vstack(all_probs)
    pred_mean        = np.mean(all_probs, axis=0)
    pred_var         = np.var(all_probs,  axis=0)

    bay_class        = np.argmax(pred_mean)
    confidence       = pred_mean[bay_class] * 100
    uncertainty      = pred_var[bay_class]
    high_uncertainty = uncertainty > 0.005

    predicted_label  = CLASS_NAMES[bay_class].upper()
    risk_status      = "HIGH RISK — REVIEW ADVISED" if high_uncertainty else "STABLE"
    localization     = "POSITIVE" if grayscale_cam.max() > 0 else "NEGATIVE"

    # ── 6. Figure ──────────────────────────────────────────────────
    fig = plt.figure(figsize=(16, 7.5), facecolor='#c8c8c8')

    gs = gridspec.GridSpec(
        1, 2,
        figure=fig,
        left=0.01, right=0.99,
        top=0.88,  bottom=0.01,   
        wspace=0.02
    )

    ax_left  = fig.add_subplot(gs[0])
    ax_right = fig.add_subplot(gs[1])

    # Main header
    fig.text(0.5, 0.97,
             "AI-ASSISTED RADIOLOGICAL REPORT: MULTI-STREAM BAYESIAN ANALYSIS",
             ha='center', va='top',
             fontsize=12, fontweight='bold', fontfamily='monospace', color='black')

    # Panel titles
    ax_left.set_title("Part A: Original MRI",
                      fontsize=11, fontweight='bold',
                      fontfamily='monospace', color='black', pad=4)
    ax_right.set_title(f"Part B: Pathology Localization ({predicted_label})",
                       fontsize=11, fontweight='bold',
                       fontfamily='monospace', color='black', pad=4)

    ax_left.imshow(rgb_img)
    ax_left.axis('off')
    ax_right.imshow(heatmap_overlay)
    ax_right.axis('off')

    # ── 7. Report box ─────────────────────────────────────────────

    box_x = 0.300   
    box_w = 0.400
    box_y = 0.115   
    box_h = 0.295   

    bg = FancyBboxPatch(
        (box_x, box_y), box_w, box_h,
        boxstyle="square,pad=0",
        transform=fig.transFigure,
        facecolor='white', alpha=0.87,
        edgecolor='black', linewidth=1.0,
        zorder=10, clip_on=False
    )
    fig.add_artist(bg)

    def ft(x, y, s, **kw):
        """Shorthand: place text in figure-fraction space."""
        fig.text(x, y, s, transform=fig.transFigure,
                 fontfamily='monospace', zorder=11, **kw)

    cx   = box_x + box_w / 2
    top  = box_y + box_h          

    # ── Header text ────────────────────────────────────────────────
    ft(cx, top - 0.022,
       "FINAL CLINICAL DIAGNOSIS",
       ha='center', va='top',
       fontsize=16, fontweight='bold', color='black')

    # Dashed line under header
    y_sep1 = top - 0.062
    fig.add_artist(plt.Line2D(
        [box_x + 0.008, box_x + box_w - 0.008], [y_sep1, y_sep1],
        transform=fig.transFigure,
        color='black', linewidth=0.8, linestyle='--', zorder=11
    ))

    # ── Three data rows (upper block) ──────────────────────────────
    lbl_x  = cx   
    val_x  = cx + 0.042   
    row_h  = 0.022         

    rows_upper = [
        ("Classification:",        predicted_label),
        ("Confidence:",            f"{confidence:.2f}%"),
        (f"Uncertainty (\u03c3\u00b2):", f"{uncertainty:.6f}"),
    ]

    y = y_sep1 - 0.004
    for lbl, val in rows_upper:
        y -= row_h
        ft(lbl_x, y, lbl, ha='right', va='top', fontsize=14, color='black')
        ft(val_x, y, val, ha='left',  va='top', fontsize=14, color='black', fontweight='bold')

    y_sep2 = y - 0.018
    fig.add_artist(plt.Line2D(
        [box_x + 0.008, box_x + box_w - 0.008], [y_sep2, y_sep2],
        transform=fig.transFigure,
        color='black', linewidth=0.8, linestyle='--', zorder=11
    ))

    # ── Two data rows (lower block) ────────────────────────────────
    rows_lower = [
        ("Risk Assessment:", risk_status),
        ("Localization:",    localization),
    ]

    y = y_sep2 - 0.004
    for lbl, val in rows_lower:
        y -= row_h
        ft(lbl_x, y, lbl, ha='right', va='top', fontsize=14, color='black')
        ft(val_x, y, val, ha='left',  va='top', fontsize=14, color='black', fontweight='bold')

    # ── Save / show ────────────────────────────────────────────────
    if save_path:
        plt.savefig(save_path, dpi=180, bbox_inches='tight',
                    facecolor=fig.get_facecolor())
        print(f"Report saved → {save_path}")

    plt.show()

    print("\n" + "=" * 50)
    print("       BRAIN TUMOR CLINICAL REPORT")
    print("=" * 50)
    print(f"  Classification    : {predicted_label}")
    print(f"  Confidence        : {confidence:.2f}%")
    print(f"  Uncertainty (σ²)  : {uncertainty:.6f}")
    print(f"  Risk Assessment   : {risk_status}")
    print(f"  Localization      : {localization}")
    print("=" * 50)


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    MODEL_PATH = 'best_dual_stream_model.pth'
    IMAGE_PATH = r"E:\DualStream-MultiClassBrainTumorClassification\DARA_512_Data\meningioma\Te-me_0027.jpg"

    generate_combined_clinical_report(
        model_path = MODEL_PATH,
        image_path = IMAGE_PATH,
        num_passes = 20,
        device     = device,
        save_path  = 'clinical_report.png'
    )