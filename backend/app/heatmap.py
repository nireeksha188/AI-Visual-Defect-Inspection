"""Mode-aware multi-layer Grad-CAM++ defect localization for Screw Body and Screw Head."""

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class HeatmapResult:
    """Generated localized heatmap PNG bytes and spatial/visual defect diagnosis."""

    png_bytes: bytes
    defect_region: str
    hotspot_coverage_pct: float
    defect_label: str
    defect_location: str


def _normalize_mode(inspection_type: str | None) -> str:
    """Normalize inspection type to 'screw_head' or 'screw_body'."""
    norm = (inspection_type or "screw_body").strip().lower().replace(" ", "_")
    if "head" in norm:
        return "screw_head"
    return "screw_body"


def _get_multilayer_targets(model: torch.nn.Module) -> List[Tuple[str, torch.nn.Module]]:
    """Select ResNet-18 layer2 (28x28) and layer3 (14x14) conv layers for fine localization."""
    targets: List[Tuple[str, torch.nn.Module]] = []
    layer2 = getattr(model, "layer2", None)
    layer3 = getattr(model, "layer3", None)

    if layer2 is not None and len(layer2) > 0 and hasattr(layer2[-1], "conv2"):
        targets.append(("layer2", layer2[-1].conv2))
    if layer3 is not None and len(layer3) > 0 and hasattr(layer3[-1], "conv2"):
        targets.append(("layer3", layer3[-1].conv2))

    if targets:
        return targets

    last_conv = None
    for module in model.modules():
        if isinstance(module, torch.nn.Conv2d):
            last_conv = module
    if last_conv is None:
        raise ValueError("No Conv2d layer found in model.")
    return [("last_conv", last_conv)]


def _compute_gradcam_pp(acts: torch.Tensor, grads: torch.Tensor) -> np.ndarray:
    """Compute normalized [0, 1] Grad-CAM++ map for one feature layer."""
    grads_pow_2 = grads.pow(2)
    grads_pow_3 = grads.pow(3)
    sum_acts = acts.sum(dim=(2, 3), keepdim=True)
    alpha_denom = 2.0 * grads_pow_2 + sum_acts * grads_pow_3 + 1e-8
    alpha = torch.where(
        grads != 0,
        grads_pow_2 / alpha_denom,
        torch.zeros_like(grads),
    )
    weights = (alpha * F.relu(grads)).sum(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * acts).sum(dim=1, keepdim=True))

    if float(cam.max()) <= 1e-8:
        std_weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((std_weights * acts).sum(dim=1, keepdim=True))

    cam_np = cam.squeeze().cpu().numpy().astype(np.float32)
    c_min = float(cam_np.min())
    c_max = float(cam_np.max())
    if c_max - c_min > 1e-8:
        return (cam_np - c_min) / (c_max - c_min)
    return np.zeros_like(cam_np, dtype=np.float32)


def _extract_screw_body_mask(
    original_bgr_img: np.ndarray,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """
    Side-profile screw body segmentation on bright background:
    Combines darkness contrast (gray < 175) with Sobel edge energy, rejects
    border-touching contours (eliminating dark-gray stage shadow), scores by
    edge_energy_sum * central_weight, and clips the bottom 8%.
    """
    h, w = original_bgr_img.shape[:2]
    gray = cv2.cvtColor(original_bgr_img, cv2.COLOR_BGR2GRAY)

    sobel_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    sobel_y = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    grad_mag = np.sqrt(sobel_x * sobel_x + sobel_y * sobel_y)

    edge_bin = (grad_mag > 25.0).astype(np.uint8) * 255
    close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    edge_closed = cv2.morphologyEx(edge_bin, cv2.MORPH_CLOSE, close_k)

    dark_mask = (gray < 175).astype(np.uint8) * 255
    combined = cv2.bitwise_and(dark_mask, edge_closed)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, close_k)

    contours, _ = cv2.findContours(
        combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    min_area = max(150.0, 0.0005 * h * w)

    non_border = []
    for c in contours:
        if cv2.contourArea(c) < min_area:
            continue
        x, y, cw, ch = cv2.boundingRect(c)
        if x <= 4 or y <= 4 or (x + cw) >= (w - 4) or (y + ch) >= (h - 4):
            continue
        non_border.append(c)

    candidates = non_border
    if not candidates:
        candidates = [
            c
            for c in contours
            if cv2.contourArea(c) >= min_area
            and (cv2.boundingRect(c)[1] + cv2.boundingRect(c)[3]) < (h - 4)
        ]

    if not candidates:
        fallback_mask = np.zeros((h, w), dtype=bool)
        y_end = int(round(h * 0.85))
        fallback_mask[:y_end, :] = gray[:y_end, :] < 210
        if not np.any(fallback_mask):
            fallback_mask[:y_end, :] = True
        return fallback_mask, (0, 0, w, y_end)

    best_contour = None
    best_score = -1.0
    for c in candidates:
        x, y, cw, ch = cv2.boundingRect(c)
        crop_mask = np.zeros((ch, cw), dtype=np.uint8)
        shifted = c - np.array([[[x, y]]], dtype=c.dtype)
        cv2.drawContours(crop_mask, [shifted], -1, 255, thickness=cv2.FILLED)

        edge_energy_sum = float(grad_mag[y : y + ch, x : x + cw][crop_mask > 0].sum())

        cx_norm = (x + cw / 2.0) / max(float(w), 1.0)
        cy_norm = (y + ch / 2.0) / max(float(h), 1.0)

        h_dist = max(0.0, abs(cx_norm - 0.50) - 0.25) / 0.25
        if 0.15 <= cy_norm <= 0.70:
            v_dist = 0.0
        elif cy_norm < 0.15:
            v_dist = (0.15 - cy_norm) / 0.25
        else:
            v_dist = (cy_norm - 0.70) / 0.25

        central_weight = float(np.exp(-2.5 * (h_dist * h_dist + v_dist * v_dist)))
        score = edge_energy_sum * central_weight

        if score > best_score:
            best_score = score
            best_contour = c

    filled = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(filled, [best_contour], -1, 255, thickness=cv2.FILLED)

    sx, sy, sw, sh = cv2.boundingRect(best_contour)
    clip_y = sy + max(1, int(round(sh * 0.92)))
    filled[clip_y:, :] = 0

    screw_bbox = (sx, sy, sw, max(1, clip_y - sy))
    return filled > 0, screw_bbox


def _extract_screw_head_mask(
    original_bgr_img: np.ndarray,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """
    Top-down circular screw head segmentation on dark background:
    Thresholds bright metallic pixels (Otsu / gray > 130), applies (7, 7)
    morphological closing + contour filling to enclose the dark Phillips/cross
    drive slot, rejects border-touching contours, and scores remaining contours
    by area * circularity * central_weight.
    """
    h, w = original_bgr_img.shape[:2]
    gray = cv2.cvtColor(original_bgr_img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    otsu_val, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright_thresh = min(max(float(otsu_val), 130.0), 175.0)
    _, bright_mask = cv2.threshold(blurred, bright_thresh, 255, cv2.THRESH_BINARY)

    # Also include pixels above 130 if Otsu was pulled high by a very bright specular ring
    _, base_bright = cv2.threshold(blurred, 130, 255, cv2.THRESH_BINARY)
    combined = cv2.bitwise_or(bright_mask, base_bright)

    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    closed = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, close_k)

    contours, _ = cv2.findContours(
        closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    min_area = max(200.0, 0.002 * h * w)
    non_border = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        x, y, cw, ch = cv2.boundingRect(c)
        if x <= 4 or y <= 4 or (x + cw) >= (w - 4) or (y + ch) >= (h - 4):
            continue
        non_border.append(c)

    if not non_border:
        # Fallback: central circular region intersected with bright head pixels
        fallback = np.zeros((h, w), dtype=np.uint8)
        cx0, cy0 = w // 2, h // 2
        rad = int(round(min(w, h) * 0.42))
        cv2.circle(fallback, (cx0, cy0), rad, 255, -1)
        head_bool = (fallback > 0) & (blurred > 110)
        if not np.any(head_bool):
            head_bool = fallback > 0
        ys, xs = np.where(head_bool)
        sx, sy = int(xs.min()), int(ys.min())
        sw, sh = int(xs.max() - sx + 1), int(ys.max() - sy + 1)
        return head_bool, (sx, sy, sw, sh)

    best_contour = None
    best_score = -1.0
    for c in non_border:
        area = float(cv2.contourArea(c))
        perimeter = float(cv2.arcLength(c, True))
        circularity = min(1.0, (4.0 * np.pi * area) / (perimeter * perimeter + 1e-8))

        x, y, cw, ch = cv2.boundingRect(c)
        cx_norm = (x + cw / 2.0) / max(float(w), 1.0)
        cy_norm = (y + ch / 2.0) / max(float(h), 1.0)
        central_weight = float(
            np.exp(-4.0 * ((cx_norm - 0.50) ** 2 + (cy_norm - 0.50) ** 2))
        )

        score = area * circularity * central_weight
        if score > best_score:
            best_score = score
            best_contour = c

    # Fill exterior contour solidly so the dark central drive slot is included
    filled = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(filled, [best_contour], -1, 255, thickness=cv2.FILLED)

    screw_bbox = cv2.boundingRect(best_contour)
    return filled > 0, screw_bbox


def _describe_region(cx_norm: float, cy_norm: float) -> str:
    """Map normalized hotspot centroid (0..1, 0..1) to a grid region label."""
    v = "Top" if cy_norm < 0.33 else ("Middle" if cy_norm <= 0.67 else "Bottom")
    h = "Left" if cx_norm < 0.33 else ("Center" if cx_norm <= 0.67 else "Right")
    if v == "Middle" and h == "Center":
        return "Center"
    return f"{v}-{h}"


def _diagnose_body_defect(
    original_bgr_img: np.ndarray,
    screw_mask: np.ndarray,
    screw_bbox: Tuple[int, int, int, int],
    hotspot_bbox: Tuple[int, int, int, int],
) -> Tuple[str, str]:
    """Diagnose side-profile Screw Body defect type and location along the shaft."""
    sx, sy, sw, sh = screw_bbox
    hx, hy, hw, hh = hotspot_bbox
    cx = hx + hw / 2.0
    cy = hy + hh / 2.0

    rel_pos = (cy - sy) / max(float(sh), 1.0) if sh >= sw else (cx - sx) / max(float(sw), 1.0)

    if rel_pos < 0.16:
        zone = "tip"
        location = "Tip"
    elif rel_pos < 0.36:
        zone = "upper"
        location = "Upper Shaft"
    elif rel_pos <= 0.72:
        zone = "middle"
        location = "Mid-Shaft"
    else:
        zone = "lower"
        location = "Lower Shaft / Neck"

    img_h, img_w = original_bgr_img.shape[:2]
    x0, y0 = max(0, hx - 6), max(0, hy - 6)
    x1, y1 = min(img_w, hx + hw + 6), min(img_h, hy + hh + 6)
    crop_bgr = original_bgr_img[y0:y1, x0:x1]
    crop_mask = screw_mask[y0:y1, x0:x1]

    if crop_bgr.size == 0 or not np.any(crop_mask):
        return f"Surface Anomaly ({location})", location

    crop_hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    crop_gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)

    h_ch, s_ch, v_ch = crop_hsv[:, :, 0], crop_hsv[:, :, 1], crop_hsv[:, :, 2]
    rust_pixels = crop_mask & (((h_ch <= 24) | (h_ch >= 165)) & (s_ch >= 45) & (v_ch >= 35))
    rust_ratio = float(np.count_nonzero(rust_pixels)) / max(float(np.count_nonzero(crop_mask)), 1.0)

    lap_var = float(cv2.Laplacian(crop_gray, cv2.CV_64F).var())
    edges = cv2.Canny(crop_gray, 60, 160)
    edge_density = float(np.count_nonzero(edges & crop_mask.astype(np.uint8))) / max(
        float(np.count_nonzero(crop_mask)), 1.0
    )

    sobel_x = cv2.Sobel(crop_gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(crop_gray, cv2.CV_64F, 0, 1, ksize=3)
    gx_energy = float(np.mean(np.abs(sobel_x)))
    gy_energy = float(np.mean(np.abs(sobel_y)))
    thread_anisotropy = gy_energy / max(gx_energy, 1e-5)

    if rust_ratio >= 0.14:
        return f"Surface Rust / Oxidation ({location})", location
    if zone == "tip" and (edge_density > 0.12 or gx_energy > gy_energy * 1.1):
        return "Bent / Deformed Tip", "Tip"
    if thread_anisotropy >= 1.15 or edge_density >= 0.16:
        return f"Damaged / Irregular Thread ({location})", location
    if lap_var >= 220.0:
        return f"Surface Scratch / Dent ({location})", location
    return f"Damaged / Irregular Thread ({location})", location


def _diagnose_head_defect(
    original_bgr_img: np.ndarray,
    screw_mask: np.ndarray,
    screw_bbox: Tuple[int, int, int, int],
    hotspot_bbox: Tuple[int, int, int, int],
) -> Tuple[str, str]:
    """Diagnose top-down Screw Head defect type from radial position and local visual cues."""
    sx, sy, sw, sh = screw_bbox
    hx, hy, hw, hh = hotspot_bbox

    head_cx = sx + sw / 2.0
    head_cy = sy + sh / 2.0
    head_radius = max(float(sw), float(sh)) / 2.0

    cx = hx + hw / 2.0
    cy = hy + hh / 2.0
    radial_norm = float(np.hypot(cx - head_cx, cy - head_cy)) / max(head_radius, 1.0)

    if radial_norm < 0.38:
        head_zone = "Center Recess"
        location = "Center Drive Recess"
    elif radial_norm <= 0.75:
        head_zone = "Inner Face"
        location = "Inner Face"
    else:
        head_zone = "Outer Rim"
        location = "Outer Rim / Edge"

    img_h, img_w = original_bgr_img.shape[:2]
    x0, y0 = max(0, hx - 6), max(0, hy - 6)
    x1, y1 = min(img_w, hx + hw + 6), min(img_h, hy + hh + 6)
    crop_bgr = original_bgr_img[y0:y1, x0:x1]
    crop_mask = screw_mask[y0:y1, x0:x1]

    if crop_bgr.size == 0 or not np.any(crop_mask):
        return f"Head Contour Deformation ({head_zone})", location

    crop_hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    crop_gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)

    h_ch, s_ch, v_ch = crop_hsv[:, :, 0], crop_hsv[:, :, 1], crop_hsv[:, :, 2]
    rust_pixels = crop_mask & (((h_ch <= 24) | (h_ch >= 165)) & (s_ch >= 45) & (v_ch >= 35))
    rust_ratio = float(np.count_nonzero(rust_pixels)) / max(float(np.count_nonzero(crop_mask)), 1.0)

    if rust_ratio >= 0.14:
        return f"Surface Rust / Oxidation ({head_zone})", location

    if head_zone == "Center Recess":
        return "Stripped / Deformed Drive Slot (Center Recess)", location

    edges = cv2.Canny(crop_gray, 60, 160)
    edge_density = float(np.count_nonzero(edges & crop_mask.astype(np.uint8))) / max(
        float(np.count_nonzero(crop_mask)), 1.0
    )

    if head_zone == "Outer Rim":
        if edge_density >= 0.12:
            return "Rim Chipping / Edge Dent (Outer Rim)", location
        return "Head Contour Deformation (Outer Rim)", location

    return f"Head Contour Deformation ({head_zone})", location


def generate_defect_heatmap(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    original_bgr_img: np.ndarray,
    target_class_idx: int,
    inspection_type: str = "screw_body",
) -> HeatmapResult:
    """
    Generate a mode-aware multi-layer Grad-CAM++ localization overlay
    restricted to the foreground fastener (screw_body or screw_head).
    """
    mode = _normalize_mode(inspection_type)
    model.eval()
    targets = _get_multilayer_targets(model)
    activations: dict[str, torch.Tensor] = {}
    gradients: dict[str, torch.Tensor] = {}
    hooks = []

    for name, layer in targets:
        def _make_fwd(layer_name: str):
            return lambda m, inp, out: activations.__setitem__(layer_name, out.detach())

        def _make_bwd(layer_name: str):
            return lambda m, grad_in, grad_out: gradients.__setitem__(layer_name, grad_out[0].detach())

        hooks.append(layer.register_forward_hook(_make_fwd(name)))
        hooks.append(layer.register_full_backward_hook(_make_bwd(name)))

    try:
        grad_tensor = input_tensor.clone().detach().requires_grad_(True)
        output = model(grad_tensor)
        model.zero_grad()
        score = output[0, target_class_idx]
        score.backward()
    finally:
        for h in hooks:
            h.remove()

    h, w = original_bgr_img.shape[:2]

    if "layer2" in activations and "layer3" in activations:
        cam2 = _compute_gradcam_pp(activations["layer2"], gradients["layer2"])
        cam3 = _compute_gradcam_pp(activations["layer3"], gradients["layer3"])
        up2 = cv2.resize(cam2, (w, h), interpolation=cv2.INTER_CUBIC)
        up3 = cv2.resize(cam3, (w, h), interpolation=cv2.INTER_CUBIC)
        cam_fused = np.clip(0.6 * up2 + 0.4 * up3, 0.0, 1.0).astype(np.float32)
    else:
        first_name = targets[0][0]
        cam_single = _compute_gradcam_pp(activations[first_name], gradients[first_name])
        cam_fused = np.clip(
            cv2.resize(cam_single, (w, h), interpolation=cv2.INTER_CUBIC), 0.0, 1.0
        ).astype(np.float32)

    # Mode-aware foreground segmentation
    if mode == "screw_head":
        screw_mask, screw_bbox = _extract_screw_head_mask(original_bgr_img)
    else:
        screw_mask, screw_bbox = _extract_screw_body_mask(original_bgr_img)

    cam_masked = np.where(screw_mask, cam_fused, 0.0).astype(np.float32)

    screw_vals = cam_masked[screw_mask]
    if screw_vals.size > 0:
        s_min = float(screw_vals.min())
        s_max = float(screw_vals.max())
        if s_max - s_min > 1e-8:
            cam_norm = np.where(
                screw_mask, (cam_masked - s_min) / (s_max - s_min), 0.0
            ).astype(np.float32)
        else:
            cam_norm = np.zeros((h, w), dtype=np.float32)
        top_12_cutoff = float(np.percentile(cam_norm[screw_mask], 88))
    else:
        cam_norm = cam_fused
        top_12_cutoff = float(np.percentile(cam_norm, 88))

    peak_cutoff = max(0.78, top_12_cutoff)
    active_mask = screw_mask & (cam_norm >= peak_cutoff)

    if not np.any(active_mask) and screw_vals.size > 0:
        peak_cutoff = float(np.percentile(cam_norm[screw_mask], 94))
        active_mask = screw_mask & (cam_norm >= peak_cutoff)

    binary_mask = (active_mask.astype(np.uint8)) * 255
    close_k = np.ones((5, 5), dtype=np.uint8)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, close_k)

    contours, _ = cv2.findContours(
        binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    overlay = original_bgr_img.copy()
    defect_region = "Center"
    defect_label = "Localized Surface Anomaly"
    defect_location = "Center Drive Recess" if mode == "screw_head" else "Mid-Shaft"
    hotspot_coverage_pct = 0.0

    if contours:
        primary = max(contours, key=cv2.contourArea)
        bx, by, bw, bh = cv2.boundingRect(primary)

        tight_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(tight_mask, [primary], -1, 255, thickness=cv2.FILLED)
        tight_bool = tight_mask > 0
        hotspot_coverage_pct = round(float(tight_bool.mean()) * 100.0, 2)

        hot_vals = cam_norm[tight_bool]
        if hot_vals.size > 0 and float(hot_vals.max()) > 0:
            scaled = np.clip(
                (cam_norm - peak_cutoff * 0.85) / max(1.0 - peak_cutoff * 0.85, 1e-5),
                0.35,
                1.0,
            )
            cam_uint8 = np.uint8(np.where(tight_bool, scaled * 255.0, 0.0))
            heatmap_color = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
            blended = cv2.addWeighted(original_bgr_img, 0.56, heatmap_color, 0.44, 0)
            overlay[tight_bool] = blended[tight_bool]

        cv2.drawContours(overlay, [primary], -1, (0, 210, 255), 1, cv2.LINE_AA)

        cx = int(round(bx + bw / 2.0))
        cy = int(round(by + bh / 2.0))
        defect_region = _describe_region(cx / max(w, 1), cy / max(h, 1))

        if mode == "screw_head":
            defect_label, defect_location = _diagnose_head_defect(
                original_bgr_img=original_bgr_img,
                screw_mask=screw_mask,
                screw_bbox=screw_bbox,
                hotspot_bbox=(bx, by, bw, bh),
            )
        else:
            defect_label, defect_location = _diagnose_body_defect(
                original_bgr_img=original_bgr_img,
                screw_mask=screw_mask,
                screw_bbox=screw_bbox,
                hotspot_bbox=(bx, by, bw, bh),
            )

        pad = max(6, min(14, int(round(min(w, h) * 0.012))))
        rx0 = max(0, bx - pad)
        ry0 = max(0, by - pad)
        rx1 = min(w - 1, bx + bw + pad)
        ry1 = min(h - 1, by + bh + pad)

        thickness = max(2, min(3, int(round(min(w, h) / 320.0))))
        cv2.rectangle(overlay, (rx0, ry0), (rx1, ry1), (15, 15, 15), thickness + 2, cv2.LINE_AA)
        cv2.rectangle(overlay, (rx0, ry0), (rx1, ry1), (0, 70, 255), thickness, cv2.LINE_AA)

        radius = max(8, min(18, int(round(min(bw, bh) * 0.35))))
        cv2.circle(overlay, (cx, cy), radius, (0, 220, 255), 1, cv2.LINE_AA)
        tick = radius + 6
        cv2.line(overlay, (cx - tick, cy), (cx - 4, cy), (0, 220, 255), 1, cv2.LINE_AA)
        cv2.line(overlay, (cx + 4, cy), (cx + tick, cy), (0, 220, 255), 1, cv2.LINE_AA)
        cv2.line(overlay, (cx, cy - tick), (cx, cy - 4), (0, 220, 255), 1, cv2.LINE_AA)
        cv2.line(overlay, (cx, cy + 4), (cx, cy + tick), (0, 220, 255), 1, cv2.LINE_AA)

        tag_text = "Defect Focus"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = max(0.45, min(0.65, w / 1100.0))
        text_thick = 1 if font_scale < 0.55 else 2
        (tw, th), baseline = cv2.getTextSize(tag_text, font, font_scale, text_thick)
        pad_x, pad_y = 6, 4
        tag_w = tw + pad_x * 2
        tag_h = th + pad_y * 2 + baseline
        tag_x = min(max(0, rx0), max(0, w - tag_w))
        tag_y = ry0 - tag_h - 4 if ry0 - tag_h - 4 >= 0 else min(h - tag_h, ry1 + 4)

        cv2.rectangle(overlay, (tag_x, tag_y), (tag_x + tag_w, tag_y + tag_h), (0, 55, 225), -1)
        cv2.putText(
            overlay,
            tag_text,
            (tag_x + pad_x, tag_y + pad_y + th),
            font,
            font_scale,
            (255, 255, 255),
            text_thick,
            cv2.LINE_AA,
        )

    ok, buffer = cv2.imencode(".png", overlay)
    if not ok:
        raise RuntimeError("Failed to encode Grad-CAM++ heatmap overlay as PNG.")

    return HeatmapResult(
        png_bytes=buffer.tobytes(),
        defect_region=defect_region,
        hotspot_coverage_pct=hotspot_coverage_pct,
        defect_label=defect_label,
        defect_location=defect_location,
    )
