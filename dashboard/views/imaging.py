import numpy as np
import plotly.graph_objects as go
import streamlit as st

from dashboard import ui

ui.page_header("Medical imaging", "CNN lesion classification with Grad-CAM and U-Net segmentation (PyTorch). DICOM, PNG and JPEG.", ":material/radiology:")

try:
    from medpredict.vision.data import synthetic_phantom
    from medpredict.vision.inference import ImagingService
except ImportError:
    st.warning("PyTorch is not installed. `pip install -r requirements/dl.txt` to enable imaging.")
    st.stop()


@st.cache_resource
def service() -> ImagingService:
    return ImagingService()


svc = service()
if not svc.ready:
    st.info("No imaging models yet. Train the demo CNN and U-Net on synthetic CT-like phantoms (≈3 min on CPU). "
            "For real data use `ImageFolderDataset` / `SegmentationDataset` (e.g. LIDC-IDRI, BraTS, ISIC).")
    if st.button("Train imaging models", type="primary", icon=":material/model_training:"):
        bar = st.progress(0.0, "Training…")
        state = {"n": 0}

        def on_epoch(epoch, row):
            state["n"] += 1
            bar.progress(min(state["n"] / 14, 1.0), f"epoch {epoch} · val metric {row['val_metric']:.3f}")

        svc.ensure_models(on_epoch=on_epoch)
        st.rerun()
    st.stop()

src = st.segmented_control("Image source", ["Synthetic phantom", "Upload scan"], default="Synthetic phantom")
img_input, truth = None, None
if src == "Upload scan":
    up = st.file_uploader("DICOM (.dcm), PNG or JPEG", type=["dcm", "png", "jpg", "jpeg"])
    if up:
        img_input = (up.getvalue(), up.name)
else:
    c1, c2 = st.columns([1, 3])
    seed = c1.number_input("Phantom seed", 0, 10_000, 7)
    lesion = c1.toggle("Contains nodule", True)
    img, mask, _ = synthetic_phantom(96, lesion=lesion, rng=np.random.default_rng(int(seed)))
    img_input, truth = img, mask

if img_input is None:
    st.stop()
res = svc.analyse(*img_input) if isinstance(img_input, tuple) else svc.analyse(img_input)

m = st.columns(4)
m[0].metric("Prediction", res.label.title())
m[1].metric("Confidence", f"{res.probability:.1%}")
m[2].metric("Segmented area", f"{res.lesion_fraction:.2%} of slice")
m[3].metric("Connected components", res.n_components)
if truth is not None and truth.sum() > 0:
    dice = 2 * (res.mask * truth).sum() / (res.mask.sum() + truth.sum() + 1e-6)
    st.caption(f"Dice vs ground-truth mask: **{dice:.3f}**")

gray = [[0, "#000000"], [1, "#ffffff"]]


def panel(z_base, overlay=None, overlay_scale=None, title=""):
    fig = go.Figure(go.Heatmap(z=z_base, colorscale=gray, showscale=False, hoverinfo="skip"))
    if overlay is not None:
        fig.add_heatmap(z=overlay, colorscale=overlay_scale, showscale=False, hoverinfo="skip", zmin=0, zmax=1)
    fig.update_yaxes(autorange="reversed", visible=False, scaleanchor="x")
    fig.update_xaxes(visible=False)
    return ui.style(fig, 340, title, legend=False)


heat = [[0, "rgba(0,0,0,0)"], [0.35, "rgba(51,140,237,0.25)"], [0.7, "rgba(242,166,0,0.55)"], [1, "rgba(220,60,61,0.8)"]]
seg = [[0, "rgba(0,0,0,0)"], [0.5, "rgba(0,0,0,0)"], [0.51, "rgba(0,184,148,0.55)"], [1, "rgba(0,184,148,0.55)"]]
cols = st.columns(3)
with cols[0].container(border=True):
    ui.chart(panel(res.image, title="Input (normalised)"), key="img")
with cols[1].container(border=True):
    ui.chart(panel(res.image, res.heatmap, heat, "Grad-CAM — where the CNN looked"), key="cam")
with cols[2].container(border=True):
    ui.chart(panel(res.image, res.mask, seg, "U-Net segmentation"), key="seg")
st.caption(":material/health_and_safety: AI triage aid trained on synthetic phantoms for pipeline demonstration — not a radiological diagnosis.")
