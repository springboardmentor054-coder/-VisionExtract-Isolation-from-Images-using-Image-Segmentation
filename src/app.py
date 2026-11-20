import os
import sys
import time
import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image

# Ensure src directory is in path for local imports
if os.path.dirname(__file__) not in sys.path:
    sys.path.insert(0, os.path.dirname(__file__))

from inference import VisionExtractPipeline

# Page configuration
st.set_page_config(
    page_title="VisionExtract AI",
    page_icon="🧩",
    layout="wide",
)


def local_css():
    st.markdown(
        """
        <style>
        .main {
            background-color: #050a1a;
            color: #e0e0e0;
        }
        .glass-card {
            background: rgba(255, 255, 255, 0.03);
            border-radius: 16px;
            box-shadow: 0 4px 30px rgba(0, 0, 0, 0.5);
            backdrop-filter: blur(8px);
            -webkit-backdrop-filter: blur(8px);
            border: 1px solid rgba(255, 255, 255, 0.08);
            padding: 24px;
            margin-bottom: 20px;
        }
        .gradient-text {
            background: linear-gradient(90deg, #00d2ff, #915aff);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-weight: 800;
            font-size: 3.5rem;
            margin-bottom: 0px;
        }
        .sub-text {
            color: #8892b0;
            font-size: 1.1rem;
            margin-bottom: 30px;
        }
        .metric-box {
            background: rgba(145, 90, 255, 0.1);
            border-radius: 12px;
            padding: 15px;
            border: 1px solid rgba(145, 90, 255, 0.3);
            text-align: center;
            box-shadow: 0 0 10px rgba(145, 90, 255, 0.1);
        }
        .metric-value {
            font-size: 1.5rem;
            font-weight: 700;
            color: #915aff;
            display: block;
        }
        .metric-label {
            font-size: 0.8rem;
            color: #8892b0;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        .stSidebar {
            background-color: #030712 !important;
        }
        div.stButton > button:first-child {
            background: linear-gradient(90deg, #00d2ff, #915aff);
            color: white;
            border: none;
            padding: 12px 28px;
            border-radius: 8px;
            font-weight: 600;
            transition: 0.3s;
            width: 100%;
        }
        div.stButton > button:first-child:hover {
            transform: translateY(-2px);
            box-shadow: 0 4px 15px rgba(145, 90, 255, 0.4);
        }
        </style>
    """,
        unsafe_allow_html=True,
    )


local_css()


@st.cache_resource
def load_pipeline(model_path: str, device: str, image_size: int) -> VisionExtractPipeline:
    return VisionExtractPipeline(model_path=model_path, device=device, image_size=image_size)


def main():
    if os.path.exists("docs/images/banner.png"):
        st.sidebar.image("docs/images/banner.png", use_container_width=True)
    st.sidebar.markdown("### ⚙️ Engine Control")

    checkpoint_dir = "checkpoints"
    available_checkpoints = []
    if os.path.exists(checkpoint_dir):
        checkpoints = [f for f in os.listdir(checkpoint_dir) if f.endswith(".pth")]
        checkpoints.sort(
            key=lambda x: (
                x != "best_model.pth",
                -int(x.split("_")[-1].split(".")[0]) if "epoch" in x else 0,
            )
        )
        available_checkpoints = checkpoints

    if available_checkpoints:
        selected_checkpoint = st.sidebar.selectbox("Model Version", available_checkpoints)
        model_path = os.path.join(checkpoint_dir, selected_checkpoint)
        st.sidebar.success(f"Loaded: {selected_checkpoint}")
    else:
        st.sidebar.error("⚠️ No models detected.")
        model_path = None

    device = st.sidebar.select_slider(
        "Computation Device",
        options=["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"],
        value="cuda" if torch.cuda.is_available() else "cpu",
    )

    image_size = st.sidebar.select_slider(
        "Inference Resolution",
        options=[256, 384, 512],
        value=256,
    )

    refinement_intensity = st.sidebar.slider(
        "Edge Refinement Intensity", min_value=0.0, max_value=1.0, value=0.6, step=0.1
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🖼️ Background Style")
    bg_options = {
        "Transparent (RGBA)": "transparent",
        "Deep Black": "black",
        "Modern Office": "docs/images/backgrounds/office.png",
        "Lush Nature": "docs/images/backgrounds/nature.png",
        "Photo Studio": "docs/images/backgrounds/studio.png",
        "Soft Blur": "blur",
    }
    selected_bg = st.sidebar.selectbox("Virtual Background", list(bg_options.keys()))

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🔬 Architecture: ResNet-UNet")
    st.sidebar.caption(
        "ResNet34 encoder + UNet decoder. Recorded COCO Validation IoU: 0.6299 (Epoch 107)."
    )

    st.markdown('<h1 class="gradient-text">VisionExtract AI</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-text">Intelligent Subject Isolation & Transparent RGBA Extraction</p>',
        unsafe_allow_html=True,
    )

    tab_extract, tab_tech = st.tabs(["✨ Extraction Engine", "📊 Technical Dashboard"])

    with tab_extract:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        uploaded_files = st.file_uploader(
            "Drop images here (Multiple supported)",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

        if uploaded_files:
            st.write(f"📂 **{len(uploaded_files)}** files queued for isolation.")

            col_btn, _ = st.columns([1, 4])
            process_all = col_btn.button("✨ START EXTRACTION")

            if process_all:
                pipeline = load_pipeline(model_path, device, image_size)

                def apply_background(img_np: np.ndarray, mask_np: np.ndarray, bg_key: str) -> np.ndarray:
                    h, w = img_np.shape[:2]
                    bg_mode = bg_options[bg_key]
                    if bg_mode == "transparent":
                        return pipeline.create_rgba_cutout(img_np, mask_np)
                    elif bg_mode == "black":
                        return (img_np * mask_np[:, :, None]).astype(np.uint8)
                    elif bg_mode == "blur":
                        background = cv2.GaussianBlur(img_np, (21, 21), 0)
                    else:
                        if os.path.exists(bg_mode):
                            background = cv2.imread(bg_mode)
                            background = cv2.cvtColor(background, cv2.COLOR_BGR2RGB)
                            background = cv2.resize(background, (w, h))
                        else:
                            return (img_np * mask_np[:, :, None]).astype(np.uint8)

                    mask_3d = mask_np[:, :, None]
                    blended = (img_np * mask_3d + background * (1 - mask_3d)).astype(np.uint8)
                    return blended

                progress_bar = st.progress(0)
                status_text = st.empty()
                results_container = st.container()

                for i, uploaded_file in enumerate(uploaded_files):
                    start_time = time.time()
                    status_text.text(f"Processing: {uploaded_file.name}...")

                    try:
                        image = Image.open(uploaded_file).convert("RGB")
                        img_rgb = np.array(image)

                        _, soft_mask = pipeline.segment_array(
                            img_rgb,
                            custom_size=image_size,
                            refinement=refinement_intensity > 0,
                            refinement_intensity=refinement_intensity,
                        )

                        final_output = apply_background(img_rgb, soft_mask, selected_bg)
                        inf_time = time.time() - start_time

                        with results_container:
                            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                            st.markdown(f"#### 🏷️ Output: {uploaded_file.name}")
                            c1, c2, c3 = st.columns([1, 1, 0.5])

                            with c1:
                                st.image(image, caption="Original", use_container_width=True)
                            with c2:
                                st.image(
                                    final_output,
                                    caption=f"Result ({selected_bg})",
                                    use_container_width=True,
                                )
                            with c3:
                                st.markdown(
                                    f"""
                                    <div class="metric-box">
                                        <span class="metric-value">⏱️ {inf_time:.2f}s</span>
                                        <span class="metric-label">Inference</span>
                                    </div>
                                """,
                                    unsafe_allow_html=True,
                                )

                                st.markdown("<br>", unsafe_allow_html=True)

                                if final_output.shape[2] == 4:
                                    encoded = cv2.imencode(
                                        ".png", cv2.cvtColor(final_output, cv2.COLOR_RGBA2BGRA)
                                    )[1].tobytes()
                                else:
                                    encoded = cv2.imencode(
                                        ".png", cv2.cvtColor(final_output, cv2.COLOR_RGB2BGR)
                                    )[1].tobytes()

                                stem = os.path.splitext(uploaded_file.name)[0]
                                st.download_button(
                                    label="Download PNG",
                                    data=encoded,
                                    file_name=f"visionextract_{stem}.png",
                                    mime="image/png",
                                    key=f"dl_{i}",
                                    use_container_width=True,
                                )
                            st.markdown("</div>", unsafe_allow_html=True)
                    except Exception as e:
                        st.error(f"Error on {uploaded_file.name}: {e}")

                    progress_bar.progress((i + 1) / len(uploaded_files))

                status_text.success("🎉 Batch Processing Complete!")

    with tab_tech:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("### 📊 Recorded Checkpoint Validation Metrics (`best_model.pth`)")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Validation IoU", "0.6299", "Epoch 107")
        m2.metric("Validation Loss", "0.5219", "BCE + Dice")
        m3.metric("Base Resolution", f"{image_size}px", "Aspect-Ratio Aware")
        m4.metric("Output Format", "RGBA (4-Ch)", "Guided Filter Matting")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("### 🏗️ Architecture Overview")
        st.info(
            "**Encoder:** ResNet34\n\n"
            "**Decoder:** Symmetric UNet with skip-connections and Bilinear Upsampling.\n\n"
            "**Pipeline:** Aspect-Ratio Aware Inference with Guided Filter Edge Refinement and 4-channel RGBA Alpha Matting."
        )
        st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
