"""
DDPM Art Generator — Streamlit App
Denoising Diffusion Probabilistic Model trained on WikiArt
"""

import streamlit as st
import torch
import torch.nn as nn
import math
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms
from io import BytesIO

# ─────────────────────────────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DDPM Art Generator",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────
# Custom CSS for premium look
# ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.main-header {
    text-align: center;
    padding: 1.5rem 0 0.5rem 0;
}
.main-header h1 {
    font-size: 2.8rem;
    font-weight: 700;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.2rem;
}
.main-header p {
    color: #94a3b8;
    font-size: 1.05rem;
    font-weight: 400;
}

.metric-card {
    background: linear-gradient(135deg, #1e1b4b 0%, #312e81 100%);
    border-radius: 16px;
    padding: 1.5rem;
    text-align: center;
    border: 1px solid rgba(139, 92, 246, 0.3);
    box-shadow: 0 4px 24px rgba(0, 0, 0, 0.15);
}
.metric-card h3 {
    color: #c4b5fd;
    font-size: 0.85rem;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-bottom: 0.5rem;
    font-weight: 500;
}
.metric-card .value {
    color: #f1f5f9;
    font-size: 2rem;
    font-weight: 700;
}
.metric-card .unit {
    color: #a78bfa;
    font-size: 0.9rem;
    font-weight: 400;
}

.step-label {
    text-align: center;
    color: #a78bfa;
    font-weight: 600;
    font-size: 0.9rem;
    margin-top: 0.5rem;
}

.info-box {
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    border-left: 4px solid #8b5cf6;
    margin: 1rem 0;
    color: #cbd5e1;
    font-size: 0.92rem;
    line-height: 1.6;
}

div[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f0c29 0%, #1a1145 50%, #24243e 100%);
}
div[data-testid="stSidebar"] .stMarkdown p,
div[data-testid="stSidebar"] .stMarkdown h1,
div[data-testid="stSidebar"] .stMarkdown h2,
div[data-testid="stSidebar"] .stMarkdown h3 {
    color: #e2e8f0;
}

.stButton > button {
    background: linear-gradient(135deg, #7c3aed 0%, #6d28d9 100%);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 0.65rem 2rem;
    font-weight: 600;
    font-size: 1rem;
    transition: all 0.3s ease;
    width: 100%;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #8b5cf6 0%, #7c3aed 100%);
    box-shadow: 0 8px 25px rgba(124, 58, 237, 0.4);
    transform: translateY(-1px);
}

.footer {
    text-align: center;
    padding: 2rem 0 1rem 0;
    color: #64748b;
    font-size: 0.82rem;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────
# Model Architecture (exact copy from notebook)
# ─────────────────────────────────────────────────────────────────────
class TimeEmbedding(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.emb_dim = emb_dim
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.SiLU(),
        )

    def forward(self, t):
        half_dim = self.emb_dim // 2
        emb = torch.exp(
            torch.arange(half_dim, dtype=torch.float32)
            * -(math.log(10000) / (half_dim - 1))
        ).to(t.device)
        emb = t[:, None].float() * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        return self.mlp(emb)


class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim):
        super().__init__()
        groups_in = min(8, in_ch) if in_ch % min(8, in_ch) == 0 else 1
        groups_out = min(8, out_ch) if out_ch % min(8, out_ch) == 0 else 1

        self.norm1 = nn.GroupNorm(groups_in, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time_mlp = nn.Linear(time_dim, out_ch)
        self.norm2 = nn.GroupNorm(groups_out, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.shortcut = (
            nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        )
        self.act = nn.SiLU()

    def forward(self, x, t_emb):
        h = self.act(self.norm1(x))
        h = self.conv1(h)
        h = h + self.time_mlp(self.act(t_emb))[:, :, None, None]
        h = self.act(self.norm2(h))
        h = self.conv2(h)
        return h + self.shortcut(x)


class Downsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return self.conv(self.up(x))


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.time_emb_dim = 256
        self.time_mlp = TimeEmbedding(self.time_emb_dim)

        # Encoder
        self.enc1 = ResidualBlock(3, 64, self.time_emb_dim)
        self.down1 = Downsample(64)
        self.enc2 = ResidualBlock(64, 128, self.time_emb_dim)
        self.down2 = Downsample(128)
        self.enc3 = ResidualBlock(128, 256, self.time_emb_dim)
        self.down3 = Downsample(256)

        # Bottleneck
        self.bot = ResidualBlock(256, 256, self.time_emb_dim)

        # Decoder
        self.up3 = Upsample(256)
        self.dec3 = ResidualBlock(256 + 256, 128, self.time_emb_dim)
        self.up2 = Upsample(128)
        self.dec2 = ResidualBlock(128 + 128, 64, self.time_emb_dim)
        self.up1 = Upsample(64)
        self.dec1 = ResidualBlock(64 + 64, 64, self.time_emb_dim)

        # Output
        self.out_norm = nn.GroupNorm(8, 64)
        self.out_conv = nn.Conv2d(64, 3, 1)

    def forward(self, x, t):
        t_emb = self.time_mlp(t)

        e1 = self.enc1(x, t_emb)
        e2 = self.enc2(self.down1(e1), t_emb)
        e3 = self.enc3(self.down2(e2), t_emb)

        b = self.bot(self.down3(e3), t_emb)

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1), t_emb)
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1), t_emb)
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1), t_emb)

        return self.out_conv(nn.functional.silu(self.out_norm(d1)))


# ─────────────────────────────────────────────────────────────────────
# Noise Schedule & Sampling Utilities
# ─────────────────────────────────────────────────────────────────────
T = 200
DEVICE = torch.device("cpu")  # Streamlit Cloud = CPU only

betas = torch.linspace(1e-4, 0.02, T).to(DEVICE)
alphas = 1.0 - betas
alpha_hat = torch.cumprod(alphas, dim=0)
sqrt_alpha_hat = torch.sqrt(alpha_hat)
sqrt_one_minus_alpha_hat = torch.sqrt(1 - alpha_hat)
sqrt_recip_alpha = torch.sqrt(1.0 / alphas)
alpha_hat_prev = torch.cat([torch.tensor([1.0]).to(DEVICE), alpha_hat[:-1]])
posterior_variance = betas * (1.0 - alpha_hat_prev) / (1.0 - alpha_hat)


def add_noise(x, t):
    noise = torch.randn_like(x)
    sa = sqrt_alpha_hat[t][:, None, None, None]
    s1a = sqrt_one_minus_alpha_hat[t][:, None, None, None]
    return sa * x + s1a * noise, noise


@torch.no_grad()
def reverse_step(model, x, t_index):
    t_batch = torch.full((x.shape[0],), t_index, device=DEVICE, dtype=torch.long)
    noise_pred = model(x, t_batch)

    coef1 = sqrt_recip_alpha[t_index]
    coef2 = betas[t_index] / sqrt_one_minus_alpha_hat[t_index]
    mean = coef1 * (x - coef2 * noise_pred)

    if t_index > 0:
        noise = torch.randn_like(x)
        std = torch.sqrt(posterior_variance[t_index])
        x_prev = mean + std * noise
    else:
        x_prev = mean
    return x_prev


@torch.no_grad()
def sample_images(model, n_images=4, progress_bar=None):
    model.eval()
    x = torch.randn(n_images, 3, 128, 128).to(DEVICE)
    intermediates = []
    capture_steps = set([T - 1, 150, 100, 50, 25, 0])

    for t_index in reversed(range(T)):
        x = reverse_step(model, x, t_index)
        if t_index in capture_steps:
            intermediates.append((t_index, x.clone().cpu()))
        if progress_bar is not None:
            progress_bar.progress((T - t_index) / T)

    return x.cpu(), intermediates


@torch.no_grad()
def reconstruct_image(model, x_noised, t_start, progress_bar=None):
    model.eval()
    x = x_noised.clone()
    intermediates = []
    capture_steps = set([t_start - 1, 150, 100, 50, 25, 0])

    for t_index in reversed(range(t_start)):
        x = reverse_step(model, x, t_index)
        if t_index in capture_steps:
            intermediates.append((t_index, x.clone().cpu()))
        if progress_bar is not None:
            progress_bar.progress((t_start - t_index) / t_start)

    return x.cpu(), intermediates


def tensor_to_numpy(t):
    return ((t * 0.5 + 0.5).clamp(0, 1).permute(1, 2, 0).cpu().numpy())


def tensor_to_pil(t):
    arr = (tensor_to_numpy(t) * 255).astype(np.uint8)
    return Image.fromarray(arr)


# ─────────────────────────────────────────────────────────────────────
# Load Model (cached so it only loads once)
# ─────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    model = UNet()
    state = torch.load("ddpm_model.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


# ─────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎨 DDPM Art Generator")
    st.markdown("---")

    mode = st.radio(
        "**Mode**",
        ["🖼️ Generate from Noise", "🔄 Reconstruct Image"],
        index=0,
    )

    st.markdown("---")

    if "Generate" in mode:
        n_images = st.slider("Number of images", 1, 8, 4)
    else:
        noise_level = st.slider(
            "Noise level (timestep)",
            min_value=20,
            max_value=T - 1,
            value=150,
            help="Higher = more noise added before reconstruction",
        )

    st.markdown("---")
    st.markdown(
        """
        <div style="color:#94a3b8; font-size:0.82rem; line-height:1.5;">
        <b>Model:</b> U-Net (~5M params)<br>
        <b>Trained on:</b> WikiArt (5 000 images)<br>
        <b>Resolution:</b> 128 × 128<br>
        <b>Timesteps:</b> 200<br>
        <b>Framework:</b> PyTorch + DDPM
        </div>
        """,
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="main-header">
        <h1>🎨 DDPM Art Generator</h1>
        <p>Denoising Diffusion Probabilistic Model · Trained on WikiArt</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Load model
with st.spinner("⏳ Loading DDPM model..."):
    model = load_model()

st.success("✅ Model loaded successfully!", icon="🚀")

# ─────────────────────────────────────────────────────────────────────
# Mode 1: Generate from Noise
# ─────────────────────────────────────────────────────────────────────
if "Generate" in mode:

    st.markdown(
        '<div class="info-box">'
        "💡 <b>Generate from Noise</b> — The model starts with pure Gaussian noise "
        "and iteratively denoises it over 200 steps to produce an art-style image."
        "</div>",
        unsafe_allow_html=True,
    )

    if st.button("🎲  Generate Images", use_container_width=True):
        progress = st.progress(0, text="Generating…")
        generated, intermediates = sample_images(model, n_images=n_images, progress_bar=progress)
        progress.empty()

        # ── Show generated images ────────────────────────────────
        st.markdown("### ✨ Generated Images")
        cols = st.columns(min(n_images, 4))
        for i, col in enumerate(cols[: n_images]):
            with col:
                pil = tensor_to_pil(generated[i])
                st.image(pil, caption=f"Image {i + 1}", use_container_width=True)

        # Extra row if > 4
        if n_images > 4:
            cols2 = st.columns(min(n_images - 4, 4))
            for i, col in enumerate(cols2):
                with col:
                    pil = tensor_to_pil(generated[i + 4])
                    st.image(pil, caption=f"Image {i + 5}", use_container_width=True)

        # ── Reverse diffusion steps ──────────────────────────────
        st.markdown("### 🔄 Reverse Diffusion Process (Image 1)")
        sorted_steps = sorted(intermediates, key=lambda x: x[0], reverse=True)
        step_cols = st.columns(len(sorted_steps))
        for col, (step, imgs) in zip(step_cols, sorted_steps):
            with col:
                pil = tensor_to_pil(imgs[0])
                st.image(pil, use_container_width=True)
                st.markdown(f'<p class="step-label">t = {step}</p>', unsafe_allow_html=True)

        # ── Download ─────────────────────────────────────────────
        st.markdown("### 💾 Download")
        dl_cols = st.columns(min(n_images, 4))
        for i, col in enumerate(dl_cols[:n_images]):
            with col:
                buf = BytesIO()
                tensor_to_pil(generated[i]).save(buf, format="PNG")
                st.download_button(
                    f"Image {i + 1}",
                    buf.getvalue(),
                    file_name=f"ddpm_generated_{i + 1}.png",
                    mime="image/png",
                    use_container_width=True,
                )


# ─────────────────────────────────────────────────────────────────────
# Mode 2: Reconstruct Image
# ─────────────────────────────────────────────────────────────────────
else:
    st.markdown(
        '<div class="info-box">'
        "💡 <b>Reconstruct Image</b> — Upload an image, add noise at a chosen level, "
        "then watch the DDPM denoise it back. PSNR & SSIM scores measure quality."
        "</div>",
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader(
        "Upload an image (JPG / PNG)", type=["jpg", "jpeg", "png"]
    )

    if uploaded is not None:
        # Preprocess
        pil_img = Image.open(uploaded).convert("RGB")
        transform = transforms.Compose(
            [
                transforms.Resize((128, 128)),
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ]
        )
        img_tensor = transform(pil_img).unsqueeze(0).to(DEVICE)

        # Show original
        col_orig, col_noised = st.columns(2)
        with col_orig:
            st.image(pil_img.resize((256, 256)), caption="Original (resized to 128²)")

        # Noise it
        t_tensor = torch.full((1,), noise_level, device=DEVICE, dtype=torch.long)
        x_noised, _ = add_noise(img_tensor, t_tensor)

        with col_noised:
            st.image(
                tensor_to_pil(x_noised[0]),
                caption=f"Noised (t = {noise_level})",
                use_container_width=True,
            )

        if st.button("🔄  Reconstruct", use_container_width=True):
            progress = st.progress(0, text="Reconstructing…")
            reconstructed, intermediates = reconstruct_image(
                model, x_noised, noise_level, progress_bar=progress
            )
            progress.empty()

            target_np = tensor_to_numpy(img_tensor[0])
            recon_np = tensor_to_numpy(reconstructed[0])

            # ── PSNR & SSIM ──────────────────────────────────────
            try:
                from skimage.metrics import (
                    peak_signal_noise_ratio as psnr_fn,
                    structural_similarity as ssim_fn,
                )

                psnr_val = psnr_fn(target_np, recon_np, data_range=1.0)
                ssim_val = ssim_fn(
                    target_np, recon_np, data_range=1.0, channel_axis=2
                )
            except ImportError:
                psnr_val = None
                ssim_val = None

            # ── Metric cards ─────────────────────────────────────
            if psnr_val is not None:
                m1, m2 = st.columns(2)
                with m1:
                    st.markdown(
                        f"""
                        <div class="metric-card">
                            <h3>PSNR</h3>
                            <span class="value">{psnr_val:.2f}</span>
                            <span class="unit"> dB</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with m2:
                    st.markdown(
                        f"""
                        <div class="metric-card">
                            <h3>SSIM</h3>
                            <span class="value">{ssim_val:.4f}</span>
                            <span class="unit"> / 1.0</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                st.markdown("")

            # ── Side by side ─────────────────────────────────────
            st.markdown("### 🔍 Comparison")
            c1, c2, c3 = st.columns(3)
            with c1:
                st.image(tensor_to_pil(img_tensor[0]), caption="Original", use_container_width=True)
            with c2:
                st.image(tensor_to_pil(x_noised[0]), caption=f"Noised (t={noise_level})", use_container_width=True)
            with c3:
                st.image(tensor_to_pil(reconstructed[0]), caption="Reconstructed", use_container_width=True)

            # ── Intermediate steps ───────────────────────────────
            if intermediates:
                st.markdown("### 🔄 Denoising Steps")
                sorted_steps = sorted(intermediates, key=lambda x: x[0], reverse=True)
                step_cols = st.columns(len(sorted_steps))
                for col, (step, imgs) in zip(step_cols, sorted_steps):
                    with col:
                        st.image(tensor_to_pil(imgs[0]), use_container_width=True)
                        st.markdown(
                            f'<p class="step-label">t = {step}</p>',
                            unsafe_allow_html=True,
                        )

            # ── Download reconstructed ───────────────────────────
            buf = BytesIO()
            tensor_to_pil(reconstructed[0]).save(buf, format="PNG")
            st.download_button(
                "💾 Download Reconstructed Image",
                buf.getvalue(),
                file_name="ddpm_reconstructed.png",
                mime="image/png",
                use_container_width=True,
            )


# ─────────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    """
    <div class="footer">
        Built with ❤️ using <b>PyTorch</b> & <b>Streamlit</b> · 
        DDPM trained on <b>WikiArt</b> dataset
    </div>
    """,
    unsafe_allow_html=True,
)
