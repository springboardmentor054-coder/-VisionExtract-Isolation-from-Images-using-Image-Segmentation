import os
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_ROOT = PROJECT_ROOT / ".cache"
os.makedirs(CACHE_ROOT / "torch", exist_ok=True)
os.makedirs(CACHE_ROOT / "matplotlib", exist_ok=True)
os.makedirs(CACHE_ROOT / "ultralytics", exist_ok=True)
os.environ.setdefault("TORCH_HOME", str(CACHE_ROOT / "torch"))
os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_ROOT / "matplotlib"))
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("YOLO_CONFIG_DIR", str(CACHE_ROOT / "ultralytics"))


class Settings(BaseSettings):
    app_name: str = "VisionExtract — Autonomous Product Content & Catalog Intelligence Platform"
    app_version: str = "2.0.0"
    debug: bool = False

    cors_allow_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "http://localhost:3000",
    ]
    max_upload_size_bytes: int = 500 * 1024 * 1024  # 500 MB upload limit
    max_active_queued_jobs: int = 0  # 0 = unlimited; set >0 in public demos (e.g. 5)
    max_allowed_sampled_frames: int = 500  # Cap sampled frames per job (e.g. 24 on public CPU demos)
    allowed_video_extensions: tuple[str, ...] = (".mp4", ".mov", ".avi", ".mkv")
    api_auth_token: Optional[str] = None  # VISIONEXTRACT_API_AUTH_TOKEN: protects all mutating endpoints
    review_api_token: Optional[str] = None  # Legacy/alias reviewer token header support
    session_secret: Optional[str] = None  # HMAC key for HttpOnly session cookies
    cookie_secure: Optional[bool] = None  # Override Secure flag on cookies (None -> auto public_deployment_mode)
    hf_model_repo: Optional[str] = None  # Optional Hugging Face model repo ID for weight downloads
    public_deployment_mode: bool = False  # Fail closed on startup if True without token configured
    protect_exports_and_assets: bool = True  # Gate /exports/* and /assets/{id}/file when auth token is set

    @property
    def configured_token(self) -> str:
        return (self.api_auth_token or self.review_api_token or "").strip()

    @property
    def auth_is_enforced(self) -> bool:
        return bool(self.configured_token or self.public_deployment_mode)

    agent_mode: str = "policy"  # "policy" (default deterministic) | "ollama" | "openai_compat"
    agent_llm_model: str = "qwen2.5:3b"
    agent_ollama_base_url: str = "http://127.0.0.1:11434"
    agent_openai_base_url: str = "http://127.0.0.1:11434/v1"
    agent_openai_api_key: Optional[str] = None
    agent_provider_timeout_sec: float = 30.0
    agent_max_steps_per_product: int = 6
    agent_max_tool_calls_per_product: int = 6
    agent_max_retries_per_tool: int = 2
    agent_product_timeout_sec: float = 45.0
    worker_poll_interval_sec: float = 0.5

    project_root: Path = PROJECT_ROOT
    storage_dir: Path = PROJECT_ROOT / "storage"
    checkpoints_dir: Path = PROJECT_ROOT / "checkpoints"
    outputs_dir: Path = PROJECT_ROOT / "outputs"

    database_url: str = f"sqlite:///{(PROJECT_ROOT / 'storage' / 'visionextract.db').as_posix()}"

    resnet_unet_checkpoint: Path = PROJECT_ROOT / "checkpoints" / "best_model.pth"
    resnet_unet_recorded_val_iou: float = 0.6299
    resnet_unet_default_size: int = 256

    yolo_seg_checkpoint: Path = PROJECT_ROOT / "checkpoints" / "yolo11s-seg.pt"
    retail_detector_checkpoint: Path = (
        PROJECT_ROOT / "checkpoints" / "experiments" / "retail_detection_v2" / "mC_3000.pt"
    )
    retail_seg_checkpoint: Path = (
        PROJECT_ROOT / "checkpoints" / "experiments" / "retail_segmentation_v2" / "mC_3000.pt"
    )
    sam2_checkpoint: Path = PROJECT_ROOT / "checkpoints" / "sam2.1_b.pt"
    enable_sam2_refinement: bool = True
    openvocab_checkpoint: Path = PROJECT_ROOT / "checkpoints" / "yoloe-11s-seg.pt"
    openvocab_pe_cache: Path = PROJECT_ROOT / "checkpoints" / "yoloe_targeted_fallback_pe.pt"
    enable_openvocab_fallback: bool = True
    openvocab_conf_threshold: float = 0.25
    enable_v3_reconciliation: bool = True
    enable_clip_visual_recognition: bool = True
    clip_cache_dir: Path = PROJECT_ROOT / "checkpoints" / "clip"
    clip_model_name: str = "ViT-B/32"
    clip_device: str = "cpu"  # "cpu" (default, 0 MB extra GPU VRAM) | "cuda"
    clip_min_similarity: float = 0.30
    clip_min_margin: float = 0.015
    yolo_tracker_config: str = str(Path(__file__).resolve().parent / "botsort_sparse.yaml")
    detector_mode: str = "coco_seg"  # "coco_seg" (default) | "retail_detector" | "hybrid_detector_segmenter" | "retail_seg"
    yolo_default_conf: float = 0.20
    yolo_default_iou: float = 0.55
    default_max_sampled_frames: int = 24
    frame_cache_max_mb: float = 256.0

    model_config = SettingsConfigDict(
        env_prefix="VISIONEXTRACT_",
        env_file=".env",
        extra="ignore",
    )

    def ensure_directories(self) -> None:
        for subdir in (
            self.storage_dir,
            self.storage_dir / "videos",
            self.storage_dir / "frames",
            self.storage_dir / "crops",
            self.storage_dir / "cutouts_rgba",
            self.storage_dir / "masks",
            self.storage_dir / "verifications",
            self.storage_dir / "exports",
            self.outputs_dir / "verification",
            self.project_root / ".cache" / "easyocr" / "user_network",
        ):
            subdir.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_directories()
