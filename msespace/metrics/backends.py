"""Local metric backends, loaded lazily; deterministic mocks are for tests only."""
from __future__ import annotations
import abc
import hashlib
import importlib
import os
from pathlib import Path
import numpy as np

def _metric_ckpt_root() -> Path:
    # 中文注释：所有本地权重默认统一放在 checkpoints 下；
    # 也可以用 MSESPACE_CKPT_ROOT 覆盖，方便迁移到别的机器。
    return Path(
        os.environ.get(
            "MSESPACE_CKPT_ROOT",
            str(Path(__file__).resolve().parents[2] / "checkpoints"),
        )
    )

def _metric_ckpt_path(*parts: str) -> Path:
    # 中文注释：拼出某个后端的本地权重路径，例如 ckpt/sam3/sam3.pt。
    return _metric_ckpt_root().joinpath(*parts)

class DinoBackend(abc.ABC):
    # 中文注释：DINO 后端输出视觉 embedding，用于 source/edit 保持性比较。
    @abc.abstractmethod
    def embed_frames(self, frames: np.ndarray) -> np.ndarray:
        """frames: [T,H,W,3] uint8.  Returns [T,D] L2-normalized."""

    def similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """a, b: [D] vectors.  Returns cosine similarity in [-1,1]."""
        a = a / (np.linalg.norm(a) + 1e-8)
        b = b / (np.linalg.norm(b) + 1e-8)
        return float(np.dot(a, b))

class VlmBackend(abc.ABC):
    # 中文注释：VLM 后端是统一裁判接口：yes/no 给兼容接口 用，
    # rate_image_pair 给 EE_v3 用，rate_pair 给 CSEP_v3 用。
    @abc.abstractmethod
    def yes_no(self, frames: np.ndarray, question: str) -> bool:
        """frames: [T,H,W,3] uint8.  Returns binary True/False."""

    def rate(self, frames: np.ndarray, prompt: str, max_score: int = 5) -> float | None:
        """Return continuous rating in [0, 1] (= score / max_score).

        Default impl raises NotImplementedError; concrete backends override.
        Returns None on parse failure.
        """
        raise NotImplementedError("rate not implemented")

    def rate_pair(
        self,
        frames_a: np.ndarray,
        frames_b: np.ndarray,
        prompt: str,
        max_score: int = 5,
    ) -> float | None:
        """Show two frame sets, return continuous rating [0, 1].
        Used for source-vs-edit comparison and cross-shot consistency."""
        raise NotImplementedError("rate_pair not implemented")

    def rate_image_pair(
        self,
        frame_a: np.ndarray,
        frame_b: np.ndarray,
        prompt: str,
        max_score: int = 5,
    ) -> float | None:
        """Show one source/edit image pair, return continuous rating [0, 1]."""
        return self.rate_pair(frame_a[None, ...], frame_b[None, ...], prompt, max_score=max_score)

    def rate_image_pairs(
        self,
        pairs: list[tuple[np.ndarray, np.ndarray]],
        prompt: str,
        max_score: int = 5,
    ) -> list[float | None]:
        """Rate several source/edit image pairs.

        Backends may override this to batch multiple pairs into one local generation.
        The compatibility implementation performs the calls serially.
        """
        return [
            self.rate_image_pair(a, b, prompt, max_score=max_score)
            for a, b in pairs
        ]

def _hash_to_unit(*items) -> float:
    h = hashlib.md5(repr(items).encode()).digest()
    return int.from_bytes(h[:4], "big") / 0xFFFFFFFF

def _hash_to_vec(*items, dim: int = 384) -> np.ndarray:
    seed = int.from_bytes(hashlib.md5(repr(items).encode()).digest()[:4], "big")
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    v /= np.linalg.norm(v) + 1e-8
    return v

class MockDino(DinoBackend):
    def embed_frames(self, frames):
        T = len(frames)
        return np.stack([_hash_to_vec(("dino", i, frames[i].mean())) for i in range(T)])

class MockVlm(VlmBackend):
    """Hash-based deterministic yes/no.  Threshold 0.5."""
    def yes_no(self, frames, question):
        return _hash_to_unit((frames.shape, frames.mean(), question)) > 0.5

    def rate(self, frames, prompt, max_score=5):
        return float(_hash_to_unit((frames.shape, frames.mean(), prompt, "rate")))

    def rate_pair(self, frames_a, frames_b, prompt, max_score=5):
        return float(_hash_to_unit((frames_a.shape, frames_a.mean(),
                                    frames_b.shape, frames_b.mean(), prompt, "rate_pair")))

    def rate_image_pair(self, frame_a, frame_b, prompt, max_score=5):
        return float(_hash_to_unit((frame_a.shape, frame_a.mean(),
                                    frame_b.shape, frame_b.mean(), prompt, "rate_image_pair")))

def _make_real_dino(name: str = "dinov2_vits14"):
    """Load the specified local DINOv2 checkpoint with timm at 518px."""
    import torch
    import os
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Map our short names → timm names + Meta CDN URLs
    # 中文注释：v2s/v2b 只是 预处理阶段 暴露的短名，这里映射到真实 DINOv2 模型。
    name_to_timm = {
        "dinov2_vits14": "vit_small_patch14_dinov2.lvd142m",
        "dinov2_vitb14": "vit_base_patch14_dinov2.lvd142m",
    }
    name_to_url = {
        "dinov2_vits14": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth",
        "dinov2_vitb14": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth",
    }
    local_path_default = {
        "dinov2_vits14": str(_metric_ckpt_path("dinov2", "dinov2_vits14.pth")),
        "dinov2_vitb14": str(_metric_ckpt_path("dinov2", "dinov2_vitb14.pth")),
    }

    import timm
    timm_name = name_to_timm[name]
    local_path = os.environ.get("DINOV2_LOCAL_PATH", local_path_default[name])
    if not Path(local_path).is_file():
        raise FileNotFoundError(
            f"DINOv2 weights missing: {local_path}; download from {name_to_url[name]}"
        )
    model = timm.create_model(timm_name, pretrained=False, num_classes=0)
    state = torch.load(local_path, map_location="cpu", weights_only=True)
    incompatible = model.load_state_dict(state, strict=False)
    unexpected = set(incompatible.unexpected_keys) - {"mask_token"}
    if incompatible.missing_keys or unexpected:
        raise RuntimeError(f"Incompatible DINOv2 weights: {incompatible}")
    model.to(device).eval()

    class _RealDino(DinoBackend):
        @torch.no_grad()
        def embed_frames(self, frames):
            from torchvision import transforms as T
            # DINOv2 timm models expect 518×518 (matches lvd142m pretrain)
            input_size = 518
            tfm = T.Compose([T.ToPILImage(), T.Resize(input_size), T.CenterCrop(input_size),
                             T.ToTensor(),
                             T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
            x = torch.stack([tfm(f) for f in frames]).to(device)
            f = model(x)
            return (f / f.norm(dim=-1, keepdim=True)).cpu().numpy()

    return _RealDino()

def get_dino(kind: str = "mock"):
    if kind == "mock": return MockDino()
    if kind == "v2s":  return _make_real_dino("dinov2_vits14")
    if kind == "v2b":  return _make_real_dino("dinov2_vitb14")
    raise ValueError(kind)

def _make_pyiqa_psq(device: str | None = None):
    """Returns a callable (frames_uint8 [T,H,W,3]) -> (musiq_0_100, laion_1_10).

    Loads MUSIQ (KonIQ-trained) + LAION-Aes once, batches all frames in a
    single forward pass per shot. ~50ms/frame on a single A100.
    """
    import torch
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    # 中文注释：pyiqa 可能间接用 torch hub/CLIP 下载权重，这里统一指向本地 ckpt 根目录。
    torch.hub.set_dir(
        os.environ.get("MSESPACE_TORCH_HUB_DIR", str(_metric_ckpt_root()))
    )
    import pyiqa
    try:
        import clip as _clip
        raw_load = _clip.load
        if not getattr(raw_load, "_msespace_ckpt_wrapped", False):
            def _load_with_ckpt_root(name, device="cpu", jit=False, download_root=None):
                return raw_load(
                    name,
                    device=device,
                    jit=jit,
                    download_root=download_root or str(_metric_ckpt_path("clip")),
                )

            _load_with_ckpt_root._msespace_ckpt_wrapped = True
            _clip.load = _load_with_ckpt_root
    except ImportError:
        pass
    musiq = pyiqa.create_metric("musiq", device=device)
    laion = pyiqa.create_metric("laion_aes", device=device)
    for m in (musiq, laion):
        m.eval()

    @torch.no_grad()
    def _score(frames: np.ndarray) -> tuple[float, float]:
        # 中文注释：对一个 shot 内所有帧分别算 MUSIQ/LAION-Aes，再取均值作为 shot 质量。
        if len(frames) == 0:
            return 0.0, 0.0
        x = torch.from_numpy(frames).permute(0, 3, 1, 2).float().to(device) / 255.0
        m_scores = musiq(x).flatten().tolist()
        l_scores = laion(x).flatten().tolist()
        # Clip each frame before averaging, as specified by the PSQ protocol.
        return float(np.mean(np.clip(m_scores, 0, 100))), float(np.mean(np.clip(l_scores, 0, 10)))

    return _score

def get_psq(kind: str = "mock"):
    """PSQ backend: callable frames -> (musiq_0_100, laion_1_10)."""
    if kind == "mock":
        _psq_mod = importlib.import_module("msespace.metrics.psq")
        return _psq_mod._mock_quality
    if kind == "pyiqa":
        return _make_pyiqa_psq()
    raise ValueError(f"PSQ backend {kind!r} unknown")

def _make_sam3_mask(ckpt_path: str | None = None,
                    score_threshold: float = 0.3,
                    device: str | None = None):
    """Returns a callable (frames_uint8 [T,H,W,3], phrase: str) -> mask [T,H,W] uint8.

    Runs SAM-3 on each frame with the text phrase. If multiple instances are
    detected, takes the union (any-instance mask). If no detection above
    threshold, returns all-zeros mask for that frame.

    SAM-3 takes ~0.7s/frame at 720p, so we expect ~5s per shot (6 frames).
    """
    import torch
    from PIL import Image
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    if ckpt_path is None:
        # 中文注释：SAM3 权重默认就是 checkpoints/sam3/sam3.pt。
        ckpt_path = os.environ.get(
            "SAM3_CKPT",
            str(_metric_ckpt_path("sam3", "sam3.pt")),
        )
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if str(device) != "cuda":
        raise RuntimeError(
            "SAM-3 image backend requires CUDA in the installed sam3 package; "
            "run with a visible GPU or use --backend_mask none."
        )
    if not Path(ckpt_path).is_file():
        raise FileNotFoundError(f"SAM3 weights missing: {ckpt_path}; run scripts/download_checkpoints.py")
    # The installed SAM3 package resolves its own bundled tokenizer vocabulary.
    model = build_sam3_image_model(
        checkpoint_path=ckpt_path,
        device=device,
        load_from_HF=False,
    ).eval()
    processor = Sam3Processor(model, device=device)

    @torch.no_grad()
    def _mask(frames: np.ndarray, phrase: str) -> np.ndarray:
        # 中文注释：输入可以是一帧或多帧；预处理阶段 当前用 source shot 的中间帧做 anchor。
        T, H, W = frames.shape[:3]
        out = np.zeros((T, H, W), dtype=np.uint8)
        for i in range(T):
            img = Image.fromarray(frames[i])
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                state = processor.set_image(img)
                res = processor.set_text_prompt(state=state, prompt=phrase)
            masks = res.get("masks")
            scores = res.get("scores")
            if masks is None or len(masks) == 0:
                continue
            # Filter by score threshold
            # 中文注释：低置信度 mask 不用；没有可用 mask 时该帧保持全 0。
            if hasattr(scores, "detach"):
                sc = scores.detach().float().cpu().numpy()
            else:
                sc = np.asarray(scores, dtype=np.float32)
            keep = sc >= score_threshold
            if not keep.any():
                continue
            # masks shape: (N, 1, H, W) or (N, H, W); take union
            # 中文注释：如果检测到多个实例，取并集，表示“目标区域整体”。
            if hasattr(masks, "detach"):
                ms = masks.detach().cpu().numpy()
            else:
                ms = np.asarray(masks)
            ms = ms.squeeze(1) if ms.ndim == 4 else ms
            union = ms[keep].astype(bool).any(axis=0).astype(np.uint8)
            if union.shape != (H, W):
                import cv2
                union = cv2.resize(union, (W, H), interpolation=cv2.INTER_NEAREST)
            out[i] = union
        return out

    return _mask

def get_mask(kind: str = "none"):
    """Mask backend: callable (frames, phrase) -> mask, or None."""
    if kind == "none":
        return None
    if kind == "sam3":
        return _make_sam3_mask()
    raise ValueError(f"Mask backend {kind!r} unknown")


def get_vlm(kind: str = "qwen35", **kwargs):
    """Load the local Qwen3.5 judge, or a mock for smoke tests."""
    if kind == "mock":
        return MockVlm()
    if kind == "qwen35":
        from .qwen35 import make_qwen35_vlm
        return make_qwen35_vlm(**kwargs)
    raise ValueError(f"Unknown VLM backend {kind!r}; choose qwen35 or mock")
