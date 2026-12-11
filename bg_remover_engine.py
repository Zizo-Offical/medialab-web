from pathlib import Path
from PIL import Image, ImageOps

try:
    import cv2
    import numpy as np

    _CV2_AVAILABLE = True
except Exception:
    _CV2_AVAILABLE = False

try:
    from rembg import new_session, remove as rembg_remove

    _REMBG_AVAILABLE = True
except Exception:
    _REMBG_AVAILABLE = False


class LightBackgroundRemover:
    """Lightweight background remover with rembg + cleanup of stray islands and semi-transparent halos."""

    def __init__(self, model_name: str = "u2netp"):
        self.model_name = (model_name or "u2netp").strip()
        self._session = None

    def _get_session(self):
        if not _REMBG_AVAILABLE:
            return None
        if self._session is None:
            try:
                self._session = new_session(self.model_name)
            except Exception:
                self._session = None
        return self._session

    def _clean_alpha(self, rgba_img: Image.Image) -> Image.Image:
        """Remove tiny disconnected specks and trim hazy semi-transparent edge halos."""
        if not _CV2_AVAILABLE:
            return rgba_img

        arr = np.array(rgba_img.convert("RGBA"))
        alpha = arr[:, :, 3].astype("float32")
        h, w = alpha.shape[:2]

        # 1. Remove tiny disconnected noise islands
        binary = (alpha > 40).astype("uint8")
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        if num_labels > 1:
            min_area = max(64, int(h * w * 0.004))
            island_mask = np.zeros_like(binary)
            for label_idx in range(1, num_labels):
                if stats[label_idx, cv2.CC_STAT_AREA] >= min_area:
                    island_mask[labels == label_idx] = 1
            alpha = np.where(island_mask == 1, alpha, 0.0)

        # 2. Trim soft hazy edge halos (e.g. smoke/cloud/bg bleed around hair)
        # Map alpha values below ~95 down to 0, and smoothly strengthen solid edges
        trimmed = np.clip((alpha - 95.0) / (210.0 - 95.0), 0.0, 1.0) * 255.0
        trimmed = cv2.GaussianBlur(trimmed.astype("uint8"), (3, 3), 0)

        arr[:, :, 3] = trimmed
        return Image.fromarray(arr, mode="RGBA")

    def _fallback_remove(self, img: Image.Image) -> Image.Image:
        rgba = img.convert("RGBA")
        if not _CV2_AVAILABLE:
            return rgba

        arr = np.array(rgba)
        rgb = arr[:, :, :3]
        h, w = rgb.shape[:2]

        mask = np.zeros((h, w), np.uint8)
        border = max(4, min(h, w) // 16)
        mask[:, :] = cv2.GC_PR_FGD
        mask[:border, :] = cv2.GC_BGD
        mask[-border:, :] = cv2.GC_BGD
        mask[:, :border] = cv2.GC_BGD
        mask[:, -border:] = cv2.GC_BGD

        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(rgb, mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
            fg_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype("uint8")
            fg_mask = cv2.GaussianBlur(fg_mask, (3, 3), 0)
            arr[:, :, 3] = fg_mask
            return Image.fromarray(arr, mode="RGBA")
        except Exception:
            return rgba

    def remove_background(self, input_path: str, output_path: str, model_name: str | None = None) -> dict:
        if model_name and model_name.strip() and model_name.strip() != self.model_name:
            self.model_name = model_name.strip()
            self._session = None

        in_file = Path(input_path)
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)

        with Image.open(in_file) as raw_img:
            oriented = ImageOps.exif_transpose(raw_img)
            orig_w, orig_h = oriented.size
            working = oriented.convert("RGBA")

            session = self._get_session()
            if session is not None:
                result_img = rembg_remove(working, session=session)
                used_engine = f"rembg:{self.model_name}"
            elif _REMBG_AVAILABLE:
                result_img = rembg_remove(working)
                used_engine = "rembg:default"
            else:
                result_img = self._fallback_remove(working)
                used_engine = "opencv-fallback"

        if not isinstance(result_img, Image.Image):
            result_img = Image.fromarray(result_img).convert("RGBA")
        else:
            result_img = result_img.convert("RGBA")

        result_img = self._clean_alpha(result_img)
        result_img.save(out_file, format="PNG", optimize=True)

        return {
            "input_path": str(in_file),
            "output_path": str(out_file),
            "original_resolution": f"{orig_w}x{orig_h}",
            "output_resolution": f"{result_img.width}x{result_img.height}",
            "engine": used_engine,
        }
from pathlib import Path
from PIL import Image, ImageOps

try:
    import cv2
    import numpy as np

    _CV2_AVAILABLE = True
except Exception:
    _CV2_AVAILABLE = False

try:
    from rembg import new_session, remove as rembg_remove

    _REMBG_AVAILABLE = True
except Exception:
    _REMBG_AVAILABLE = False


class LightBackgroundRemover:
    """Lightweight background remover with rembg + cleanup of small stray islands."""

    def __init__(self, model_name: str = "u2netp"):
        self.model_name = (model_name or "u2netp").strip()
        self._session = None

    def _get_session(self):
        if not _REMBG_AVAILABLE:
            return None
        if self._session is None:
            try:
                self._session = new_session(self.model_name)
            except Exception:
                self._session = None
        return self._session

    def _clean_alpha_islands(self, rgba_img: Image.Image) -> Image.Image:
        """Remove tiny disconnected foreground specks left by lightweight models."""
        if not _CV2_AVAILABLE:
            return rgba_img

        arr = np.array(rgba_img.convert("RGBA"))
        alpha = arr[:, :, 3]
        h, w = alpha.shape[:2]

        binary = (alpha > 25).astype("uint8")
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        if num_labels <= 1:
            return rgba_img

        # Keep main components and filter out tiny stray noise islands (< 0.4% of image area)
        min_area = max(64, int(h * w * 0.004))
        cleaned_mask = np.zeros_like(binary)

        for label_idx in range(1, num_labels):
            area = stats[label_idx, cv2.CC_STAT_AREA]
            if area >= min_area:
                cleaned_mask[labels == label_idx] = 255

        # Soften edges slightly and apply to alpha channel
        soft_mask = cv2.GaussianBlur(cleaned_mask, (3, 3), 0)
        new_alpha = np.minimum(alpha, soft_mask).astype("uint8")
        arr[:, :, 3] = new_alpha
        return Image.fromarray(arr, mode="RGBA")

    def _fallback_remove(self, img: Image.Image) -> Image.Image:
        rgba = img.convert("RGBA")
        if not _CV2_AVAILABLE:
            return rgba

        arr = np.array(rgba)
        rgb = arr[:, :, :3]
        h, w = rgb.shape[:2]

        mask = np.zeros((h, w), np.uint8)
        border = max(4, min(h, w) // 16)
        mask[:, :] = cv2.GC_PR_FGD
        mask[:border, :] = cv2.GC_BGD
        mask[-border:, :] = cv2.GC_BGD
        mask[:, :border] = cv2.GC_BGD
        mask[:, -border:] = cv2.GC_BGD

        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(rgb, mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
            fg_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype("uint8")
            fg_mask = cv2.GaussianBlur(fg_mask, (3, 3), 0)
            arr[:, :, 3] = fg_mask
            return Image.fromarray(arr, mode="RGBA")
        except Exception:
            return rgba

    def remove_background(self, input_path: str, output_path: str, model_name: str | None = None) -> dict:
        if model_name and model_name.strip() and model_name.strip() != self.model_name:
            self.model_name = model_name.strip()
            self._session = None

        in_file = Path(input_path)
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)

        with Image.open(in_file) as raw_img:
            oriented = ImageOps.exif_transpose(raw_img)
            orig_w, orig_h = oriented.size
            working = oriented.convert("RGBA")

            session = self._get_session()
            if session is not None:
                result_img = rembg_remove(working, session=session)
                used_engine = f"rembg:{self.model_name}"
            elif _REMBG_AVAILABLE:
                result_img = rembg_remove(working)
                used_engine = "rembg:default"
            else:
                result_img = self._fallback_remove(working)
                used_engine = "opencv-fallback"

        if not isinstance(result_img, Image.Image):
            result_img = Image.fromarray(result_img).convert("RGBA")
        else:
            result_img = result_img.convert("RGBA")

        result_img = self._clean_alpha_islands(result_img)
        result_img.save(out_file, format="PNG", optimize=True)

        return {
            "input_path": str(in_file),
            "output_path": str(out_file),
            "original_resolution": f"{orig_w}x{orig_h}",
            "output_resolution": f"{result_img.width}x{result_img.height}",
            "engine": used_engine,
        }