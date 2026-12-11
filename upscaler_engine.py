from pathlib import Path
from PIL import Image, ImageFilter, ImageOps

try:
    import cv2
    import numpy as np

    _CV2_AVAILABLE = True
except Exception:
    _CV2_AVAILABLE = False

PRESET_MAX_DIMS: dict[str, tuple[int, int]] = {
    "1080p": (1920, 1080),
    "1440p": (2560, 1440),
    "2K": (2560, 1440),
    "4K": (3840, 2160),
}

SUPPORTED_ENGINES = {"auto", "opencv", "pillow"}


class LightImageUpscaler:
    """Lightweight image upscaler with cleaner detail enhancement and low memory use."""

    def __init__(self, engine: str = "auto", profile: str = "balanced"):
        clean_engine = (engine or "auto").strip().lower()
        if clean_engine not in SUPPORTED_ENGINES:
            clean_engine = "auto"

        if clean_engine == "auto":
            self.engine = "opencv" if _CV2_AVAILABLE else "pillow"
        elif clean_engine == "opencv" and not _CV2_AVAILABLE:
            self.engine = "pillow"
        else:
            self.engine = clean_engine

        clean_profile = (profile or "balanced").strip().lower()
        self.profile = clean_profile if clean_profile in {"fast", "balanced", "crisp"} else "balanced"

    def _compute_target_size(self, orig_w: int, orig_h: int, preset: str) -> tuple[int, int]:
        max_w, max_h = PRESET_MAX_DIMS.get(preset, PRESET_MAX_DIMS["2K"])
        scale = min(max_w / max(orig_w, 1), max_h / max(orig_h, 1))
        effective_scale = max(1.0, scale)
        new_w = max(1, int(round(orig_w * effective_scale)))
        new_h = max(1, int(round(orig_h * effective_scale)))
        return new_w, new_h

    def _upscale_with_pillow(self, img: Image.Image, target_w: int, target_h: int) -> Image.Image:
        resized = img.resize((target_w, target_h), resample=Image.Resampling.LANCZOS)

        if self.profile == "fast":
            return resized

        radius = 1.2 if self.profile == "balanced" else 1.6
        percent = 85 if self.profile == "balanced" else 130
        threshold = 2 if self.profile == "balanced" else 1
        return resized.filter(ImageFilter.UnsharpMask(radius=radius, percent=percent, threshold=threshold))

    def _enhance_bgr_clarity(self, bgr: "np.ndarray", amount: float, sigma: float, use_clahe: bool) -> "np.ndarray":
        out = bgr
        if use_clahe:
            lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
            l_chan, a_chan, b_chan = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=1.4, tileGridSize=(8, 8))
            l_enh = clahe.apply(l_chan)
            # Blend subtle local contrast so highlights and darks stay natural
            l_blended = cv2.addWeighted(l_chan, 0.65, l_enh, 0.35, 0)
            out = cv2.cvtColor(cv2.merge([l_blended, a_chan, b_chan]), cv2.COLOR_LAB2BGR)

        blurred = cv2.GaussianBlur(out, (0, 0), sigmaX=sigma)
        sharpened = cv2.addWeighted(out, 1.0 + amount, blurred, -amount, 0)
        return sharpened

    def _upscale_with_opencv(self, img: Image.Image, target_w: int, target_h: int) -> Image.Image:
        has_alpha = img.mode == "RGBA"
        rgb_img = img.convert("RGBA" if has_alpha else "RGB")
        arr = np.array(rgb_img)

        if has_alpha:
            bgra = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)
            resized = cv2.resize(bgra, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
            if self.profile != "fast":
                amount = 0.42 if self.profile == "balanced" else 0.68
                sigma = 1.1 if self.profile == "balanced" else 1.4
                bgr_part = self._enhance_bgr_clarity(
                    resized[:, :, :3],
                    amount=amount,
                    sigma=sigma,
                    use_clahe=(self.profile == "crisp"),
                )
                resized[:, :, :3] = bgr_part
            out_rgba = cv2.cvtColor(resized, cv2.COLOR_BGRA2RGBA)
            return Image.fromarray(out_rgba, mode="RGBA")

        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        resized = cv2.resize(bgr, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
        if self.profile != "fast":
            amount = 0.42 if self.profile == "balanced" else 0.68
            sigma = 1.1 if self.profile == "balanced" else 1.4
            resized = self._enhance_bgr_clarity(
                resized,
                amount=amount,
                sigma=sigma,
                use_clahe=(self.profile == "crisp"),
            )

        out_rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        return Image.fromarray(out_rgb, mode="RGB")

    def upscale_image(
        self,
        input_path: str,
        output_path: str,
        preset: str = "2K",
        engine: str | None = None,
        profile: str | None = None,
    ) -> dict:
        if engine is not None or profile is not None:
            self.__init__(engine=engine or self.engine, profile=profile or self.profile)

        in_file = Path(input_path)
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)

        with Image.open(in_file) as raw_img:
            oriented = ImageOps.exif_transpose(raw_img)
            orig_w, orig_h = oriented.size
            target_w, target_h = self._compute_target_size(orig_w, orig_h, preset)

            working = oriented.copy()
            if working.mode not in {"RGB", "RGBA"}:
                working = working.convert("RGBA" if "A" in working.getbands() else "RGB")

            if self.engine == "opencv" and _CV2_AVAILABLE:
                result_img = self._upscale_with_opencv(working, target_w, target_h)
                used_engine = "opencv"
            else:
                result_img = self._upscale_with_pillow(working, target_w, target_h)
                used_engine = "pillow"

        ext = out_file.suffix.lower()
        save_kwargs: dict = {}
        if ext in {".jpg", ".jpeg"}:
            if result_img.mode == "RGBA":
                bg = Image.new("RGB", result_img.size, (0, 0, 0))
                bg.paste(result_img, mask=result_img.split()[3])
                result_img = bg
            else:
                result_img = result_img.convert("RGB")
            save_kwargs = {"quality": 95, "subsampling": 0, "optimize": True}
        elif ext == ".webp":
            save_kwargs = {"quality": 95, "method": 4}
        elif ext == ".png":
            save_kwargs = {"optimize": True, "compress_level": 4}

        result_img.save(out_file, **save_kwargs)

        return {
            "input_path": str(in_file),
            "output_path": str(out_file),
            "original_resolution": f"{orig_w}x{orig_h}",
            "output_resolution": f"{target_w}x{target_h}",
            "engine": used_engine,
            "profile": self.profile,
        }