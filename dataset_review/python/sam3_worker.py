"""SAM 3 inference worker for the dataset review app.

The Rust UI starts this process once and exchanges one JSON request per line on
stdin/stdout. The model is loaded lazily on the first request and stays in GPU
memory for later images. Each request writes an RGBA overlay PNG; the UI only
has to display that file.

Every other stream (warnings, SAM 3 logging, tracebacks) is redirected to
stderr, which the app writes to ``state/sam3_worker.log``.
"""

from __future__ import annotations

import json
import sys
import traceback
from collections import OrderedDict
from pathlib import Path
from unittest.mock import patch

PROTOCOL = sys.stdout
sys.stdout = sys.stderr

import numpy as np
from PIL import Image, ImageFilter

TOBACCO_COLOR = np.array([255.0, 121.0, 18.0], dtype=np.float32)
BOUNDARY_COLOR = np.array([255.0, 209.0, 92.0], dtype=np.float32)
TOBACCO_ALPHA = 0.52
BOUNDARY_ALPHA = 0.95
REFERENCE_CACHE_SIZE = 8


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def emit(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=False), file=PROTOCOL, flush=True)


def normalized_cxcywh(box_xywh) -> list[float]:
    """Convert a normalized xywh sample box to SAM 3's cxcywh convention."""
    if not isinstance(box_xywh, (list, tuple)) or len(box_xywh) != 4:
        raise ValueError("Reference box must contain x, y, width and height.")
    x, y, width, height = (float(value) for value in box_xywh)
    values = (x, y, width, height)
    if not all(np.isfinite(value) for value in values):
        raise ValueError("Reference box values must be finite.")
    if x < 0.0 or y < 0.0 or width <= 0.0 or height <= 0.0:
        raise ValueError("Reference box must be positive and inside the image.")
    if x + width > 1.0001 or y + height > 1.0001:
        raise ValueError("Reference box must be inside the image.")
    return [x + width / 2.0, y + height / 2.0, width, height]


class Sam3Predictor:
    def __init__(self) -> None:
        self.processor = None
        self.checkpoint: Path | None = None
        self.confidence: float | None = None
        self.reference_cache: OrderedDict[str, tuple] = OrderedDict()

    def ensure_model(self, request: dict) -> None:
        import torch

        checkpoint = Path(request["checkpoint"]).expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"SAM 3 checkpoint not found: {checkpoint}")
        confidence = float(request.get("confidence") or 0.7)
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("Confidence must be between 0 and 1.")
        if (
            self.processor is not None
            and self.checkpoint == checkpoint
            and self.confidence == confidence
        ):
            return

        self.processor = None
        self.reference_cache.clear()
        log(f"loading SAM 3 checkpoint: {checkpoint}")

        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        resolution = 1008
        state = payload
        if isinstance(payload, dict):
            if "options" in payload:
                resolution = int(payload["options"].get("resolution", resolution))
            state = payload.get("model", payload)
        if not isinstance(state, dict):
            raise ValueError("Checkpoint does not contain SAM 3 model weights.")
        if any(key.startswith("detector.") for key in state):
            state = {
                key.removeprefix("detector."): value
                for key, value in state.items()
                if key.startswith("detector.")
            }
        state = {
            key: value
            for key, value in state.items()
            if not key.startswith("backbone.vision_backbone.sam2_convs.")
        }

        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        model = build_sam3_image_model(
            device="cpu",
            eval_mode=True,
            load_from_HF=False,
            enable_segmentation=True,
            enable_inst_interactivity=False,
            compile=False,
        )
        model.load_state_dict(state, strict=True)
        for block in model.backbone.vision_backbone.trunk.blocks:
            mlp = block.mlp
            block.mlp = torch.nn.Sequential(
                OrderedDict(
                    (name, getattr(mlp, name))
                    for name in ("fc1", "act", "drop1", "norm", "fc2", "drop2")
                )
            )
        model = model.cuda().eval()
        self.processor = Sam3Processor(
            model, resolution=resolution, confidence_threshold=confidence
        )
        self.checkpoint = checkpoint
        self.confidence = confidence
        log("SAM 3 ready")

    def reference_prompt(self, method_key: str, samples: list[dict], dataset_dir: str):
        import torch

        cached = self.reference_cache.get(method_key)
        if cached is not None:
            self.reference_cache.move_to_end(method_key)
            return cached

        if not samples:
            raise ValueError("Reference box method has no sample images.")
        prompts, masks = [], []
        for sample in samples:
            box = normalized_cxcywh(sample.get("box_xywh"))
            image_path = Path(dataset_dir) / sample["image"]
            if not image_path.is_file():
                raise FileNotFoundError(f"Reference image not found: {image_path}")
            with Image.open(image_path) as source:
                image = source.convert("RGB")
            state = self.processor.set_image(image)
            state = self.processor.add_geometric_prompt(
                state=state, box=box, label=True
            )
            prompt, prompt_mask, _ = self.processor.model._encode_prompt(
                state["backbone_out"],
                self.processor.find_stage,
                state["geometric_prompt"],
                encode_text=not prompts,
            )
            prompts.append(prompt)
            masks.append(prompt_mask)

        reference = (torch.cat(prompts, dim=0), torch.cat(masks, dim=1))
        self.reference_cache[method_key] = reference
        while len(self.reference_cache) > REFERENCE_CACHE_SIZE:
            self.reference_cache.popitem(last=False)
        return reference

    def predict(self, request: dict):
        import torch

        self.ensure_model(request)
        image_path = Path(request["image"])
        if not image_path.is_file():
            raise FileNotFoundError(f"Target image not found: {image_path}")
        with Image.open(image_path) as source:
            image = source.convert("RGB")

        kind = request.get("kind")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = self.processor.set_image(image)
            if kind in ("prompt", "text"):
                self.processor.reset_all_prompts(state)
                output = self.processor.set_text_prompt(
                    prompt=request.get("prompt") or "tobacco plant", state=state
                )
            elif kind == "reference_box":
                reference = self.reference_prompt(
                    request["method_key"],
                    request.get("samples") or [],
                    request["dataset_dir"],
                )
                output = predict_with_reference(self.processor, state, reference)
            else:
                raise ValueError(f"Unsupported method kind: {kind}")
        return image, output


def predict_with_reference(processor, state, reference_prompt):
    """Apply an encoded reference prompt to a target image (SAM 3 internals)."""
    state["geometric_prompt"] = processor.model._get_dummy_prompt()
    prompt, prompt_mask = reference_prompt

    def use_reference_prompt(backbone_out, find_input, geometric_prompt):
        return prompt, prompt_mask, backbone_out

    with patch.object(processor.model, "_encode_prompt", new=use_reference_prompt):
        return processor._forward_grounding(state)


def tobacco_instances(output: dict, shape: tuple[int, int], threshold: float):
    masks = output.get("masks")
    scores = output.get("scores")
    if masks is None or scores is None:
        return []
    instances = []
    for mask, score in zip(masks, scores):
        score = float(score)
        if not np.isfinite(score) or score < threshold:
            continue
        array = np.asarray(mask.detach().cpu().numpy())
        if array.size != shape[0] * shape[1]:
            raise ValueError(
                f"SAM mask dimensions do not match image: {array.shape} vs {shape}"
            )
        array = array.reshape(shape).astype(bool)
        if array.any():
            instances.append((score, array))
    return instances


def instance_box(mask: np.ndarray) -> list[float]:
    """Normalized x, y, width and height of one retained mask."""
    ys, xs = np.nonzero(mask)
    height, width = mask.shape
    return [
        float(xs.min()) / width,
        float(ys.min()) / height,
        float(xs.max() - xs.min() + 1) / width,
        float(ys.max() - ys.min() + 1) / height,
    ]


def write_overlay(image: Image.Image, instances, output_path: Path) -> tuple[float, Path]:
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    shape = rgb.shape[:2]
    union = np.zeros(shape, dtype=bool)
    for _, mask in instances:
        union |= mask

    out = rgb.copy()
    if union.any():
        out[union] = out[union] * (1.0 - TOBACCO_ALPHA) + TOBACCO_COLOR * TOBACCO_ALPHA
        edge = np.asarray(
            Image.fromarray((union.astype(np.uint8) * 255)).filter(
                ImageFilter.FIND_EDGES
            )
        )
        edge = edge > 0
        out[edge] = out[edge] * (1.0 - BOUNDARY_ALPHA) + BOUNDARY_COLOR * BOUNDARY_ALPHA

    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(out, 0.0, 255.0).astype(np.uint8)).save(output_path)

    # The mask editor needs the pixels, not the tinted overlay. The file name
    # mirrors the Rust side's ``mask_path``: <key>.mask.png next to <key>.png.
    mask_path = output_path.with_name(f"{output_path.stem}.mask.png")
    Image.fromarray((union.astype(np.uint8) * 255)).save(mask_path)
    return float(union.mean()), mask_path


def handle(request: dict) -> dict:
    predictor = PREDICTOR
    image, output = predictor.predict(request)
    shape = (image.height, image.width)
    instances = tobacco_instances(
        output, shape, float(request.get("confidence") or 0.7)
    )
    ordered = sorted(instances, key=lambda item: -item[0])
    overlay = Path(request["output"])
    fraction, mask_path = write_overlay(image, ordered, overlay)
    best = float(ordered[0][0]) if ordered else None
    return {
        "ok": True,
        "output": str(overlay),
        "mask": str(mask_path),
        "instances": len(ordered),
        "score": best,
        "mask_fraction": fraction,
        "width": int(image.width),
        "height": int(image.height),
        "boxes": [
            {"box_xywh": instance_box(mask), "score": score}
            for score, mask in ordered
        ],
    }


PREDICTOR = Sam3Predictor()


def main() -> int:
    log("dataset_review SAM 3 worker started")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        request = None
        try:
            request = json.loads(line)
            if not isinstance(request, dict):
                raise ValueError("Request must be a JSON object.")
            response = handle(request)
        except Exception as error:  # noqa: BLE001 - reported to the UI
            traceback.print_exc()
            response = {
                "ok": False,
                "error": f"{type(error).__name__}: {error}",
            }
        response["id"] = request.get("id") if isinstance(request, dict) else None
        emit(response)
    log("dataset_review SAM 3 worker finished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
