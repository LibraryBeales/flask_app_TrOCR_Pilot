"""
OCR Models Service for Google Cloud Run.
Models are loaded from GCS on startup and cached locally in /tmp.
Uses Detectron2 for line segmentation instead of Kraken.
"""
import os
import logging
import torch
import cv2
import numpy as np
from PIL import Image
from typing import List, Dict, Tuple, Optional

from .gcs_utils import ensure_model_downloaded, download_to_temp

logger = logging.getLogger(__name__)

# Detectron2 import
try:
    from detectron2.config import get_cfg
    from detectron2.engine import DefaultPredictor
    from detectron2 import model_zoo
    from detectron2.data import MetadataCatalog
    DETECTRON2_AVAILABLE = True
    logger.info("Detectron2 available")
except Exception as e:
    DETECTRON2_AVAILABLE = False
    logger.exception(f"Detectron2 not available: {e}")

# Transformers import
try:
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    TRANSFORMERS_AVAILABLE = True
except Exception as e:
    TRANSFORMERS_AVAILABLE = False
    logger.exception(f"Transformers not available: {e}")


class TextlineExtractor:
    """
    Detectron2-based textline extraction.
    Uses model_final.pth downloaded from GCS.
    """

    def __init__(self, model_path: str):
        if not DETECTRON2_AVAILABLE:
            raise ImportError("Detectron2 not available")

        self.cfg       = self._setup_cfg(model_path)
        self.predictor = DefaultPredictor(self.cfg)
        logger.info(f"Detectron2 TextlineExtractor initialised on {self.cfg.MODEL.DEVICE}")

    def _setup_cfg(self, model_path: str):
        cfg = get_cfg()
        cfg.merge_from_file(
            model_zoo.get_config_file(
                "COCO-InstanceSegmentation/mask_rcnn_R_101_FPN_3x.yaml"
            )
        )
        cfg.MODEL.DEVICE                    = "cuda" if torch.cuda.is_available() else "cpu"
        cfg.MODEL.ROI_HEADS.NUM_CLASSES     = 2
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
        cfg.MODEL.WEIGHTS                   = model_path
        cfg.DATASETS.TEST                   = ("page_test",)
        MetadataCatalog.get("page_test").thing_classes = ["textline", "baseline"]
        return cfg

    def extract_textlines(self, image: np.ndarray):
        outputs   = self.predictor(image)
        instances = outputs["instances"].to("cpu")
        mask      = instances.pred_classes == 0
        boxes     = instances.pred_boxes[mask].tensor.numpy()
        scores    = instances.scores[mask].numpy()
        return boxes, scores, outputs

    def filter_and_sort(self, boxes: np.ndarray,
                        scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Filter small boxes and sort by vertical position"""
        if len(boxes) == 0:
            return boxes, scores

        # Filter boxes that are too small
        areas   = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        avg     = np.mean(areas)
        keep    = areas >= (avg * 0.125)
        boxes   = boxes[keep]
        scores  = scores[keep]

        # Sort top to bottom
        order   = np.argsort(boxes[:, 1])
        return boxes[order], scores[order]


class OCRModelsService:
    """
    Manages TrOCR and Detectron2 models for Cloud Run.
    Downloads models from GCS on first use and caches in /tmp.
    """

    def __init__(self, config):
        self.config             = config
        self.processor          = None
        self.model              = None
        self.textline_extractor = None
        self.device             = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu'
        )
        logger.info(f"OCRModelsService initialised, device: {self.device}")

    def _load_trocr_from_dir(self, local_path: str):
        from transformers import VisionEncoderDecoderConfig
        dtype = torch.float16 if self.device.type == 'cuda' else torch.float32
        self.processor = TrOCRProcessor.from_pretrained(
            local_path,
            local_files_only=True
        )
        self.processor.tokenizer.clean_up_tokenization_spaces = False

        # Build concrete model on target device from config and load weights directly (avoids meta tensors)
        cfg = VisionEncoderDecoderConfig.from_pretrained(local_path, local_files_only=True)
        model = VisionEncoderDecoderModel(cfg)

        st_path  = os.path.join(local_path, "model.safetensors")
        bin_path = os.path.join(local_path, "pytorch_model.bin")
        if os.path.exists(st_path):
            from safetensors.torch import load_file
            state_dict = load_file(st_path, device="cpu")
        elif os.path.exists(bin_path):
            state_dict = torch.load(bin_path, map_location="cpu", weights_only=True)
        else:
            raise FileNotFoundError(f"No model.safetensors or pytorch_model.bin in {local_path}")

        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            logger.warning(f"TrOCR missing keys ({len(missing)}): {missing[:5]}")
        model.tie_weights()
        self.model = model.to(device=self.device, dtype=dtype)
        self.model.eval()

    def load_trocr_model(self):
        """Load TrOCR model, downloading from GCS if not cached locally"""
        if self.processor is not None and self.model is not None:
            return

        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("Transformers not available")

        logger.info("Loading TrOCR model...")

        try:
            local_path = ensure_model_downloaded(
                self.config.trocr_spanish_gcs,
                self.config.trocr_spanish_local
            )
            logger.info(f"Loading TrOCR from local cache: {local_path}")
            self._load_trocr_from_dir(local_path)
            logger.info(f"TrOCR Spanish model loaded on {self.device} ({self.model.dtype})")

        except Exception as e:
            logger.error(f"Spanish TrOCR failed: {e}, trying fallback", exc_info=True)
            local_path = ensure_model_downloaded(
                self.config.trocr_fallback_gcs,
                self.config.trocr_fallback_local
            )
            self._load_trocr_from_dir(local_path)
            logger.info(f"Fallback TrOCR loaded on {self.device} ({self.model.dtype})")

    def load_textline_model(self):
        """Load Detectron2 model, downloading from GCS if needed"""
        if not DETECTRON2_AVAILABLE:
            logger.warning("Detectron2 not available")
            return

        if self.textline_extractor is not None:
            return

        logger.info("Loading Detectron2 textline model from GCS...")

        try:
            if not os.path.exists(self.config.textline_model_local):
                gcs_path   = self.config.textline_model_gcs
                path       = gcs_path.replace('gs://', '')
                parts      = path.split('/', 1)
                bucket     = parts[0]
                blob_name  = parts[1]

                from .gcs_utils import get_client
                client     = get_client()
                bucket_obj = client.bucket(bucket)
                blob       = bucket_obj.blob(blob_name)
                os.makedirs(os.path.dirname(self.config.textline_model_local),
                            exist_ok=True)
                blob.download_to_filename(self.config.textline_model_local)
                logger.info(
                    f"Downloaded model_final.pth to "
                    f"{self.config.textline_model_local}"
                )

            self.textline_extractor = TextlineExtractor(
                self.config.textline_model_local
            )
            logger.info("Detectron2 textline model loaded successfully")

        except Exception as e:
            logger.error(f"Failed to load Detectron2 model: {e}", exc_info=True)
            self.textline_extractor = None

    def extract_textlines_from_image(self, image_path: str):
        """Extract textlines using Detectron2 with fallback to basic grid"""
        try:
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not load image: {image_path}")

            if self.textline_extractor is not None:
                try:
                    boxes, scores, _ = self.textline_extractor.extract_textlines(
                        image
                    )
                    if len(boxes) > 0:
                        boxes, scores = self.textline_extractor.filter_and_sort(
                            boxes, scores
                        )
                        logger.info(
                            f"Detectron2 found {len(boxes)} lines"
                        )
                        return boxes, scores, image
                except Exception as e:
                    logger.warning(f"Detectron2 segmentation failed: {e}", exc_info=True)

            # Hard fallback: divide page into equal strips
            logger.warning("Using fallback grid segmentation")
            height, width = image.shape[:2]
            num_lines     = 20
            line_h        = height // num_lines
            boxes         = np.array([
                [50, i * line_h, width - 50, (i + 1) * line_h - 5]
                for i in range(num_lines)
            ])
            scores = np.ones(num_lines)
            return boxes, scores, image

        except Exception as e:
            logger.error(f"extract_textlines_from_image error: {e}")
            return np.array([]), np.array([]), None

    def crop_textlines_with_padding(self, image: np.ndarray,
                                    boxes: np.ndarray,
                                    padding: int = 5):
        """Crop line regions from image with padding"""
        if len(boxes) == 0:
            return [], []

        crops        = []
        padded_boxes = []
        h, w         = image.shape[:2]

        for box in boxes:
            x1, y1, x2, y2 = [int(c) for c in box]
            x1p = max(0, x1 - padding)
            y1p = max(0, y1 - padding)
            x2p = min(w, x2 + padding)
            y2p = min(h, y2 + padding)
            crops.append(image[y1p:y2p, x1p:x2p])
            padded_boxes.append([x1p, y1p, x2p, y2p])

        return crops, padded_boxes

    def process_textlines_with_trocr(self, cropped_textlines: list) -> list:
        """Run TrOCR recognition on a list of line crops"""
        if not cropped_textlines:
            return []

        self.load_trocr_model()
        device  = next(self.model.parameters()).device
        dtype   = self.model.dtype
        results = []

        for idx, crop in enumerate(cropped_textlines):
            try:
                rgb       = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                pil_img   = Image.fromarray(rgb)
                px        = self.processor(
                    images=pil_img, return_tensors="pt"
                ).pixel_values.to(device=device, dtype=dtype)

                with torch.no_grad():
                    ids  = self.model.generate(px, max_new_tokens=128)
                    text = self.processor.batch_decode(
                        ids, skip_special_tokens=True
                    )[0]

                results.append({
                    'line_index': idx,
                    'text':       text.strip(),
                    'confidence': 1.0
                })
            except Exception as e:
                logger.error(f"TrOCR error on line {idx}: {e}")
                results.append({
                    'line_index': idx,
                    'text':       '',
                    'confidence': 0.0
                })

        return results

    def perform_ocr_inference(self, image_path: str) -> str:
        """Single-pass full-page TrOCR inference"""
        try:
            self.load_trocr_model()
            device = next(self.model.parameters()).device
            dtype  = self.model.dtype
            image  = Image.open(image_path).convert("RGB")
            px     = self.processor(
                images=image, return_tensors="pt"
            ).pixel_values.to(device=device, dtype=dtype)

            with torch.no_grad():
                ids  = self.model.generate(px, max_new_tokens=128)
                text = self.processor.batch_decode(
                    ids, skip_special_tokens=True
                )[0]
            return text

        except Exception as e:
            logger.error(f"perform_ocr_inference error: {e}")
            return f"OCR Error: {e}"