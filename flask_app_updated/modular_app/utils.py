"""
Utility functions updated for Google Cloud Storage.
JSON outputs are written to GCS. Local /tmp is used for temp files only.
"""
import os
import io
import json
import time
import logging
import cv2
import numpy as np
from typing import List, Dict, Optional
from werkzeug.utils import secure_filename

logger = logging.getLogger(__name__)

try:
    import fitz
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False


def save_json_data(data: Dict, filepath: str) -> bool:
    """
    Save JSON data. If filepath starts with gs:// writes to GCS,
    otherwise writes locally. Also always writes a local copy to /tmp.
    """
    try:
        json_str = json.dumps(data, ensure_ascii=False, indent=2)

        if filepath.startswith('gs://'):
            from .gcs_utils import upload_string
            path   = filepath.replace('gs://', '')
            parts  = path.split('/', 1)
            bucket = parts[0]
            blob   = parts[1]
            upload_string(json_str, bucket, blob)
        else:
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(json_str)

        return True

    except Exception as e:
        logger.error(f"save_json_data error for {filepath}: {e}")
        return False


def load_json_data(filepath: str) -> Optional[Dict]:
    """
    Load JSON data. If filepath starts with gs:// reads from GCS,
    otherwise reads locally.
    """
    try:
        if filepath.startswith('gs://'):
            from .gcs_utils import download_string
            path   = filepath.replace('gs://', '')
            parts  = path.split('/', 1)
            bucket = parts[0]
            blob   = parts[1]
            text   = download_string(bucket, blob)
            return json.loads(text) if text else None
        else:
            if not os.path.exists(filepath):
                return None
            with open(filepath, 'r', encoding='utf-8') as f:
                return json.load(f)

    except Exception as e:
        logger.error(f"load_json_data error for {filepath}: {e}")
        return None


def save_line_segment_image(crop: np.ndarray,
                             filename: str,
                             config) -> str:
    """
    Save a line segment image to GCS and return the GCS blob name.
    """
    from .gcs_utils import upload_bytes

    success, buf = cv2.imencode('.png', crop)
    if not success:
        raise RuntimeError(f"Could not encode line segment image: {filename}")

    blob_name = f"{config.line_segments_prefix}{filename}"
    upload_bytes(
        buf.tobytes(),
        config.scans_bucket,
        blob_name,
        content_type='image/png'
    )
    return blob_name


def upload_scan_to_gcs(local_path: str, filename: str, config) -> str:
    """Upload a scanned page image to the scans bucket"""
    from .gcs_utils import upload_file
    blob_name = f"{config.scans_prefix}{filename}"
    upload_file(local_path, config.scans_bucket, blob_name)
    return blob_name


def save_inference_to_gcs(data: Dict, filename: str, config) -> str:
    """Save inference JSON to GCS outputs prefix"""
    blob_name = f"{config.outputs_prefix}{filename}.json"
    gcs_path  = f"gs://{config.scans_bucket}/{blob_name}"
    save_json_data(data, gcs_path)
    return blob_name


def load_inference_from_gcs(filename: str, config) -> Optional[Dict]:
    """Load inference JSON from GCS outputs prefix"""
    blob_name = f"{config.outputs_prefix}{filename}.json"
    gcs_path  = f"gs://{config.scans_bucket}/{blob_name}"
    return load_json_data(gcs_path)


def create_inference_data(filename: str,
                          original_text: str = "",
                          pre_llm_text: str = "",
                          corrected_text: str = "",
                          manual_text: str = "",
                          line_segments: List = None,
                          total_lines: int = 0,
                          pipeline: str = "unknown",
                          gemini_processing: bool = False,
                          llm_corrected: bool = False,
                          manually_edited: bool = False,
                          **kwargs) -> Dict:
    return {
        'image':              filename,
        'original_text':      original_text,
        'pre_llm_text':       pre_llm_text if pre_llm_text else original_text,
        'corrected_text':     corrected_text,
        'manual_text':        manual_text,
        'line_segments':      line_segments or [],
        'total_lines':        total_lines,
        'pipeline':           pipeline,
        'gemini_processing':  gemini_processing,
        'llm_corrected':      llm_corrected,
        'manually_edited':    manually_edited,
        'timestamp':          time.time(),
        **kwargs
    }


def generate_unique_filename(filename: str) -> str:
    name, ext = os.path.splitext(filename)
    return f"{name}_{int(time.time())}{ext}"


def sanitize_filename(filename: str) -> str:
    return secure_filename(os.path.basename(filename))


def allowed_file(filename: str, allowed_extensions: set) -> bool:
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in allowed_extensions


def is_image_file(filename: str, image_extensions: set) -> bool:
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in image_extensions


def combine_text_from_segments(line_segments: List[Dict],
                                prefer: str = 'best') -> str:
    if not line_segments:
        return ""
    sorted_segs = sorted(line_segments, key=lambda x: x.get('line_index', 0))
    lines = []
    for seg in sorted_segs:
        if prefer == 'manual':
            text = seg.get('ocr_text_manual', '')
        elif prefer == 'corrected':
            text = seg.get('ocr_text_corrected', '')
        elif prefer == 'pre_llm':
            text = seg.get('ocr_text_pre_llm', '')
        elif prefer == 'raw':
            text = seg.get('ocr_text', '')
        else:
            text = (
                seg.get('ocr_text_manual') or
                seg.get('ocr_text_corrected') or
                seg.get('ocr_text_pre_llm') or
                seg.get('ocr_text', '')
            )
        if text and text.strip():
            lines.append(text.strip())
    return "\n".join(lines)


def get_last_two_lines(text: str) -> str:
    if not text:
        return ""
    lines = text.strip().split('\n')
    if len(lines) >= 2:
        return '\n'.join(lines[-2:])
    return lines[0] if lines else ""


def convert_pdf_to_images(pdf_path: str, output_base: str,
                           upload_folder: str, dpi: int = 200) -> List[Dict]:
    if not PYMUPDF_AVAILABLE:
        raise ImportError("PyMuPDF not available")

    page_infos = []
    doc = fitz.open(pdf_path)

    for i in range(len(doc)):
        page     = doc.load_page(i)
        mat      = fitz.Matrix(dpi / 72, dpi / 72)
        pix      = page.get_pixmap(matrix=mat)
        img_data = pix.tobytes("png")
        nparr    = np.frombuffer(img_data, np.uint8)
        img      = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        page_filename = f"{output_base}_page_{i + 1:03d}.png"
        page_path     = os.path.join(upload_folder, page_filename)
        cv2.imwrite(page_path, img)

        page_infos.append({
            'page_index':     i,
            'image_filename': page_filename,
            'image_path':     page_path
        })

    doc.close()
    return page_infos

def split_image_into_halves(image_path: str, filename: str, upload_folder: Optional[str] = None) -> Dict:
    """Split image into left and right halves and save them"""
    try:
        image = cv2.imread(image_path)
        if image is None:
            return {'success': False, 'error': 'Could not load image for splitting'}

        height, width = image.shape[:2]
        mid_point = width // 2

        left_half = image[:, :mid_point]
        right_half = image[:, mid_point:]

        name, ext = os.path.splitext(filename)
        timestamp = str(int(time.time()))
        left_filename = f"{name}_left_{timestamp}{ext}"
        right_filename = f"{name}_right_{timestamp}{ext}"

        target_dir = upload_folder or os.path.dirname(image_path) or "."
        left_path = os.path.join(target_dir, left_filename)
        right_path = os.path.join(target_dir, right_filename)

        cv2.imwrite(left_path, left_half)
        cv2.imwrite(right_path, right_half)

        return {
            'success': True,
            'left_path': left_path,
            'right_path': right_path,
            'left_filename': left_filename,
            'right_filename': right_filename,
            'original_dimensions': (width, height),
            'split_point': mid_point
        }
    except Exception as e:
        return {'success': False, 'error': str(e)}


def update_line_segment_filenames(segments: List[Dict], prefix: str, line_segments_folder: str) -> None:
    """Prefix and rename line segment image files on disk to avoid filename collisions"""
    for seg in segments:
        img_name = seg.get('image_filename')
        if not img_name:
            continue
        if not img_name.startswith(f"{prefix}_"):
            old_path = os.path.join(line_segments_folder, img_name)
            new_name = f"{prefix}_{img_name}"
            new_path = os.path.join(line_segments_folder, new_name)
            if os.path.exists(old_path):
                try:
                    os.replace(old_path, new_path)
                except Exception:
                    pass
            seg['image_filename'] = new_name


def adjust_line_indices_for_continuation(segments: List[Dict], offset: int) -> None:
    """Shift line indices on right-half segments so numbering continues after left-half segments"""
    for seg in segments:
        if 'line_index' in seg and isinstance(seg['line_index'], int):
            seg['line_index'] += offset
        if 'line_number' in seg and isinstance(seg['line_number'], int):
            seg['line_number'] += offset