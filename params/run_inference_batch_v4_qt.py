"""ViViT Batch inference and accuracy statistics"""

import csv
import json
import logging
import os
import subprocess
import gc
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from absl import app, flags
import cv2
import ffmpeg
from flax.training import checkpoints
import jax
import jax.numpy as jnp
import ml_collections
import numpy as np
import pandas as pd
from tqdm import tqdm
import qwix

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

FLAGS = flags.FLAGS

flags.DEFINE_string("checkpoint_path", None, "Path to ViViT checkpoint")
flags.DEFINE_string("video_dir", None, "Directory containing videos")
flags.DEFINE_string("csv_path", None, "Path to CSV with labels (video_path, Start, end, label)")
flags.DEFINE_string(
    "calibration_csv_path",
    None,
    "CSV used only for SRQ activation calibration. Defaults to --csv_path.",
)
flags.DEFINE_string(
    "calibration_video_dir",
    None,
    "Video directory used only for SRQ calibration. Defaults to --video_dir.",
)
flags.DEFINE_string("label_map_path", None, "Path to label2idx mapping file (text format)")
flags.DEFINE_string("output_dir", "./vivit_results", "Output directory for results")
flags.DEFINE_integer("num_frames", 32, "Number of frames to extract")
flags.DEFINE_integer("frame_size", 224, "Frame size (height/width)")
flags.DEFINE_integer("num_workers", 4, "Number of parallel workers")
flags.DEFINE_integer(
    "calibration_samples",
    1000,
    "Maximum number of CSV videos used to calibrate SRQ activation ranges. "
    "Set to 0 to use every available video.",
)
flags.DEFINE_boolean("save_predictions", True, "Save predictions to CSV")
flags.DEFINE_enum(
    "extract_backend",
    "cv2",
    ["cv2", "ffmpeg"],
    "Frame extraction backend. 'cv2' uses OpenCV seeks; 'ffmpeg' uses ffmpeg filter pipeline.",
)
flags.DEFINE_enum(
    "input_dtype",
    "float32",
    ["float32", "float16"],
    "Input batch dtype for inference. float16 can reduce host/GPU memory usage.",
)
flags.DEFINE_boolean(
    "capture_intermediates",
    False,
    "Whether to capture model intermediates for each video.",
)
flags.DEFINE_string(
    "intermediate_dir",
    None,
    "Directory to save per-video intermediates (.pkl). Required when --capture_intermediates=True.",
)


class LabelManager:
  """Manage label mapping"""

  def __init__(self, label_map_path: Optional[str] = None):
    self.label_to_idx = {}
    self.idx_to_label = {}

    if label_map_path and Path(label_map_path).exists():
      self._load_from_file(label_map_path)
    else:
      logger.warning("??  Label mapping file not provided")

  def _load_from_file(self, label_map_path: str):
    try:
      file_ext = Path(label_map_path).suffix.lower()

      if file_ext == '.txt':
        self._load_from_txt(label_map_path)
      elif file_ext == '.json':
        self._load_from_json(label_map_path)
      elif file_ext == '.csv':
        self._load_from_csv(label_map_path)
      else:
        logger.warning(f"Unknown file format {file_ext}, trying TXT format")
        self._load_from_txt(label_map_path)

      logger.info(f"? Successfully loaded {len(self.label_to_idx)} label mappings")

    except Exception as e:
      logger.error(f"? Failed to load label mapping: {e}")

  def _load_from_txt(self, label_map_path: str):
    with open(label_map_path, 'r', encoding='utf-8') as f:
      # TODO: Verify ordering or parse idx/label from file
      for idx, line in enumerate(f):  
        label_name = line.strip()
        if label_name:
          self.label_to_idx[label_name] = idx
          self.idx_to_label[idx] = label_name

  def _load_from_json(self, label_map_path: str):
    with open(label_map_path, 'r', encoding='utf-8') as f:
      data = json.load(f)

    if data:
      first_value = next(iter(data.values()))
      if isinstance(first_value, int):
        self.label_to_idx = data
        self.idx_to_label = {v: k for k, v in data.items()}
      else:
        self.idx_to_label = {int(k): v for k, v in data.items()}
        self.label_to_idx = {v: int(k) for k, v in data.items()}

  def _load_from_csv(self, label_map_path: str):
    with open(label_map_path, 'r', encoding='utf-8') as f:
      reader = csv.DictReader(f)
      if reader.fieldnames:
        if 'id' in reader.fieldnames and 'name' in reader.fieldnames:
          id_col, name_col = 'id', 'name'
        elif 'index' in reader.fieldnames and 'label' in reader.fieldnames:
          id_col, name_col = 'index', 'label'
        else:
          id_col, name_col = reader.fieldnames[0], reader.fieldnames[1]

        for row in reader:
          idx = int(row[id_col])
          name = row[name_col]
          self.label_to_idx[name] = idx
          self.idx_to_label[idx] = name

  def get_label(self, idx: int) -> Optional[str]:
    return self.idx_to_label.get(idx)

  def num_classes(self) -> int:
    return len(self.label_to_idx)

  def print_sample(self, num_samples: int = 10):
    logger.info(f"\n?? Label mapping sample ( {num_samples} ):")
    for idx in range(min(num_samples, len(self.idx_to_label))):
      label = self.idx_to_label.get(idx, "N/A")
      logger.info(f"   {idx}: {label}")


def extract_frames_cv2(video_path: str,
                       num_frames: int = 32,
                       frame_size: int = 224,
                       Start_time: float = 0.0,
                       end_time: Optional[float] = None) -> Optional[np.ndarray]:
  """Extract frames using OpenCV"""
  try:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
      return None

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 10.0

    Start_time = max(0.0, Start_time)
    if end_time is None:
      end_time = duration
    else:
      end_time = min(duration, end_time)

    if Start_time >= end_time:
      cap.release()
      return None

    Start_frame = int(Start_time * fps)
    end_frame = int(end_time * fps)
    frame_indices = np.linspace(Start_frame, max(Start_frame, end_frame - 1), num_frames, dtype=int)

    frames = []
    for frame_idx in frame_indices:
      cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
      ret, frame = cap.read()
      if not ret:
        frame = np.zeros((frame_size, frame_size, 3), dtype=np.uint8)
      else:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (frame_size, frame_size))
      frames.append(frame)

    cap.release()
    return np.stack(frames, axis=0).astype(np.float32)
  except Exception as e:
    logger.debug(f"Frame extraction failed(cv2): {e}")
    return None


def extract_frames_ffmpeg(video_path: str,
                          num_frames: int = 32,
                          frame_size: int = 224,
                          Start_time: float = 0.0,
                          end_time: Optional[float] = None) -> Optional[np.ndarray]:
  """Extract fixed number of RGB frames using ffmpeg """
  try:
    probe = ffmpeg.probe(video_path)
    video_stream = next((s for s in probe.get('streams', []) if s.get('codec_type') == 'video'), None)
    if not video_stream:
      return None

    duration = float(video_stream.get('duration', probe.get('format', {}).get('duration', 0.0) or 0.0))
    if duration <= 0:
      return None

    Start_time = max(0.0, Start_time)
    end_time = min(duration, end_time if end_time is not None else duration)
    if Start_time >= end_time:
      return None

    clip_duration = end_time - Start_time
    target_fps = max(1e-6, num_frames / clip_duration)

    out, _ = (
        ffmpeg
        .input(video_path, ss=Start_time, t=clip_duration)
        .filter('fps', fps=target_fps)
        .filter('scale', frame_size, frame_size)
        .output('pipe:', format='yuvj420p', pix_fmt='rgb24', vframes=num_frames)
        .run(capture_stdout=True, capture_stderr=True, quiet=True)
    )

    frame_bytes = frame_size * frame_size * 3
    if not out:
      return None

    total_frames = len(out) // frame_bytes
    if total_frames <= 0:
      return None

    frames = np.frombuffer(out, np.uint8).reshape((total_frames, frame_size, frame_size, 3))

    if total_frames < num_frames:
      pad = np.repeat(frames[-1][np.newaxis, ...], num_frames - total_frames, axis=0)
      frames = np.concatenate([frames, pad], axis=0)
    elif total_frames > num_frames:
      idx = np.linspace(0, total_frames - 1, num_frames, dtype=int)
      frames = frames[idx]
    logging.info(f"Frame extraction succeeded(ffmpeg) at line 224: {frames.shape}")
    return frames.astype(np.float32)
      
  except ffmpeg.Error as e:
    logging.info(f"Frame extraction failed(ffmpeg) at line 228: {e.stderr.decode()}")
    logger.debug(f"Frame extraction failed(ffmpeg): {e}")
    return None
  except Exception as e:
    logger.debug(f"Frame extraction failed(ffmpeg): {e}")
    return None


def extract_frames(video_path: str,
                   num_frames: int = 32,
                   frame_size: int = 224,
                   Start_time: float = 0.0,
                   end_time: Optional[float] = None,
                   backend: str = 'cv2') -> Optional[np.ndarray]:
  """Extract frames (cv2/ffmpeg) """
  if backend == 'ffmpeg':
    return extract_frames_ffmpeg(video_path, num_frames, frame_size, Start_time, end_time)
  return extract_frames_cv2(video_path, num_frames, frame_size, Start_time, end_time)


def normalize_frames(frames: np.ndarray) -> np.ndarray:
  frames = frames / 255.0
  mean = np.array([0.485, 0.456, 0.406]).reshape(1, 1, 1, 3)
  std = np.array([0.229, 0.224, 0.225]).reshape(1, 1, 1, 3)
  return (frames - mean) / std


def prepare_batch(frames: np.ndarray,
                  normalize: bool = True,
                  input_dtype: str = "float32") -> jnp.ndarray:
  if normalize:
    frames = normalize_frames(frames)
  if input_dtype == "float16":
    frames = frames.astype(np.float16, copy=False)
  else:
    frames = frames.astype(np.float32, copy=False)
  return jnp.expand_dims(frames, axis=0)


def _to_host_numpy_tree(tree):
  """Best-effort move pytree leaves to host without forcing tracer conversion."""

  def _to_host_leaf(x):
    try:
      if isinstance(x, jax.core.Tracer):
        return None
      if isinstance(x, jax.Array):
        return np.asarray(jax.device_get(x))
      if isinstance(x, np.ndarray):
        return x
      if isinstance(x, (str, bytes, int, float, bool, type(None))):
        return x
      # Ensure unknown objects are pickle-safe.
      return repr(x)
    except Exception:
      # Keep a pickle-safe placeholder when conversion is not possible.
      return None

  return jax.tree_util.tree_map(_to_host_leaf, tree)


def load_vivit_model(checkpoint_path: str, config: ml_collections.ConfigDict):
  del config
  try:
    checkpoint_data = checkpoints.restore_checkpoint(checkpoint_path, target=None)
    if checkpoint_data is None:
      return None, None
    logging.info(checkpoint_data.keys())
    if ('params' in checkpoint_data) and ('model_state' in checkpoint_data):
      params = checkpoint_data['params']
      model_state = checkpoint_data['model_state']
    else:
      params = checkpoint_data['optimizer']["target"]
      model_state = checkpoint_data['model_state']
    return params, model_state
  except Exception as e:
    logger.error(f"Failed to load model: {e}")
    return None, None


def _make_srq_rules():
  """Returns the int8 rules shared by calibration and SRQ inference."""
  return [
      qwix.QuantizationRule(
          module_path=".*(Dense|query|key|value|out).*",
          weight_qtype="int8",
          act_qtype="int8",
          act_static_scale=True,
          act_calibration_method="absmax",
          act_batch_axes=(0,),
      )
  ]


def calibrate_srq_activations(flax_model, params, model_state,
                              calibration_videos: List[Tuple], num_frames: int,
                              frame_size: int, extract_backend: str,
                              input_dtype: str):
  """Collects static activation ranges from representative video batches."""
  if not calibration_videos:
    raise ValueError("SRQ requires at least one successfully decoded calibration video.")

  calibration_model = qwix.quantize_model(
      flax_model, qwix.QtProvider(_make_srq_rules()))
  variables = {'params': params, **model_state}
  quant_stats = None
  decoded_count = 0
  for video_path, Start, end, _ in tqdm(
      calibration_videos, desc="SRQ fix", leave=False):
    frames = extract_frames(
        video_path,
        num_frames=num_frames,
        frame_size=frame_size,
        Start_time=float(Start),
        end_time=float(end) if end is not None else None,
        backend=extract_backend,
    )
    if frames is None:
      continue
    batch = prepare_batch(frames, normalize=True, input_dtype=input_dtype)
    calibration_variables = dict(variables)
    if quant_stats is not None:
      calibration_variables['quant_stats'] = quant_stats
    _, mutable_state = calibration_model.apply(
        calibration_variables, batch, train=False, mutable=['quant_stats'])
    quant_stats = mutable_state['quant_stats']
    decoded_count += 1

  if quant_stats is None:
    raise ValueError("SRQ could not decode any calibration video.")
  logger.info("? SRQ activation calibration completed with %d videos.",
              decoded_count)
  return quant_stats


def quantize_vivit_params_srq(flax_model, params, model_state,
                              calibration_videos: List[Tuple], num_frames: int,
                              frame_size: int, extract_backend: str,
                              input_dtype: str):
  """Apply Qwix int8 static-range quantization (SRQ)."""
  try:
    params = jax.tree_util.tree_map(jnp.asarray, params)
    dummy_input = jnp.zeros((1, num_frames, frame_size, frame_size, 3))
    rng = jax.random.PRNGKey(0)

    quant_stats = calibrate_srq_activations(
        flax_model, params, model_state, calibration_videos, num_frames,
        frame_size, extract_backend, input_dtype)
    srq_model = qwix.quantize_model(
        flax_model, qwix.PtqProvider(_make_srq_rules()))

    from functools import partial
    init_fn = partial(srq_model.init, train=False)
    logging.info("Extracting SRQ quantization parameter structure (using eval_shape)...")
    abstract_variables = jax.eval_shape(init_fn, rng, dummy_input)
    abs_srq_params = abstract_variables['params']

    quant_params = qwix.quantize_params(params, abs_srq_params, quant_stats)
    logging.info("? Qwix SRQ workflow success!")
    return quant_params, srq_model
  except Exception as e:
    logging.error(f"? SRQ quantization failed, fallback to original params/model: {e}")
    return params, flax_model


def select_calibration_videos(video_infos: List[Tuple]) -> List[Tuple]:
  """Selects representative CSV videos for SRQ calibration without caching frames."""
  limit = FLAGS.calibration_samples
  selected_infos = video_infos if limit == 0 else video_infos[:limit]
  logger.info("SRQ will calibrate with up to %d videos.", len(selected_infos))
  return selected_infos


def vivit_forward_pass(batch: jnp.ndarray, params, model_state, flax_model,
                       deterministic: bool = True,
                       capture_intermediates: bool = False):
  try:
    variables = {'params': params, **model_state}
    if capture_intermediates:
      try:
        logits, state = flax_model.apply(
            variables, batch, train=False, capture_intermediates=True, mutable=['intermediates'])
        intermediates = _to_host_numpy_tree(state.get('intermediates', {}))
        return logits, intermediates
      except Exception as e:
        logger.warning("Failed to capture intermediates, falling back to normal inference: %s", e)
        return flax_model.apply(variables, batch, train=False), None
    return flax_model.apply(variables, batch, train=False), None
  except Exception as e:
    logger.error(f"Forward pass failed: {e}")
    return None, None


class VideoInferenceResult:
  def __init__(self, video_path: str, video_name: str, label: Optional[str] = None):
    self.video_path = video_path
    self.video_name = video_name
    self.label = label
    self.predicted_idx = None
    self.predicted_label = None
    self.confidence = None
    self.top5_preds = []
    self.success = False
    self.error_msg = None

  def to_dict(self) -> Dict:
    top5_str = ", ".join([f"{l}({p:.4f})" for l, p in self.top5_preds])
    return {
        'video_name': self.video_name,
        'true_label': self.label or 'N/A',
        'predicted_label': self.predicted_label or 'N/A',
        'confidence': f"{self.confidence:.4f}" if self.confidence else 'N/A',
        'top5_predictions': top5_str or 'N/A',
        'correct': str(self.label == self.predicted_label) if self.label else 'N/A',
        'error': self.error_msg or 'None'
    }


def infer_single_video(video_info: Tuple, params, model_state, flax_model,
                       label_manager: LabelManager, num_frames: int = 32,
                       frame_size: int = 224, extract_backend: str = 'cv2',
                       input_dtype: str = 'float32',
                       capture_intermediates: bool = False,
                       intermediate_dir: Optional[Path] = None, cnt:int=100) -> VideoInferenceResult:
  video_path, Start, end, label = video_info
  result = VideoInferenceResult(video_path, Path(video_path).name, label)

  try:
    frames = extract_frames(
        video_path,
        num_frames=num_frames,
        frame_size=frame_size,
        Start_time=float(Start),
        end_time=float(end) if end is not None else None,
        backend=extract_backend,
    )

    if frames is None:
      result.error_msg = f"Frame extraction failed({extract_backend})"
      return result

    #logging.info("checkpoint 2: successfully extracted frames with %s", extract_backend)

    batch = prepare_batch(frames, normalize=True, input_dtype=input_dtype)
    logging.info(f"batch shape: {batch.shape}")
    
    
    logits, intermediates = vivit_forward_pass(
        batch,
        params,
        model_state,
        flax_model,
        capture_intermediates=capture_intermediates)
    
    if logits is None:
      result.error_msg = "Forward pass failed"
      return result
    
    if capture_intermediates and intermediate_dir is not None:
      logging.info("intermediate")
      safe_name = Path(video_path).stem.replace("/", "_")
      out_path = intermediate_dir / f"{safe_name}.pkl"
      logging.info(intermediates.keys())      
      logging.info(intermediates['SpatialTransformer'].keys())
      #============================== output video frame ===============================
      base_dir = FLAGS.output_dir + "video_decode"
      logging.info("--ricky check --")
      target_dir = Path(base_dir+"_in(after conv & pos-embedding)")
      res_path = target_dir / f"./sample_video_{cnt}_in.txt"
      res_path.parent.mkdir(parents=True, exist_ok=True)
      logging.info(f"Processing smaple video {cnt}")
      logging.info(target_dir)
      # x = intermediates['SpatialTransformer']['encoderblock_0']['layer_norm_input_1'][0].flatten().tolist()
      # y = intermediates['SpatialTransformer']['encoder_output_after_layernorm'][0].flatten().tolist()
      # logging.info(f"intermediate input{cnt}, length: {len(x)}")
      # with open(res_path, "w") as f:
      #   for i in range(len(x)):
      #     if (i % 64 == 0 and i != 0):
      #       f.write("\n")
      #     f.write(f"{x[i]} ")
      # # video outputs
      # target_dir = Path(base_dir+"_out")
      # res_path_out = target_dir / f"./sample_video_{cnt}_out.txt"
      # res_path_out.parent.mkdir(parents=True, exist_ok=True)
      # #y = logits.flatten().tolist()
      # logging.info("--- intermediate path check---")
      # logging.info(res_path)
      # logging.info(res_path_out)
      # with open(res_path_out, "w") as f:
      #   for i in range(len(y)):
      #     if (i % 64 == 0 and i != 0):
      #       f.write("\n")
      #     f.write(f"{y[i]} ")
      #=================================================================================

      try:
        with open(out_path, 'wb') as f:
          import pickle
          pickle.dump(intermediates, f, protocol=pickle.HIGHEST_PROTOCOL)
      except Exception as e:
        logger.warning("saving intermediates fail(%s): %s", out_path, e)

    #logging.info("checkpoint 3: successfully got logits from model")

    probs = jax.nn.softmax(logits[0])
    pred_idx = int(jnp.argmax(probs))
    result.predicted_idx = pred_idx
    result.predicted_label = label_manager.get_label(pred_idx)
    result.confidence = float(probs[pred_idx])

    #logging.info("checkpoint 4: predicted label = %s with confidence %.4f", result.predicted_label, result.confidence)

    top5_indices = jnp.argsort(probs)[-5:][::-1]
    for idx in top5_indices:
      idx = int(idx)
      result.top5_preds.append((label_manager.get_label(idx), float(probs[idx])))

    logging.info("checkpoint 5: top-5 predictions = %s", result.top5_preds)

    # Explicitly release per-video tensors.
    del frames, batch, logits, probs, top5_indices, intermediates
    gc.collect()

    result.success = True
  except Exception as e:
    result.error_msg = str(e)
    logger.error(f"Inference {video_path} fail: {e}")
  return result


def batch_inference(video_infos: List[Tuple], calibration_video_infos: List[Tuple],
                    checkpoint_path: str,
                    config: ml_collections.ConfigDict,
                    label_manager: LabelManager,
                    num_workers: int = 4,
                    num_frames: int = 32,
                    frame_size: int = 224,
                    extract_backend: str = 'cv2') -> List[VideoInferenceResult]:
  params, model_state = load_vivit_model(checkpoint_path, config)
  if params is None:
    logger.error("? Failed to load model")
    return []
  else:
    logger.info("? Loaded params and model state successfully.")
  from scenic.projects.vivit import model as vivit_model_lib
  flax_model = vivit_model_lib.get_model_cls(config.model_name)(
      config, {'num_classes': config.num_classes}).flax_model

  calibration_videos = select_calibration_videos(calibration_video_infos)
  # SRQ first calibrates static activation ranges, then quantizes weights/scales.
  params, flax_model = quantize_vivit_params_srq(
      flax_model, params, model_state, calibration_videos, num_frames, frame_size,
      extract_backend, FLAGS.input_dtype)

  if num_workers != 1:
    logger.warning("?? --num_workers=%s.", num_workers)

  results = []
  intermediate_path = None
  if FLAGS.capture_intermediates:
    if not FLAGS.intermediate_dir:
      raise ValueError("--intermediate_dir is required when --capture_intermediates is enabled")
    intermediate_path = Path(FLAGS.intermediate_dir)
    intermediate_path.mkdir(parents=True, exist_ok=True)

  with tqdm(total=len(video_infos), desc="Inference done") as pbar:
    cnt = 0
    for video_info in video_infos:
      results.append(
          infer_single_video(
              video_info,
              params,
              model_state,
              flax_model,
              label_manager,
              num_frames,
              frame_size,
              extract_backend,
              FLAGS.input_dtype,
              FLAGS.capture_intermediates,
              intermediate_path,
              cnt
          ))
      pbar.update(1)
      cnt +=1
  return results


class AccuracyStatistics:
  def __init__(self, results: List[VideoInferenceResult]):
    self.results = results
    self.calculate()

  def calculate(self):
    self.total = len(self.results)
    self.successful = sum(1 for r in self.results if r.success)
    self.failed = self.total - self.successful
    valid_results = [r for r in self.results if r.success and r.label]
    self.evaluated = len(valid_results)

    if self.evaluated > 0:
      self.correct_count = sum(1 for r in valid_results if r.label == r.predicted_label)
      self.accuracy = self.correct_count / self.evaluated
      self.top5_correct_count = sum(
          1 for r in valid_results if any(label == r.label for label, _ in r.top5_preds))
      self.top5_accuracy = self.top5_correct_count / self.evaluated
    else:
      self.correct_count = 0
      self.accuracy = 0.0
      self.top5_correct_count = 0
      self.top5_accuracy = 0.0

    self.per_class_stats = {}
    for result in valid_results:
      self.per_class_stats.setdefault(result.label, {'total': 0, 'correct': 0})
      self.per_class_stats[result.label]['total'] += 1
      if result.label == result.predicted_label:
        self.per_class_stats[result.label]['correct'] += 1

  def print_summary(self):
    logger.info("\n" + "=" * 60)
    logger.info("?? Inference result")
    logger.info("=" * 60)
    logger.info(f"\nTotal videos: {self.total}")
    logger.info(f"Inference success: {self.successful}")
    logger.info(f"Inference fail: {self.failed}")
    logger.info(f"Evaluated samples: {self.evaluated}")
    if self.evaluated > 0:
      logger.info(f"\n?? Top-1 Accuracy: {self.accuracy * 100:.2f}% ({self.correct_count}/{self.evaluated})")
      logger.info(f"?? Top-5 Accuracy: {self.top5_accuracy * 100:.2f}% ({self.top5_correct_count}/{self.evaluated})")
    logger.info("=" * 60 + "\n")


def load_csv_labels(csv_path: str, video_dir: str) -> List[Tuple]:
  try:
    df = pd.read_csv(csv_path)
    video_infos = []
    for _, row in df.iterrows():
      video_full_path = os.path.join(video_dir, row['video_path'])
      if not Path(video_full_path).exists():
        logger.warning(f"??  Video not found: {video_full_path}")
        continue
      video_infos.append((video_full_path, float(row['start']), float(row['end']), row.get('label', None)))
    logger.info(f"? Loaded {len(video_infos)}  video labels")
    return video_infos
  except Exception as e:
    logger.error(f"Loaded CSV fail: {e}")
    return []


def get_all_videos_in_dir(video_dir: str) -> List[Tuple]:
  video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv'}
  video_infos = []
  for filename in sorted(os.listdir(video_dir)):
    if Path(filename).suffix.lower() in video_extensions:
      video_infos.append((os.path.join(video_dir, filename), 0.0, None, None))
  return video_infos


def save_results_to_csv(results: List[VideoInferenceResult], output_path: str):
  pd.DataFrame([r.to_dict() for r in results]).to_csv(output_path, index=False, encoding='utf-8')
  logger.info(f"? Results saved to: {output_path}")


def main(argv):
  del argv
  if not FLAGS.checkpoint_path:
    raise ValueError("Missing required argument:  --checkpoint_path")
  if not FLAGS.video_dir:
    raise ValueError("Missing required argument:  --video_dir")
  if not FLAGS.label_map_path:
    raise ValueError("Missing required argument:  --label_map_path")


  output_dir = Path(FLAGS.output_dir)
  output_dir.mkdir(parents=True, exist_ok=True)
  print(output_dir)
  label_manager = LabelManager(FLAGS.label_map_path)
  label_manager.print_sample(num_samples=10)

  if FLAGS.csv_path and Path(FLAGS.csv_path).exists():
    video_infos = load_csv_labels(FLAGS.csv_path, FLAGS.video_dir)
  else:
    video_infos = get_all_videos_in_dir(FLAGS.video_dir)

  if not video_infos:
    logger.error("? No videos found")
    return
  logging.info("Processing calibration dataset")

  calibration_csv_path = FLAGS.calibration_csv_path or FLAGS.csv_path
  calibration_video_dir = FLAGS.calibration_video_dir or FLAGS.video_dir
  if calibration_csv_path and Path(calibration_csv_path).exists():
    calibration_video_infos = load_csv_labels(
        calibration_csv_path, calibration_video_dir)
  else:
    calibration_video_infos = get_all_videos_in_dir(calibration_video_dir)
  if not calibration_video_infos:
    raise ValueError("SRQ No videos found in SRQ calibration dataset")

  config = ml_collections.ConfigDict({
      'model_name': 'vivit_classification',
      'num_classes': 400, #label_manager.num_classes(),
      'model': ml_collections.ConfigDict()
  })
  config.model.hidden_size = 768
  config.model.attention_config = ml_collections.ConfigDict()
  config.model.attention_config.type = 'factorized_encoder'
  config.model.patches = ml_collections.ConfigDict()
  config.model.spatial_transformer = ml_collections.ConfigDict()
  config.model.spatial_transformer.num_heads = 12
  config.model.spatial_transformer.mlp_dim = 3072
  config.model.spatial_transformer.num_layers = 12
  config.model.temporal_transformer = ml_collections.ConfigDict()
  config.model.temporal_transformer.num_heads = 12
  config.model.temporal_transformer.mlp_dim = 3072
  config.model.temporal_transformer.num_layers = 12
  config.model.representation_size = None
  config.model.classifier = 'token'
  config.model.attention_dropout_rate = 0.1
  config.model.dropout_rate = 0.1
  config.model_dtype_str = 'float32'
  config.model.temporal_encoding_config = ml_collections.ConfigDict()
  config.model.temporal_encoding_config.method = '3d_conv'
  config.model.patches.size = (16, 16, 2)
  config.model.temporal_encoding_config.kernel_init_method = 'central_frame_initializer'
  # Applies when temporal_encoding_config.method='temporal_sampling'
  config.model.temporal_encoding_config.n_sampled_frames = 16  # Unused here.

  logging.info("Start")

  results = batch_inference(
      video_infos,
      calibration_video_infos,
      FLAGS.checkpoint_path,
      config,
      label_manager,
      num_workers=FLAGS.num_workers,
      num_frames=FLAGS.num_frames,
      frame_size=FLAGS.frame_size,
      extract_backend=FLAGS.extract_backend,
  )

  stats = AccuracyStatistics(results)
  stats.print_summary()

  if FLAGS.save_predictions:
    save_results_to_csv(results, str(output_dir / "predictions_0304.csv"))

  logger.info(f"? Inference, success result save to: {output_dir}")


if __name__ == "__main__":
  app.run(main)

"""
python run_inference_batch_v3.py \
  --checkpoint_path=/users/undergraduate/rjchen25/scenic-vivit/train/train_0301_5/checkpoint_114001 \
  --video_dir=/users/undergraduate/rjchen25/kinetic400-test/test_datasets/videos_val/ \
  --csv_path=/users/undergraduate/rjchen25/kinetic400-test/test_datasets/output.csv \
  --label_map_path=/users/undergraduate/rjchen25/k400/csv_files/kinetics_400_labels.csv \
  --output_dir=./vivit_results \
  --num_frames=32 \
  --frame_size=224 \
  --num_workers=4 \
  --extract_backend=ffmpeg > inf_0304.log 2>&1
"""
"""
python run_inference_batch_v4.py \
  --checkpoint_path=/users/undergraduate/rjchen25/scenic-vivit/train/checkpoints/checkpoint_3596490 \
  --video_dir=/users/undergraduate/rjchen25/k400/val_vid \
  --csv_path=/users/undergraduate/rjchen25/k400/csv_files/mini_val_set.csv \
  --label_map_path=/users/undergraduate/rjchen25/k400/csv_files/kinetics_400_labels.csv \
  --output_dir=./vivit_results \
  --num_frames=32 \
  --frame_size=224 \
  --num_workers=4 \
  --capture_intermediates=True \
  --intermediate_dir=./vivit_intermediates_0710 \
  --extract_backend=cv2 > inf_0710.log 2>&1

python ./run_inference_batch_v4_qt.py \
  --checkpoint_path /users/undergraduate/rjchen25/scenic-vivit/train/checkpoints/checkpoint_3596490 \
  --label_map_path /users/undergraduate/rjchen25/k400/csv_files/kinetics_400_labels.csv \
  --calibration_csv_path /users/undergraduate/rjchen25/k400/csv_files/mini_1000_k400_train.csv \
  --calibration_video_dir /users/undergraduate/rjchen25/k400/train_vid \
  --calibration_samples 1000 \
  --csv_path /users/undergraduate/rjchen25/k400/csv_files/k400_val_total.csv \
  --video_dir /users/undergraduate/rjchen25/k400/val_vid  > qt_0805_.log 2>&1



python run_inference_batch_v4.py \
  --checkpoint_path=/users/undergraduate/rjchen25/scenic-vivit/checkpoint/scenic-ckpt/checkpoint_300 \
  --video_dir=/users/undergraduate/rjchen25/k400/test_vid \
  --csv_path=/users/undergraduate/rjchen25/k400/csv_files/k400_test_total.csv \
  --label_map_path=/users/undergraduate/rjchen25/k400/csv_files/kinetics_400_labels.csv \
  --output_dir=./vivit_results \
  --num_frames=32 \
  --frame_size=224 \
  --num_workers=4 \
  --capture_intermediates=False \
  --intermediate_dir=./vivit_intermediates_0715_1 \
  --extract_backend=cv2 > inf_0715_1.log 2>&1
"""
