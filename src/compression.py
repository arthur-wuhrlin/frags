from gsplat.compression import PngCompression
import numpy as np
from constants import OCTREE_NODE_MAX_GS
from simple_trainer import Runner, Config
from splats import Splats, TrainingSplatsLayer
import torch
import os
import json
import time

SPLATS_LAYER_DIR = "results/lapis/360_v2/bicycle/pt"
SPLATS_LAYER_PATH = SPLATS_LAYER_DIR + "/splats.json"
SPLATS_FILE_NAME = "splats_29999.pt"
SPLATS_FILEPATH = SPLATS_LAYER_DIR + "/" + SPLATS_FILE_NAME
get_pt_file_drom_layer_idx = lambda idx : SPLATS_LAYER_DIR + f"/{idx}/{SPLATS_FILE_NAME}"
COMPRESSION_OUT_DIR = "benchmarks/compression/data"

def compute_dir_size(folder_path):
  total_size = 0
  for dirpath, _, filenames in os.walk(folder_path):
    for f in filenames:
      fp = os.path.join(dirpath, f)
      if os.path.isfile(fp):
        total_size += os.path.getsize(fp)
  return total_size

def sogs_compute_loaded_size(folder_path):
  with open(folder_path + '/meta.json', 'r') as f:
    meta: dict = json.load(f)
  
  loaded_size = 0
  for key, param in meta.items():
    shape = tuple(param["shape"])
    dtype = np.dtype(param["dtype"])
    num_elements = np.prod(shape)
    itemsize = dtype.itemsize
    loaded_size += num_elements * itemsize
  return loaded_size  

def lapis_compute_stored_size(filepath):
  return os.path.getsize(filepath)
 
def lapis_compute_loaded_size(filepath):
  splats = Splats.load(filepath)
  size = 0
  for v in splats.values():
    size += v.numel() * v.element_size()
  return size

def size_info():
  sogs_stored_size = compute_dir_size(COMPRESSION_OUT_DIR)
  sogs_loaded_size = sogs_compute_loaded_size(COMPRESSION_OUT_DIR)

  def format_size(size_bytes):
    if size_bytes < 1024:
      return f"{size_bytes} B"
    elif size_bytes < 1024 ** 2:
      return f"{size_bytes / 1024:.2f} KB"
    elif size_bytes < 1024 ** 3:
      return f"{size_bytes / (1024 ** 2):.2f} MB"
    else:
      return f"{size_bytes / (1024 ** 3):.2f} GB"

  sogs_stored_size_fmt = format_size(sogs_stored_size)
  sogs_loaded_size_fmt = format_size(sogs_loaded_size)

  return sogs_loaded_size_fmt, sogs_stored_size_fmt

def evaluate_compression_quality(splats: torch.nn.ParameterDict, compression_class: PngCompression, layer_idx: int = 0, data_factor: int = 16, size: int) -> dict:
  compression_class.compress(compress_dir=f"{COMPRESSION_OUT_DIR}/{size}/compr", splats=splats.cuda())
  t0 = time.time_ns()
  compressed_splats = compression_class.decompress(compress_dir=f"{COMPRESSION_OUT_DIR}/{size}/compr")
  t1 = time.time_ns()
  # print(f"Duration of decompression : {(t1 - t0) / 1e6}ms.")
  runner = Runner(0, 0, 1, Config(data_factor=data_factor))

  # print(f"---- Evaluating Compressed Splats ----")
  runner.splats = TrainingSplatsLayer(compressed_splats).cuda()
  stats = {}
  stats["compressed"] = runner.eval(0)

  # print(f"---- Evaluating on Layered Splats ----")
  runner.splats = TrainingSplatsLayer(splats).cuda()
  stats["original"] = runner.eval(0)
  stats["original"]["size"], stats["compressed"]["size"] = size_info()

  return stats

if __name__ == "__main__":
  splats = torch.load(SPLATS_FILEPATH, weights_only=False)
  downsize_factors = [0.25, 0.5, 0.75, 1.0]
  sizes = [OCTREE_NODE_MAX_GS, 2* OCTREE_NODE_MAX_GS, 4*OCTREE_NODE_MAX_GS, 8*OCTREE_NODE_MAX_GS]
  n_gaussians = splats['means'].shape[0]

  results = []

  for size in sizes:
    downsize_n_gaussian = size #int(downsize_factor * splats['means'].shape[0])
    downsized_splats = torch.nn.ParameterDict({key: param[:downsize_n_gaussian] for key, param in splats.items()}).cuda()
    nearest_square_gaussians = int(downsize_n_gaussian ** 0.5) ** 2

    compression_class = PngCompression()
    stats = evaluate_compression_quality(splats=downsized_splats, compression_class=compression_class, downsize_n_gaussian)
    stats['gs'] = {"default": downsize_n_gaussian, "nearest_square": nearest_square_gaussians}
    results.append(stats)

  # Pretty print results with ratios
  def parse_size(size_str):
    size_str = size_str.strip().upper()
    if size_str.endswith("KB"):
      return float(size_str[:-2]) * 1024
    elif size_str.endswith("MB"):
      return float(size_str[:-2]) * 1024 * 1024
    elif size_str.endswith("GB"):
      return float(size_str[:-2]) * 1024 * 1024 * 1024
    elif size_str.endswith("B"):
      return float(size_str[:-1])
    else:
      return float(size_str)

  for i, res in enumerate(results):
    print(f"\n--- Downsize factor: {downsize_factors[i]} ---")
    print(f"Num Gaussians: {res['gs']['default']} (nearest square: {res['gs']['nearest_square']})")
    print("Metric           | Original      | Compressed    | Ratio (Comp/Orig)")
    print("-" * 62)
    for metric in ['psnr', 'ssim', 'lpips', 'ellipse_time', 'num_GS']:
      orig = res['original'][metric]
      comp = res['compressed'][metric]
      ratio = comp / orig if orig != 0 else float('nan')
      print(f"{metric:<16} | {orig:<13.4f} | {comp:<13.4f} | {ratio:<.4f}")
    # Handle size separately (parse MB/KB/GB)
    orig_size = parse_size(res['original']['size'])
    comp_size = parse_size(res['compressed']['size'])
    size_ratio = comp_size / orig_size if orig_size != 0 else float('nan')
    print(f"{'size':<16} | {res['original']['size']:<13} | {res['compressed']['size']:<13} | {size_ratio:<.4f}")