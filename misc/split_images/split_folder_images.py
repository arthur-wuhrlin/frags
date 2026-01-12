import os
import shutil
from PIL import Image

def split_images(input_folder, output_folder):
  for root, dirs, files in os.walk(input_folder):
    # Compute corresponding output directory
    rel_path = os.path.relpath(root, input_folder)
    out_dir = os.path.join(output_folder, rel_path)
    os.makedirs(out_dir, exist_ok=True)

    for file in files:
      if 'error' in file.lower():
        continue
      if not file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
        continue

      # Parse filename
      parts = file.rsplit('.', 1)[0].split('_')
      if len(parts) < 3:
        continue  # Unexpected filename format

      scene_name = parts[0]
      method = parts[1:-1]
      idx = parts[-1]
      file_path = os.path.join(root, file)

      # Open image and split
      with Image.open(file_path) as img:
        w, h = img.size
        mid = w // 2
        gt_img = img.crop((0, 0, mid, h))
        method_img = img.crop((mid, 0, w, h))

        # Save ground truth
        gt_name = f"{scene_name}_ground_truth_{idx}.png"
        gt_path = os.path.join(out_dir, gt_name)
        gt_img.save(gt_path)

        # Save method result (right part) with original name
        method_path = os.path.join(out_dir, file)
        method_img.save(method_path)

if __name__ == "__main__":
  input_folder = "eval\\FRAGS\\images"
  output_folder = "eval\\FRAGS\\images_test_2"
  split_images(input_folder, output_folder)