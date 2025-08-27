import os
from PIL import Image
from tqdm import tqdm

def downscale_images(input_dir, downscale_factor):
    images_dir = os.path.join(input_dir, 'images')
    output_dir = os.path.join(input_dir, f'images_{downscale_factor}')
    os.makedirs(output_dir, exist_ok=True)

    for filename in os.listdir(images_dir):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff')):
            input_path = os.path.join(images_dir, filename)
            output_path = os.path.join(output_dir, filename)
            with Image.open(input_path) as img:
                new_size = (
                    max(1, img.width // downscale_factor),
                    max(1, img.height // downscale_factor)
                )
                downscaled_img = img.resize(new_size, Image.LANCZOS)
                downscaled_img.save(output_path)

# Example usage:
# downscale_images('/path/to/dataset', 4)
if __name__ == "__main__":
    datasets =  ["bicycle","bonsai","counter", "flowers","garden","kitchen","room","stump","treehill"] # ["drjohnson", "playroom", "train", "truck"]

    for name in tqdm(datasets):
        downscale_images(f"data/360_v2/{name}", 16)
