import pathlib
import onnxruntime as ort
import numpy as np
from PIL import Image

def preprocess_image(image_path, target_size=(1024, 1024)):
    img = Image.open(image_path).convert("RGB")
    img = img.resize(target_size, Image.Resampling.LANCZOS)
    img_array = np.array(img).astype(np.float32) / 255.0
    img_array = np.transpose(img_array, (2, 0, 1))  # HWC to CHW
    return img_array

def create_batch(image_paths, target_size=(1024, 1024)):
    batch = [preprocess_image(img_path, target_size) for img_path in image_paths]
    return np.stack(batch, axis=0)  # [batch_size, 3, 1024, 1024]

def apply_sigmoid(x):
    return 1 / (1 + np.exp(-x))

def normalize_output(output, target_size=(1024, 1024)):
    output = np.squeeze(output)
    if np.max(output) > 1 or np.min(output) < 0:
        output = (output - np.min(output)) / (np.max(output) - np.min(output))
    output = np.clip(output, 0, 1)
    output_resized = np.array(
        Image.fromarray((output * 255).astype(np.uint8)).resize(target_size, Image.Resampling.LANCZOS)
    ) / 255.0
    return output_resized

# Function to apply masks to the original images
def apply_masks(image_paths, masks):
    results = []
    for img_path, mask in zip(image_paths, masks):
        # Load the original image
        original_img = Image.open(img_path).convert("RGBA")
        
        # Resize the mask to match the image size
        mask_img = Image.fromarray(mask).resize(original_img.size, Image.Resampling.LANCZOS)
        
        # Normalize mask to range [0, 255]
        mask_array = np.array(mask_img).astype(np.float32)
        mask_normalized = (mask_array - mask_array.min()) / (mask_array.max() - mask_array.min()) * 255.0
        alpha = Image.fromarray(mask_normalized.astype(np.uint8))
        
        # Apply the alpha channel to the original image
        original_img.putalpha(alpha)
        results.append(original_img)
    return results


def process_model(model_path, image_paths, output_paths):
    session = ort.InferenceSession(model_path)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    batch = create_batch(image_paths)
    outputs = session.run([output_name], {input_name: batch})[0]

    print(f"Output shape: {outputs.shape}")
    print(f"Raw output range: min={np.min(outputs)}, max={np.max(outputs)}")

    outputs = apply_sigmoid(outputs)
    print(f"Post-sigmoid range: min={np.min(outputs)}, max={np.max(outputs)}")

    masks = [normalize_output(outputs[i]) for i in range(outputs.shape[0])]
    for i, mask in enumerate(masks):
        debug_mask = Image.fromarray((mask * 255).astype(np.uint8))
        debug_mask.save(f"debug_mask_{i}.png")

    results = apply_masks(image_paths, masks)
    for result_img, output_path in zip(results, output_paths):
        result_img.save(output_path)
        print(f"Processed image saved to {output_path}")


input_dir = pathlib.Path("./input_images")
output_dir = pathlib.Path("./output_images")
model_path = "/home/swirx/dev/projects/python/rmbg_py/models/rmbg-1.4.onnx"

output_dir.mkdir(parents=True, exist_ok=True)

extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

image_paths = [
    str(f) for f in input_dir.iterdir() 
    if f.suffix.lower() in extensions
]

output_paths = [
    str(output_dir / (pathlib.Path(f).stem + ".png")) 
    for f in image_paths
]

if not image_paths:
    print(f"No images found in {input_dir}")
else:
    print(f"Found {len(image_paths)} images. Starting processing...")
    process_model(model_path, image_paths, output_paths)