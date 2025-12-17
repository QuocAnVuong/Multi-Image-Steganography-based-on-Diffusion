import numpy as np
import cv2
import argparse
import os
from PIL import Image
from torchvision import transforms
import torch

# Import common functionality
from common import ODESolve, load_image, load_VAE, ldm_stable, device
from TestChaotic import make_bitstream_from_image, bitstream_to_noise, lorenz_sequence, scramble_image

def apply_last_noise(vae, latent_image, a, x0, dt, init_state, secret_image_path):
    """Apply chaotic noise encoding to latent image using VAE.
    
    Args:
        vae: VAE model for encoding
        latent_image: Input latent image
        a, x0, dt, init_state: Chaotic system parameters
        secret_image_path: Path to the secret image to embed
    """
    input_shape = (256, 256, 3)
    output_shape = (512, 512, 3)
    
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])
    
    # Load the secret image from the provided path
    if not os.path.exists(secret_image_path):
        raise FileNotFoundError(f"Secret image not found at: {secret_image_path}")
    
    pil_img = Image.open(secret_image_path).convert("RGB")
    img = transform(pil_img).to(device).unsqueeze(0)  # [1,C,H,W]
    secret, *_ = vae.encode(img)
    
    # LOSSLESS conversion: Split float32 into 4 uint8 bytes
    secret_np = secret.cpu().numpy()[0].transpose(1, 2, 0)  # [H,W,C] float32
    original_shape = secret_np.shape
    
    # Ensure contiguous memory layout for view operation
    secret_np = np.ascontiguousarray(secret_np)
    
    # Convert float32 to raw bytes (4 bytes per float)
    byte_view = secret_np.view(np.uint8)
    
    # Reshape to [H, W, C*4] where the last dimension contains 4 bytes per original float
    secret_bytes = byte_view.reshape(original_shape[0], original_shape[1], original_shape[2] * 4)
    
    # Now we need to handle the expanded dimensions in our bitstream
    n_bits = 2 
    
    # Process the entire byte array as one unit
    bitstream = make_bitstream_from_image(secret_bytes, n_bits, a, x0, dt, init_state)
    noise = bitstream_to_noise(bitstream, n_bits, output_shape)
    seq_noise = lorenz_sequence(np.prod(output_shape[:-1]), dt, init_state)
    noise = scramble_image(noise, seq_noise)
    
    # Use modular arithmetic instead of overflow handling for reversibility
    overflow_mask = (latent_image + noise) > 255
    combined = np.where(overflow_mask, 
                           latent_image - noise,
                           latent_image + noise)
    latent_noise = combined.astype(np.uint8)
    
    assert latent_noise.max() <= 255, f"Maximum value {latent_noise.max()} exceeds 255"
    assert latent_noise.min() >= 0, f"Minimum value {latent_noise.min()} is below 0"
    assert latent_noise.dtype == np.uint8, f"Expected uint8, got {latent_noise.dtype}"
    
    return latent_noise

def get_noise(latent_image, a, x0, dt, init_state):
    """Generate chaotic noise from latent image."""
    input_shape = (512, 512, 3)
    output_shape = (512, 512, 3)

    secret_np = latent_image
    n_bits = 8
    bitstream = make_bitstream_from_image(secret_np, n_bits, a, x0, dt, init_state)
    noise = bitstream_to_noise(bitstream, n_bits, output_shape)
    seq_noise = lorenz_sequence(np.prod(output_shape[:-1]), dt, init_state)
    noise = scramble_image(noise, seq_noise)
    noise = noise.astype(np.uint8)

    return noise

if __name__ == "__main__":
    seed = 42
    np.random.seed(seed)
    torch.manual_seed(seed)

    parser = argparse.ArgumentParser()
    parser.add_argument('--image_path', type=str, default='./asserts/1.png', help='test image path')
    parser.add_argument('--secret_image', type=str, required=True, help='Path to secret image to embed')
    parser.add_argument('--private_key', type=str, default='Effiel tower', help='text prompt of the private key')
    parser.add_argument('--public_key', type=str, default='a tree', help='text prompt of the public key')
    parser.add_argument('--save_path', type=str, default='./output', help='output save path')
    parser.add_argument('--num_steps', type=int, default=50, help='sampling step of DDIM')        
    args = parser.parse_args()

    if not os.path.exists(args.save_path):
        os.makedirs(args.save_path)

    ode = ODESolve(ldm_stable, args.num_steps)

    image_path = args.image_path
    prompt_1 = args.private_key
    prompt_2 = args.public_key

    offsets = (0, 0, 0, 0)
    image_gt, h, w = load_image(image_path, *offsets, resize=True)
    a = np.random.uniform(0.1, 0.9)
    x0 = np.random.uniform(0.0, 1.0)
    dt = np.random.uniform(0.001, 0.02)
    init_state = tuple(np.random.uniform(-1.0, 1.0, size=3))

    vae = load_VAE("model.ckpt")

    image_gt_latent = ode.image2latent(image_gt)
    cv2.imwrite("{:s}/gt.png".format(args.save_path), cv2.cvtColor(image_gt, cv2.COLOR_RGB2BGR))

    # Hide process
    latent_noise = ode.invert(prompt_1, image_gt_latent, is_forward=True)
    image_hide_latent = ode.invert(prompt_2, latent_noise, is_forward=False)

    # Save container image
    image_hide = ode.latent2image(image_hide_latent)
    image_hide_noise = apply_last_noise(vae, image_hide, a, x0, dt, init_state, secret_image_path=args.secret_image)
    
    noise = get_noise(image_hide, a, x0, dt, init_state)
    cv2.imwrite("{:s}/hide_noise.png".format(args.save_path), cv2.cvtColor(noise, cv2.COLOR_RGB2BGR))
    print(f"Noise image save at 'output/hide_noise.png'")
    cv2.imwrite("{:s}/hide.png".format(args.save_path), cv2.cvtColor(image_hide_noise, cv2.COLOR_RGB2BGR))
    print(f"Stego image save at 'output/hide.png'")