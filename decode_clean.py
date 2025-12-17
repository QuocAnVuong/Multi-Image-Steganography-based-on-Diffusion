import numpy as np
import cv2
import argparse
import os
from PIL import Image
import torch
from torchvision.utils import save_image

# Import common functionality
from common import ODESolve, load_image, load_VAE, ldm_stable, device
from TestChaotic import make_bitstream_from_image, bitstream_to_noise, lorenz_sequence, scramble_image, inverse_scramble_image, bits_from_noise, image_from_bitstream

def apply_last_noise(latent_image, a, x0, dt, init_state):
    """Apply chaotic noise to latent image for steganography."""
    input_shape = (64, 64, 3)
    output_shape = (512, 512, 3)

    pil = Image.open("original_torch.png").convert("RGB")
    pil_small = pil.resize((input_shape[0], input_shape[1]), resample=Image.LANCZOS)
    secret_np = np.array(pil_small, dtype=np.uint8)

    cv2.imwrite("original_np.png", cv2.cvtColor(secret_np, cv2.COLOR_RGB2BGR))
    
    n_bits = 2
    bitstream = make_bitstream_from_image(secret_np, n_bits, a, x0, dt, init_state)
    noise = bitstream_to_noise(bitstream, n_bits, output_shape)
    seq_noise = lorenz_sequence(np.prod(output_shape[:-1]), dt, init_state)
    noise = scramble_image(noise, seq_noise)
    
    latent_image = latent_image.astype(np.uint16)
    noise = noise.astype(np.uint16)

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
    """Generate noise from latent image."""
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

def decode_image(latent_image, a, x0, dt, init_state):
    """Decode hidden image from latent representation."""
    input_shape = (512, 512, 3)
    output_shape = (512, 512, 3)
    n_bits = 8

    # Inverse-scramble
    seq_noise = lorenz_sequence(np.prod(output_shape[:-1]), dt, init_state)
    loaded = inverse_scramble_image(latent_image, seq_noise)

    # Recover the bitstream and the small image
    recovered_bits = bits_from_noise(loaded, n_bits, input_shape)
    recovered_np = image_from_bitstream(
        recovered_bits, *input_shape, a, x0, dt, init_state
    )
    
    # cv2.imwrite("recovered_image.png", cv2.cvtColor(recovered_np, cv2.COLOR_RGB2BGR))
    # print(f"Recovered image save at 'recovered_image.png'")
    
    return recovered_np

def decode_noise(model, noise, a, x0, dt, init_state):
    """Decode noise to recover hidden data using VAE."""
    input_shape = (64, 64, 12)
    original_shape = (64, 64, 3)
    output_shape = (512, 512, 3)
    n_bits = 2
    
    # Inverse-scramble
    seq_noise = lorenz_sequence(np.prod(output_shape[:-1]), dt, init_state)
    loaded = inverse_scramble_image(noise, seq_noise)
    
    # Recover the bitstream and the byte array
    recovered_bits = bits_from_noise(loaded, n_bits, input_shape)
    recovered_bytes = image_from_bitstream(
        recovered_bits, *input_shape, a, x0, dt, init_state
    )
    
    # LOSSLESS reconstruction: Convert bytes back to float32
    # Reshape to flatten the byte dimension
    flat_bytes = recovered_bytes.reshape(original_shape[0], original_shape[1], -1)
    
    # Ensure contiguous memory layout for view operation
    flat_bytes = np.ascontiguousarray(flat_bytes)
    
    # View the bytes as float32 (4 bytes = 1 float32)
    recovered_float32 = flat_bytes.view(np.float32).reshape(original_shape)
    
    # Convert back to torch tensor - NO LOSS of precision
    recovered_t = (
        torch.from_numpy(recovered_float32)  # [H,W,C] - keep original float32 values
             .permute(2, 0, 1)               # [C,H,W]
             .float()                        # ensure float32
             .unsqueeze(0)                   # [1,C,H,W]
    ).to(device)
    
    # Decode with VAE
    recon = model.decode(recovered_t)
    
    # Save image (using CPU tensor)
    save_image(recon, "./output/recovered_secret.png")
    print(f"Recovered secret save at 'output/recovered_secret.png'")

    return recon

if __name__ == "__main__":
    seed = 42
    np.random.seed(seed)
    torch.manual_seed(seed)

    parser = argparse.ArgumentParser()
    parser.add_argument('--image_path', type=str, default='./asserts/1.png', help='test image path')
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

    rev_prompt_1 = prompt_1
    rev_prompt_2 = prompt_2

    offsets = (0, 0, 0, 0)
    image_gt, h, w = load_image(image_path, *offsets, resize=True)
    a = np.random.uniform(0.1, 0.9)
    x0 = np.random.uniform(0.0, 1.0)
    dt = np.random.uniform(0.001, 0.02)
    init_state = tuple(np.random.uniform(-1.0, 1.0, size=3))

    vae = load_VAE("model.ckpt")

    # Get Stego image
    pil = Image.open("./output/hide_noise.png").convert("RGB")
    pil_small = pil.resize((512, 512), resample=Image.LANCZOS)
    noise = np.array(pil_small, dtype=np.uint8)
    image = decode_image(noise, a, x0, dt, init_state)

    # Get Stego image 2
    pil = Image.open("./output/hide.png").convert("RGB")
    pil_small = pil.resize((512, 512), resample=Image.LANCZOS)
    stego = np.array(pil_small, dtype=np.uint8)

    # Reveal
    li = image.astype(np.int16)
    ln = stego.astype(np.int16)
    mask = (ln < li)

    noise_recover = np.where(mask,
                     li - ln,
                     ln - li
                    ).astype(np.uint8)
    
    decode_noise(vae, noise_recover, a, x0, dt, init_state)

    # Reveal process for important image
    image_hide_latent_reveal = ode.image2latent(image)
    latent_noise = ode.invert(rev_prompt_2, image_hide_latent_reveal, is_forward=True)

    image_reverse_latent = ode.invert(rev_prompt_1, latent_noise, is_forward=False)
    image_reverse = ode.latent2image(image_reverse_latent)
    cv2.imwrite("{:s}/reverse.png".format(args.save_path), cv2.cvtColor(image_reverse, cv2.COLOR_RGB2BGR))
    print(f"Reverse image save at 'output/reversed.png'")