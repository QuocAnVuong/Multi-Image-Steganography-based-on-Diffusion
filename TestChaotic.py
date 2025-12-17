import torch
import numpy as np
from scipy.integrate import odeint
from dataLoader import get_dataloader
from imageio import imread, imwrite
from torchvision.utils import save_image

def piecewise_linear_sequence(length, a, x0):
    seq = np.empty(length, dtype=float)
    x = x0
    for i in range(length):
        seq[i] = x
        x = x / a if x < a else (1.0 - x) / (1.0 - a)
    return seq

def scramble_image(img, seq):
    H, W, C = img.shape
    flat = img.reshape(-1, C)
    indices = np.argsort(seq)
    return flat[indices].reshape(H, W, C)

def lorenz_deriv(state, t, sigma, rho, beta):
    x, y, z = state
    return [sigma*(y - x), x*(rho - z) - y, x*y - beta*z]

def lorenz_sequence(length, dt, init_state, sigma=10., rho=28., beta=8./3.):
    t = np.linspace(0, dt*(length-1), length)
    sol = odeint(lorenz_deriv, init_state, t, args=(sigma, rho, beta))
    return sol[:,0]

def diffuse_image(img, seq):
    H, W, C = img.shape
    flat = img.reshape(-1, C)
    indices = np.argsort(seq)
    return flat[indices].reshape(H, W, C)

DNA_RULE = {'00':'A','01':'C','10':'G','11':'T'}
INV_DNA = {v:k for k,v in DNA_RULE.items()}

def pixel_to_dna(img):
    H, W, C = img.shape
    flat = img.reshape(-1, C)
    dna = []
    for pix in flat:
        for ch in pix:
            bits = f"{ch:08b}"
            for i in range(0, 8, 2):
                dna.append(DNA_RULE[bits[i:i+2]])
    return dna

def dna_to_bitstream(dna):
    return ''.join(INV_DNA[x] for x in dna)

def make_bitstream_from_image(secret_img_np, n_bits, a, x0, dt, init_state):
    H, W, C = secret_img_np.shape
    seq1 = piecewise_linear_sequence(H*W, a, x0)
    scrambled = scramble_image(secret_img_np, seq1)
    seq2 = lorenz_sequence(H*W, dt, init_state)
    diffused = diffuse_image(scrambled, seq2)
    dna = pixel_to_dna(diffused)
    return dna_to_bitstream(dna)

def bitstream_to_noise(bits, n_bits, shape):
    rem = len(bits) % n_bits
    if rem:
        bits += '0' * (n_bits - rem)
    di = [int(bits[i:i+n_bits], 2) for i in range(0, len(bits), n_bits)]
    # ri = np.array(di, float) / (2**n_bits)
    flat = np.array(di, dtype=int)
    size = np.prod(shape)
    if flat.size < size:
        pad = size - flat.size
        flat = np.concatenate([flat, np.zeros(pad, dtype=flat.dtype)])
    return flat[:size].reshape(shape)

def bits_from_noise(R_np, n_bits, orig_shape):
    flat = R_np.flatten().astype(int)

    chunks = [format(val, f'0{n_bits}b') for val in flat]
    bitstr = ''.join(chunks)
    H, W, C = orig_shape
    original_bit_len = H * W * C * 8

    return bitstr[:original_bit_len]


def dna_from_bitstream(bitstr):
    return [DNA_RULE[bitstr[i:i+2]] for i in range(0, len(bitstr), 2)]

def image_from_dna(dna_seq, H, W, C):
    flat = []
    for i in range(0, len(dna_seq), 4):
        bits = ''.join(INV_DNA[b] for b in dna_seq[i:i+4])
        flat.append(int(bits, 2))
    return np.array(flat, dtype=np.uint8).reshape(H, W, C)

def image_from_bitstream(bitstr, H, W, C, a, x0, dt, init_state):
    dna_seq = dna_from_bitstream(bitstr)
    diff_img = image_from_dna(dna_seq, H, W, C)
    seq2 = lorenz_sequence(H*W, dt, init_state)
    unscrambled = diffuse_inverse = None  # placeholder
    unscrambled = inverse_diffuse_image(diff_img, seq2)
    seq1 = piecewise_linear_sequence(H*W, a, x0)
    return inverse_scramble_image(unscrambled, seq1)

def inverse_diffuse_image(img, seq):
    H, W, C = img.shape
    flat = img.reshape(-1, C)
    idx = np.argsort(seq)
    inv = np.empty_like(flat)
    inv[idx] = flat
    return inv.reshape(H, W, C)

def inverse_scramble_image(img, seq):
    H, W, C = img.shape
    flat = img.reshape(-1, C)
    idx = np.argsort(seq)
    inv = np.empty_like(flat)
    inv[idx] = flat
    return inv.reshape(H, W, C)

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    seed = 32
    np.random.seed(seed)
    torch.manual_seed(seed)

    a = np.random.uniform(0.1, 0.9)
    x0 = np.random.uniform(0.0, 1.0)
    dt = np.random.uniform(0.001, 0.02)
    init_state = tuple(np.random.uniform(-1.0, 1.0, size=3))
    print(f"Parameters: a={a}, x0={x0}, dt={dt}, init_state={init_state}")

    input_shape = (16, 16, 3)
    output_shape = (64, 64, 3)

    train_loader, val_loader = get_dataloader("./coco", batch_size=1, H=16, W=16)
    secret_tensor, _ = next(iter(val_loader))
    secret_np = (secret_tensor[0].permute(1,2,0)
                 .mul(255).cpu().numpy().astype(np.uint8))
    if secret_np.shape != input_shape:
        raise ValueError(f"Expected input shape {input_shape}, got {secret_np.shape}")
    imwrite("original_np.png", secret_np)

    n_bits = 8
    bitstream = make_bitstream_from_image(secret_np, n_bits, a, x0, dt, init_state)
    noise = bitstream_to_noise(bitstream, n_bits, output_shape)
    seq_noise = lorenz_sequence(np.prod(output_shape[:-1]), dt, init_state)
    noise = scramble_image(noise, seq_noise)
    imwrite("noise_R.png", (noise * 255).astype(np.uint8))
    print("Saved noise map to noise_R.png")

    loaded = imread("noise_R.png").astype(float) / 255.0
    loaded = inverse_scramble_image(loaded, seq_noise)
    recovered_bits = bits_from_noise(loaded, n_bits, input_shape)
    recovered = image_from_bitstream(recovered_bits, *input_shape, a, x0, dt, init_state)
    imwrite("recovered_secret.png", recovered)
    print("Recovered secret saved as recovered_secret.png")
