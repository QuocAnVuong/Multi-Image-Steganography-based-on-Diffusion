## Requirements

```bash
pip install -r requirements.txt
```

or

```bash
conda env create -f environment.yml
```

## Usage

### Encoding

To embed a secret image into a cover image:

```bash
python encode_clean.py --image_path <cover_image> --secret_image <secret_image> --private_key "<description>" --public_key "<description>" --save_path <output_dir> --num_steps <steps>
```

**Parameters:**

- `--image_path`: Path to the cover image
- `--secret_image`: Path to the image you want to hide
- `--private_key`: Text description for decoding (keep secret)
- `--public_key`: Text description visible to others
- `--save_path`: Directory to save the encoded image
- `--num_steps`: Number of processing steps

### Decoding

To extract the hidden image:

```bash
python decode_clean.py --image_path <encoded_image> --private_key "<description>" --public_key "<description>" --save_path <output_dir> --num_steps <steps>
```

**Parameters:**

- `--image_path`: Path to the encoded image
- `--private_key`: Same private key used during encoding
- `--public_key`: Same public key used during encoding
- `--save_path`: Directory to save the decoded secret image
- `--num_steps`: Same number of steps used during encoding

## Examples

### Example 1: Wolf/Fox Keys

**Encoding:**

```bash
python encode_clean.py \
  --image_path ./asserts/1.jpg \
  --secret_image ./asserts/secret.jpg \
  --private_key "an adult wolf with it's mouth open and tongue hanging out, standing in" \
  --public_key "an adult fox with it's mouth open and tongue hanging out, standing in" \
  --save_path ./output \
  --num_steps 50
```

**Decoding:**

```bash
python decode_clean.py \
  --image_path ./asserts/1.jpg \
  --private_key "an adult wolf with it's mouth open and tongue hanging out, standing in" \
  --public_key "an adult fox with it's mouth open and tongue hanging out, standing in" \
  --save_path ./output \
  --num_steps 50
```

### Example 2: Cat/Tiger Keys

**Encoding:**

```bash
python encode_clean.py \
  --image_path ./asserts/2.png \
  --secret_image ./asserts/secret.jpg \
  --private_key "a cat is sitting on the grass" \
  --public_key "a tiger is sitting on the grass" \
  --save_path ./output \
  --num_steps 50
```

**Decoding:**

```bash
python decode_clean.py \
  --image_path ./asserts/2.png \
  --private_key "a cat is sitting on the grass" \
  --public_key "a tiger is sitting on the grass" \
  --save_path ./output \
  --num_steps 50
```
