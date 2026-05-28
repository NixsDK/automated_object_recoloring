# automated_object_recoloring# Automated Recoloring Prototype

This project is a **prototype** for automated recoloring of objects in product images.

Goal:
- Recolor objects in batches (for example, filters and similar product photos).
- Keep natural shading and texture.
- Work in a workflow similar in spirit to Adobe Lightroom batch edits, but with AI masking.

Current state:
- This version is **not fully fine-tuned yet**.
- It works, but still needs quality improvements and optimization.
- Expect edge cases and occasional manual correction needs.

Main script:
- `U-2-Net/batch_recolor_with_mask_professional.py`

## Quick Start (Clone + Run)

```bash
git clone https://github.com/NixsDK/automated_object_recoloring.git
cd Script_for_Batch_Color_Masking
pip install -r U-2-Net/requirements.txt
python U-2-Net/batch_recolor_with_mask_professional.py
```

If your folder name is different after clone, just `cd` into that folder.

## Important Note About Development

This project was developed with assistance from **Cursor AI**.
The logic, iterations, and integration decisions were created by the project author with AI support for implementation speed and troubleshooting.

## What Must Be Downloaded / Installed

### 1) Python
- Python 3.10+ recommended.

### 2) Python dependencies
Install from project root:

```bash
pip install -r U-2-Net/requirements.txt
```

### 3) Segment Anything (SAM1 source)
The script imports SAM1 from a local folder path.

```bash
git clone https://github.com/facebookresearch/segment-anything.git
pip install -e segment-anything
```

### 4) SAM1 checkpoint (required)
Download:
- `sam_vit_h_4b8939.pth`

Put it at:
- `segment-anything/checkpoints/sam_vit_h_4b8939.pth`

### 5) SAM2 (optional but supported)
If you want SAM2 refinement:

```bash
git clone https://github.com/facebookresearch/sam2.git
```

Optional checkpoint path:
- `sam2/checkpoints/sam2.1_hiera_small.pth`

### 6) GPU backend notes (AMD / NVIDIA / CPU)
- **NVIDIA**: CUDA execution provider when available.
- **AMD**:
  - On Windows: DirectML (`onnxruntime-directml`) is used.
  - On Linux: ROCm is the typical AMD acceleration path.
- **CPU** fallback is supported but slower.

## Current Run Modes

### Folder mode (default, CSV optional)
If no CSV is present, the script automatically processes all images in input folder.

```bash
python U-2-Net/batch_recolor_with_mask_professional.py
```

Current default folders:
- Input: `U-2-Net/filters_input`
- Output: `U-2-Net/output_images`

## Example (Input -> Output)

### Input example (`filter4.jpg`)

![Input filter example](U-2-Net/filters_input/filter4.jpg)

### Output example (`filter4_out.jpg`)

![Output recolor example](U-2-Net/output_images/filter4_out.jpg)

### CSV mode (optional)
Users can add CSV later if they want per-image mapping:

```bash
python U-2-Net/batch_recolor_with_mask_professional.py --mode csv
```

If `jobs.csv` is missing, script falls back to folder mode.

### Using your own CSV (what to change)

You can use your own CSV, but this current prototype expects a specific CSV layout.

#### Option A: Keep code unchanged (recommended for now)
- Create `U-2-Net/jobs.csv` in the same structure as the original workflow.
- Run:

```bash
python U-2-Net/batch_recolor_with_mask_professional.py --mode csv
```

#### Option B: Use a different CSV schema (edit code)
If your CSV columns are different, update these parts in `U-2-Net/batch_recolor_with_mask_professional.py`:

1. `Config.MASTER_CSV_FILE`
- Set your custom CSV path/file name.

2. `load_job_list()` mapping logic
- Change:
  - `naming_cols_map = {h.split('.')[0]: h for h in headers[7:13]}`
  - `SOURCE_IMAGE_LIST_COLUMN = headers[77]`
  - `base_id = row.get('Riferimento')`
- Replace them with your real column names, for example:
  - source image column
  - output name column
  - target style/color column

3. `Config.PRODUCT_RULES`
- Update style keys and colors to match your own CSV categories.

4. Optional naming rule cleanup
- If you do not need special suffix logic, simplify this block:
  - `img_suffix_part` handling
  - `final_output_name` generation

After these edits, CSV mode will work with your own dataset format.

### Username / path safety note

This repository no longer hardcodes your Windows username in the main script path config.
Paths are built from the project directory (relative-style), which is safer for sharing and cloning.

## Known Limitations / Improvements Needed

- More robust masking for difficult edges and complex backgrounds.
- Better color matching across very different lighting conditions.
- More stable output naming/mapping for large mixed datasets.
- Faster processing and cleaner setup UX.
- Additional quality checks before export.
