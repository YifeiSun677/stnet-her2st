#!/usr/bin/env python3
"""
Apply the compatibility fixes bryanhe/ST-Net needs to run on a modern
(pandas >= 2, macOS) stack. Idempotent - safe to re-run.

    python patch_stnet.py /path/to/ST-Net
"""
import os
import pathlib
import sys


def patch(path, old, new, label):
    p = pathlib.Path(path)
    s = p.read_text()
    if new in s:
        print(f"  [ok]   {label} (already applied)")
        return
    if old not in s:
        print(f"  [MISS] {label} - pattern not found, apply by hand")
        return
    p.write_text(s.replace(old, new, 1))
    print(f"  [done] {label}")


def main():
    root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    if not (root / "stnet").is_dir():
        sys.exit(f"{root} does not look like the ST-Net repo")
    print(f"Patching {root}")

    # 1. pandas >= 2 removed positional int lookup on a string-indexed Series.
    #    The tumour table is read with row[1] / row[2] / row[4].
    patch(root / "stnet/cmd/prepare/spatial.py",
          'if isinstance(row[1], float) or isinstance(row[2], float):\n'
          '                        not_int = True\n'
          '                    tumor[(int(round(row[1])), int(round(row[2])))] = (row[4] == "tumor")',
          'if isinstance(row.iloc[1], float) or isinstance(row.iloc[2], float):\n'
          '                        not_int = True\n'
          '                    tumor[(int(round(row.iloc[1])), int(round(row.iloc[2])))] = (row.iloc[4] == "tumor")',
          "prepare/spatial.py: pandas positional access")

    # 2. her2st whole-slide JPEGs are ~10k x 10k, over PIL's decompression-bomb
    #    limit, so skimage.io.imread refuses to load them.
    patch(root / "stnet/cmd/prepare/spatial.py",
          "def spatial(args):\n    import skimage.io\n",
          "def spatial(args):\n    import skimage.io\n"
          "    import PIL.Image\n"
          "    PIL.Image.MAX_IMAGE_PIXELS = None\n",
          "prepare/spatial.py: lift PIL pixel limit")

    # 3. os.sched_getaffinity does not exist on macOS.
    patch(root / "stnet/cmd/run_spatial.py",
          'logger.info("CPUs: {}".format(os.sched_getaffinity(0)))',
          'logger.info("CPUs: {}".format(\n'
          '            os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else os.cpu_count()))',
          "run_spatial.py: macOS CPU affinity")

    # 4. create_tifs.sh imports a module name from an earlier version of the
    #    project, and ImageMagick chokes on 100-megapixel JPEGs. Use libvips.
    tifs = root / "bin/create_tifs.sh"
    tifs.write_text(
        '#!/bin/bash\n'
        '# Convert the section JPEGs into tiled TIFFs that openslide can read.\n'
        'set -e\n'
        'cd `python -c "import stnet; print(stnet.config.SPATIAL_RAW_ROOT)"`\n'
        'for i in */*/*.jpg;\n'
        'do\n'
        '    [ -f "${i%.jpg}.tif" ] && continue\n'
        '    echo ${i}\n'
        '    vips tiffsave "${i}" "${i%.jpg}.tif" \\\n'
        '        --tile --tile-width 256 --tile-height 256 \\\n'
        '        --pyramid --compression jpeg --Q 90\n'
        'done\n')
    os.chmod(tifs, 0o755)
    print("  [done] bin/create_tifs.sh: rewritten to use vips")

    # 5. The HGNC table ensembl.py expects is not in the repo. her2st counts
    #    already use approved symbols, so an empty table is correct here:
    #    the lookup falls through to an identity mapping.
    ens = root / "stnet/utils/ensembl.tsv"
    if ens.exists():
        print("  [ok]   stnet/utils/ensembl.tsv (already present)")
    else:
        ens.write_text("HGNC ID\tApproved symbol\tApproved name\t"
                       "Ensembl ID(supplied by Ensembl)\n")
        print("  [done] stnet/utils/ensembl.tsv: identity-mapping stub written")

    print("\nDone.")


if __name__ == "__main__":
    main()
