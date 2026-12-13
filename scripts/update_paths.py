from pathlib import Path

path = Path("scripts/benchmark_224_3seeds.py")
text = path.read_text()

old_call = "        img_p = resolve_file_path(row[img_col], data_dir, repo_root)\n        mask_p = resolve_file_path(row[mask_col], data_dir, repo_root)"
new_call = (
    "        img_p = resolve_file_path(row[img_col], data_dir, repo_root, args.img_size, \"images\")\n"
    "        mask_p = resolve_file_path(row[mask_col], data_dir, repo_root, args.img_size, \"masks\")"
)

old_fn = """def resolve_file_path(raw_path, data_dir, repo_root):
    # type: (str, Path, Path) -> Path
    p = Path(str(raw_path))
    if p.is_absolute() and p.exists():
        return p
    for candidate in [repo_root / p, data_dir / p, data_dir / p.name]:
        if candidate.exists():
            return candidate
    return repo_root / p"""

new_fn = """def resolve_file_path(raw_path, data_dir, repo_root, img_size=224, kind="images"):
    # type: (str, Path, Path, int, str) -> Path
    p = Path(str(raw_path))
    if p.is_absolute() and p.exists():
        return p
    size_dir = data_dir / ("crops_" + str(img_size))
    candidates = [
        repo_root / p,
        data_dir / p,
        size_dir / kind / p.name,
        size_dir / p.name,
        data_dir / kind / p.name,
        data_dir / p.name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return size_dir / kind / p.name"""

if old_fn not in text or old_call not in text:
    raise RuntimeError("Could not locate expected snippet in scripts/benchmark_224_3seeds.py")

text = text.replace(old_fn, new_fn, 1).replace(old_call, new_call, 1)
path.write_text(text)
print("Updated scripts/benchmark_224_3seeds.py successfully.")
