from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen
import shutil

from huggingface_hub import hf_hub_download, snapshot_download

ROOT_DIR = Path(__file__).resolve().parents[1]
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"
GROUNDINGGPT_DIR = CHECKPOINTS_DIR / "groundinggpt"
TRAJECTORY_DIR = CHECKPOINTS_DIR / "TrajectoryCrafter"
MMAUDIO_DIR = CHECKPOINTS_DIR / "mmaudio"

DIRECT_FILES = [
    {
        "url": "https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/blip2_pretrained_flant5xxl.pth",
        "dest": GROUNDINGGPT_DIR / "blip2_pretrained_flant5xxl.pth",
    },
    {
        "url": "https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/eva_vit_g.pth",
        "dest": GROUNDINGGPT_DIR / "eva_vit" / "eva_vit_g.pth",
    },
]

HF_FILES = [
    {
        "repo_id": "DAMO-NLP-SG/Video-LLaMA-2-7B-Pretrained",
        "filename": "imagebind_huge.pth",
        "dest": GROUNDINGGPT_DIR / "imagebind" / "imagebind_huge.pth",
    }
]

HF_SNAPSHOTS = [
    {
        "repo_id": "TrajectoryCrafter/TrajectoryCrafter",
        "local_dir": TRAJECTORY_DIR / "TrajectoryCrafter",
    },
    {
        "repo_id": "tencent/DepthCrafter",
        "local_dir": TRAJECTORY_DIR / "DepthCrafter",
    },
    {
        "repo_id": "stabilityai/stable-video-diffusion-img2vid",
        "local_dir": TRAJECTORY_DIR / "stable-video-diffusion-img2vid",
    },
    {
        "repo_id": "alibaba-pai/CogVideoX-Fun-V1.1-5b-InP",
        "local_dir": TRAJECTORY_DIR / "CogVideoX-Fun-V1.1-5b-InP",
    },
    {
        "repo_id": "Salesforce/blip2-opt-2.7b",
        "local_dir": TRAJECTORY_DIR / "blip2-opt-2.7b",
    },
    {
        "repo_id": "zwli/GroundingGPT",
        "local_dir": GROUNDINGGPT_DIR / "groundinggpt",
    },
    {
        "repo_id": "hkchengrex/MMAudio",
        "local_dir": MMAUDIO_DIR,
    },
]

EXTRA_DIRS = [
    CHECKPOINTS_DIR,
    GROUNDINGGPT_DIR,
    GROUNDINGGPT_DIR / "eva_vit",
    GROUNDINGGPT_DIR / "imagebind",
    GROUNDINGGPT_DIR / "vits",
    TRAJECTORY_DIR,
    MMAUDIO_DIR,
]


def ensure_directories():
    for directory in EXTRA_DIRS:
        directory.mkdir(parents=True, exist_ok=True)


def download_binary_file(url: str, dest: Path):
    if dest.exists():
        print(f"[skip] {dest} already exists")
        return
    print(f"[get] {url} -> {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urlopen(url) as response, open(dest, "wb") as output:
            shutil.copyfileobj(response, output)
    except (HTTPError, URLError) as exc:
        raise RuntimeError(f"Failed to download {url}: {exc}") from exc


def download_hf_file(repo_id: str, filename: str, dest: Path):
    if dest.exists():
        print(f"[skip] {dest} already exists")
        return
    print(f"[hf file] {repo_id}/{filename} -> {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    cached_path = Path(hf_hub_download(repo_id=repo_id, filename=filename))
    shutil.copy2(cached_path, dest)


def download_snapshot(repo_id: str, local_dir: Path):
    if local_dir.exists() and any(local_dir.iterdir()):
        print(f"[skip] {local_dir} already populated")
        return
    print(f"[hf repo] {repo_id} -> {local_dir}")
    snapshot_download(repo_id=repo_id, local_dir=local_dir, local_dir_use_symlinks=False)


def main():
    ensure_directories()

    for spec in DIRECT_FILES:
        download_binary_file(spec["url"], spec["dest"])

    for spec in HF_FILES:
        download_hf_file(spec["repo_id"], spec["filename"], spec["dest"])

    for spec in HF_SNAPSHOTS:
        download_snapshot(spec["repo_id"], spec["local_dir"])

    print("All checkpoints processed.")


if __name__ == "__main__":
    main()
