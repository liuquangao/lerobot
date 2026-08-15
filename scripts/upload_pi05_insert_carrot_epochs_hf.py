#!/usr/bin/env python

from pathlib import Path

from huggingface_hub import HfApi

CHECKPOINT_ROOT = Path(
    "/scratch/u6pw/ql337.u6pw/projects/lerobot/outputs/"
    "pi05_insert_carrot_bf16_4gpu_10epoch_relative_from_base_20260814/checkpoints"
)
TARGETS = (
    ("Aikwed/pi0.5-insert-carrot-epoch-3", "002355"),
    ("Aikwed/pi0.5-insert-carrot-epoch-5", "003925"),
    ("Aikwed/pi0.5-insert-carrot-epoch-10", "007850"),
)
REQUIRED_FILES = {
    "config.json",
    "model.safetensors",
    "policy_postprocessor.json",
    "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
    "policy_preprocessor.json",
    "policy_preprocessor_step_3_normalizer_processor.safetensors",
    "train_config.json",
}


def main() -> None:
    api = HfApi()
    for repo_id, checkpoint_step in TARGETS:
        folder = CHECKPOINT_ROOT / checkpoint_step / "pretrained_model"
        local_files = {path.name for path in folder.iterdir() if path.is_file()}
        missing = REQUIRED_FILES - local_files
        if missing:
            raise RuntimeError(f"{folder} is missing required files: {sorted(missing)}")

        print(f"CREATE_PUBLIC {repo_id}", flush=True)
        api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
        print(f"UPLOAD_START {repo_id} checkpoint={checkpoint_step}", flush=True)
        api.upload_folder(
            repo_id=repo_id,
            repo_type="model",
            folder_path=folder,
            ignore_patterns=[".cache/**"],
            commit_message=f"Upload pi0.5 insert-carrot epoch {int(checkpoint_step) // 785}",
        )

        info = api.model_info(repo_id, files_metadata=True)
        remote_files = {sibling.rfilename for sibling in info.siblings}
        remote_missing = REQUIRED_FILES - remote_files
        if remote_missing:
            raise RuntimeError(f"{repo_id} is missing remote files: {sorted(remote_missing)}")
        if info.private:
            raise RuntimeError(f"{repo_id} is unexpectedly private")
        print(f"UPLOAD_VERIFIED {repo_id} files={len(remote_files)} public=true", flush=True)

    print("ALL_UPLOADS_VERIFIED", flush=True)


if __name__ == "__main__":
    main()
