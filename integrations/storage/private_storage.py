from __future__ import annotations

import os
from pathlib import Path

import boto3
from botocore.config import Config

from schemas.production import FinancialAuthorizationRequest
from security.financial_firewall.firewall import ZeroCostFinancialFirewall
from security.secret_management.redactor import get_secret


class PrivateStorageClient:
    """
    Isolated private storage client for Backblaze B2 (`san-storyland-private-v9`)
    and Hugging Face Private Dataset (`san-storyland/storyland-private-data`).
    Never creates public URLs; uses short-lived S3v4 presigned URLs only.
    """

    def __init__(self, firewall: ZeroCostFinancialFirewall) -> None:
        self.firewall = firewall
        self.b2_key_id = get_secret("B2_KEY_ID")
        self.b2_app_key = get_secret("B2_APPLICATION_KEY")
        self.b2_bucket = os.environ.get("B2_BUCKET_NAME", "san-storyland-private-v9")
        self.b2_endpoint = os.environ.get("B2_ENDPOINT", "s3.us-east-005.backblazeb2.com")
        self.hf_token = get_secret("HF_TOKEN")
        self.hf_dataset = os.environ.get("HF_PRIVATE_DATASET", "san-storyland/storyland-private-data")
        self._s3 = None

    def _get_b2_client(self):
        if self._s3 is None:
            if not self.b2_key_id or not self.b2_app_key:
                raise RuntimeError("Backblaze B2 credentials are not configured.")
            endpoint_url = (
                self.b2_endpoint
                if self.b2_endpoint.startswith("https://")
                else f"https://{self.b2_endpoint}"
            )
            self._s3 = boto3.client(
                "s3",
                endpoint_url=endpoint_url,
                aws_access_key_id=self.b2_key_id,
                aws_secret_access_key=self.b2_app_key,
                config=Config(signature_version="s3v4"),
            )
        return self._s3

    def upload_private_file(
        self, local_path: Path, object_key: str, content_type: str, job_id: str | None = None
    ) -> dict[str, str]:
        size_gb = local_path.stat().st_size / (1024 ** 3)
        decision = self.firewall.authorize(
            FinancialAuthorizationRequest(
                job_id=job_id,
                provider="backblaze_b2",
                operation="private_upload",
                units=max(0.0001, size_gb),
                unit_type="gb_storage",
                estimated_cost_pkr=0.0,
                contains_private_data=True,
            )
        )
        if not decision.allowed:
            raise PermissionError(f"Financial Firewall denied B2 upload: {decision.reason}")

        s3 = self._get_b2_client()
        s3.upload_file(
            str(local_path),
            self.b2_bucket,
            object_key,
            ExtraArgs={"ContentType": content_type},
        )
        self.firewall.reconcile("backblaze_b2", max(0.0001, size_gb), max(0.0001, size_gb), job_id)
        return {"bucket": self.b2_bucket, "key": object_key, "storage": "backblaze_b2"}

    def download_private_file(self, object_key: str, dest_path: Path) -> Path:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        s3 = self._get_b2_client()
        s3.download_file(self.b2_bucket, object_key, str(dest_path))
        return dest_path

    def generate_private_download_url(self, object_key: str, expires_in_sec: int = 900) -> str:
        s3 = self._get_b2_client()
        return s3.generate_presigned_url(
            "get_object",
            Params={"Bucket": self.b2_bucket, "Key": object_key},
            ExpiresIn=min(max(60, expires_in_sec), 3600),
        )

    def sync_json_to_hf_private_dataset(
        self, path_in_repo: str, content_bytes: bytes, commit_message: str, job_id: str | None = None
    ) -> str:
        if not self.hf_token:
            raise RuntimeError("HF_TOKEN is not configured.")
        size_gb = len(content_bytes) / (1024 ** 3)
        decision = self.firewall.authorize(
            FinancialAuthorizationRequest(
                job_id=job_id,
                provider="huggingface_dataset",
                operation="hf_private_sync",
                units=max(0.0001, size_gb),
                unit_type="gb_storage",
                estimated_cost_pkr=0.0,
                contains_private_data=True,
            )
        )
        if not decision.allowed:
            raise PermissionError(f"Financial Firewall denied HF sync: {decision.reason}")

        from huggingface_hub import HfApi

        api = HfApi(token=self.hf_token)
        api.upload_file(
            path_or_fileobj=content_bytes,
            path_in_repo=path_in_repo,
            repo_id=self.hf_dataset,
            repo_type="dataset",
            commit_message=commit_message,
        )
        self.firewall.reconcile("huggingface_dataset", max(0.0001, size_gb), max(0.0001, size_gb), job_id)
        return f"hf://datasets/{self.hf_dataset}/{path_in_repo}"
