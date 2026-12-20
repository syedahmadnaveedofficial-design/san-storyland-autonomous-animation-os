from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from integrations.storage.private_storage import PrivateStorageClient
from schemas.contracts import (
    AssetLicenseRecord,
    AssetProvenanceRecord,
    AssetQualityStatus,
)
from security.financial_firewall.firewall import ZeroCostFinancialFirewall
from security.secret_management.redactor import get_secret


AssetCategory = Literal[
    "character_model_sheet",
    "character_layered_rig",
    "facial_expressions",
    "mouth_visemes",
    "environment_layer",
    "prop_asset",
    "animation_sequence",
    "voice_asset",
    "sound_effect",
    "approved_shot",
]


class ContentAddressableAssetCache:
    """
    Step 7: Private Content-Addressable Asset Cache (CAS).
    - Addresses every binary artifact by cryptographic SHA-256 content hash (`cas/blobs/<sha256>.<ext>`).
    - Maintains deterministic logical identity indexes (`cas/index/<category>/<identity_key>.json`)
      pointing strictly to `PROFESSIONAL_APPROVED` content hashes.
    - Enforces Design-by-Contract cache invariant: `REJECTED`, `INTERNAL_PLACEHOLDER`,
      `PENDING_INSPECTION`, and `UNAVAILABLE` assets are strictly barred from entering
      the approved identity index.
    - Synchronizes privately with Backblaze B2 (`san-storyland-private-v9`) when configured,
      reusing approved illustrated character and environment assets across episodes/containers
      without redundant Neuron expenditure.
    """

    def __init__(
        self,
        local_root: Path | None = None,
        firewall: ZeroCostFinancialFirewall | None = None,
        use_remote_b2: bool = True,
    ) -> None:
        self.local_root = local_root or Path("/tmp/storyland_cas_v91")
        self.blobs_dir = self.local_root / "blobs"
        self.meta_dir = self.local_root / "meta"
        self.index_dir = self.local_root / "index"
        self.firewall = firewall
        self.use_remote_b2 = use_remote_b2
        self._b2: PrivateStorageClient | None = None

    def _ensure_dirs(self) -> None:
        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        self.meta_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir.mkdir(parents=True, exist_ok=True)

    def _get_b2(self) -> PrivateStorageClient | None:
        if not self.use_remote_b2:
            return None
        if not get_secret("B2_KEY_ID") or not get_secret("B2_APPLICATION_KEY"):
            return None
        if self._b2 is None and self.firewall is not None:
            try:
                self._b2 = PrivateStorageClient(self.firewall)
            except Exception:
                return None
        return self._b2

    @staticmethod
    def compute_sha256_bytes(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    @classmethod
    def compute_sha256_file(cls, path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    def put_approved_asset(
        self,
        *,
        category: AssetCategory,
        identity_key: str,
        file_path: Path,
        quality_status: AssetQualityStatus,
        provenance: AssetProvenanceRecord,
        licensing: AssetLicenseRecord | None = None,
        compatibility: dict[str, Any] | None = None,
        extension: str = "png",
        content_type: str = "image/png",
        job_id: str | None = None,
    ) -> dict[str, Any]:
        """
        Stores a validated `PROFESSIONAL_APPROVED` asset into the private CAS.
        Raises ValueError if an unapproved, rejected, or placeholder asset is submitted.
        """
        if quality_status != AssetQualityStatus.PROFESSIONAL_APPROVED:
            raise ValueError(
                f"CAS admission rejected: asset '{identity_key}' has status "
                f"'{quality_status.value}' != PROFESSIONAL_APPROVED."
            )
        if not file_path.exists() or file_path.stat().st_size == 0:
            raise ValueError(f"CAS admission rejected: empty or missing file '{file_path}'.")

        lic = licensing or AssetLicenseRecord()
        if not lic.commercial_eligible or lic.third_party_proprietary_copied:
            raise ValueError(
                f"CAS admission rejected: asset '{identity_key}' fails commercial IP contract."
            )

        self._ensure_dirs()
        ext = extension.lstrip(".")
        content_hash = self.compute_sha256_file(file_path)
        blob_path = self.blobs_dir / f"{content_hash}.{ext}"
        if not blob_path.exists():
            blob_path.write_bytes(file_path.read_bytes())

        now_iso = datetime.now(timezone.utc).isoformat()
        record = {
            "content_sha256": content_hash,
            "category": category,
            "identity_key": identity_key,
            "extension": ext,
            "size_bytes": blob_path.stat().st_size,
            "created_at": provenance.created_at or now_iso,
            "indexed_at": now_iso,
            "provider": provenance.provider,
            "model_id": provenance.model_id,
            "model_version": provenance.model_version,
            "generation_params": provenance.generation_params,
            "license": lic.model_dump(mode="json"),
            "quality_status": quality_status.value,
            "compatibility": compatibility or {},
            "cas_blob_key": f"cas/blobs/{content_hash}.{ext}",
        }

        meta_path = self.meta_dir / f"{content_hash}.json"
        meta_bytes = json.dumps(record, indent=2, sort_keys=True).encode("utf-8")
        meta_path.write_bytes(meta_bytes)

        cat_idx_dir = self.index_dir / category
        cat_idx_dir.mkdir(parents=True, exist_ok=True)
        idx_path = cat_idx_dir / f"{identity_key}.json"
        idx_path.write_bytes(meta_bytes)

        b2 = self._get_b2()
        if b2 is not None:
            try:
                b2.upload_private_file(
                    blob_path, f"cas/blobs/{content_hash}.{ext}", content_type, job_id=job_id
                )
                b2.upload_private_file(
                    meta_path, f"cas/meta/{content_hash}.json", "application/json", job_id=job_id
                )
                b2.upload_private_file(
                    idx_path,
                    f"cas/index/{category}/{identity_key}.json",
                    "application/json",
                    job_id=job_id,
                )
            except Exception:
                pass

        return record | {"local_blob_path": str(blob_path)}

    def lookup_approved_asset(
        self,
        category: AssetCategory,
        identity_key: str,
        required_compatibility: dict[str, Any] | None = None,
    ) -> tuple[Path, dict[str, Any]] | None:
        """
        Looks up an approved asset by category and stable identity key (local first, then private B2).
        Verifies cryptographic SHA-256 integrity, `PROFESSIONAL_APPROVED` status, and compatibility
        before returning `(local_blob_path, metadata)`.
        """
        self._ensure_dirs()
        cat_idx_dir = self.index_dir / category
        cat_idx_dir.mkdir(parents=True, exist_ok=True)
        idx_path = cat_idx_dir / f"{identity_key}.json"

        b2 = self._get_b2()
        if not idx_path.exists() and b2 is not None:
            try:
                b2.download_private_file(
                    f"cas/index/{category}/{identity_key}.json", idx_path
                )
            except Exception:
                idx_path.unlink(missing_ok=True)

        if not idx_path.exists():
            return None

        try:
            meta = json.loads(idx_path.read_text(encoding="utf-8"))
        except Exception:
            idx_path.unlink(missing_ok=True)
            return None

        if meta.get("quality_status") != AssetQualityStatus.PROFESSIONAL_APPROVED.value:
            return None

        if required_compatibility:
            comp = meta.get("compatibility") or {}
            for req_k, req_v in required_compatibility.items():
                if comp.get(req_k) != req_v:
                    return None

        content_hash = str(meta.get("content_sha256") or "")
        ext = str(meta.get("extension") or "png").lstrip(".")
        if not content_hash:
            return None

        blob_path = self.blobs_dir / f"{content_hash}.{ext}"
        if not blob_path.exists() and b2 is not None:
            try:
                b2.download_private_file(f"cas/blobs/{content_hash}.{ext}", blob_path)
            except Exception:
                blob_path.unlink(missing_ok=True)

        if not blob_path.exists():
            return None

        # Cryptographic content-hash verification (zero corrupted/tampered reuse)
        actual_hash = self.compute_sha256_file(blob_path)
        if actual_hash != content_hash:
            blob_path.unlink(missing_ok=True)
            return None

        return blob_path, meta
