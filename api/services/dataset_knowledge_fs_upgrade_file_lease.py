"""Physical-retention checks for legacy files captured by an upgrade snapshot."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime

import sqlalchemy as sa
from sqlalchemy.orm import Session, aliased, sessionmaker

from core.db.session_factory import sessionmaker_for
from extensions.ext_storage import storage
from libs.datetime_utils import naive_utc_now
from models.knowledge_fs import KnowledgeFSUpgradeFileLease, KnowledgeFSUpgradeFileLeaseStatus
from models.model import UploadFile
from repositories.file.upload_file_repository import UploadFileRepository
from services.file_adapters import build_upload_file_reclaimer


def active_upgrade_file_ids(
    session: Session,
    upload_file_ids: Iterable[str],
    *,
    now: datetime | None = None,
) -> set[str]:
    """Return source files whose physical deletion must wait for migration."""

    normalized_ids = frozenset(str(upload_file_id) for upload_file_id in upload_file_ids if upload_file_id)
    if not normalized_ids:
        return set()
    return set(
        session.scalars(
            sa.select(KnowledgeFSUpgradeFileLease.old_upload_file_id).where(
                KnowledgeFSUpgradeFileLease.old_upload_file_id.in_(normalized_ids),
                KnowledgeFSUpgradeFileLease.status == KnowledgeFSUpgradeFileLeaseStatus.ACTIVE,
                KnowledgeFSUpgradeFileLease.expires_at > (now or naive_utc_now()),
            )
        )
    )


def reserve_upgrade_file_cleanup(
    session: Session,
    upload_file_ids: Iterable[str],
    *,
    now: datetime | None = None,
) -> set[str]:
    """Persist cleanup intent for files whose active migration lease blocks deletion."""

    requested_at = now or naive_utc_now()
    normalized_ids = frozenset(str(upload_file_id) for upload_file_id in upload_file_ids if upload_file_id)
    if not normalized_ids:
        return set()
    leases = list(
        session.scalars(
            sa.select(KnowledgeFSUpgradeFileLease)
            .where(
                KnowledgeFSUpgradeFileLease.old_upload_file_id.in_(normalized_ids),
                KnowledgeFSUpgradeFileLease.status == KnowledgeFSUpgradeFileLeaseStatus.ACTIVE,
                KnowledgeFSUpgradeFileLease.expires_at > requested_at,
            )
            .with_for_update()
        )
    )
    for lease in leases:
        if lease.cleanup_requested_at is None:
            lease.cleanup_requested_at = requested_at
    return {lease.old_upload_file_id for lease in leases}


def release_upgrade_file_lease(
    session: Session,
    *,
    job_id: str,
    upload_file_id: str,
    now: datetime | None = None,
) -> bool:
    """Release one lease in the caller's transaction.

    A pending upload is eligible for reclamation once no active lease protects
    it. Return whether upload deletion was staged. A rollback preserves the
    lease and upload, and the expiry sweep can revisit a retained upload.
    """

    released_at = now or naive_utc_now()
    leases = list(
        session.scalars(
            sa.select(KnowledgeFSUpgradeFileLease)
            .where(KnowledgeFSUpgradeFileLease.old_upload_file_id == upload_file_id)
            .with_for_update()
        )
    )
    current = next((lease for lease in leases if lease.job_id == job_id), None)
    if current is None:
        return False
    current.status = KnowledgeFSUpgradeFileLeaseStatus.RELEASED
    current.released_at = released_at
    cleanup_requested = any(lease.cleanup_requested_at is not None for lease in leases)
    still_protected = any(
        lease.status == KnowledgeFSUpgradeFileLeaseStatus.ACTIVE and lease.expires_at > released_at for lease in leases
    )
    if not cleanup_requested or still_protected:
        return False
    # Let the upgrade checkpoint commit if an owner is busy. The request stays
    # pending so the sweep can retry the ownership check.
    deleted = _reclaim_deferred_upload(session, upload_file_id, scan_full_chat_history=False, retry_on_contention=False)
    if deleted:
        for lease in leases:
            lease.cleanup_requested_at = None
    return deleted


def cleanup_deferred_upgrade_files(
    session_maker: sessionmaker[Session],
    *,
    limit: int = 100,
    now: datetime | None = None,
) -> int:
    """Process up to `limit` pending uploads whose protection has ended.

    Each candidate is rechecked under lease locks. Commit expiry and clear the
    request after an ownership check. Count deleted upload rows and delete
    their blobs after commit. A failed transaction leaves its request pending.
    """

    cleanup_at = now or naive_utc_now()
    with session_maker() as session:
        candidate = aliased(KnowledgeFSUpgradeFileLease)
        blocking = aliased(KnowledgeFSUpgradeFileLease)
        upload_file_ids = list(
            session.scalars(
                sa.select(candidate.old_upload_file_id)
                .where(
                    candidate.cleanup_requested_at.is_not(None),
                    ~sa.exists(
                        sa.select(blocking.id).where(
                            blocking.old_upload_file_id == candidate.old_upload_file_id,
                            blocking.status == KnowledgeFSUpgradeFileLeaseStatus.ACTIVE,
                            blocking.expires_at > cleanup_at,
                        )
                    ),
                )
                .distinct()
                .limit(limit)
            )
        )
    cleaned = 0
    for upload_file_id in upload_file_ids:
        with session_maker.begin() as session:
            leases = list(
                session.scalars(
                    sa.select(KnowledgeFSUpgradeFileLease)
                    .where(KnowledgeFSUpgradeFileLease.old_upload_file_id == upload_file_id)
                    .with_for_update()
                )
            )
            for lease in leases:
                if lease.status == KnowledgeFSUpgradeFileLeaseStatus.ACTIVE and lease.expires_at <= cleanup_at:
                    lease.status = KnowledgeFSUpgradeFileLeaseStatus.EXPIRED
            still_protected = any(
                lease.status == KnowledgeFSUpgradeFileLeaseStatus.ACTIVE and lease.expires_at > cleanup_at
                for lease in leases
            )
            if not still_protected and any(lease.cleanup_requested_at is not None for lease in leases):
                cleaned += int(
                    _reclaim_deferred_upload(
                        session, upload_file_id, scan_full_chat_history=True, retry_on_contention=True
                    )
                )
                for lease in leases:
                    lease.cleanup_requested_at = None
    return cleaned


def _reclaim_deferred_upload(
    session: Session,
    upload_file_id: str,
    *,
    scan_full_chat_history: bool,
    retry_on_contention: bool,
) -> bool:
    """Stage orphan deletion in the transaction holding the candidate's lease locks.

    Resolve the owner scope from the persisted upload. Return false for missing
    or retained uploads. The shared reclaimer locks the upload, checks its
    owners, and only deletes its blob after commit.
    """

    tenant_id = session.scalar(sa.select(UploadFile.tenant_id).where(UploadFile.id == upload_file_id))
    if tenant_id is None:
        return False
    session_maker = sessionmaker_for(session)
    reclaimer = build_upload_file_reclaimer(
        session_factory=session_maker,
        files=UploadFileRepository(session_factory=session_maker),
        scan_full_chat_history=scan_full_chat_history,
    )
    return bool(
        reclaimer.delete_unreferenced_files_in_session(
            session,
            tenant_id=tenant_id,
            file_ids=[upload_file_id],
            delete_blob=storage.delete,
            retry_on_contention=retry_on_contention,
        )
    )


__all__ = [
    "active_upgrade_file_ids",
    "cleanup_deferred_upgrade_files",
    "release_upgrade_file_lease",
    "reserve_upgrade_file_cleanup",
]
