"""Azure Table Storage implementation of :class:`~aismm.store.base.Store`.

Follows the SandBox convention exactly (``GenBox/azurestorage.py``,
``ComicBook/azurestorage.py``): **one table per project**, with the entity type
in the ``PartitionKey`` and the entity id in the ``RowKey``. So a single table —
``aismm`` by default — holds accounts, instructions, runs, staged posts,
per-instruction state and locks, and provisioning is one table plus one blob
container.

    PartitionKey   RowKey                     what
    ------------   ------------------------   ---------------------------------
    account        <account id>               connected social profile
    instruction    <instruction id>           brief + schedule + publish mode
    run            <run id>                   one execution
    staged         <staged id>                preview / approval queue item
    state          <instruction id>           carry-over memory + operator note
    lock           <lock key, sanitized>      single-flight lock

Notes that shaped this implementation:

* **Tokens stay encrypted.** Fernet applies exactly as in the SQLite store — the
  ``*_enc`` fields cross this boundary already-encrypted, so the storage account
  never holds a usable token.
* **Table Storage cannot sort or paginate server-side**, so lists are sorted and
  trimmed in Python — the same thing ``GenBox.get_last_n_rows`` does.
* **Datetimes are stored as ISO strings.** The SDK's native datetime support
  round-trips through UTC with second precision and its own tz handling; ISO
  strings are lossless and match the lock timestamps SandBox writes.
* **A property caps at 64 KB.** ``MAX_PROPERTY_CHARS`` guards the two free-text
  fields that could realistically grow (brief, memory) with a clear error rather
  than an opaque Azure 400.
* **Locks are ``create_entity`` + ``ResourceExistsError``**, with a TTL reclaim —
  ``GenBox._try_acquire_lock``, ported verbatim in spirit.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from datetime import datetime, timedelta, timezone

from ..crypto import decrypt, encrypt
from ..models import (
    Account, AttachmentPurpose, DeletionRequest, ENV_IMAGE_ID, ENV_LLM_ID, ENV_VIDEO_ID,
    Instruction,
    InstructionFile, InstructionState, InstructionTask, LLMConfig, MediaPref, PlatformApp,
    PlatformName, ProviderConfig, PublishMode, Run, RunStatus, StagedPost, StagedStatus,
    UserProfile, Workspace, WorkspaceMember, WorkspaceRole,
)
from .base import (
    Store, _as_utc, _published_since, build_git_settings, build_image_settings,
    build_llm_settings, build_video_settings,
)

logger = logging.getLogger("aismm.store.azure")

PK_ACCOUNT = "account"
PK_INSTRUCTION = "instruction"
PK_RUN = "run"
PK_STAGED = "staged"
PK_STATE = "state"
PK_APP = "app"
PK_FILE = "file"
PK_LOCK = "lock"
PK_WORKSPACE = "workspace"
PK_MEMBER = "member"
PK_LLM = "llm"
PK_PROVIDER = "provider"
PK_USER = "user"
PK_DELETION = "deletion"

# Azure caps a single string property at 64 KB; ComicBook uses a similar guard.
MAX_PROPERTY_CHARS = 32_000

# The SDK's own defaults are 300 seconds per connect and per read, retried several
# times, so one stalled response could hold a caller for many minutes. READ is the
# wait between bytes, not for the whole answer, so a big scan is not cut short.
CONNECT_TIMEOUT_SECONDS = 10
READ_TIMEOUT_SECONDS = 30

_DATETIME_FIELDS = {
    "expires_at", "created_at", "updated_at", "memory_updated_at", "note_updated_at",
    "acquired_at", "metrics_updated_at", "last_login_at", "last_active_at",
}
# RowKey forbids / \ # ? and control chars — lock keys contain ':'.
_ROWKEY_UNSAFE = re.compile(r"[/\\#?\x00-\x1f\x7f-\x9f]")

# What a LIST of runs shows. Everything but ``prompt`` and ``log``, which are most of
# a run row's bytes and only ever shown on one run's own page. Reading them for
# every list view is what made a dashboard tab left open on /runs cost hundreds of
# GB a month of cross-region reads.
_RUN_SUMMARY_FIELDS = (
    "RowKey", "workspace_id", "instruction_id", "account_id", "status", "caption",
    "asset_path", "asset_paths_json", "placement", "external_url", "external_id",
    "metrics_json", "metrics_updated_at", "cost_json", "error", "created_at",
)
# How long one read of the run summaries answers every list and count. Any run
# this process writes clears it at once, so the only staleness left is a run
# written by ANOTHER process (the CLI), visible within this many seconds.
RUN_SUMMARY_TTL_SECONDS = 45.0


def _ws_match(value: str, workspace_id) -> bool:
    """Does this row's workspace_id match the requested one (or ones)?

    Several ids is how the default workspace also claims rows written before
    workspaces existed — see LocalStore._ws_clause for the reasoning.
    """
    if isinstance(workspace_id, str):
        return value == workspace_id
    return value in set(workspace_id)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _safe_key(value: str) -> str:
    return _ROWKEY_UNSAFE.sub("_", value or "")


def _iso(value):
    return value.isoformat() if isinstance(value, datetime) else value


def _parse_dt(value):
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _check_size(entity: dict) -> None:
    for key, value in entity.items():
        if isinstance(value, str) and len(value) > MAX_PROPERTY_CHARS:
            raise ValueError(
                f"'{key}' is {len(value)} characters; Azure Table Storage caps a property at "
                f"{MAX_PROPERTY_CHARS}. Shorten it (or move that field to blob storage)."
            )


class AzureStore(Store):
    """Table-backed store. Pass ``table_client`` to inject a fake in tests."""

    def __init__(self, table_client=None) -> None:
        self._table = table_client
        # (monotonic time, summary entities) or None. ``_summary_gen`` counts run
        # writes, so a read that raced a write is never cached as current.
        self._summaries: tuple[float, list[dict]] | None = None
        self._summary_gen = 0
        self._summary_lock = threading.Lock()
        if table_client is None:
            self.init()

    # --- plumbing ---------------------------------------------------------- #
    def init(self) -> None:
        """Create the table if missing and cache its client."""
        if self._table is not None:
            return
        from azure.data.tables import TableServiceClient

        from ..config import settings

        cfg = settings.azure_storage
        if not cfg.configured:
            raise RuntimeError(
                "Azure storage is not configured. Set AZURE_STORAGE_CONNECTION_STRING "
                "(or SandBox's `connection_string`) in your .env."
            )
        service = TableServiceClient.from_connection_string(
            conn_str=cfg.connection_string, connection_timeout=CONNECT_TIMEOUT_SECONDS,
            read_timeout=READ_TIMEOUT_SECONDS)
        try:
            service.create_table(cfg.table_name)
            logger.info("Created table %s", cfg.table_name)
        except Exception:  # noqa: BLE001 - already exists is the normal case
            pass
        self._table = service.get_table_client(cfg.table_name)

    @property
    def table(self):
        if self._table is None:
            self.init()
        return self._table

    def _upsert(self, partition: str, row: str, payload: dict) -> None:
        from azure.data.tables import UpdateMode

        entity = {"PartitionKey": partition, "RowKey": _safe_key(row)}
        entity.update({k: _iso(v) for k, v in payload.items() if v is not None})
        _check_size(entity)
        self.table.upsert_entity(entity=entity, mode=UpdateMode.REPLACE)
        if partition == PK_RUN:
            self._forget_run_summaries()

    def _get(self, partition: str, row: str):
        try:
            return self.table.get_entity(partition_key=partition, row_key=_safe_key(row))
        except Exception:  # noqa: BLE001 - ResourceNotFoundError and friends
            return None

    def _query(self, partition: str, *, where: dict | None = None,
               select=None) -> list[dict]:
        """Every entity of one type, optionally narrowed by exact property matches.

        ``where`` is pushed into the server-side filter, so only matching rows
        cross the wire; ``select`` names the properties to bring back.
        """
        query = f"PartitionKey eq '{partition}'"
        for name, value in (where or {}).items():
            escaped = str(value).replace("'", "''")
            query += f" and {name} eq '{escaped}'"
        kwargs = {"select": list(select)} if select else {}
        return list(self.table.query_entities(query_filter=query, **kwargs))

    def _delete(self, partition: str, row: str) -> None:
        try:
            self.table.delete_entity(partition_key=partition, row_key=_safe_key(row))
        except Exception:  # noqa: BLE001 - absent is fine
            pass
        if partition == PK_RUN:
            self._forget_run_summaries()

    # --- run summaries (cached, without prompt and log) -------------------- #
    def _forget_run_summaries(self) -> None:
        with self._summary_lock:
            self._summary_gen += 1
            self._summaries = None

    def _run_summary_entities(self) -> list[dict]:
        """Every run WITHOUT prompt and log, read at most once per TTL.

        The entities are cached, never the ``Run`` objects, so a caller that
        changes a run it was given cannot change what the next caller sees.
        """
        with self._summary_lock:
            cached, generation = self._summaries, self._summary_gen
        if cached is not None and time.monotonic() - cached[0] < RUN_SUMMARY_TTL_SECONDS:
            return cached[1]
        rows = [{k: v for k, v in dict(e).items() if v is not None}
                for e in self._query(PK_RUN, select=_RUN_SUMMARY_FIELDS)]
        with self._summary_lock:
            if self._summary_gen == generation:
                self._summaries = (time.monotonic(), rows)
        return rows

    def _run_summaries(self) -> list[Run]:
        return [self._run_from_entity(e) for e in self._run_summary_entities()]

    # --- model <-> entity -------------------------------------------------- #
    @staticmethod
    def _account_to_entity(a: Account) -> dict:
        return {
            "workspace_id": a.workspace_id,
            "platform": a.platform.value, "handle": a.handle, "external_id": a.external_id,
            "access_token_enc": a.access_token_enc, "refresh_token_enc": a.refresh_token_enc,
            "expires_at": a.expires_at, "meta_json": a.meta_json, "created_at": a.created_at,
        }

    @staticmethod
    def _account_from_entity(e) -> Account:
        return Account(
            id=e["RowKey"], workspace_id=e.get("workspace_id", ""),
            platform=PlatformName(e["platform"]), handle=e.get("handle", ""),
            external_id=e.get("external_id", ""),
            access_token_enc=e.get("access_token_enc", ""),
            refresh_token_enc=e.get("refresh_token_enc", ""),
            expires_at=_parse_dt(e.get("expires_at")), meta_json=e.get("meta_json", "{}"),
            created_at=_parse_dt(e.get("created_at")) or _now(),
        )

    @staticmethod
    def _instruction_to_entity(i: Instruction) -> dict:
        return {
            "workspace_id": i.workspace_id,
            "name": i.name, "brief": i.brief, "account_ids_json": i.account_ids_json,
            "schedule": i.schedule, "schedule_start_at": i.schedule_start_at,
            "tools_json": i.tools_json,
            "llm_config_id": i.llm_config_id,
            "image_config_id": i.image_config_id,
            "video_config_id": i.video_config_id,
            "git_config_id": i.git_config_id,
            "video_style": i.video_style,
            "last_video_style": i.last_video_style,
            "keep_style": i.keep_style,
            "task_type": i.task_type.value,
            "engagement_targets": i.engagement_targets,
            "engagement_policy": i.engagement_policy,
            "youtube_privacy": i.youtube_privacy,
            "youtube_made_for_kids": i.youtube_made_for_kids,
            "twitter_community_id": i.twitter_community_id,
            "twitter_share_with_followers": i.twitter_share_with_followers,
            "publish_mode": i.publish_mode.value,
            "media_pref": i.media_pref.value, "enabled": i.enabled,
            "disclose_ai": i.disclose_ai,
            "created_at": i.created_at, "updated_at": i.updated_at,
        }

    @staticmethod
    def _instruction_from_entity(e) -> Instruction:
        return Instruction(
            id=e["RowKey"], workspace_id=e.get("workspace_id", ""),
            name=e.get("name", ""), brief=e.get("brief", ""),
            account_ids_json=e.get("account_ids_json", "[]"), schedule=e.get("schedule", ""),
            schedule_start_at=_parse_dt(e.get("schedule_start_at")),
            tools_json=e.get("tools_json", "[]"),
            llm_config_id=e.get("llm_config_id", ""),
            image_config_id=e.get("image_config_id", ""),
            video_config_id=e.get("video_config_id", ""),
            git_config_id=e.get("git_config_id", ""),
            video_style=e.get("video_style", ""),
            last_video_style=e.get("last_video_style", ""),
            keep_style=bool(e.get("keep_style", True)),
            task_type=InstructionTask(e.get("task_type", "publish")),
            engagement_targets=e.get("engagement_targets", ""),
            engagement_policy=e.get("engagement_policy", ""),
            youtube_privacy=e.get("youtube_privacy", ""),
            youtube_made_for_kids=e.get("youtube_made_for_kids", ""),
            twitter_community_id=e.get("twitter_community_id", ""),
            twitter_share_with_followers=e.get("twitter_share_with_followers", ""),
            publish_mode=PublishMode(e.get("publish_mode", "dry_run")),
            media_pref=MediaPref(e.get("media_pref", "auto")),
            enabled=bool(e.get("enabled", True)),
            disclose_ai=bool(e.get("disclose_ai", True)),
            created_at=_parse_dt(e.get("created_at")) or _now(),
            updated_at=_parse_dt(e.get("updated_at")) or _now(),
        )

    @staticmethod
    def _run_to_entity(r: Run) -> dict:
        return {
            "workspace_id": r.workspace_id,
            "instruction_id": r.instruction_id, "account_id": r.account_id,
            "status": r.status.value, "caption": r.caption, "asset_path": r.asset_path,
            "asset_paths_json": r.asset_paths_json, "placement": r.placement,
            "external_url": r.external_url, "external_id": r.external_id,
            "metrics_json": r.metrics_json, "metrics_updated_at": r.metrics_updated_at,
            "cost_json": r.cost_json,
            "error": r.error, "log": r.log,
            "prompt": r.prompt, "created_at": r.created_at,
        }

    @staticmethod
    def _run_from_entity(e) -> Run:
        return Run(
            id=e["RowKey"], workspace_id=e.get("workspace_id", ""),
            instruction_id=e.get("instruction_id", ""),
            account_id=e.get("account_id", ""), status=RunStatus(e.get("status", "running")),
            caption=e.get("caption", ""), asset_path=e.get("asset_path", ""),
            asset_paths_json=e.get("asset_paths_json", "[]"),
            placement=e.get("placement", "feed"),
            external_url=e.get("external_url", ""), external_id=e.get("external_id", ""),
            metrics_json=e.get("metrics_json", "{}"),
            metrics_updated_at=_parse_dt(e.get("metrics_updated_at")),
            cost_json=e.get("cost_json", "{}"),
            error=e.get("error", ""),
            log=e.get("log", ""), prompt=e.get("prompt", ""),
            created_at=_parse_dt(e.get("created_at")) or _now(),
        )

    @staticmethod
    def _staged_to_entity(s: StagedPost) -> dict:
        return {
            "workspace_id": s.workspace_id,
            "instruction_id": s.instruction_id, "account_id": s.account_id, "run_id": s.run_id,
            "caption": s.caption, "asset_path": s.asset_path, "media_kind": s.media_kind,
            "asset_paths_json": s.asset_paths_json, "placement": s.placement,
            "action_type": s.action_type, "target_type": s.target_type,
            "target_id": s.target_id, "target_conversation": s.target_conversation,
            "target_excerpt": s.target_excerpt,
            "status": s.status.value, "external_url": s.external_url, "created_at": s.created_at,
            "publish_at": s.publish_at,
        }

    @staticmethod
    def _staged_from_entity(e) -> StagedPost:
        return StagedPost(
            id=e["RowKey"], workspace_id=e.get("workspace_id", ""),
            instruction_id=e.get("instruction_id", ""),
            account_id=e.get("account_id", ""), run_id=e.get("run_id", ""),
            caption=e.get("caption", ""), asset_path=e.get("asset_path", ""),
            media_kind=e.get("media_kind", "text"),
            asset_paths_json=e.get("asset_paths_json", "[]"),
            placement=e.get("placement", "feed"),
            action_type=e.get("action_type", "post"),
            target_type=e.get("target_type", ""),
            target_id=e.get("target_id", ""),
            target_conversation=e.get("target_conversation", ""),
            target_excerpt=e.get("target_excerpt", ""),
            status=StagedStatus(e.get("status", "preview")),
            external_url=e.get("external_url", ""),
            created_at=_parse_dt(e.get("created_at")) or _now(),
            publish_at=_parse_dt(e.get("publish_at")),
        )

    # --- accounts ---------------------------------------------------------- #
    def upsert_account(self, account, *, access_token=None, refresh_token=None):
        existing = self._get(PK_ACCOUNT, account.id)
        if access_token is not None:
            account.access_token_enc = encrypt(access_token)
        elif existing is not None:
            account.access_token_enc = account.access_token_enc or existing.get(
                "access_token_enc", "")
        if refresh_token is not None:
            account.refresh_token_enc = encrypt(refresh_token)
        elif existing is not None:
            account.refresh_token_enc = account.refresh_token_enc or existing.get(
                "refresh_token_enc", "")
        self._upsert(PK_ACCOUNT, account.id, self._account_to_entity(account))
        return account

    def get_account(self, account_id):
        entity = self._get(PK_ACCOUNT, account_id)
        return self._account_from_entity(entity) if entity else None

    def list_accounts(self, *, workspace_id=None):
        accounts = [self._account_from_entity(e) for e in self._query(PK_ACCOUNT)]
        if workspace_id is not None:
            accounts = [a for a in accounts if _ws_match(a.workspace_id, workspace_id)]
        return sorted(accounts, key=lambda a: a.created_at)

    def delete_account(self, account_id):
        self._delete(PK_ACCOUNT, account_id)

    def get_tokens(self, account_id):
        account = self.get_account(account_id)
        if not account:
            return "", ""
        return decrypt(account.access_token_enc), decrypt(account.refresh_token_enc)

    # --- platform apps ------------------------------------------------------ #
    def upsert_platform_app(self, app, *, client_secret=None):
        existing = self._get(PK_APP, app.id)
        if client_secret:
            app.client_secret_enc = encrypt(client_secret)
        elif existing is not None:
            app.client_secret_enc = app.client_secret_enc or existing.get("client_secret_enc", "")
        self._upsert(PK_APP, app.id, {
            "workspace_id": app.workspace_id, "platform": app.platform.value,
            "name": app.name, "client_id": app.client_id,
            "client_secret_enc": app.client_secret_enc, "extra_json": app.extra_json,
            "enabled": app.enabled, "created_at": app.created_at,
        })
        return app

    @staticmethod
    def _app_from_entity(e) -> PlatformApp:
        return PlatformApp(
            id=e["RowKey"], workspace_id=e.get("workspace_id", ""),
            platform=PlatformName(e["platform"]), name=e.get("name", ""),
            client_id=e.get("client_id", ""),
            client_secret_enc=e.get("client_secret_enc", ""),
            extra_json=e.get("extra_json", "{}"), enabled=bool(e.get("enabled", True)),
            created_at=_parse_dt(e.get("created_at")) or _now(),
        )

    def get_platform_app(self, app_id):
        entity = self._get(PK_APP, app_id)
        return self._app_from_entity(entity) if entity else None

    def list_platform_apps(self, platform=None):
        apps = [self._app_from_entity(e) for e in self._query(PK_APP)]
        if platform is not None:
            apps = [a for a in apps if a.platform == platform]
        return sorted(apps, key=lambda a: a.created_at)

    def delete_platform_app(self, app_id):
        self._delete(PK_APP, app_id)

    def get_app_secret(self, app_id):
        app = self.get_platform_app(app_id)
        return decrypt(app.client_secret_enc) if app else ""

    # --- LLM connections ---------------------------------------------------- #
    def upsert_llm_config(self, config, *, azure_api_key=None, apim_subscription_key=None):
        existing = self._get(PK_LLM, config.id)
        if azure_api_key is not None:
            config.azure_api_key_enc = encrypt(azure_api_key)
        elif existing is not None:
            config.azure_api_key_enc = (config.azure_api_key_enc
                                        or existing.get("azure_api_key_enc", ""))
        if apim_subscription_key is not None:
            config.apim_subscription_key_enc = encrypt(apim_subscription_key)
        elif existing is not None:
            config.apim_subscription_key_enc = (config.apim_subscription_key_enc
                                                or existing.get("apim_subscription_key_enc", ""))
        self._upsert(PK_LLM, config.id, {
            "workspace_id": config.workspace_id, "created_by": config.created_by,
            "name": config.name, "provider": config.provider, "model": config.model,
            "azure_endpoint": config.azure_endpoint,
            "azure_api_key_enc": config.azure_api_key_enc,
            "azure_api_version": config.azure_api_version,
            "apim_base_url": config.apim_base_url,
            "apim_subscription_key_enc": config.apim_subscription_key_enc,
            "apim_key_header": config.apim_key_header,
            "apim_api_version": config.apim_api_version,
            "shared_with_workspace": config.shared_with_workspace,
            "shared_with_json": config.shared_with_json,
            "enabled": config.enabled, "created_at": config.created_at,
        })
        return config

    @staticmethod
    def _llm_from_entity(e) -> LLMConfig:
        return LLMConfig(
            id=e["RowKey"], workspace_id=e.get("workspace_id", ""),
            created_by=e.get("created_by", ""), name=e.get("name", ""),
            provider=e.get("provider", "azure"), model=e.get("model", ""),
            azure_endpoint=e.get("azure_endpoint", ""),
            azure_api_key_enc=e.get("azure_api_key_enc", ""),
            azure_api_version=e.get("azure_api_version", "2025-04-01-preview"),
            apim_base_url=e.get("apim_base_url", ""),
            apim_subscription_key_enc=e.get("apim_subscription_key_enc", ""),
            apim_key_header=e.get("apim_key_header", "api-key"),
            apim_api_version=e.get("apim_api_version", "2025-04-01-preview"),
            shared_with_workspace=bool(e.get("shared_with_workspace", False)),
            shared_with_json=e.get("shared_with_json", "[]"),
            enabled=bool(e.get("enabled", True)),
            created_at=_parse_dt(e.get("created_at")) or _now(),
        )

    def get_llm_config(self, config_id):
        entity = self._get(PK_LLM, config_id)
        return self._llm_from_entity(entity) if entity else None

    def list_llm_configs(self, *, workspace_id=None):
        items = [self._llm_from_entity(e) for e in self._query(PK_LLM)]
        if workspace_id is not None:
            items = [c for c in items if _ws_match(c.workspace_id, workspace_id)]
        return sorted(items, key=lambda c: c.created_at)

    def delete_llm_config(self, config_id):
        self._delete(PK_LLM, config_id)

    def resolve_llm_settings(self, config_id):
        from ..config import settings
        cfg = self.get_llm_config(config_id)
        if cfg is None:
            # The deployment default always resolves to .env even before its
            # sentinel row is created (lazily, when the owner opens Settings).
            return settings.llm if config_id == ENV_LLM_ID else None
        if not cfg.enabled:
            return None
        if cfg.is_env:
            return settings.llm
        return build_llm_settings(
            cfg,
            azure_api_key=decrypt(cfg.azure_api_key_enc),
            apim_subscription_key=decrypt(cfg.apim_subscription_key_enc),
        )

    # --- provider connections (image / video) ------------------------------- #
    def upsert_provider_config(self, config, *, secrets=None):
        existing = self._get(PK_PROVIDER, config.id)
        if secrets is not None:
            config.secrets_enc = encrypt(json.dumps(secrets))
        elif existing is not None:
            config.secrets_enc = config.secrets_enc or existing.get("secrets_enc", "")
        self._upsert(PK_PROVIDER, config.id, {
            "workspace_id": config.workspace_id, "created_by": config.created_by,
            "kind": config.kind, "name": config.name,
            "config_json": config.config_json, "secrets_enc": config.secrets_enc,
            "shared_with_workspace": config.shared_with_workspace,
            "shared_with_json": config.shared_with_json,
            "enabled": config.enabled, "created_at": config.created_at,
        })
        return config

    @staticmethod
    def _provider_from_entity(e) -> ProviderConfig:
        return ProviderConfig(
            id=e["RowKey"], workspace_id=e.get("workspace_id", ""),
            created_by=e.get("created_by", ""), kind=e.get("kind", "image"),
            name=e.get("name", ""), config_json=e.get("config_json", "{}"),
            secrets_enc=e.get("secrets_enc", ""),
            shared_with_workspace=bool(e.get("shared_with_workspace", False)),
            shared_with_json=e.get("shared_with_json", "[]"),
            enabled=bool(e.get("enabled", True)),
            created_at=_parse_dt(e.get("created_at")) or _now(),
        )

    def get_provider_config(self, config_id):
        entity = self._get(PK_PROVIDER, config_id)
        return self._provider_from_entity(entity) if entity else None

    def list_provider_configs(self, *, kind=None, workspace_id=None):
        items = [self._provider_from_entity(e) for e in self._query(PK_PROVIDER)]
        if kind is not None:
            items = [c for c in items if c.kind == kind]
        if workspace_id is not None:
            items = [c for c in items if _ws_match(c.workspace_id, workspace_id)]
        return sorted(items, key=lambda c: c.created_at)

    def delete_provider_config(self, config_id):
        self._delete(PK_PROVIDER, config_id)

    def _decrypt_provider_secrets(self, cfg) -> dict:
        raw = decrypt(cfg.secrets_enc) if cfg.secrets_enc else ""
        try:
            got = json.loads(raw) if raw else {}
            return got if isinstance(got, dict) else {}
        except (json.JSONDecodeError, TypeError):
            return {}

    def resolve_image_settings(self, config_id):
        from ..config import settings
        cfg = self.get_provider_config(config_id)
        if cfg is None:
            return settings.image if config_id == ENV_IMAGE_ID else None
        if not cfg.enabled:
            return None
        if cfg.is_env:
            return settings.image
        secrets = self._decrypt_provider_secrets(cfg)
        return build_image_settings(cfg, api_key=secrets.get("api_key", ""))

    def resolve_git_settings(self, config_id):
        cfg = self.get_provider_config(config_id) if config_id else None
        if cfg is None or cfg.kind != "git" or not cfg.enabled:
            return None
        secrets = self._decrypt_provider_secrets(cfg)
        return build_git_settings(cfg, token=secrets.get("token", ""))

    def resolve_video_settings(self, config_id):
        from ..config import settings
        cfg = self.get_provider_config(config_id)
        if cfg is None:
            return settings.video if config_id == ENV_VIDEO_ID else None
        if not cfg.enabled:
            return None
        if cfg.is_env:
            return settings.video
        secrets = self._decrypt_provider_secrets(cfg)
        return build_video_settings(cfg, keys=secrets.get("keys_csv", ""))

    # --- user profiles ------------------------------------------------------ #
    def record_login(self, email, display_name=""):
        addr = (email or "").strip().lower()
        if not addr:
            return
        existing = self._get(PK_USER, addr)
        now = _now()
        payload = {"email": addr, "last_login_at": now, "last_active_at": now}
        if display_name:
            payload["display_name"] = display_name
        payload["created_at"] = (_parse_dt(existing.get("created_at")) if existing else None) or now
        self._upsert(PK_USER, addr, payload)

    def record_activity(self, email):
        addr = (email or "").strip().lower()
        if not addr:
            return
        existing = self._get(PK_USER, addr)
        now = _now()
        # _upsert REPLACEs the whole entity, so carry the login/name forward or
        # a mere page view would wipe last_login_at and display_name.
        payload = {
            "email": addr,
            "last_active_at": now,
            "last_login_at": (_parse_dt(existing.get("last_login_at")) if existing else None) or now,
            "display_name": (existing.get("display_name", "") if existing else ""),
            "created_at": (_parse_dt(existing.get("created_at")) if existing else None) or now,
        }
        self._upsert(PK_USER, addr, payload)

    @staticmethod
    def _userprofile_from_entity(e) -> UserProfile:
        return UserProfile(
            email=e.get("email", "") or e["RowKey"],
            display_name=e.get("display_name", ""),
            last_login_at=_parse_dt(e.get("last_login_at")) or _now(),
            last_active_at=(_parse_dt(e.get("last_active_at"))
                            or _parse_dt(e.get("last_login_at")) or _now()),
            created_at=_parse_dt(e.get("created_at")) or _now(),
        )

    def get_user_profile(self, email):
        entity = self._get(PK_USER, (email or "").strip().lower())
        return self._userprofile_from_entity(entity) if entity else None

    def list_user_profiles(self):
        items = [self._userprofile_from_entity(e) for e in self._query(PK_USER)]
        return sorted(items, key=lambda u: u.email)

    # --- instructions ------------------------------------------------------ #
    def upsert_instruction(self, instruction):
        instruction.updated_at = _now()
        self._upsert(PK_INSTRUCTION, instruction.id, self._instruction_to_entity(instruction))
        return instruction

    def get_instruction(self, instruction_id):
        entity = self._get(PK_INSTRUCTION, instruction_id)
        return self._instruction_from_entity(entity) if entity else None

    def list_instructions(self, *, enabled_only=False, workspace_id=None):
        items = [self._instruction_from_entity(e) for e in self._query(PK_INSTRUCTION)]
        if workspace_id is not None:
            items = [i for i in items if _ws_match(i.workspace_id, workspace_id)]
        if enabled_only:
            items = [i for i in items if i.enabled]
        return sorted(items, key=lambda i: i.created_at)

    def delete_instruction(self, instruction_id):
        self._delete(PK_INSTRUCTION, instruction_id)
        self._delete(PK_STATE, instruction_id)      # don't orphan memory/notes
        for attachment in self.list_instruction_files(instruction_id):
            self._delete(PK_FILE, attachment.id)

    # --- instruction attachments ------------------------------------------- #
    def add_instruction_file(self, file):
        self._upsert(PK_FILE, file.id, {
            "instruction_id": file.instruction_id, "filename": file.filename,
            "content_type": file.content_type, "purpose": file.purpose.value,
            "asset_path": file.asset_path, "size_bytes": file.size_bytes,
            "text": file.text, "note": file.note, "created_at": file.created_at,
        })
        return file

    @staticmethod
    def _file_from_entity(e) -> InstructionFile:
        return InstructionFile(
            id=e["RowKey"], instruction_id=e.get("instruction_id", ""),
            filename=e.get("filename", ""), content_type=e.get("content_type", ""),
            purpose=AttachmentPurpose(e.get("purpose", "context")),
            asset_path=e.get("asset_path", ""), size_bytes=int(e.get("size_bytes", 0) or 0),
            text=e.get("text", ""), note=e.get("note", ""),
            created_at=_parse_dt(e.get("created_at")) or _now(),
        )

    def list_instruction_files(self, instruction_id):
        files = [self._file_from_entity(e) for e in self._query(PK_FILE)
                 if e.get("instruction_id") == instruction_id]
        return sorted(files, key=lambda f: f.created_at)

    def get_instruction_file(self, file_id):
        entity = self._get(PK_FILE, file_id)
        return self._file_from_entity(entity) if entity else None

    def delete_instruction_file(self, file_id):
        self._delete(PK_FILE, file_id)

    # --- instruction state (agent memory + human note) --------------------- #
    def get_state(self, instruction_id):
        entity = self._get(PK_STATE, instruction_id)
        if not entity:
            return InstructionState(instruction_id=instruction_id)
        return InstructionState(
            instruction_id=instruction_id, memory=entity.get("memory", ""),
            note=entity.get("note", ""),
            memory_updated_at=_parse_dt(entity.get("memory_updated_at")),
            note_updated_at=_parse_dt(entity.get("note_updated_at")),
            compactions=int(entity.get("compactions", 0) or 0),
        )

    def _put_state(self, state: InstructionState) -> InstructionState:
        self._upsert(PK_STATE, state.instruction_id, {
            "memory": state.memory, "note": state.note,
            "memory_updated_at": state.memory_updated_at,
            "note_updated_at": state.note_updated_at,
            "compactions": state.compactions,
        })
        return state

    def set_memory(self, instruction_id, memory, *, compacted=False):
        state = self.get_state(instruction_id)
        state.memory = memory or ""
        state.memory_updated_at = _now()
        if compacted:
            state.compactions += 1
        return self._put_state(state)

    def set_note(self, instruction_id, note):
        state = self.get_state(instruction_id)
        state.note = note or ""
        state.note_updated_at = _now()
        return self._put_state(state)

    # --- runs -------------------------------------------------------------- #
    def add_run(self, run):
        self._upsert(PK_RUN, run.id, self._run_to_entity(run))
        return run

    def update_run(self, run):
        self._upsert(PK_RUN, run.id, self._run_to_entity(run))
        return run

    def get_run(self, run_id):
        entity = self._get(PK_RUN, run_id)
        return self._run_from_entity(entity) if entity else None

    def _matching_runs(self, *, status, instruction_id, account_id, search,
                       workspace_id=None):
        """Filter in Python: Table Storage has no LIKE and no server-side sort.

        Full rows, because callers may write them back. A status filter is the
        one condition the table can apply itself, so it is sent with the query:
        the stale-run sweep asks for the few ``running`` rows, not the whole table.
        """
        if status and not (search or "").strip():
            wanted = status.value if hasattr(status, "value") else str(status)
            entities = self._query(PK_RUN, where={"status": wanted})
        else:
            entities = self._query(PK_RUN)
        runs = [self._run_from_entity(e) for e in entities]
        return self._filter_runs(runs, status=status, instruction_id=instruction_id,
                                 account_id=account_id, search=search,
                                 workspace_id=workspace_id)

    def _filter_runs(self, runs, *, status, instruction_id, account_id, search,
                     workspace_id=None):
        if status:
            wanted = status.value if hasattr(status, "value") else str(status)
            runs = [r for r in runs if r.status.value == wanted]
        if workspace_id is not None:
            runs = [r for r in runs if _ws_match(r.workspace_id, workspace_id)]
        if instruction_id:
            runs = [r for r in runs if r.instruction_id == instruction_id]
        if account_id:
            runs = [r for r in runs if r.account_id == account_id]
        term = (search or "").strip().lower()
        if term:
            # Match the instruction NAME too, which is what a human searches for.
            named = {i.id for i in self.list_instructions() if term in i.name.lower()}
            runs = [r for r in runs
                    if term in (r.caption or "").lower()
                    or term in (r.error or "").lower()
                    or term in (r.log or "").lower()
                    or term in (r.external_url or "").lower()
                    or r.instruction_id in named]
        return runs

    def _summaries_matching(self, *, status, instruction_id, account_id, search,
                            workspace_id=None):
        """Runs for a list view. A search reads full rows, because it covers the log."""
        if (search or "").strip():
            return self._matching_runs(status=status, instruction_id=instruction_id,
                                       account_id=account_id, search=search,
                                       workspace_id=workspace_id)
        return self._filter_runs(self._run_summaries(), status=status,
                                 instruction_id=instruction_id, account_id=account_id,
                                 search="", workspace_id=workspace_id)

    _RUN_SORT_KEYS = {
        "created_at": lambda r: r.created_at,
        "status": lambda r: r.status.value,
        "instruction_id": lambda r: r.instruction_id,
        "account_id": lambda r: r.account_id,
    }

    def _sorted(self, runs, sort, descending):
        keys = self._RUN_SORT_KEYS
        runs.sort(key=keys.get(sort, keys["created_at"]), reverse=descending)
        return runs

    def list_runs(self, *, limit=100, offset=0, status=None, instruction_id=None,
                  account_id=None, workspace_id=None, search="", sort="created_at",
                  descending=True):
        runs = self._matching_runs(status=status, instruction_id=instruction_id,
                                   account_id=account_id, workspace_id=workspace_id,
                                   search=search)
        return self._sorted(runs, sort, descending)[offset:offset + limit]

    def count_runs(self, *, status=None, instruction_id=None, account_id=None,
                   workspace_id=None, search=""):
        # A count needs no prompt or log, so it is answered from the summaries.
        return len(self._summaries_matching(status=status, instruction_id=instruction_id,
                                            account_id=account_id, search=search,
                                            workspace_id=workspace_id))

    def run_summaries(self, *, limit=100, offset=0, status=None, instruction_id=None,
                      account_id=None, workspace_id=None, search="", sort="created_at",
                      descending=True):
        runs = self._summaries_matching(status=status, instruction_id=instruction_id,
                                        account_id=account_id, search=search,
                                        workspace_id=workspace_id)
        return self._sorted(runs, sort, descending)[offset:offset + limit], len(runs)

    def published_run_summaries(self, *, since=None, limit=200, workspace_id=None):
        runs = self._summaries_matching(status=RunStatus.published, instruction_id=None,
                                        account_id=None, search="",
                                        workspace_id=workspace_id)
        return _published_since(self._sorted(runs, "created_at", True)[:limit], since)

    # --- staged posts ------------------------------------------------------ #
    def add_staged(self, staged):
        self._upsert(PK_STAGED, staged.id, self._staged_to_entity(staged))
        return staged

    def get_staged(self, staged_id):
        entity = self._get(PK_STAGED, staged_id)
        return self._staged_from_entity(entity) if entity else None

    def update_staged(self, staged):
        self._upsert(PK_STAGED, staged.id, self._staged_to_entity(staged))
        return staged

    def _delete_where_account(self, partition, account_id):
        # Table Storage cannot filter on a property server-side without a scan anyway,
        # so read the partition and delete the matches one by one.
        doomed = [e["RowKey"] for e in self._query(partition)
                  if e.get("account_id", "") == account_id]
        for row in doomed:
            self._delete(partition, row)
        return len(doomed)

    def delete_runs_for_account(self, account_id):
        return self._delete_where_account(PK_RUN, account_id)

    def delete_staged_for_account(self, account_id):
        return self._delete_where_account(PK_STAGED, account_id)

    @staticmethod
    def _deletion_from_entity(e) -> DeletionRequest:
        return DeletionRequest(
            id=e["RowKey"], source=e.get("source", ""), user_ref=e.get("user_ref", ""),
            app_id=e.get("app_id", ""), status=e.get("status", "received"),
            accounts_deleted=int(e.get("accounts_deleted", 0) or 0),
            runs_deleted=int(e.get("runs_deleted", 0) or 0),
            staged_deleted=int(e.get("staged_deleted", 0) or 0),
            detail=e.get("detail", ""),
            requested_at=_parse_dt(e.get("requested_at")) or _now(),
            completed_at=_parse_dt(e.get("completed_at")),
        )

    def upsert_deletion_request(self, request):
        self._upsert(PK_DELETION, request.id, {
            "source": request.source, "user_ref": request.user_ref, "app_id": request.app_id,
            "status": request.status, "accounts_deleted": request.accounts_deleted,
            "runs_deleted": request.runs_deleted, "staged_deleted": request.staged_deleted,
            "detail": request.detail, "requested_at": request.requested_at,
            "completed_at": request.completed_at,
        })
        return request

    def get_deletion_request(self, code):
        entity = self._get(PK_DELETION, code) if code else None
        return self._deletion_from_entity(entity) if entity else None

    def list_deletion_requests(self, *, status=None):
        items = [self._deletion_from_entity(e) for e in self._query(PK_DELETION)]
        if status:
            items = [r for r in items if r.status == status]
        return sorted(items, key=lambda r: r.requested_at, reverse=True)

    def list_staged(self, *, pending_only=False, limit=100, workspace_id=None):
        items = [self._staged_from_entity(e) for e in self._query(PK_STAGED)]
        if workspace_id is not None:
            items = [s for s in items if _ws_match(s.workspace_id, workspace_id)]
        if pending_only:
            items = [s for s in items if s.status == StagedStatus.pending_approval]
        items.sort(key=lambda s: s.created_at, reverse=True)
        return items[:limit]

    def list_due_staged(self, now):
        """Asked every minute, so only the approved rows cross the wire.

        The base version read EVERY staged row (1,900 of them, nearly all long since
        published) each minute, and then looked at the newest 500 only, so a post
        scheduled far ahead could drop out of sight before its time came.
        """
        due = [s for s in (self._staged_from_entity(e) for e in self._query(
                   PK_STAGED, where={"status": StagedStatus.approved.value}))
               if s.publish_at is not None and _as_utc(s.publish_at) <= _as_utc(now)]
        return sorted(due, key=lambda s: _as_utc(s.publish_at))

    def open_staged_reply_keys(self, account_id):
        """Every open reply of this account, not just those in the newest 500 rows."""
        from ..engagement_ledger import key as _key

        keys: set[str] = set()
        for status in (StagedStatus.preview, StagedStatus.pending_approval,
                       StagedStatus.approved):
            for e in self._query(PK_STAGED, where={
                    "account_id": account_id, "action_type": "reply",
                    "status": status.value}, select=("target_type", "target_id")):
                keys.add(_key(e.get("target_type") or "", e.get("target_id") or ""))
        return keys

    # --- workspaces -------------------------------------------------------- #
    def upsert_workspace(self, workspace):
        self._upsert(PK_WORKSPACE, workspace.id, {
            "name": workspace.name,
            "claims_unassigned": workspace.claims_unassigned,
            "created_by": workspace.created_by,
            "created_at": workspace.created_at,
        })
        return workspace

    @staticmethod
    def _workspace_from_entity(e) -> Workspace:
        return Workspace(
            id=e["RowKey"], name=e.get("name", ""),
            # auto_join is the pre-rename name of the same flag.
            claims_unassigned=bool(e.get("claims_unassigned", e.get("auto_join", False))),
            created_by=e.get("created_by", ""),
            created_at=_parse_dt(e.get("created_at")) or _now(),
        )

    def get_workspace(self, workspace_id):
        entity = self._get(PK_WORKSPACE, workspace_id)
        return self._workspace_from_entity(entity) if entity else None

    def list_workspaces(self):
        rows = [self._workspace_from_entity(e) for e in self._query(PK_WORKSPACE)]
        return sorted(rows, key=lambda w: w.created_at)

    def delete_workspace(self, workspace_id):
        self._delete(PK_WORKSPACE, workspace_id)
        for member in self.list_members(workspace_id):
            self._delete(PK_MEMBER, member.id)

    @staticmethod
    def _member_from_entity(e) -> WorkspaceMember:
        return WorkspaceMember(
            id=e["RowKey"], workspace_id=e.get("workspace_id", ""),
            email=e.get("email", ""), role=WorkspaceRole(e.get("role", "member")),
            display_name=e.get("display_name", ""),
            created_at=_parse_dt(e.get("created_at")) or _now(),
        )

    def add_member(self, member):
        member.email = (member.email or "").strip().lower()
        existing = next((m for m in self.list_members(member.workspace_id)
                         if m.email == member.email), None)
        if existing:
            member.id = existing.id
            member.created_at = existing.created_at
            member.display_name = member.display_name or existing.display_name
        self._upsert(PK_MEMBER, member.id, {
            "workspace_id": member.workspace_id, "email": member.email,
            "role": member.role.value, "display_name": member.display_name,
            "created_at": member.created_at,
        })
        return member

    def remove_member(self, workspace_id, email):
        email = (email or "").strip().lower()
        for member in self.list_members(workspace_id):
            if member.email == email:
                self._delete(PK_MEMBER, member.id)

    def list_members(self, workspace_id):
        rows = [self._member_from_entity(e) for e in self._query(PK_MEMBER)]
        rows = [m for m in rows if m.workspace_id == workspace_id]
        return sorted(rows, key=lambda m: m.created_at)

    def list_memberships(self, email):
        email = (email or "").strip().lower()
        rows = [self._member_from_entity(e) for e in self._query(PK_MEMBER)]
        rows = [m for m in rows if m.email == email]
        return sorted(rows, key=lambda m: m.created_at)

    # --- single-flight locks ---------------------------------------------- #
    def acquire_lock(self, key: str, ttl_seconds: int = 3600) -> bool:
        """Atomic ``create_entity``; ``ResourceExistsError`` means held.

        A lock older than ``ttl_seconds`` is stale and reclaimed — the same
        scheme as ``GenBox._try_acquire_lock``.
        """
        from azure.core.exceptions import ResourceExistsError

        entity = {"PartitionKey": PK_LOCK, "RowKey": _safe_key(key),
                  "acquired_at": _now().isoformat()}
        try:
            self.table.create_entity(entity=entity)
            return True
        except ResourceExistsError:
            existing = self._get(PK_LOCK, key)
            acquired = _parse_dt(existing.get("acquired_at")) if existing else None
            if acquired is None or acquired > _now() - timedelta(seconds=ttl_seconds):
                return False        # held and fresh (or unreadable — stay safe)
            # Stale: reclaim.
            self._delete(PK_LOCK, key)
            try:
                self.table.create_entity(entity=entity)
                return True
            except Exception:  # noqa: BLE001 - someone else won the race
                return False

    def touch_lock(self, key: str) -> bool:
        if self._get(PK_LOCK, key) is None:
            return False
        self._upsert(PK_LOCK, key, {"acquired_at": _now().isoformat()})
        return True

    def release_lock(self, key: str) -> None:
        self._delete(PK_LOCK, key)
