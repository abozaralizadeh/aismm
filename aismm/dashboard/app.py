"""The AISMM dashboard (Flask).

This is the control center: connect social accounts via OAuth, author Instructions
(select accounts + brief + schedule + publish mode), and review/approve posts.
Async platform/agent calls are driven from sync routes via ``asyncio.run``.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import io
import json
import logging
import re
import threading
from collections.abc import Callable

from flask import (
    Flask, Response, abort, flash, g, jsonify, redirect, render_template, request, send_file,
    send_from_directory, session, url_for,
)
from markupsafe import Markup, escape
from werkzeug.utils import secure_filename

from ..config import (
    DEFAULT_VIDEO_MODEL, YOUTUBE_PRIVACY_CHOICES, settings, video_resolution,
)
from ..assets import browser_url, public_url
from .. import (attachments, cooldown, data_deletion, llm_access, schedules, stuck,
               tokens, video_style, workspaces)
from ..agent.prompts import MANAGER_INSTRUCTIONS
from ..assets import save_bytes
from ..models import (
    Account, AttachmentPurpose, ENV_IMAGE_ID, ENV_LLM_ID, ENV_VIDEO_ID, Instruction,
    InstructionFile, InstructionTask,
    LLMConfig, MediaPref, PlatformApp, PlatformName, ProviderConfig, PublishMode, RunStatus,
    WorkspaceMember,
    WorkspaceRole,
)
from ..platforms import apps as platform_apps
from ..platforms import setup_guides
from ..platforms.registry import get_platform
from ..schedules import describe as describe_schedule
from ..auth import oauth
from . import humanize, sso
from .metrics_display import format_metrics as _format_metrics
from .platform_icons import icon as platform_icon
from ..platforms.twitter import HOME_TIMELINE as TW_HOME_TIMELINE
from ..platforms.twitter import community_ids as twitter_community_ids
from .. import costs, orchestrator, scheduler
from ..store import get_store

logger = logging.getLogger("aismm.dashboard")

# The instruction page's Schedule widget (https://github.com/abozaralizadeh/cronai),
# loaded in this order. GitHub Pages first: it caches for 10 minutes, while
# jsDelivr's @master is cached up to 7 days in the browser, so a fix to the widget
# would take a week to arrive. jsDelivr is the backup if Pages is unreachable, and
# the page falls back to a plain-text box if neither loads.
CRONAI_WIDGET_URLS = (
    "https://abozaralizadeh.github.io/cronai/widget/cronai-widget.js",
    "https://cdn.jsdelivr.net/gh/abozaralizadeh/cronai@master/widget/dist/cronai-widget.js",
)


def account_groups(accounts) -> dict:
    """``(platform, external_id) -> [rows, oldest first]``.

    The LAST row in each group is the survivor — the most recently connected one,
    holding the token the newest authorization minted. Reconnect and the duplicate
    cleanup both pick it this way, so they can never disagree about which row is
    the real account.
    """
    groups: dict[tuple, list] = {}
    for account in accounts:
        if account.external_id:
            groups.setdefault((account.platform, account.external_id), []).append(account)
    for group in groups.values():
        group.sort(key=lambda a: a.created_at)
    return groups


def repoint_instructions(store, instructions, stale_ids: set, keep_id: str) -> int:
    """Move every instruction targeting a stale account row onto ``keep_id``.

    An instruction stores account IDs, so a duplicate row is not just untidy: the
    instruction goes on pointing at a row whose token the newest authorization
    invalidated, and publishing stops with nothing on the page to explain it.
    Returns how many instructions were changed.
    """
    if not stale_ids:
        return 0
    changed = 0
    for instruction in instructions:
        ids = list(instruction.account_ids or [])
        if not any(i in stale_ids for i in ids):
            continue
        # dict.fromkeys keeps order and collapses the duplicate that appears when
        # an instruction targeted BOTH the stale row and the surviving one.
        instruction.set_account_ids(
            list(dict.fromkeys(keep_id if i in stale_ids else i for i in ids)))
        store.upsert_instruction(instruction)
        changed += 1
    return changed


class ReverseProxyPrefixMiddleware:
    """Mount a WSGI app at a fixed prefix, whether nginx strips it or not."""

    def __init__(self, app: Callable, prefix: str):
        self.app = app
        self.prefix = prefix

    def __call__(self, environ: dict, start_response: Callable):
        path = environ.get("PATH_INFO", "")
        if path == self.prefix:
            environ["PATH_INFO"] = "/"
        elif path.startswith(f"{self.prefix}/"):
            environ["PATH_INFO"] = path[len(self.prefix):]

        script_name = environ.get("SCRIPT_NAME", "").rstrip("/")
        if not (script_name == self.prefix or script_name.endswith(self.prefix)):
            environ["SCRIPT_NAME"] = f"{script_name}{self.prefix}"
        return self.app(environ, start_response)


def create_app() -> Flask:
    app = Flask(__name__)
    app.secret_key = settings.dashboard.secret_key
    prefix = settings.dashboard.reverse_proxy_prefix
    if prefix:
        # APPLICATION_ROOT covers cookies and URL generation outside requests;
        # the middleware sets SCRIPT_NAME for normal proxied requests.
        app.config["APPLICATION_ROOT"] = prefix
        app.wsgi_app = ReverseProxyPrefixMiddleware(app.wsgi_app, prefix)

    # SSO guard + /login, /auth/callback, /logout. Registered before the routes
    # below so every one of them is behind the session check (except /assets,
    # which Instagram must be able to fetch — see sso.PUBLIC_ENDPOINTS).
    sso.init_app(app, settings)

    # The setup guides are written with light markdown so they stay readable in
    # the source file; render just bold / italic / code, escaping first.
    _MD_PATTERNS = (
        (re.compile(r"\*\*(.+?)\*\*"), r"<strong>\1</strong>"),
        (re.compile(r"`(.+?)`"), r"<code>\1</code>"),
        (re.compile(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])"), r"<em>\1</em>"),
    )

    @app.template_filter("md_inline")
    def _md_inline(text):
        rendered = escape(text or "")
        for pattern, replacement in _MD_PATTERNS:
            rendered = pattern.sub(replacement, str(rendered))
        return Markup(rendered)

    # ---- helpers --------------------------------------------------------- #
    def _platforms_view():
        store = get_store()
        workspace_id = _platform_app_scope()
        allow_env = workspaces.can_use_deployment_config(store, _workspace())
        view = []
        for p in PlatformName:
            view.append({"name": p.value,
                         "configured": platform_apps.is_configured(
                             p, store, workspace_id, allow_env=allow_env),
                         "options": platform_apps.connection_options(
                             p, store, workspace_id, allow_env=allow_env),
                         "capabilities": get_platform(p).capabilities})
        return view

    # ---- workspaces ------------------------------------------------------- #
    # Every scoped query goes through _workspace(); a route that forgets it
    # shows another workspace's data, so these are deliberately short and used
    # everywhere rather than each route filtering by hand.
    _WORKSPACE_KEY = "workspace_id"

    def _identity() -> tuple[str, str, bool]:
        """``(email, display_name, unauthenticated)``.

        With SSO off the dashboard has no identity at all and is already
        unauthenticated — so rather than invent a user, one implicit local
        operator owns everything. See aismm/workspaces.py.
        """
        if not settings.auth.enabled:
            return workspaces.LOCAL_USER, workspaces.LOCAL_USER_NAME, True
        user = sso.current_user() or {}
        return (user.get("email", ""), user.get("name", "") or user.get("email", ""), False)

    def _my_workspaces():
        if "workspace_list" not in g.__dict__:
            email, _name, anon = _identity()
            g.workspace_list = workspaces.accessible(get_store(), email, unauthenticated=anon)
        return g.workspace_list

    def _workspace():
        """The workspace this request acts in, or None when the user has none."""
        if "workspace" in g.__dict__:
            return g.workspace
        mine = _my_workspaces()
        chosen = session.get(_WORKSPACE_KEY)
        email, _name, anon = _identity()
        current = (next((w for w in mine if w.id == chosen), None)
                   or workspaces.landing(get_store(), email, unauthenticated=anon))
        if current is not None and session.get(_WORKSPACE_KEY) != current.id:
            session[_WORKSPACE_KEY] = current.id
        g.workspace = current
        return current

    def _workspace_id():
        """The scope for store queries.

        The DEFAULT workspace also claims rows that carry no workspace at all —
        anything written before workspaces existed, or by a path that forgot to
        set one. Resolving that at read time rather than rewriting every row on
        boot means the migration cannot silently lose anything, and costs no
        table scan.
        """
        return workspaces.scope_for(_workspace())

    def _in_scope(obj) -> bool:
        scope = _workspace_id()
        owner = getattr(obj, "workspace_id", None)
        if owner is None:
            return False
        return owner in scope if isinstance(scope, list) else owner == scope

    def _new_workspace_id() -> str:
        """Where a row created right now belongs — always one concrete id."""
        current = _workspace()
        return current.id if current else ""

    def _platform_app_scope() -> str | list[str]:
        """The current workspace's OAuth apps (plus its legacy unassigned apps)."""
        return workspaces.scope_for(_workspace())

    def _my_role():
        current = _workspace()
        if current is None:
            return None
        email, _name, anon = _identity()
        return workspaces.role_in(get_store(), current.id, email, unauthenticated=anon)

    def _require_owner(workspace_id=None):
        """403 unless the caller owns the workspace. Membership is not enough."""
        email, _name, anon = _identity()
        target = workspace_id or _new_workspace_id()
        if not workspaces.can_admin(get_store(), target, email, unauthenticated=anon):
            abort(403)

    def _owned(obj):
        """Return ``obj`` if it belongs to the current workspace, else 404.

        404 rather than 403 on purpose: whether an id exists in someone else's
        workspace is not this user's business.
        """
        if obj is None or not _in_scope(obj):
            abort(404)
        return obj

    # ---- site owner (a single, env-defined operator) ---------------------- #
    def _is_site_owner() -> bool:
        """The global owner set by ``AUTH_OWNER_EMAILS``.

        With SSO off the dashboard is unauthenticated and one local operator
        owns everything — the same convention as workspaces — so treat that as
        the owner too. Otherwise it is a strict membership test.
        """
        email, _name, anon = _identity()
        return bool(anon) or settings.auth.is_owner(email)

    def _require_site_owner():
        """404 (not 403) unless the caller is the site owner — hide existence."""
        if not _is_site_owner():
            abort(404)

    def _my_workspace_ids() -> set[str]:
        """Every workspace id the current identity can see (for LLM sharing)."""
        return {w.id for w in _my_workspaces()} | {""}

    def _visible_llm_configs() -> list[LLMConfig]:
        email, _name, _anon = _identity()
        return llm_access.visible_configs(get_store(), email, _my_workspace_ids(),
                                          is_owner=_is_site_owner())

    def _llm_options() -> list[dict]:
        """Picker options for the instruction form (deployment default is the
        separate value-"" option in the template, so it is excluded here).

        Own connections show their full label; shared ones the NAME only.
        """
        email, _name, _anon = _identity()
        out = []
        for cfg in _visible_llm_configs():
            if cfg.is_env:
                continue
            owned = llm_access.is_owned(cfg, email)
            out.append({"id": cfg.id,
                        "label": cfg.label if owned else (cfg.name or "Shared connection")})
        return out

    def _ensure_env_llm_config():
        """Materialise the ``.env`` sentinel row so the owner can share/manage it.

        Resolution works without it (``resolve_llm_settings('env')`` falls back
        to ``settings.llm``), but a real row is needed to persist the owner's
        people-shares. Owner-only, best-effort.
        """
        if not _is_site_owner():
            return None
        store = get_store()
        existing = store.get_llm_config(ENV_LLM_ID)
        if existing is not None:
            return existing
        email, _name, _anon = _identity()
        cfg = llm_access.env_config()
        if not cfg.created_by:
            cfg.created_by = email
        return store.upsert_llm_config(cfg)

    # --- image / video (ProviderConfig) — same helpers, keyed by kind -------- #
    _ENV_PROVIDER_IDS = {"image": ENV_IMAGE_ID, "video": ENV_VIDEO_ID}

    def _visible_provider_configs(kind: str) -> list[ProviderConfig]:
        email, _name, _anon = _identity()
        return llm_access.visible_provider_configs(
            get_store(), kind, email, _my_workspace_ids(), is_owner=_is_site_owner())

    def _provider_options(kind: str) -> list[dict]:
        """Instruction-picker options for one kind (the deployment default is the
        separate value-"" option in the template). Own = full label; shared = name."""
        email, _name, _anon = _identity()
        out = []
        for cfg in _visible_provider_configs(kind):
            if cfg.is_env:
                continue
            owned = llm_access.is_owned(cfg, email)
            out.append({"id": cfg.id,
                        "label": cfg.label if owned else (cfg.name or "Shared connection")})
        return out

    def _ensure_env_provider_config(kind: str):
        """Materialise the ``.env`` image/video sentinel so the owner can share it.
        Owner-only, best-effort — resolution works without a row."""
        if not _is_site_owner():
            return None
        store = get_store()
        env_id = _ENV_PROVIDER_IDS[kind]
        existing = store.get_provider_config(env_id)
        if existing is not None:
            return existing
        email, _name, _anon = _identity()
        cfg = llm_access.env_provider_config(kind)
        if not cfg.created_by:
            cfg.created_by = email
        return store.upsert_provider_config(cfg)

    @app.before_request
    def _bootstrap_workspaces():
        """Give a newly signed-in identity its workspaces, once per session."""
        if request.endpoint in sso.PUBLIC_ENDPOINTS:
            return None
        email, name, anon = _identity()
        if anon:
            return None
        if not email or session.get("workspace_bootstrapped") == email:
            return None
        store = get_store()
        workspaces.ensure_user(store, email, name)
        # Persist last-login so the owner's Admin page can attribute usage to a
        # person and show when they were last active. Best-effort, never fatal.
        try:
            store.record_login(email, name)
        except Exception:  # noqa: BLE001 - a login record must never block a request
            app.logger.warning("Could not record login for %s", email, exc_info=True)
        session["workspace_bootstrapped"] = email
        return None

    # At most one activity write per session per this many seconds — every
    # request would otherwise hit the DB just to advance a timestamp by a moment.
    _ACTIVITY_THROTTLE_SECONDS = 120

    @app.before_request
    def _touch_activity():
        """Record that this identity is still using the site (last_active_at).

        Distinct from the once-per-session login record above: a person who
        signed in yesterday and is clicking around now is *active today*, and the
        Admin page should say so. Throttled and best-effort — a timestamp bump
        must never slow or fail a request.
        """
        if request.endpoint in sso.PUBLIC_ENDPOINTS:
            return None
        email, _name, anon = _identity()
        if anon or not email:
            return None
        now = int(dt.datetime.now(dt.timezone.utc).timestamp())
        if now - int(session.get("last_active_at_written", 0)) < _ACTIVITY_THROTTLE_SECONDS:
            return None
        try:
            get_store().record_activity(email)
        except Exception:  # noqa: BLE001 - never block a request on a timestamp
            app.logger.warning("Could not record activity for %s", email, exc_info=True)
        session["last_active_at_written"] = now
        return None

    @app.template_global("platform_icon")
    def _platform_icon(name, size=14):
        return platform_icon(name, size=size)

    @app.template_global("format_metrics")
    def _format_metrics_global(metrics):
        """A run's counters as ordered ``{label, value}`` pills for the templates."""
        return _format_metrics(metrics or {})

    @app.template_global("describe_cost")
    def _describe_cost(cost):
        """What a run spent, as a total and lines, or None when it was not recorded."""
        return costs.describe(cost)

    @app.template_global("video_style_box")
    def _video_style_box(instruction):
        """``(text, pinned)`` for the instruction form's one editable Video style box."""
        return video_style.form_value(instruction) if instruction else ("", False)

    @app.template_global("x_long_posts")
    def _x_long_posts(account):
        from ..platforms.twitter import long_posts
        return long_posts(account)

    @app.template_global("schedule_box")
    def _schedule_box(instruction):
        """``(words, saved)`` for the Schedule widget: what to show, and whether it is
        a widget schedule (restored whole) or the older grammar (shown as text, UTC)."""
        value = instruction.schedule if instruction else ""
        return schedules.label(value), schedules.is_saved(value)

    @app.template_global("cronai_widget_urls")
    def _cronai_widget_urls():
        return list(CRONAI_WIDGET_URLS)

    @app.template_global("schedule_label")
    def _schedule_label(schedule):
        return schedules.label(schedule)

    @app.template_global("time_until")
    def _time_until(when):
        """"in 3 minutes" / "2 hours ago" beside an absolute UTC timestamp.

        The absolute time is what you cross-check against a log; the relative one
        is what answers the question actually being asked of a "Next run" column.
        """
        return humanize.time_until(when)

    @app.template_global("media_url")
    def _media_url(asset_path, download=False):
        """Where a template should point at media: blob first, us as the fallback.

        Every `<img>`/`<video>` in the dashboard goes through this, so media is
        fetched from storage directly and the VM is not in the path. Downloads
        stay on our route — a blob URL cannot set the attachment header iOS needs.
        """
        if not asset_path:
            return ""
        name = str(asset_path).rsplit("/", 1)[-1]
        if not download:
            direct = browser_url(name)
            if direct:
                return direct
        return url_for("asset", filename=name, **({"download": 1} if download else {}))

    @app.context_processor
    def _inject_workspaces():
        try:
            current = _workspace()
        except Exception:  # noqa: BLE001 - never break a page over the switcher
            return {}
        return {"current_workspace": current, "my_workspaces": _my_workspaces(),
                "my_workspace_role": _my_role(), "is_site_owner": _is_site_owner()}

    @app.route("/workspaces")
    def workspaces_page():
        store = get_store()
        email, _name, anon = _identity()
        rows = []
        for workspace in _my_workspaces():
            members = store.list_members(workspace.id)
            rows.append({
                "workspace": workspace,
                "role": workspaces.role_in(store, workspace.id, email, unauthenticated=anon),
                "members": members,
                "shared": len(members) > 1,
                "counts": workspaces.content_counts(store, workspace),
            })
        return render_template("workspaces.html", rows=rows, current=_workspace())

    @app.route("/workspaces", methods=["POST"])
    def create_workspace():
        email, name, _anon = _identity()
        workspace = workspaces.create(get_store(), request.form.get("name", ""), email,
                                      display_name=name)
        session[_WORKSPACE_KEY] = workspace.id
        flash(f"Created {workspace.name}. It is private to you until you add a member.",
              "success")
        return redirect(url_for("workspaces_page"))

    @app.route("/workspaces/switch", methods=["POST"])
    def switch_workspace_form():
        """The header selector. A plain form post, so it works without JS."""
        return switch_workspace(request.form.get("workspace_id", ""))

    @app.route("/workspaces/<workspace_id>/switch", methods=["POST"])
    def switch_workspace(workspace_id):
        if not any(w.id == workspace_id for w in _my_workspaces()):
            abort(404)
        session[_WORKSPACE_KEY] = workspace_id
        # Through _safe_next: the destination comes from a form field, so it must
        # not be able to bounce anyone off-site — and it needs the reverse-proxy
        # prefix added, for the same reason the post-login redirect does.
        return redirect(sso._safe_next(request.form.get("next")))

    @app.route("/workspaces/<workspace_id>/rename", methods=["POST"])
    def rename_workspace(workspace_id):
        _require_owner(workspace_id)
        store = get_store()
        workspace = store.get_workspace(workspace_id)
        if not workspace:
            abort(404)
        workspaces.rename(store, workspace, request.form.get("name", ""))
        flash("Workspace renamed.", "success")
        return redirect(url_for("workspaces_page"))

    @app.route("/workspaces/<workspace_id>/members", methods=["POST"])
    def add_workspace_member(workspace_id):
        _require_owner(workspace_id)
        store = get_store()
        email = workspaces.normalize(request.form.get("email", ""))
        if "@" not in email:
            flash("That does not look like an email address.", "error")
            return redirect(url_for("workspaces_page"))
        role = (WorkspaceRole.owner if request.form.get("role") == "owner"
                else WorkspaceRole.member)
        store.add_member(WorkspaceMember(workspace_id=workspace_id, email=email, role=role))
        # Being a member is not the same as being allowed to sign in: the SSO
        # allowlist is a separate gate, and adding someone here does not open it.
        note = ("" if settings.auth.allows(email)
                else " They are NOT on the sign-in allowlist yet, so they cannot log in — "
                     "add them to AUTH_ALLOWED_EMAILS/AUTH_ALLOWED_DOMAINS.")
        flash(f"Added {email} as {role.value}.{note}", "success" if not note else "error")
        return redirect(url_for("workspaces_page"))

    @app.route("/workspaces/<workspace_id>/members/remove", methods=["POST"])
    def remove_workspace_member(workspace_id):
        _require_owner(workspace_id)
        store = get_store()
        email = workspaces.normalize(request.form.get("email", ""))
        remaining = [m for m in workspaces.owners(store, workspace_id) if m.email != email]
        if not remaining:
            # A workspace with no owner cannot have its membership changed ever
            # again — nobody would be able to add one back. Say what to do
            # instead, which is not the same advice in both cases: removing
            # yourself from a workspace you are alone in means deleting it.
            workspace = store.get_workspace(workspace_id)
            counts = workspaces.content_counts(store, workspace) if workspace else {}
            if len(store.list_members(workspace_id)) <= 1:
                what = ("Delete the workspace instead — that is what removing yourself from "
                        "it means." if not any(counts.values()) else
                        f"Empty it first ({counts['accounts']} account(s), "
                        f"{counts['instructions']} instruction(s), {counts['runs']} run(s), "
                        f"{counts['staged']} staged post(s)), "
                        f"then delete it.")
            else:
                what = "Make one of the other members an owner first."
            flash(f"You are the last owner of that workspace. {what}", "error")
            return redirect(url_for("workspaces_page"))
        store.remove_member(workspace_id, email)
        flash(f"Removed {email}.", "success")
        return redirect(url_for("workspaces_page"))

    @app.route("/workspaces/<workspace_id>/delete", methods=["POST"])
    def delete_workspace(workspace_id):
        _require_owner(workspace_id)
        store = get_store()
        workspace = store.get_workspace(workspace_id)
        if not workspace:
            abort(404)
        counts = workspaces.content_counts(store, workspace)
        if any(counts.values()):
            # Content is never cascaded: deleting instructions and runs by
            # accident is unrecoverable, and the accounts still hold live tokens.
            flash(f"That workspace still holds {counts['accounts']} account(s), "
                  f"{counts['instructions']} instruction(s), {counts['runs']} run(s) and "
                  f"{counts['staged']} staged post(s). "
                  f"Remove them first.", "error")
            return redirect(url_for("workspaces_page"))
        store.delete_workspace(workspace_id)
        session.pop(_WORKSPACE_KEY, None)
        flash("Workspace deleted.", "success")
        return redirect(url_for("workspaces_page"))

    # ---- overview -------------------------------------------------------- #
    @app.route("/")
    def index():
        store = get_store()
        insights = _overview_insights(store, _workspace_id())
        return render_template(
            "index.html",
            settings=settings,
            scheduler_running=scheduler.get_scheduler().running,
            **insights,
        )

    # ---- accounts -------------------------------------------------------- #
    @app.route("/accounts")
    def accounts():
        store = get_store()
        rows = store.list_accounts(workspace_id=_workspace_id())
        # An expired token is the difference between "publishes fine" and "401 on
        # everything tomorrow morning", so say it in words and say whether it can
        # renew itself. The refresh token is only tested for presence, never shown.
        token_state = {
            a.id: {"expiry": tokens.describe_expiry(a),
                   "expires_at": tokens.expires_at(a),
                   "stale": tokens.needs_refresh(a),
                   "refreshable": bool(store.get_tokens(a.id)[1])}
            for a in rows
        }

        # What each account is actually FOR. Disconnecting one that three
        # instructions publish through is a different decision from disconnecting
        # an unused one, and the page said nothing either way.
        used_by: dict[str, list[str]] = {}
        for instruction in store.list_instructions(workspace_id=_workspace_id()):
            for account_id in instruction.account_ids or []:
                used_by.setdefault(account_id, []).append(instruction.name)

        # Duplicates: the same platform account connected twice. Reconnect used to
        # create a second row rather than updating the first, and the leftovers are
        # actively harmful — an instruction points at ONE of them, and the other
        # holds a token the newest authorization invalidated.
        groups = account_groups(rows)
        duplicates = {a.id: len(group) for group in groups.values() if len(group) > 1
                      for a in group}
        # The survivor is the last of each group — the same rule reconnect and the
        # cleanup use, so the page can never disagree with them about which row is
        # the real account.
        superseded = {a.id for group in groups.values() if len(group) > 1
                      for a in group[:-1]}

        health = {}
        for a in rows:
            state = token_state[a.id]
            platform = get_platform(a.platform)
            granted = set((a.meta or {}).get("granted_scopes") or [])
            required = set(getattr(platform, "REQUIRED_SCOPES", ()) or platform.scopes)
            if a.id in superseded:
                health[a.id] = ("bad", "superseded by a newer connection")
            elif state["stale"] and not state["refreshable"]:
                health[a.id] = ("bad", "token expired and cannot renew — reconnect")
            elif granted and (required - granted):
                health[a.id] = ("bad", "missing a permission publishing needs")
            elif granted and (set(platform.scopes) - granted):
                health[a.id] = ("warn", "some optional features are not granted")
            else:
                health[a.id] = ("ok", "")

        # Grouped, because a flat list of eight is where duplicates hide.
        grouped: dict[str, list] = {}
        for a in rows:
            grouped.setdefault(a.platform.value, []).append(a)

        return render_template("accounts.html", accounts=rows, grouped=grouped,
                               token_state=token_state, platforms=_platforms_view(),
                               used_by=used_by, duplicates=duplicates,
                               superseded=superseded, health=health)

    def _community_entries(form) -> list:
        """``[(id, name), …]`` from the accounts page's row editor.

        One ID field and one Name field per row, paired by position — a
        19-digit number and a free-text label are two different things, and the
        single textarea they used to share made an operator learn a grammar
        (``ID = Name``, one entry per line, commas meaning something else)
        before they could type either.

        The free-text ``community_id`` field is still accepted when no rows are
        posted: it is the documented shape, ``parse_community_entries`` is the
        one place that knows that grammar, and a bookmarked POST or a script
        should keep working.
        """
        from ..platforms.twitter import parse_community_entries

        rows = form.getlist("community_row_id")
        if not rows:
            return parse_community_entries(form.get("community_id", ""))
        names = form.getlist("community_row_name")
        entries, seen = [], set()
        for index, cid in enumerate(rows):
            cid = cid.strip()
            if not cid or cid in seen:      # blank rows and repeats are not entries
                continue
            seen.add(cid)
            entries.append((cid, (names[index] if index < len(names) else "").strip()))
        return entries

    @app.route("/accounts/<account_id>/community", methods=["POST"])
    def choose_twitter_community(account_id):
        store = get_store()
        account = _owned(store.get_account(account_id))
        _require_owner()
        if account.platform is not PlatformName.twitter:
            abort(404)
        meta = dict(account.meta)
        entries = _community_entries(request.form)
        ids = [cid for cid, _name in entries]
        bad = [c for c in ids if not c.isdigit()]
        if bad:
            flash(f"An X Community ID contains digits only — {', '.join(bad)} does not. "
                  f"Copy it from the community URL (x.com/i/communities/ID), or leave "
                  f"every row empty for the home timeline.", "error")
            return redirect(url_for("accounts"))

        # Names, so nothing in this app ever asks a human to recognise a 19-digit
        # number. A label the operator typed WINS: it is deliberate, and X cannot
        # always answer (the endpoint is not on every app tier, and a community
        # the account has not joined is not in its listing).
        names = dict(meta.get("community_names") or {})
        typed = {cid: name for cid, name in entries if name}
        unlabelled = [cid for cid in ids if cid not in typed and cid not in names]
        if unlabelled:
            try:
                token = tokens.valid_access_token_sync(account, store)
                resolved = asyncio.run(get_platform(PlatformName.twitter)
                                       .resolve_community_names(token, account, unlabelled))
                names.update(resolved)
            except Exception as exc:  # noqa: BLE001 - a missing name is cosmetic
                logger.info("Could not resolve X community names: %s", exc)
        names.update(typed)
        names = {cid: name for cid, name in names.items() if cid in ids}

        share = request.form.get("share_with_followers") == "on"
        previous = meta.get("community_ids") or ([meta["community_id"]]
                                                 if meta.get("community_id") else [])
        if ids:
            meta["community_ids"] = ids
            meta["community_id"] = ids[0]        # the single-value form, still read by older code
            meta["community_names"] = names
            meta["share_with_followers"] = share
            # Only reset the rotation when the LIST changed; re-saving the same
            # communities to flip the followers switch should not send the next
            # post back to the first one.
            if list(previous) != ids:
                meta["community_cursor"] = 0
        else:
            # No community, no choice to remember: the flag only exists to widen
            # a community post, and leaving it set would silently apply to a
            # community added later.
            for key in ("community_id", "community_ids", "community_names",
                        "share_with_followers", "community_cursor"):
                meta.pop(key, None)
        account.set_meta(meta)
        store.upsert_account(account)

        def _label(cid):
            return names.get(cid) or cid

        if len(ids) > 1:
            flash(f"X posts rotate through {len(ids)} communities, one per run, starting with "
                  f"{_label(ids[0])}"
                  + (" — and go to your followers too." if share
                     else ". Followers will not see them."), "success")
        elif ids:
            flash(f"X posts go to {_label(ids[0])}"
                  + (" and to your followers." if share
                     else " only — followers will not see them."), "success")
        else:
            flash("X posts go to the home timeline.", "success")
        return redirect(url_for("accounts"))

    @app.route("/accounts/<account_id>/subreddit", methods=["POST"])
    def choose_reddit_subreddit(account_id):
        store = get_store()
        account = _owned(store.get_account(account_id))
        _require_owner()
        if account.platform is not PlatformName.reddit:
            abort(404)
        sr = (request.form.get("subreddit") or "").strip()
        # Store the bare name — the platform strips r/ too, but keep meta clean.
        sr = sr.removeprefix("/r/").removeprefix("r/").strip("/")
        meta = dict(account.meta)
        if sr:
            meta["subreddit"] = sr
        else:
            meta.pop("subreddit", None)
        account.set_meta(meta)
        store.upsert_account(account)
        if sr:
            flash(f"Reddit posts go to r/{sr}.", "success")
        else:
            flash(f"Reddit posts go to your profile (u_{account.handle}).", "success")
        return redirect(url_for("accounts"))

    @app.route("/accounts/<account_id>/x-long-posts", methods=["POST"])
    def set_x_long_posts(account_id):
        """Long posts or threads on this X account: follow what X reports, or say so."""
        from ..platforms.twitter import LONG_POSTS_KEY, long_posts

        store = get_store()
        account = _owned(store.get_account(account_id))
        _require_owner()
        if account.platform is not PlatformName.twitter:
            abort(404)
        choice = request.form.get("x_long_posts", "").strip().lower()
        meta = dict(account.meta)
        if choice in ("yes", "no"):
            meta[LONG_POSTS_KEY] = choice
        else:
            meta.pop(LONG_POSTS_KEY, None)
        account.set_meta(meta)
        store.upsert_account(account)
        flash(f"{account.handle or account.external_id} now posts "
              + ("one long post (up to 25,000 characters)." if long_posts(account)
                 else "threads of 280 characters."), "success")
        return redirect(url_for("accounts"))

    @app.route("/accounts/<account_id>/x-premium/check", methods=["POST"])
    def check_x_premium(account_id):
        """Ask X whether this account has a paid tier. One read of /users/me."""
        from ..platforms.twitter import SUBSCRIPTION_KEY, long_posts

        store = get_store()
        account = _owned(store.get_account(account_id))
        _require_owner()
        if account.platform is not PlatformName.twitter:
            abort(404)
        access_token = tokens.valid_access_token_sync(account, store)
        if not access_token:
            flash("No stored token, reconnect this account.", "error")
            return redirect(url_for("accounts"))
        try:
            identity = asyncio.run(get_platform(account.platform).fetch_identity(access_token))
        except Exception as exc:  # noqa: BLE001
            flash(f"X did not answer: {exc}", "error")
            return redirect(url_for("accounts"))
        subscription = identity.meta.get(SUBSCRIPTION_KEY, "")
        if not subscription:
            flash("X did not report a subscription for this account. Pick Yes or No by hand.",
                  "error")
            return redirect(url_for("accounts"))
        meta = dict(account.meta)
        meta[SUBSCRIPTION_KEY] = subscription
        account.set_meta(meta)
        store.upsert_account(account)
        flash(f"X says {account.handle or account.external_id} has: {subscription}. Posts are "
              + ("one long post." if long_posts(account) else "threads of 280."), "success")
        return redirect(url_for("accounts"))

    @app.route("/accounts/<account_id>/dm-access", methods=["POST"])
    def set_instagram_dm_access(account_id):
        """Declare whether App Review granted Advanced Access to DMs.

        Graph has no endpoint that reports an app's access LEVEL, and under
        Standard Access it hides most conversations without saying so — so this
        cannot be detected, only declared. It defaults to "not granted" because
        that is the state every app starts in, and the wrong default here has a
        run announce an empty inbox on the evidence of a filtered one.
        """
        from ..platforms.instagram import DM_ADVANCED_ACCESS_KEY

        store = get_store()
        account = _owned(store.get_account(account_id))
        _require_owner()
        if account.platform is not PlatformName.instagram:
            abort(404)
        granted = request.form.get("dm_advanced_access") == "on"
        meta = dict(account.meta)
        if granted:
            meta[DM_ADVANCED_ACCESS_KEY] = True
        else:
            meta.pop(DM_ADVANCED_ACCESS_KEY, None)
        account.set_meta(meta)
        store.upsert_account(account)
        flash("Instagram DM reads are treated as complete for "
              f"{account.handle or account.external_id}." if granted else
              "Instagram DM reads are treated as partial for "
              f"{account.handle or account.external_id} — runs will say so.",
              "success")
        return redirect(url_for("accounts"))

    @app.route("/accounts/<account_id>/check", methods=["POST"])
    def check_account(account_id):
        """What does this account's stored token ACTUALLY allow?

        The scopes AISMM asks for and the scopes a login grants are not the same
        thing — the dialog lets a user untick a Page, and a missing page
        permission stays invisible until a publish fails several minutes and one
        generated image later with a message about "impersonating a user's page".
        This asks Graph directly.
        """
        store = get_store()
        account = _owned(store.get_account(account_id))
        account_workspace = (store.get_workspace(account.workspace_id) if account.workspace_id
                             else workspaces.legacy_workspace(store))
        platform = get_platform(account.platform,
                                platform_apps.resolve_creds(account.platform, store,
                                                            (account.meta or {}).get("app_id", ""),
                                                            workspaces.scope_for(account_workspace),
                                                            allow_env=workspaces.can_use_deployment_config(
                                                                store, account_workspace)))
        # Refresh first: the diagnostic must report the token publishing would
        # actually use, not a stale one that nothing would ever send.
        access_token = tokens.valid_access_token_sync(account, store)
        if not access_token:
            flash("No stored token — reconnect this account.", "error")
            return redirect(url_for("accounts"))

        try:
            info = asyncio.run(platform.inspect_token(access_token, account))
        except Exception as exc:  # noqa: BLE001
            flash(f"Could not inspect the token: {exc}", "error")
            return redirect(url_for("accounts"))

        if not info:
            flash("Could not inspect this token — the app credentials may not match the "
                  "app that authorised it.", "error")
            return redirect(url_for("accounts"))

        granted = info.get("scopes", [])
        detail = (f"type={info.get('type') or '?'} · valid={info.get('is_valid')} · "
                  f"scopes: {', '.join(sorted(granted)) or 'not recorded'}")
        if info.get("source") == "identity check":
            # No introspection endpoint on this platform: the token was proved by
            # using it, and the scopes are the ones recorded at connect time.
            detail += " (scopes as granted at connect; "
            detail += f"{account.platform.value} has no token-introspection endpoint)"

        # The decisive check. Publishing acts as the Page, so a USER token here
        # fails with "impersonating a user's page" no matter how good the scopes
        # look — which is exactly what makes that error so confusing.
        if account.platform is PlatformName.instagram and info.get("type") == "USER":
            flash(f"This is a USER token, not a PAGE token — that is why publishing fails "
                  f"with \"impersonating a user's page\". The login did not grant access to "
                  f"the Page. Disconnect, reconnect, and on the Pages step make sure THIS "
                  f"account's Page is ticked. {detail}", "error")
            return redirect(url_for("accounts"))

        if not info.get("is_valid", True):
            why = info.get("error", "")
            flash(f"{account.platform.value} rejected this token — reconnect the account. "
                  f"{why} {detail}".strip(), "error")
            return redirect(url_for("accounts"))

        if not granted:
            # Nothing to compare against: the token works, and that is all this
            # platform will tell us. Claiming it is "healthy" would overstate it.
            flash(f"The token works — {account.platform.value} accepted it just now. "
                  f"No scope list is available for this account (connected before scopes "
                  f"were recorded, or the provider returned none). {detail}", "success")
            return redirect(url_for("accounts"))

        # Two different answers, and conflating them is what made a perfectly
        # working X account report "publishing fails" because it had no dm.read.
        # A missing REQUIRED scope breaks publishing; a missing optional one only
        # switches off the feature it powers.
        required = set(getattr(platform, "REQUIRED_SCOPES", ()) or platform.scopes)
        optional = set(platform.scopes) - required
        features = getattr(platform, "SCOPE_FEATURES", {}) or {}
        missing_required = sorted(required - set(granted))
        missing_optional = sorted(optional - set(granted))

        reconnect = ("Disconnect and reconnect, ticking this account's Page in the dialog."
                     if account.platform is PlatformName.instagram
                     else "Disconnect and reconnect to grant them.")

        if missing_required:
            flash(f"Publishing will FAIL — the token is missing "
                  f"{', '.join(missing_required)}. {reconnect} {detail}", "error")
        elif missing_optional:
            lost = ", ".join(sorted({features[scope] for scope in missing_optional
                                     if scope in features}))
            flash(f"Publishing works. Not granted: {', '.join(missing_optional)}"
                  + (f" — so {lost} {'are' if ',' in lost else 'is'} unavailable "
                     f"on this account." if lost else ".")
                  + f" Everything else is fine; reconnect only if you want those. {detail}",
                  "warning")
        else:
            flash(f"Looks healthy — everything is granted. {detail}", "success")
        return redirect(url_for("accounts"))

    @app.route("/accounts/<account_id>/reconnect", methods=["POST"])
    def reconnect_account(account_id):
        """Re-authorize an EXISTING account, with the app that connected it.

        Without this the only route back was the "Connect another" grid at the
        bottom of the page, where the operator has to remember which app minted
        this account — and picking the wrong one silently connects a different
        thing. The account row (and its id, so instructions keep working) is
        updated in place by the callback.
        """
        store = get_store()
        account = _owned(store.get_account(account_id))
        _require_owner()
        app_id = (account.meta or {}).get("app_id", "")
        return redirect(url_for("oauth_start", platform=account.platform.value,
                                app=app_id))

    @app.route("/accounts/prune-duplicates", methods=["POST"])
    def prune_duplicate_accounts():
        """Delete superseded copies of an account, keeping the newest of each.

        Reconnecting used to add a row instead of updating one, so an operator who
        reconnected a Meta login ended up with every linked account twice. The
        older copies hold tokens that the newest authorization invalidated, so
        they are not a harmless mess: an instruction still pointing at one has
        silently stopped publishing.
        """
        store = get_store()
        _require_owner()
        scope = _workspace_id()
        groups = account_groups(store.list_accounts(workspace_id=scope))

        removed, repointed = 0, 0
        for group in groups.values():
            if len(group) < 2:
                continue
            keep, stale = group[-1], group[:-1]
            stale_ids = {row.id for row in stale}
            # Repoint BEFORE deleting: an instruction whose only account row is
            # about to disappear would otherwise be broken for good.
            repointed += repoint_instructions(
                store, store.list_instructions(workspace_id=scope), stale_ids, keep.id)
            for row in stale:
                store.delete_account(row.id)
                removed += 1

        if not removed:
            flash("No duplicate accounts to clean up.", "success")
        else:
            note = (f" {repointed} instruction(s) were repointed at the surviving "
                    f"account." if repointed else "")
            flash(f"Removed {removed} superseded account row(s), keeping the newest "
                  f"connection of each.{note}", "success")
        return redirect(url_for("accounts"))

    @app.route("/oauth/<platform>/start")
    def oauth_start(platform):
        try:
            name = PlatformName(platform)
        except ValueError:
            abort(404)
        # Connecting spends a real OAuth grant and adds a publishable account,
        # so it is an owner action, not a member one.
        _require_owner()
        app_id = request.args.get("app", "")
        creds = platform_apps.resolve_creds(
            name, get_store(), app_id, _platform_app_scope(),
            allow_env=workspaces.can_use_deployment_config(get_store(), _workspace()))
        integ = get_platform(name, creds)
        if not (integ.creds and integ.creds.configured):
            flash(f"No credentials for {platform} yet — add an app first.", "error")
            return redirect(url_for("platform_apps_page", platform=platform))
        state = oauth.random_state()
        # Remember which workspace the connect was started from: the callback
        # arrives later, and an account must never land somewhere the operator
        # was not looking when they clicked Connect.
        session[f"oauth_ws_{platform}"] = _new_workspace_id()
        session[f"oauth_state_{platform}"] = state
        # Remember which app authorised this, so the callback exchanges the code
        # with the SAME credentials and the account records its origin.
        session[f"oauth_app_{platform}"] = app_id
        code_challenge = None
        if integ.use_pkce:
            verifier, code_challenge = oauth.generate_pkce()
            session[f"oauth_verifier_{platform}"] = verifier
        url = integ.authorize_url(redirect_uri=settings.redirect_uri(platform),
                                  state=state, code_challenge=code_challenge)
        return redirect(url)

    @app.route("/oauth/<platform>/callback")
    def oauth_callback(platform):
        try:
            name = PlatformName(platform)
        except ValueError:
            abort(404)
        if request.args.get("error"):
            flash(f"{platform} authorization denied: {request.args.get('error_description', '')}", "error")
            return redirect(url_for("accounts"))
        if request.args.get("state") != session.get(f"oauth_state_{platform}"):
            flash("OAuth state mismatch — please retry the connection.", "error")
            return redirect(url_for("accounts"))
        code = request.args.get("code", "")
        app_id = session.pop(f"oauth_app_{platform}", "")
        connect_workspace = session.pop(f"oauth_ws_{platform}", "") or _new_workspace_id()
        store = get_store()
        callback_workspace = store.get_workspace(connect_workspace)
        integ = get_platform(name, platform_apps.resolve_creds(
            name, store, app_id, workspaces.scope_for(callback_workspace),
            allow_env=workspaces.can_use_deployment_config(store, callback_workspace)))
        verifier = session.get(f"oauth_verifier_{platform}")
        try:
            token = asyncio.run(integ.exchange_code(
                code=code, redirect_uri=settings.redirect_uri(platform), code_verifier=verifier))
            # EVERY profile this authorization covers, not just the first. One
            # Meta app holds a single grant per Facebook user, so claiming all the
            # linked Pages here is what stops the next connect from replacing the
            # grant the previous ones depend on.
            identities = asyncio.run(integ.fetch_identities(token.access_token))
        except Exception as exc:  # noqa: BLE001
            flash(f"Failed to connect {platform}: {exc}", "error")
            return redirect(url_for("accounts"))

        expires_at = None
        if token.expires_in and integ.stored_token_expires:
            expires_at = dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=int(token.expires_in))

        # Reconnecting must UPDATE the account, never add a second one.
        # `upsert_account` keys on the row id, and a fresh Account() mints a new
        # uuid — so every reconnect used to duplicate every account the login
        # covers (one Meta login claims every linked Page, so reconnecting one
        # Instagram account duplicated all of them). Worse than untidy: an
        # instruction stores account IDs, so the instructions kept pointing at
        # the OLD rows, whose tokens the re-authorization had just invalidated.
        # The identity of an account is (platform, external_id) in a workspace.
        callback_scope = workspaces.scope_for(callback_workspace)
        groups = account_groups(store.list_accounts(workspace_id=callback_scope))
        existing_accounts = {key: group[-1] for key, group in groups.items()}

        connected = []
        reconnected = 0
        adopted = 0
        for identity in identities:
            meta = dict(identity.meta)
            if app_id:
                meta["app_id"] = app_id
            # What the provider actually GRANTED, which is not always what was
            # asked for — a consent screen can drop scopes silently. Recorded
            # here because most platforms offer no way to ask afterwards, so
            # "Check permissions" would have nothing to report otherwise.
            granted = (token.scope or "").replace(",", " ").split()
            if granted:
                meta["granted_scopes"] = granted
            # Platforms may override the token to store (Instagram: the PAGE token).
            access = meta.pop("access_token", token.access_token)
            refresh = meta.pop("refresh_token", token.refresh_token)

            acct = existing_accounts.get((name, identity.external_id))
            if acct is not None:
                # Keep the row (and its id, so instructions still point at it) and
                # its operator-set settings — the X community list, the
                # share-with-followers switch, the publish ledger and cooldown all
                # live in meta and are not re-derivable from an OAuth callback.
                kept = acct.meta or {}
                merged = {**kept, **meta}
                acct.handle = identity.handle or acct.handle
                acct.expires_at = expires_at
                acct.set_meta(merged)
                reconnected += 1
                # Duplicates from before reconnect updated in place: their
                # instructions are still pointing at a row this authorization has
                # just invalidated. Move them onto the account being kept, so a
                # reconnect repairs the damage instead of leaving it.
                stale = {row.id for row in groups.get((name, identity.external_id), [])
                         if row.id != acct.id}
                adopted += repoint_instructions(
                    store, store.list_instructions(workspace_id=callback_scope),
                    stale, acct.id)
            else:
                acct = Account(platform=name, handle=identity.handle,
                               external_id=identity.external_id, expires_at=expires_at,
                               workspace_id=connect_workspace)
                acct.set_meta(meta)
            store.upsert_account(acct, access_token=access, refresh_token=refresh)
            connected.append((acct, identity.handle or identity.external_id))

        if not connected:
            flash(f"{platform} authorized, but no account could be stored.", "error")
            return redirect(url_for("accounts"))

        names = ", ".join(handle for _acct, handle in connected)
        added = len(connected) - reconnected
        moved = (f" {adopted} instruction(s) still pointing at an older duplicate now use "
                 f"this connection." if adopted else "")
        if reconnected and not added:
            what = f"Reconnected {platform}: {names}.{moved}"
        elif reconnected:
            what = (f"Connected {platform}: {names} "
                    f"({added} new, {reconnected} refreshed).{moved}")
        else:
            what = (f"Connected {platform}: {names}"
                    + (f" ({len(connected)} accounts from one login)"
                       if len(connected) > 1 else ""))
        flash(what, "success")
        _warn_about_collateral_damage(store, [a for a, _ in connected], integ,
                                      workspace_id=connect_workspace)
        return redirect(url_for("accounts"))

    @app.route("/accounts/<account_id>/delete-data", methods=["POST"])
    def delete_account_data(account_id):
        """The manual path for platforms with no deletion callback (X, YouTube, LinkedIn,
        Reddit) and for any request that arrives by email: the same purge as the
        callbacks, with the same confirmation code to send back."""
        store = get_store()
        account = _owned(store.get_account(account_id))
        _require_owner()
        req = data_deletion.submit(store, source="operator", account_id=account.id,
                                   background=False)
        flash(Markup(
            f"Deleted all data of {escape(account.handle or account.external_id)}: "
            f"{req.runs_deleted} run(s), {req.staged_deleted} staged item(s). Confirmation "
            f"code <code>{escape(req.id)}</code> — status page: "
            f'<a href="{escape(data_deletion.status_url(req.id))}">'
            f"{escape(data_deletion.status_url(req.id))}</a>"), "success")
        return redirect(url_for("accounts"))

    @app.route("/accounts/<account_id>/delete", methods=["POST"])
    def delete_account(account_id):
        store = get_store()
        _owned(store.get_account(account_id))
        _require_owner()
        store.delete_account(account_id)
        flash("Account disconnected.", "success")
        return redirect(url_for("accounts"))

    # ---- platform apps (OAuth credentials + setup guides) ---------------- #
    @app.route("/apps")
    @app.route("/apps/<platform>")
    def platform_apps_page(platform=None):
        store = get_store()
        selected = None
        if platform:
            try:
                selected = PlatformName(platform)
            except ValueError:
                abort(404)
        return render_template(
            "apps.html",
            platforms=list(PlatformName),
            selected=selected,
            apps={p: [a for a in store.list_platform_apps(p)
                      if a.workspace_id in _platform_app_scope()] for p in PlatformName},
            guides={p.value: setup_guides.guide_for(p) for p in PlatformName},
            env_creds=({p.value: platform_apps.env_creds(p) for p in PlatformName}
                       if workspaces.can_use_deployment_config(store, _workspace()) else {}),
            env_app_id=platform_apps.ENV_APP_ID,
            redirect_uris={p.value: settings.redirect_uri(p.value) for p in PlatformName},
            terms_url=settings.dashboard.external_url("legal/terms"),
            privacy_url=settings.dashboard.external_url("legal/privacy"),
            deletion_urls={
                "meta": settings.dashboard.external_url("data-deletion/meta"),
                "tiktok": settings.dashboard.external_url("data-deletion/tiktok"),
                "page": settings.dashboard.external_url("data-deletion"),
            },
        )

    @app.route("/apps", methods=["POST"])
    def save_platform_app():
        _require_owner()
        store = get_store()
        f = request.form
        try:
            name = PlatformName(f.get("platform", ""))
        except ValueError:
            abort(400)
        app_id = f.get("id") or None
        record = store.get_platform_app(app_id) if app_id else None
        if record is not None and record.workspace_id not in _platform_app_scope():
            abort(404)
        if record is None:
            record = PlatformApp(platform=name, workspace_id=_new_workspace_id())
        record.platform = name
        record.name = f.get("name", "").strip()
        record.client_id = f.get("client_id", "").strip()
        record.enabled = f.get("enabled") == "on"
        extra = {key[6:]: f.get(key, "").strip()
                 for key in f if key.startswith("extra_") and f.get(key, "").strip()}
        if extra:
            record.set_extra(extra)
        # An empty secret box means "leave the stored one alone" — the form never
        # shows a secret back, so blanking it must not wipe it.
        store.upsert_platform_app(record, client_secret=f.get("client_secret", "").strip() or None)
        flash(f"Saved {name.value} app '{record.label}'.", "success")
        return redirect(url_for("platform_apps_page", platform=name.value))

    @app.route("/apps/<app_id>/delete", methods=["POST"])
    def delete_platform_app(app_id):
        _require_owner()
        store = get_store()
        record = store.get_platform_app(app_id)
        if record is None or record.workspace_id not in _platform_app_scope():
            abort(404)
        store.delete_platform_app(app_id)
        flash("App credentials deleted. Accounts connected with it keep working "
              "until their token expires.", "success")
        return redirect(url_for("platform_apps_page",
                                platform=record.platform.value if record else None))

    # ---- instructions ---------------------------------------------------- #
    # One key per COLUMN of the table, because every column heading is clickable.
    # `created_at` has no column of its own but stays: it is the default order a
    # link elsewhere may still ask for, and dropping a key silently rewrites the
    # sort to "name" rather than erroring.
    INSTRUCTION_SORTS = {"name": "Name", "accounts": "Accounts", "schedule": "Schedule",
                         "next_run": "Next run", "publish_mode": "Publish mode",
                         "media": "Media", "enabled": "State", "created_at": "Created"}

    @app.route("/instructions")
    def instructions():
        """The instruction list, searchable and sortable.

        Filtered HERE rather than in the store, unlike runs: the run table grows
        without bound and must be paged in SQL, while an operator has tens of
        instructions at most. One extra query for the thumbnails, not one per row.
        """
        store = get_store()
        scope = _workspace_id()
        rows = store.list_instructions(workspace_id=scope)
        next_runs = {i.id: _next_run_info(i, store) for i in rows}

        # Which platforms each instruction actually posts to. "3 accounts" does
        # not say where; the marks do, in less room. One query, not one per row,
        # and an account that has since been disconnected simply drops out.
        platform_of = {a.id: a.platform.value
                       for a in store.list_accounts(workspace_id=scope)}

        args = request.args
        search = args.get("q", "").strip()
        enabled = args.get("enabled", "").strip()
        mode = args.get("mode", "").strip()
        sort = args.get("sort", "name")
        if sort not in INSTRUCTION_SORTS:
            sort = "name"
        descending = args.get("dir", "asc") == "desc"

        if search:
            needle = search.lower()
            rows = [i for i in rows
                    if needle in i.name.lower() or needle in (i.brief or "").lower()
                    or needle in schedules.label(i.schedule).lower()]
        if enabled in ("1", "0"):
            rows = [i for i in rows if i.enabled == (enabled == "1")]
        if mode:
            rows = [i for i in rows if i.publish_mode.value == mode]

        far_future = dt.datetime.max.replace(tzinfo=dt.timezone.utc)

        def _next_at(instruction):
            info = next_runs.get(instruction.id) or {}
            return info.get("at") or far_future

        # Every key falls back to the name, so equal values (three paused
        # instructions, four in dry_run) stay in a stable, readable order
        # instead of shuffling on each request.
        keys = {"name": lambda i: (i.name.lower(),),
                "created_at": lambda i: (i.created_at, i.name.lower()),
                "accounts": lambda i: (len(i.account_ids or []), i.name.lower()),
                "schedule": lambda i: (schedules.label(i.schedule).lower(), i.name.lower()),
                "next_run": lambda i: (_next_at(i), i.name.lower()),
                "publish_mode": lambda i: (i.publish_mode.value, i.name.lower()),
                "media": lambda i: (i.media_pref.value, i.name.lower()),
                "enabled": lambda i: (not i.enabled, i.name.lower())}
        rows.sort(key=keys[sort], reverse=descending)

        def instructions_url(**overrides):
            params = {"q": search, "enabled": enabled, "mode": mode, "sort": sort,
                      "dir": "desc" if descending else "asc"}
            # The shared sort header also resets `page`; this list isn't paged,
            # so an unknown key is dropped rather than becoming a dead query arg.
            params.update({k: v for k, v in overrides.items() if k in params})
            return url_for("instructions",
                           **{k: v for k, v in params.items() if v not in ("", None)})

        return render_template(
            "instructions.html", instructions=rows, next_runs=next_runs,
            # What the schedule text was understood to MEAN. A raw cron string
            # wrapped across three lines in a narrow column is unreadable, and
            # the reading is the thing you actually want to check.
            readbacks={i.id: describe_schedule(i.schedule) if i.schedule else ""
                       for i in rows},
            total=len(rows),
            platforms={i.id: sorted({platform_of[a] for a in (i.account_ids or [])
                                     if a in platform_of})
                       for i in rows},
            modes=list(PublishMode), sorts=INSTRUCTION_SORTS,
            filters={"q": search, "enabled": enabled, "mode": mode, "sort": sort,
                     "dir": "desc" if descending else "asc"},
            instructions_url=instructions_url,
        )

    def _twitter_communities():
        """Every X community the workspace's accounts post to, with its NAME.

        The instruction form offers a choice, not a text box: an operator should
        never be asked to recall which 19-digit number is which. Grouped by
        account, since two accounts can each have their own.
        """
        from ..platforms.twitter import community_ids as _ids
        from ..platforms.twitter import community_names as _names

        groups = []
        for account in get_store().list_accounts(workspace_id=_workspace_id()):
            if account.platform is not PlatformName.twitter:
                continue
            names = _names(account)
            options = [{"id": cid, "name": names.get(cid) or cid} for cid in _ids(account)]
            if options:
                groups.append({"handle": account.handle or account.external_id,
                               "options": options})
        return groups

    def _has_youtube() -> bool:
        return any(a.platform is PlatformName.youtube
                   for a in get_store().list_accounts(workspace_id=_workspace_id()))

    def _selected_platforms(instr) -> set:
        """Which platforms this instruction actually posts to.

        The form hides the fields that belong to a platform it doesn't target —
        a YouTube visibility picker on an Instagram-only instruction records a
        decision that can never take effect. Computed server-side so the first
        paint is already correct; the page's script keeps it true while the
        account ticks change.
        """
        if instr is None:
            return set()
        platform_of = {a.id: a.platform.value
                       for a in get_store().list_accounts(workspace_id=_workspace_id())}
        return {platform_of[i] for i in (instr.account_ids or []) if i in platform_of}

    # An outreach target's KIND is carried by a sigil in the stored text
    # (`#ai, r/rust, @openai, prompt engineering`) — the grammar `targets.py`
    # parses. The form asks for the kind instead of asking an operator to
    # remember it, and rebuilds the text; `parse_targets` stays the one place
    # that knows the grammar.
    TARGET_SIGILS = {"keyword": "", "hashtag": "#", "subreddit": "r/", "account": "@"}

    def _target_rows(instr) -> list[dict]:
        """``engagement_targets`` → ``[{kind, value}, …]`` for the row editor."""
        from ..targets import parse_targets

        parsed = parse_targets(instr.engagement_targets if instr else "")
        rows = []
        for kind, values in (("keyword", parsed.keywords), ("hashtag", parsed.hashtags),
                             ("subreddit", parsed.subreddits), ("account", parsed.accounts)):
            rows += [{"kind": kind, "value": value} for value in values]
        return rows

    def _engagement_targets(form) -> str:
        """The rows back as the stored free-text line.

        The free-text ``engagement_targets`` field is still accepted when no rows
        are posted — it is the documented shape, and a script or a bookmarked
        POST should keep working.
        """
        kinds = form.getlist("target_kind")
        if not kinds:
            return form.get("engagement_targets", "").strip()
        values = form.getlist("target_value")
        out = []
        for index, kind in enumerate(kinds):
            value = (values[index] if index < len(values) else "").strip()
            # A comma, newline or semicolon SEPARATES targets in the stored text,
            # so one inside a value cannot survive the round trip — a space is
            # closer to what was meant than a target split in half. Runs of
            # whitespace collapse with it: a keyword may be a phrase, but ", "
            # would otherwise leave a double space inside one.
            value = re.sub(r"[,\n;\s]+", " ", value).strip()
            low = value.lower()
            for prefix in ("/r/", "r/"):        # the operator typed the sigil too
                if low.startswith(prefix):
                    value = value[len(prefix):]
                    break
            value = value.lstrip("#@").strip()
            if value:
                out.append(TARGET_SIGILS.get(kind, "") + value)
        return ", ".join(dict.fromkeys(out))

    @app.route("/instructions/new")
    def new_instruction():
        return render_template("instruction_form.html", instruction=None, state=None,
                               files=[], purposes=list(AttachmentPurpose),
                               accounts=get_store().list_accounts(workspace_id=_workspace_id()),
                               settings=settings,
                               tool_groups=_tool_catalog([]),
                               llm_options=_llm_options(),
                               image_options=_provider_options("image"),
                               video_options=_provider_options("video"),
                               git_options=_provider_options("git"),
                               modes=list(PublishMode), media_prefs=list(MediaPref),
                               twitter_communities=_twitter_communities(),
                               has_youtube=_has_youtube(),
                               selected_platforms=set(),
                               target_rows=_target_rows(None),
                               youtube_privacy_choices=YOUTUBE_PRIVACY_CHOICES,
                               tasks=list(InstructionTask))

    def _engagement_tool_gaps(instr):
        """Engagement work this instruction's accounts CAN do but it may not.

        A narrowed tool list never receives a tool registered after it was saved,
        so an instruction ticked before the DM tools existed reports "no DMs
        needed replies" for ever, having no way to look. Nothing on the page said
        so — the tool simply was not in the list.
        """
        from ..agent.manager_agent import _ENGAGEMENT_TOOLS

        if instr is None or not instr.tools:      # empty list = every tool
            return []
        if instr.task_type not in (InstructionTask.engage, InstructionTask.auto):
            return []
        enabled = set(instr.tools)
        gaps, seen = [], set()
        for account in store_accounts_for(instr):
            caps = get_platform(account.platform).capabilities
            for capability, tool, what in _ENGAGEMENT_TOOLS.get(account.platform.value, []):
                if getattr(caps, capability, False) and tool not in enabled and tool not in seen:
                    seen.add(tool)
                    gaps.append({"tool": tool, "what": what,
                                 "platform": account.platform.value})
        return gaps

    def _engagement_blind_spots(instr):
        """Engagement work this instruction can never do, whatever it is told.

        Not a missing tool — a missing API, on two platforms for two reasons:

        * **X** does not index replies made inside a Community and has no endpoint
          that returns them, so an account posting on a community rotation has an
          engage run that finds nothing on every fire. Reported live as "the
          comments responses in X are not working".
        * **Instagram** under Standard Access returns only the conversations with
          people who hold a role in the Meta app, and hides the rest without
          saying so. Reported live as "it is only seeing the DMs I sent from my
          other account". That one is fixable — by App Review — so the account
          carries a declaration to switch this notice off.

        The run says both too, but by then a schedule has been running for weeks.
        """
        from ..platforms.instagram import dm_visibility_is_partial
        from ..platforms.twitter import HOME_TIMELINE, community_ids

        if instr is None or instr.task_type not in (InstructionTask.engage,
                                                    InstructionTask.auto):
            return []
        pinned = str(getattr(instr, "twitter_community_id", "") or "").strip()
        notes = []
        for account in store_accounts_for(instr):
            handle = account.handle or account.external_id
            if account.platform is PlatformName.twitter:
                if pinned == HOME_TIMELINE:       # posts go to the timeline
                    continue
                if pinned or community_ids(account):
                    notes.append({"kind": "x_community", "handle": handle})
            elif account.platform is PlatformName.instagram:
                if dm_visibility_is_partial(account):
                    notes.append({"kind": "ig_dm_access", "handle": handle,
                                  "account_id": account.id})
        return notes

    def store_accounts_for(instr):
        by_id = {a.id: a for a in get_store().list_accounts(workspace_id=_workspace_id())}
        return [by_id[i] for i in (instr.account_ids or []) if i in by_id]

    @app.route("/instructions/<instruction_id>/edit")
    def edit_instruction(instruction_id):
        store = get_store()
        instr = _owned(store.get_instruction(instruction_id))
        return render_template("instruction_form.html", instruction=instr,
                               state=store.get_state(instruction_id),
                               files=store.list_instruction_files(instruction_id),
                               purposes=list(AttachmentPurpose),
                               accounts=store.list_accounts(workspace_id=_workspace_id()),
                               settings=settings,
                               schedule_readback=describe_schedule(
                                   instr.schedule, starts_at=instr.schedule_start_at),
                               next_run=_next_run_info(instr, store),
                               tool_groups=_tool_catalog(instr.tools),
                               tool_gaps=_engagement_tool_gaps(instr),
                               community_blind_spots=_engagement_blind_spots(instr),
                               llm_options=_llm_options(),
                               image_options=_provider_options("image"),
                               video_options=_provider_options("video"),
                               git_options=_provider_options("git"),
                               modes=list(PublishMode), media_prefs=list(MediaPref),
                               twitter_communities=_twitter_communities(),
                               has_youtube=_has_youtube(),
                               selected_platforms=_selected_platforms(instr),
                               target_rows=_target_rows(instr),
                               youtube_privacy_choices=YOUTUBE_PRIVACY_CHOICES,
                               tasks=list(InstructionTask))

    @app.route("/instructions", methods=["POST"])
    def save_instruction():
        store = get_store()
        f = request.form
        instr_id = f.get("id") or None
        instr = _owned(store.get_instruction(instr_id)) if instr_id else None
        if instr is None:
            instr = Instruction(name=f.get("name", "Untitled"),
                                workspace_id=_new_workspace_id())
        instr.name = f.get("name", "Untitled").strip() or "Untitled"
        instr.brief = f.get("brief", "").strip()
        # The widget posts its JSON as `schedule_json`; without it (a script, an
        # older page, the widget could not load) the plain `schedule` box counts.
        try:
            if "schedule_json" in f:
                instr.schedule = schedules.from_widget(
                    f.get("schedule_json", ""), typed=f.get("schedule_typed"),
                    shown=f.get("schedule_shown", ""), current=instr.schedule or "")
            else:
                instr.schedule = schedules.from_text(f.get("schedule", ""),
                                                     current=instr.schedule or "")
        except schedules.ScheduleError as exc:
            flash(f"Schedule not changed: {exc}.", "error")
        instr.schedule_start_at = _parse_datetime_local(f.get("schedule_start_at", ""))
        instr.publish_mode = PublishMode(f.get("publish_mode", "dry_run"))
        instr.task_type = InstructionTask(f.get("task_type", "publish"))
        instr.engagement_targets = _engagement_targets(f)
        instr.engagement_policy = f.get("engagement_policy", "").strip()
        privacy = f.get("youtube_privacy", "").strip().lower()
        instr.youtube_privacy = privacy if privacy in YOUTUBE_PRIVACY_CHOICES else ""
        # A checkbox posts nothing when unticked, so "not on this form at all"
        # and "unticked" look identical — the same trap `tools_present` solves.
        # Without the marker, editing the schedule of a kids instruction from a
        # form where the YouTube section was hidden would silently un-declare it.
        if f.get("youtube_fields_present"):
            instr.youtube_made_for_kids = "yes" if f.get("youtube_made_for_kids") else "no"
        # X destination. "" inherits the account's rotation, "none" is the home
        # timeline, anything else is one community id. Validated against the ids
        # the selected accounts actually have, so a stale pick (the community was
        # removed from the account) falls back to inheriting rather than posting
        # somewhere the operator can no longer see.
        chosen_community = f.get("twitter_community_id", "").strip()
        if chosen_community and chosen_community != TW_HOME_TIMELINE:
            available = set()
            for account in store.list_accounts(workspace_id=_workspace_id()):
                if account.platform is PlatformName.twitter:
                    available.update(twitter_community_ids(account))
            if chosen_community not in available:
                chosen_community = ""
        instr.twitter_community_id = chosen_community
        share = f.get("twitter_share_with_followers", "").strip().lower()
        instr.twitter_share_with_followers = share if share in {"yes", "no"} else ""
        instr.media_pref = MediaPref(f.get("media_pref", "auto"))
        instr.disclose_ai = f.get("disclose_ai") == "on"
        instr.enabled = f.get("enabled") == "on"
        # LLM connection: "" is the deployment default (gated at run time, so it
        # can produce the clear "no LLM" error). A NON-empty pick must be one the
        # user may actually select, or a stale/forbidden id could smuggle a
        # private connection into the run — keep the prior value on refusal.
        chosen_llm = f.get("llm_config_id", "").strip()
        if chosen_llm:
            email, _name, _anon = _identity()
            cfg = store.get_llm_config(chosen_llm)
            if cfg is None or not llm_access.can_select(cfg, email, _my_workspace_ids(),
                                                        is_owner=_is_site_owner()):
                flash("That LLM connection is not available to you; keeping the previous "
                      "choice.", "error")
                chosen_llm = instr.llm_config_id
        instr.llm_config_id = chosen_llm
        # Image / video connections: same access check ("" = deployment default,
        # which is optional here — an inaccessible pick just disables generation).
        def _pick_provider(kind, field, prior):
            chosen = f.get(field, "").strip()
            if not chosen:
                return ""
            email, _name, _anon = _identity()
            cfg = store.get_provider_config(chosen)
            if cfg is None or cfg.kind != kind or not llm_access.can_select(
                    cfg, email, _my_workspace_ids(), is_owner=_is_site_owner()):
                flash(f"That {kind} connection is not available to you; keeping the "
                      "previous choice.", "error")
                return prior
            return chosen
        instr.image_config_id = _pick_provider("image", "image_config_id",
                                               instr.image_config_id)
        instr.video_config_id = _pick_provider("video", "video_config_id",
                                               instr.video_config_id)
        # Git has no deployment default, so "" really means "no repository access".
        instr.git_config_id = _pick_provider("git", "git_config_id", instr.git_config_id)
        # Only when the field was on the form: a POST without it (a script, an old
        # bookmark) must not wipe a style the operator pinned. The box is pre-filled with
        # the AGENT's style when nothing is pinned, so only an edit pins it — see
        # video_style.style_from_form.
        # An unticked checkbox posts nothing, so only a form that carried the marker
        # may switch it off; a POST without the field leaves the setting alone.
        if f.get("style_fields_present"):
            instr.keep_style = f.get("keep_style") == "on"
        if "video_style" in f:
            was = f.get("video_style_pinned")
            instr.video_style = video_style.style_from_form(
                f.get("video_style", ""),
                shown=f.get("video_style_shown"),
                was_pinned=None if was is None else was == "1",
                current=instr.video_style or "")
        accounts = {a.id: a for a in store.list_accounts(workspace_id=_workspace_id())}
        chosen_accounts = [a for a in request.form.getlist("account_ids") if a in accounts]
        instr.set_account_ids(chosen_accounts)
        # Warn NOW if this task can't run on some of the chosen accounts — otherwise
        # the operator only finds out when the run silently skips (outreach on
        # Instagram, engage on TikTok). A warning, not a block: a mixed instruction
        # (outreach on X + Instagram) is valid — it just runs where it can.
        blocked_platforms = sorted({
            accounts[a].platform.value for a in chosen_accounts
            if orchestrator.task_unsupported_reason(
                instr.task_type, get_platform(accounts[a].platform).capabilities)
        })
        if blocked_platforms:
            usable = len(chosen_accounts) - sum(
                1 for a in chosen_accounts
                if accounts[a].platform.value in blocked_platforms)
            tail = ("no chosen account can — this instruction will do nothing"
                    if usable == 0 else f"those account(s) will be skipped")
            flash(f"'{instr.task_type.value}' can't run on {', '.join(blocked_platforms)}; "
                  f"{tail}.", "error" if usable == 0 else "info")
        # Only touch the selection when the picker was actually on the form, so a
        # POST that predates it (or omits it) leaves the stored choice alone
        # rather than resetting the instruction to every tool.
        if request.form.get("tools_present"):
            instr.set_tools(_selected_tools(request.form.getlist("tools")))
        store.upsert_instruction(instr)
        # The note is the human's channel into a running instruction; the memory
        # box is only rendered for an existing one, so leave it alone otherwise.
        store.set_note(instr.id, f.get("note", "").strip())
        memory_note = _save_memory_edit(store, instr.id, f)
        _refresh_scheduler()
        flash(f"Saved instruction '{instr.name}'.", "success")
        if memory_note:
            flash(memory_note, "info")

        # A file chosen on the CREATE form: there was no instruction id to hang
        # it on until now, so it rides along with the save.
        attached = False
        for upload in request.files.getlist("file"):
            if not upload or not upload.filename:
                continue
            ok, message = _attach_file(store, instr.id, upload,
                                       f.get("purpose", "context"), f.get("note", ""))
            flash(message, "success" if ok else "error")
            attached = True
        if attached:
            # Land on the edit page so they can see what was attached and add more.
            return redirect(url_for("edit_instruction", instruction_id=instr.id))
        return redirect(url_for("instructions"))

    @app.route("/instructions/<instruction_id>/delete", methods=["POST"])
    def delete_instruction(instruction_id):
        store = get_store()
        _owned(store.get_instruction(instruction_id))
        store.delete_instruction(instruction_id)
        _refresh_scheduler()
        flash("Instruction deleted.", "success")
        return redirect(url_for("instructions"))

    @app.route("/instructions/<instruction_id>/run", methods=["POST"])
    def run_instruction_now(instruction_id):
        _owned(get_store().get_instruction(instruction_id))
        # Named and logged: this thread is not the scheduler's, so when the worker
        # restarts mid-run it dies silently. The lock it holds is heartbeated, so a
        # death now frees the instruction within one lock TTL instead of blocking
        # its scheduled runs for half an hour.
        def _manual_run():
            app.logger.info("Manual run started for instruction %s", instruction_id)
            try:
                orchestrator.run_instruction(instruction_id, manual=True)
            except Exception:  # noqa: BLE001 - a thread that dies quietly is undebuggable
                app.logger.exception("Manual run failed for instruction %s", instruction_id)
            finally:
                app.logger.info("Manual run finished for instruction %s", instruction_id)

        threading.Thread(target=_manual_run, name=f"manual-run:{instruction_id[:8]}",
                         daemon=True).start()
        flash("Run started — check Runs in a moment.", "success")
        return redirect(url_for("runs"))

    @app.route("/instructions/<instruction_id>/resume", methods=["POST"])
    def resume_instruction(instruction_id):
        """Put a stuck instruction back on its normal schedule now.

        It would resume by itself after a clean run or an edit of the brief or
        note; this is for an operator who fixed the cause somewhere else (the
        source page, an account) and does not want to wait for the daily probe.
        """
        store = get_store()
        instruction = _owned(store.get_instruction(instruction_id))
        resumed = []
        for account_id in instruction.account_ids:
            account = store.get_account(account_id)
            if account and stuck.clear(store, account, instruction.id):
                resumed.append(account.handle or account.external_id)
        if resumed:
            app.logger.warning("Stuck instruction '%s' resumed by hand for %s",
                               instruction.name, ", ".join(resumed))
            flash(f"Back on its normal schedule for {', '.join(resumed)}.", "success")
        else:
            flash("Nothing to resume: this instruction was not marked as stuck.", "info")
        return redirect(request.referrer or url_for("instructions"))

    @app.route("/instructions/<instruction_id>/clear-cooldown", methods=["POST"])
    def clear_instruction_cooldown(instruction_id):
        """Lift the publishing cooldown on this instruction's accounts, by hand.

        An override, not a fix: the cooldown exists because the platform refused
        for volume reasons, and knocking again before it has really lifted is what
        makes Meta extend the block. The strike count is deliberately kept, so if
        the next attempt is refused too the backoff resumes where it left off
        instead of restarting at the base duration.
        """
        store = get_store()
        instruction = _owned(store.get_instruction(instruction_id))

        lifted = []
        for account_id in instruction.account_ids:
            account = store.get_account(account_id)
            if account and cooldown.clear(account, store, reset_strikes=False):
                lifted.append(account.handle or account.external_id)

        if lifted:
            app.logger.warning("Publishing cooldown cleared by hand for %s", ", ".join(lifted))
            flash(f"Cooldown cleared for {', '.join(lifted)}. If the platform is still "
                  f"blocking, the next attempt will be refused and paused for longer.",
                  "success")
        else:
            flash("No active cooldown on this instruction's accounts.", "success")
        return redirect(request.referrer or url_for("instructions"))

    # ---- instruction attachments ----------------------------------------- #
    @app.route("/instructions/<instruction_id>/files", methods=["POST"])
    def upload_instruction_file(instruction_id):
        store = get_store()
        _owned(store.get_instruction(instruction_id))
        upload = request.files.get("file")
        if not upload or not upload.filename:
            flash("Choose a file to upload.", "error")
            return redirect(url_for("edit_instruction", instruction_id=instruction_id))
        ok, message = _attach_file(store, instruction_id, upload,
                                   request.form.get("purpose", "context"),
                                   request.form.get("note", ""))
        flash(message, "success" if ok else "error")
        return redirect(url_for("edit_instruction", instruction_id=instruction_id))

    @app.route("/files/<file_id>/delete", methods=["POST"])
    def delete_instruction_file(file_id):
        store = get_store()
        record = store.get_instruction_file(file_id)
        if record:
            _owned(store.get_instruction(record.instruction_id))
        store.delete_instruction_file(file_id)
        flash("Attachment removed.", "success")
        return redirect(url_for("edit_instruction",
                                instruction_id=record.instruction_id) if record
                        else url_for("instructions"))

    # ---- runs / approvals ------------------------------------------------ #
    RUN_SORTS = {"created_at": "When", "status": "Status",
                 "instruction_id": "Instruction", "account_id": "Account"}
    PER_PAGE_CHOICES = (25, 50, 100, 200)

    @app.route("/runs")
    def runs():
        store = get_store()
        args = request.args
        search = args.get("q", "").strip()
        status = args.get("status", "").strip()
        instruction_id = args.get("instruction", "").strip()
        account_id = args.get("account", "").strip()
        sort = args.get("sort", "created_at")
        if sort not in RUN_SORTS:
            sort = "created_at"
        descending = args.get("dir", "desc") != "asc"
        try:
            per_page = int(args.get("per_page", 25))
        except ValueError:
            per_page = 25
        per_page = per_page if per_page in PER_PAGE_CHOICES else 25
        try:
            page = max(int(args.get("page", 1)), 1)
        except ValueError:
            page = 1

        status_filter = None
        if status:
            try:
                status_filter = RunStatus(status)
            except ValueError:
                status_filter = None

        filters = {"status": status_filter, "instruction_id": instruction_id or None,
                   "account_id": account_id or None, "search": search,
                   "workspace_id": _workspace_id()}
        # One read answers the page AND the total (on Azure, without prompt/log).
        rows, total = store.run_summaries(limit=per_page, offset=(page - 1) * per_page,
                                          sort=sort, descending=descending, **filters)
        pages = max((total + per_page - 1) // per_page, 1)
        if page > pages:  # a stale link past the end: show the last page instead
            page = pages
            rows, total = store.run_summaries(limit=per_page,
                                              offset=(page - 1) * per_page,
                                              sort=sort, descending=descending, **filters)
        # The page reloads itself only while something is actually running.
        running_now = store.count_runs(status=RunStatus.running,
                                       workspace_id=_workspace_id()) > 0
        scope = _workspace_id()
        scoped_instructions = store.list_instructions(workspace_id=scope)
        scoped_accounts = store.list_accounts(workspace_id=scope)

        current = {"q": search, "status": status, "instruction": instruction_id,
                   "account": account_id, "sort": sort,
                   "dir": "desc" if descending else "asc", "per_page": per_page}

        def runs_url(**overrides):
            """A /runs URL that keeps the current filters, changing only what's given.

            Built here because Jinja macros can't take ``**kwargs``.
            """
            params = {**current, "page": page, **overrides}
            return url_for("runs", **{k: v for k, v in params.items() if v not in ("", None)})

        return render_template(
            "runs.html",
            runs=rows,
            pending=store.list_staged(pending_only=True, workspace_id=scope),
            accounts={a.id: a for a in scoped_accounts},
            instructions={i.id: i for i in scoped_instructions},
            all_instructions=scoped_instructions,
            all_accounts=scoped_accounts,
            running_now=running_now,
            statuses=list(RunStatus),
            # A run stuck on "running" has no process behind it — the service was
            # restarted mid-run. Offer the tidy-up only when there is something
            # to tidy, so the button isn't permanent furniture.
            stale_runs=len(_stale_runs(store)),
            sorts=RUN_SORTS,
            per_page_choices=PER_PAGE_CHOICES,
            filters=current,
            runs_url=runs_url,
            page=page, pages=pages, total=total,
        )

    def _stale_runs(store):
        """This workspace's abandoned runs. Never another workspace's."""
        return [run for run in orchestrator.reap_stale_runs(store, apply=False)
                if _in_scope(run)]

    @app.route("/runs/reap", methods=["POST"])
    def reap_runs():
        """Close out runs abandoned by a crashed or restarted process."""
        store = get_store()
        closed = orchestrator.close_stale_runs(store, _stale_runs(store))
        flash(f"Closed {closed} abandoned run(s) — they were still marked running "
              f"long after the service that started them stopped." if closed
              else "No abandoned runs to close.", "success")
        return redirect(request.referrer or url_for("runs"))

    @app.route("/runs/<run_id>")
    def run_detail(run_id):
        store = get_store()
        run = _owned(store.get_run(run_id))
        staged = [s for s in store.list_staged(limit=500, workspace_id=_workspace_id())
                  if s.run_id == run.id]
        instruction = store.get_instruction(run.instruction_id)
        return render_template(
            "run_detail.html",
            run=run,
            system_prompt=MANAGER_INSTRUCTIONS,
            instruction_state=store.get_state(run.instruction_id) if instruction else None,
            attachments=(store.list_instruction_files(run.instruction_id)
                         if instruction else []),
            instruction=instruction,
            account=store.get_account(run.account_id),
            staged=staged,
            asset_url=public_url(run.asset_path) if run.asset_path else "",
        )

    @app.route("/runs/<run_id>/refresh-metrics", methods=["POST"])
    def refresh_run_metrics(run_id):
        """Poll this one post's counters now, instead of waiting for the daily sweep.

        One API call, operator-initiated — deliberately per-run rather than the
        whole sweep, because some platforms (X) bill per call. Runs synchronously:
        it is a single quick request and the operator is watching for the number.
        """
        store = get_store()
        run = _owned(store.get_run(run_id))
        if not run.external_id:
            flash("This run has no published post id to check — nothing to refresh.",
                  "error")
            return redirect(url_for("run_detail", run_id=run_id))
        try:
            metrics = orchestrator.refresh_run_metrics(run_id, store)
        except Exception:  # noqa: BLE001 - surface the failure, never 500 the page
            app.logger.exception("Manual metrics refresh for run %s failed", run_id[:8])
            metrics = None
        if metrics:
            flash("Performance refreshed.", "success")
        elif metrics == {}:
            flash("Checked — the platform reported no counters for this post yet.",
                  "success")
        else:
            flash("Could not read this post's performance — the platform has no "
                  "metrics API, the post is gone, or the token/credits are exhausted. "
                  "See the log.", "error")
        return redirect(url_for("run_detail", run_id=run_id))

    @app.route("/runs/<run_id>/republish", methods=["POST"])
    def republish_run(run_id):
        """Send this run's existing media again — no agent, no regeneration.

        The usual reason a run failed is the publish step, not the content: a
        rate limit, an expired token, X out of API credits. Re-running the agent
        for that costs a fresh video clip or image and produces *different*
        content than the one already reviewed.
        """
        store = get_store()
        _owned(store.get_run(run_id))
        caption = request.form.get("caption", "")

        def _republish():
            app.logger.info("Republish of run %s started", run_id[:8])
            try:
                orchestrator.republish_run(run_id, caption)
            except Exception:  # noqa: BLE001 - a silent thread is undebuggable
                app.logger.exception("Republish of run %s failed", run_id[:8])
            finally:
                app.logger.info("Republish of run %s finished", run_id[:8])

        threading.Thread(target=_republish, name=f"republish:{run_id[:8]}",
                         daemon=True).start()
        flash("Publishing that run's media again — check Runs in a moment.", "success")
        return redirect(url_for("runs"))

    @app.route("/runs/<run_id>/retry", methods=["POST"])
    def retry_run(run_id):
        store = get_store()
        run = _owned(store.get_run(run_id))
        prompt = request.form.get("prompt", "")

        def _retry():
            app.logger.info("Retry of run %s started", run_id[:8])
            try:
                orchestrator.retry_run(run_id, prompt)
            except Exception:  # noqa: BLE001 - a thread that dies quietly is undebuggable
                app.logger.exception("Retry of run %s failed", run_id[:8])
            finally:
                app.logger.info("Retry of run %s finished", run_id[:8])

        threading.Thread(target=_retry, name=f"retry-run:{run_id[:8]}", daemon=True).start()
        flash("Retry started as a new run — check Runs in a moment.", "success")
        return redirect(url_for("runs"))

    @app.route("/staged/<staged_id>/approve", methods=["POST"])
    def approve(staged_id):
        staged = _owned(get_store().get_staged(staged_id))
        when = _parse_datetime_local(request.form.get("publish_at", ""))
        # Publish LATER: a fast DB write, so it stays synchronous and flashes the
        # scheduled time.
        if when is not None and when > dt.datetime.now(dt.timezone.utc):
            res = orchestrator.approve_staged(staged_id, publish_at=when)
            if res.get("status") == "scheduled":
                flash(f"Scheduled to publish at {when:%Y-%m-%d %H:%M} UTC.", "success")
            else:
                flash(res.get("message") or res.get("error") or "Could not schedule this item.",
                      "error")
            return redirect(request.referrer or url_for("runs"))

        # A REPLY is a quick text send (no media upload), so it stays synchronous
        # and shows the outcome + link immediately — the blocking problem is a video
        # POST, which is backgrounded below.
        if staged and staged.action_type == "reply":
            res = orchestrator.approve_staged(staged_id)
            if res.get("status") in ("replied", "staged", "skipped"):
                url = res.get("url")
                flash("Reply sent." + (f" {url}" if url else ""), "success")
            else:
                flash(res.get("message") or res.get("error") or "Could not send this reply.",
                      "error")
            return redirect(request.referrer or url_for("runs"))

        # Publish NOW in the background: publishing a video can take a while, and a
        # synchronous request blocks the page and is CANCELLED if the operator
        # navigates away. The outcome shows on the run/queue on refresh.
        def _approve():
            app.logger.info("Approve of staged %s started", staged_id[:8])
            try:
                res = orchestrator.approve_staged(staged_id)
                app.logger.info("Approve of staged %s: %s", staged_id[:8],
                                res.get("status") or res.get("error"))
            except Exception:  # noqa: BLE001 - a thread that dies quietly is undebuggable
                app.logger.exception("Approve of staged %s failed", staged_id[:8])

        threading.Thread(target=_approve, name=f"approve:{staged_id[:8]}",
                         daemon=True).start()
        flash("Publishing in the background — refresh in a moment to see the result.",
              "success")
        # Back where it was clicked: the run page is where the post is visible.
        return redirect(request.referrer or url_for("runs"))

    @app.route("/staged/<staged_id>/reject", methods=["POST"])
    def reject(staged_id):
        _owned(get_store().get_staged(staged_id))
        orchestrator.reject_staged(staged_id)
        flash("Post rejected.", "success")
        return redirect(request.referrer or url_for("runs"))

    # ---- assets (also the PUBLIC url Instagram fetches) ------------------ #
    # Intentionally exempt from the SSO guard: Instagram fetches media from this
    # URL server-side, with no session cookie. Filenames are uuid4, so the URL
    # itself is the secret.
    @app.route("/assets/<path:filename>")
    def asset(filename):
        # ?download=1 forces a save rather than inline playback. iOS Safari gives
        # no way to save a <video> it is playing — long-press does nothing — so
        # without this there is no route to the file from a phone at all.
        as_attachment = bool(request.args.get("download"))
        local = settings.assets_dir / secure_filename(filename)
        if local.is_file():
            return send_from_directory(settings.assets_dir, filename,
                                       as_attachment=as_attachment)

        # Pruned from the local cache but still in blob storage. Streamed rather
        # than redirected so ?download=1 keeps working and a private container
        # still serves — without this, tidying the disk would break every
        # thumbnail and preview of anything older than the retention window.
        from ..store import blob_media

        if not blob_media.enabled():
            abort(404)
        try:
            data = blob_media.download(local.name)
        except Exception:  # noqa: BLE001 - genuinely gone
            abort(404)
        return send_file(io.BytesIO(data), mimetype=blob_media.content_type_for(local.name),
                         as_attachment=as_attachment, download_name=local.name)

    @app.route("/healthz")
    def healthz():
        """Unauthenticated liveness probe for the reverse proxy / systemd."""
        return {"status": "ok"}

    # ---- public legal pages ---------------------------------------------- #
    # TikTok (and other developer consoles) will not approve an app without a
    # reachable Terms of Service and Privacy Policy URL. These must be PUBLIC —
    # the platform's crawler fetches them with no session — so they are in
    # sso.PUBLIC_ENDPOINTS alongside /assets and /healthz.
    def _legal_context() -> dict:
        d = settings.dashboard
        contact = d.legal_contact_email or (
            settings.auth.owner_emails[0] if settings.auth.owner_emails else "")
        return {
            "product_name": "AI Social Media Manager (AISM²)",
            "entity_name": d.legal_entity_name or "AI Social Media Manager (AISM²)",
            "contact_email": contact,
            "updated": d.legal_updated or "August 2026",
            "terms_url": d.external_url("legal/terms"),
            "privacy_url": d.external_url("legal/privacy"),
        }

    @app.route("/legal/terms")
    def terms():
        return render_template("legal/terms.html", **_legal_context())

    @app.route("/legal/privacy")
    def privacy():
        return render_template("legal/privacy.html", **_legal_context())

    # ---- user data deletion (aismm/data_deletion.py) ---------------------- #
    # All four are PUBLIC (sso.PUBLIC_ENDPOINTS): the two callbacks are called
    # server-to-server by Meta and TikTok with no session, and the pages are for
    # people who are not users of this dashboard at all.
    @app.route("/data-deletion")
    def data_deletion_page():
        return render_template("legal/data_deletion.html", **_legal_context())

    @app.route("/data-deletion/status", defaults={"code": ""})
    @app.route("/data-deletion/status/<code>")
    def data_deletion_status(code):
        code = (code or request.args.get("code", "")).strip()
        if not code:
            return redirect(url_for("data_deletion_page"))
        req = get_store().get_deletion_request(code)
        if req is None:
            return render_template("legal/data_deletion_status.html", req=None,
                                   code=code, **_legal_context()), 404
        return render_template("legal/data_deletion_status.html", req=req, code=code,
                               **_legal_context())

    @app.route("/data-deletion/meta", methods=["POST"])
    def meta_data_deletion():
        """Meta's Data Deletion Request Callback (Instagram and Facebook apps)."""
        store = get_store()
        try:
            payload, app_id = data_deletion.parse_meta_signed_request(
                request.form.get("signed_request", ""),
                data_deletion.app_secrets(store, data_deletion.META_PLATFORMS))
        except data_deletion.InvalidSignature as exc:
            logger.warning("Rejected a Meta data deletion callback: %s", exc)
            return jsonify({"error": "invalid signed_request"}), 400
        user_id = str(payload.get("user_id", "") or "")
        if not user_id:
            return jsonify({"error": "signed_request carries no user_id"}), 400
        req = data_deletion.submit(store, source="meta", user_id=user_id, app_id=app_id)
        return jsonify({"url": data_deletion.status_url(req.id), "confirmation_code": req.id})

    @app.route("/data-deletion/tiktok", methods=["POST"])
    def tiktok_data_deletion():
        """TikTok webhook: ``authorization.removed`` deletes that user's data."""
        store = get_store()
        body = request.get_data()
        try:
            client_key = data_deletion.verify_tiktok_signature(
                request.headers.get("TikTok-Signature", ""), body,
                data_deletion.app_secrets(store, [PlatformName.tiktok]))
        except data_deletion.InvalidSignature as exc:
            logger.warning("Rejected a TikTok webhook: %s", exc)
            return jsonify({"error": "invalid signature"}), 401
        try:
            event = json.loads(body or b"{}")
        except ValueError:
            return jsonify({"error": "body is not JSON"}), 400
        if event.get("event") != data_deletion.TIKTOK_EVENT:
            return jsonify({"ok": True, "ignored": event.get("event", "")})
        open_id = str(event.get("user_openid", "") or "")
        if not open_id:
            return jsonify({"error": "event carries no user_openid"}), 400
        req = data_deletion.submit(store, source="tiktok", user_id=open_id, app_id=client_key)
        return jsonify({"ok": True, "confirmation_code": req.id})

    # ---- domain-verification files --------------------------------------- #
    # TikTok (and other consoles) prove domain ownership by fetching a signature
    # file. The exact URL depends on the property registered: TikTok appends the
    # filename to the URL PREFIX you gave it (e.g. .../aismm/verify/), so the file
    # can be requested at the site root OR under a sub-path. We therefore match on
    # the trailing filename at any depth. The mapping {filename: body} comes from
    # settings.dashboard.site_verification (TIKTOK_VERIFICATION_CODE or the general
    # SITE_VERIFICATION_JSON). PUBLIC — the crawler carries no session — so the
    # endpoint is in sso.PUBLIC_ENDPOINTS. Flask's literal rules outrank this
    # dynamic path, so it never shadows a named route (/assets, /legal/…, etc.).
    @app.route("/<path:verify_file>")
    def site_verification(verify_file):
        mapping = settings.dashboard.site_verification
        body = mapping.get(verify_file) or mapping.get(verify_file.rsplit("/", 1)[-1])
        if body is None:
            abort(404)
        return Response(body, mimetype="text/plain")

    # ---- admin (site owner only) ----------------------------------------- #
    @app.route("/admin")
    def admin():
        """Cross-workspace USAGE for the single site owner. Never content.

        Shows account & platform usage, last login & activity, workspaces &
        members, and an LLM-connections summary — aggregated across every
        workspace. Instruction bodies and secrets are never read here.
        """
        _require_site_owner()
        _ensure_env_llm_config()
        _ensure_env_provider_config("image")
        _ensure_env_provider_config("video")
        store = get_store()

        user_agg: dict[str, dict] = {}

        def _acc(email: str) -> dict:
            key = (email or "").strip().lower()
            return user_agg.setdefault(key, {
                "email": key, "display_name": "", "last_login": None, "last_active": None,
                "accounts": 0, "platforms": set(), "instructions": 0,
                "runs": 0, "published": 0, "failed": 0,
                "workspaces_owned": 0, "workspaces_member": 0,
            })

        ws_rows = []
        for ws in store.list_workspaces():
            scope = workspaces.scope_for(ws)
            accounts = store.list_accounts(workspace_id=scope)
            members = store.list_members(ws.id)
            counts = workspaces.content_counts(store, ws)
            published = store.count_runs(workspace_id=scope, status=RunStatus.published)
            failed = store.count_runs(workspace_id=scope, status=RunStatus.failed)
            ws_rows.append({"workspace": ws, "counts": counts, "members": members,
                            "shared": len(members) > 1, "published": published,
                            "failed": failed})
            owner = _acc(ws.created_by)
            owner["workspaces_owned"] += 1
            owner["accounts"] += len(accounts)
            owner["platforms"].update(a.platform for a in accounts)
            owner["instructions"] += counts["instructions"]
            owner["runs"] += counts["runs"]
            owner["published"] += published
            owner["failed"] += failed
            for member in members:
                _acc(member.email)["workspaces_member"] += 1

        for profile in store.list_user_profiles():
            agg = _acc(profile.email)
            agg["last_login"] = profile.last_login_at
            agg["last_active"] = profile.last_active_at
            agg["display_name"] = profile.display_name

        users = []
        for agg in user_agg.values():
            row = dict(agg)
            row["platforms"] = len(agg["platforms"])
            row["is_owner"] = settings.auth.is_owner(row["email"])
            users.append(row)
        users.sort(key=lambda u: (not u["is_owner"], u["email"]))

        # LLM connections summary — names/counts only, never secrets/endpoints.
        llm_by_creator: dict[str, list] = {}
        for cfg in store.list_llm_configs():
            llm_by_creator.setdefault((cfg.created_by or "").strip().lower(), []).append({
                "label": cfg.label, "provider": cfg.provider, "enabled": cfg.enabled,
                "is_env": cfg.is_env, "shared_workspace": cfg.shared_with_workspace,
                "shared_people": len(cfg.shared_with),
            })

        # Image / video connections summary — names/counts only, never secrets.
        provider_by_creator: dict[str, list] = {}
        for cfg in store.list_provider_configs():
            provider_by_creator.setdefault((cfg.created_by or "").strip().lower(), []).append({
                "label": cfg.label, "kind": cfg.kind, "enabled": cfg.enabled,
                "is_env": cfg.is_env, "shared_workspace": cfg.shared_with_workspace,
                "shared_people": len(cfg.shared_with),
            })

        return render_template("admin.html", ws_rows=ws_rows, users=users,
                               llm_by_creator=llm_by_creator,
                               provider_by_creator=provider_by_creator,
                               owner_emails=settings.auth.owner_emails,
                               sso_enabled=settings.auth.enabled)

    # ---- settings -------------------------------------------------------- #
    @app.route("/settings")
    def settings_view():
        from ..tools import video_config
        store = get_store()
        _ensure_env_llm_config()               # owner-only inside; materialises .env row
        _ensure_env_provider_config("image")
        _ensure_env_provider_config("video")
        email, _name, _anon = _identity()
        configs = _visible_llm_configs()
        owned = [c for c in configs if llm_access.is_owned(c, email)]
        shared = [c for c in configs if not llm_access.is_owned(c, email)]

        def _split(kind):
            got = _visible_provider_configs(kind)
            return ([c for c in got if llm_access.is_owned(c, email)],
                    [c for c in got if not llm_access.is_owned(c, email)])
        img_owned, img_shared = _split("image")
        vid_owned, vid_shared = _split("video")
        git_owned, git_shared = _split("git")

        people: list[str] = []
        if _is_site_owner():
            all_ws = store.list_workspaces()
            people = sorted(
                {p.email for p in store.list_user_profiles()}
                | {m.email for w in all_ws for m in store.list_members(w.id)}
                | {w.created_by for w in all_ws if w.created_by}
            )
        return render_template("settings.html", settings=settings, platforms=_platforms_view(),
                               video_enabled=video_config.enabled(),
                               image_enabled=settings.image.enabled,
                               owned_configs=owned, shared_configs=shared,
                               image_owned=img_owned, image_shared=img_shared,
                               video_owned=vid_owned, video_shared=vid_shared,
                               git_owned=git_owned, git_shared=git_shared,
                               share_people=people, env_llm_id=ENV_LLM_ID,
                               # Sharing names PEOPLE, and with sign-in off there
                               # is one implicit local operator who already owns
                               # everything — the form would be inert, so the
                               # page says so instead of rendering it.
                               sso_enabled=settings.auth.enabled,
                               env_image_id=ENV_IMAGE_ID, env_video_id=ENV_VIDEO_ID)

    @app.route("/settings/llm", methods=["POST"])
    def save_llm_config():
        store = get_store()
        f = request.form
        email, _name, _anon = _identity()
        cfg_id = f.get("id") or None
        if cfg_id:
            cfg = store.get_llm_config(cfg_id)
            if cfg is None or not llm_access.is_owned(cfg, email):
                abort(404)
            if cfg.is_env:
                flash("The deployment default is configured from .env and cannot be edited "
                      "here.", "error")
                return redirect(url_for("settings_view"))
        else:
            cfg = LLMConfig(created_by=email, workspace_id=_new_workspace_id())
        provider = f.get("provider", "azure").strip().lower()
        cfg.provider = provider if provider in ("azure", "apim") else "azure"
        cfg.name = f.get("name", "").strip()
        cfg.model = f.get("model", "").strip()
        cfg.azure_endpoint = f.get("azure_endpoint", "").strip()
        cfg.azure_api_version = (f.get("azure_api_version", "").strip()
                                 or "2025-04-01-preview")
        cfg.apim_base_url = f.get("apim_base_url", "").strip()
        cfg.apim_key_header = f.get("apim_key_header", "").strip() or "api-key"
        cfg.apim_api_version = (f.get("apim_api_version", "").strip()
                                or "2025-04-01-preview")
        cfg.enabled = f.get("enabled") == "on"
        # An empty secret box means "leave the stored one alone" — secrets are
        # never echoed back to the form, so blanking must not wipe them.
        store.upsert_llm_config(
            cfg,
            azure_api_key=f.get("azure_api_key", "").strip() or None,
            apim_subscription_key=f.get("apim_subscription_key", "").strip() or None,
        )
        flash(f"Saved LLM connection '{cfg.label}'.", "success")
        return redirect(url_for("settings_view"))

    @app.route("/settings/llm/<config_id>/delete", methods=["POST"])
    def delete_llm_config(config_id):
        store = get_store()
        email, _name, _anon = _identity()
        cfg = store.get_llm_config(config_id)
        if cfg is None or not llm_access.is_owned(cfg, email):
            abort(404)
        if cfg.is_env:
            flash("The deployment default cannot be deleted.", "error")
            return redirect(url_for("settings_view"))
        store.delete_llm_config(config_id)
        flash("LLM connection deleted. Instructions using it will fail until you pick "
              "another.", "success")
        return redirect(url_for("settings_view"))

    def _share_recipients(form) -> tuple[list[str], str]:
        """``(emails, rejected)`` — who a connection is shared with after this save.

        The rows that came back are the ones the operator did NOT remove: each
        carries its own hidden ``shared_with``, so deleting the row is what stops
        the sharing. ``share_add`` is the new one they typed.

        Typed rather than picked: the old multi-select was populated from the
        people this deployment had already seen, which on a fresh install is
        nobody — so the form rendered with no controls, and "Update sharing"
        submitted an empty body and reported success. A rejected address is
        returned rather than dropped, because silently ignoring what someone
        typed looks exactly like sharing that quietly does not work.
        """
        people: list[str] = []
        for entry in form.getlist("shared_with"):
            entry = entry.strip().lower()
            if entry and entry not in people:
                people.append(entry)
        typed = form.get("share_add", "").strip().lower()
        if not typed:
            return people, ""
        if "@" not in typed or " " in typed:
            return people, typed
        if typed not in people:
            people.append(typed)
        return people, ""

    def _sharing_message(cfg) -> str:
        """What the sharing button actually did, in words.

        "Sharing updated." reads the same whether something changed or the form
        had nothing to submit — which is precisely the confusion this replaces.
        """
        parts = []
        if getattr(cfg, "shared_with_workspace", False):
            parts.append("everyone in this workspace")
        if cfg.shared_with:
            count = len(cfg.shared_with)
            parts.append(f"{count} " + ("person" if count == 1 else "people"))
        if not parts:
            return f"“{cfg.label}” is private to you."
        return f"“{cfg.label}” is shared with " + " and ".join(parts) + "."

    @app.route("/settings/llm/<config_id>/share", methods=["POST"])
    def share_llm_config(config_id):
        store = get_store()
        email, _name, _anon = _identity()
        cfg = store.get_llm_config(config_id)
        if cfg is None and config_id == ENV_LLM_ID and _is_site_owner():
            cfg = _ensure_env_llm_config()
        if cfg is None or not llm_access.is_owned(cfg, email):
            abort(404)
        f = request.form
        if cfg.is_env:
            # The deployment model is owner-managed only: it is never workspace-
            # shared (that would leak it to a whole silo), only people-shared.
            cfg.shared_with_workspace = False
        else:
            cfg.shared_with_workspace = f.get("shared_with_workspace") == "on"
        # People-sharing is the owner's privilege alone.
        if _is_site_owner():
            people, bad = _share_recipients(f)
            if bad:
                flash(f"“{bad}” is not an email address, so nothing was shared with it.",
                      "error")
            cfg.set_shared_with(people)
        store.upsert_llm_config(cfg)
        flash(_sharing_message(cfg), "success")
        return redirect(url_for("settings_view"))

    # --- image / video (ProviderConfig) CRUD + share ------------------------ #
    def _pool_rows(form) -> tuple[list[str], list[str], list[str]]:
        """``(endpoints, models, keys)`` from the settings page's row editor.

        The pool is stored as three CSVs (``endpoints_csv`` / ``models_csv`` /
        ``keys_csv``) because that is what ``video_config`` reads — but three
        comma-separated boxes that have to line up BY POSITION is a format an
        operator can only get right by counting commas across all three, and
        getting it wrong sends one resource's key to another. One resource per
        row makes the alignment structural; this rebuilds the CSVs from it.
        """
        endpoints = form.getlist("pool_endpoint")
        models = form.getlist("pool_model")
        keys = form.getlist("pool_key")

        def at(values: list[str], index: int) -> str:
            return values[index].strip() if index < len(values) else ""

        rows: tuple[list[str], list[str], list[str]] = ([], [], [])
        for index, endpoint in enumerate(endpoints):
            endpoint = endpoint.strip()
            if not endpoint:            # the blank row at the end is not a resource
                continue
            rows[0].append(endpoint)
            rows[1].append(at(models, index) or DEFAULT_VIDEO_MODEL)
            rows[2].append(at(keys, index))
        return rows

    @app.route("/settings/provider/<kind>", methods=["POST"])
    def save_provider_config(kind):
        if kind not in ("image", "video", "git"):
            abort(404)
        store = get_store()
        f = request.form
        email, _name, _anon = _identity()
        cfg_id = f.get("id") or None
        if cfg_id:
            cfg = store.get_provider_config(cfg_id)
            if cfg is None or not llm_access.is_owned(cfg, email):
                abort(404)
            if cfg.is_env:
                flash("The deployment default is configured from .env and cannot be edited "
                      "here.", "error")
                return redirect(url_for("settings_view"))
        else:
            cfg = ProviderConfig(kind=kind, created_by=email,
                                 workspace_id=_new_workspace_id())
        cfg.name = f.get("name", "").strip()
        cfg.enabled = f.get("enabled") == "on"
        secrets: dict | None
        if kind == "git":
            api_url = (f.get("api_url", "").strip() or "https://api.github.com").rstrip("/")
            # The token is sent to this host on every call, so it must be HTTPS: a
            # plain-http API URL would put a PAT that reads private code on the wire.
            if not api_url.startswith("https://"):
                flash("The GitHub API URL must start with https://.", "error")
                return redirect(url_for("settings_view"))
            repos = [r.strip().strip("/") for r in
                     f.get("repos", "").replace("\n", ",").split(",") if r.strip()]
            bad = [r for r in repos if r.count("/") != 1]
            if bad:
                flash(f"“{bad[0]}” is not a repository — use owner/name, or owner/* for "
                      "everything an owner has.", "error")
                return redirect(url_for("settings_view"))
            token = f.get("token", "").strip()
            if not cfg_id and not token:
                flash("A Git connection needs a personal access token.", "error")
                return redirect(url_for("settings_view"))
            cfg.set_config({"api_url": api_url, "repos_csv": ", ".join(repos)})
            secrets = {"token": token} if token else None
        elif kind == "image":
            cfg.set_config({
                "endpoint": f.get("endpoint", "").strip(),
                "api_version": f.get("api_version", "").strip() or "2025-04-01-preview",
                "model": f.get("model", "").strip() or "gpt-image-1",
            })
            key = f.get("api_key", "").strip()
            secrets = {"api_key": key} if key else None
        else:
            endpoints, models, keys = _pool_rows(f)
            if not endpoints:
                flash("A video connection needs at least one video resource.", "error")
                return redirect(url_for("settings_view"))
            # The stored keys line up with the stored endpoints BY POSITION and are
            # never echoed back, so they can only be kept as a set: the moment the
            # resource list changes, or one key is retyped, every key has to be
            # given again or a key would end up on the wrong resource.
            typed = [k for k in keys if k]
            known = [e.strip() for e in cfg.config.get("endpoints_csv", "").split(",")
                     if e.strip()]
            if typed and len(typed) != len(keys):
                flash("Every video resource needs its own API key. The stored keys are "
                      "replaced as a set, so typing one means typing them all.", "error")
                return redirect(url_for("settings_view"))
            if not typed and known != endpoints:
                flash("Type an API key for each video resource." if not known else
                      "The resource list changed, so the stored keys no longer line up "
                      "with it — type each resource's API key again.", "error")
                return redirect(url_for("settings_view"))
            cfg.set_config({
                "endpoints_csv": ", ".join(endpoints),
                "models_csv": ", ".join(models),
                "resolution": video_resolution(f.get("resolution")),
                "max_attempts": f.get("max_attempts", "").strip() or "0",
            })
            secrets = {"keys_csv": ", ".join(keys)} if typed else None
        # An empty secret box means "leave the stored one alone" — secrets are
        # never echoed back to the form, so blanking must not wipe them.
        store.upsert_provider_config(cfg, secrets=secrets)
        flash(f"Saved {kind} connection '{cfg.label}'.", "success")
        return redirect(url_for("settings_view"))

    @app.route("/settings/provider/<config_id>/delete", methods=["POST"])
    def delete_provider_config(config_id):
        store = get_store()
        email, _name, _anon = _identity()
        cfg = store.get_provider_config(config_id)
        if cfg is None or not llm_access.is_owned(cfg, email):
            abort(404)
        if cfg.is_env:
            flash("The deployment default cannot be deleted.", "error")
            return redirect(url_for("settings_view"))
        store.delete_provider_config(config_id)
        flash(f"{cfg.kind.title()} connection deleted.", "success")
        return redirect(url_for("settings_view"))

    @app.route("/settings/provider/<config_id>/share", methods=["POST"])
    def share_provider_config(config_id):
        store = get_store()
        email, _name, _anon = _identity()
        cfg = store.get_provider_config(config_id)
        if cfg is None and config_id in (ENV_IMAGE_ID, ENV_VIDEO_ID) and _is_site_owner():
            cfg = _ensure_env_provider_config(
                "image" if config_id == ENV_IMAGE_ID else "video")
        if cfg is None or not llm_access.is_owned(cfg, email):
            abort(404)
        f = request.form
        if cfg.is_env:
            # The deployment default is owner-managed only: never workspace-shared
            # (that would leak it to a whole silo), only people-shared.
            cfg.shared_with_workspace = False
        else:
            cfg.shared_with_workspace = f.get("shared_with_workspace") == "on"
        if _is_site_owner():
            people, bad = _share_recipients(f)
            if bad:
                flash(f"“{bad}” is not an email address, so nothing was shared with it.",
                      "error")
            cfg.set_shared_with(people)
        store.upsert_provider_config(cfg)
        flash(_sharing_message(cfg), "success")
        return redirect(url_for("settings_view"))

    return app


def _refresh_scheduler() -> None:
    """Re-sync scheduler jobs if the scheduler is actually running."""
    try:
        if scheduler.get_scheduler().running:
            scheduler.refresh_jobs()
    except Exception:  # noqa: BLE001
        pass


# How the tool picker groups and explains the registry, so a long flat list of
# 21 names reads as a handful of capabilities. Unknown tools fall into "Other",
# so registering a new one never breaks the page.
#
# The third element is the PLATFORM whose accounts a group's tools need, or "".
# A platform group is hidden unless the instruction targets that platform: the
# eleven Instagram tools on an X-only instruction are eleven decisions that
# cannot take effect, since each factory returns None for a run that doesn't
# target its platform. That "no effect either way" is also why hiding a group
# whose boxes are TICKED is safe — nothing in effect disappears, unlike the
# platform fields, which need `data-platform-keep` for exactly that reason.
TOOL_GROUPS: list[tuple[str, str, str, tuple[str, ...]]] = [
    ("Essentials", "Reading the brief and finishing the run.", "",
     ("get_context", "publish", "finish_engagement", "skip_run", "report_failure")),
    ("Continuity", "Carrying work across scheduled runs.", "",
     ("read_memory", "update_memory", "read_attachment")),
    ("Research", "Finding real, current material to post about.", "",
     ("web_search", "browse_page", "save_media", "describe_image")),
    ("Git repositories", "Reading repositories — private ones too — through the "
                         "instruction's Git connection. Read-only.", "",
     ("git_list_repos", "git_recent_commits", "git_commit", "git_compare",
      "git_read_file", "git_pull_requests")),
    ("Media", "Generating images and video.", "",
     ("generate_image", "generate_video", "plan_video", "create_video_sequence")),
    ("Instagram", "Reading the feed, comments and DMs.", "instagram",
     ("instagram_recent_posts", "instagram_save_post_images",
      "instagram_comments", "instagram_recent_comments", "instagram_reply_to_comment",
      "instagram_dms", "instagram_reply_to_dm",
      "instagram_moderate_comment", "instagram_insights",
      "instagram_publishing_limit", "instagram_profile", "instagram_mentions")),
    ("X (Twitter)", "Reading the timeline, replying and DMs. Every X call spends "
                    "pay-per-use API credits.", "twitter",
     ("x_recent_posts", "x_mentions", "x_replies", "x_reply_to_post", "x_like_post",
      "x_dms", "x_reply_to_dm", "x_post_metrics", "x_profile", "x_delete_post")),
    ("YouTube", "Reading and replying to comment threads.", "youtube",
     ("youtube_comments", "youtube_reply_to_comment")),
    ("Reddit", "Finding and replying to submissions and private messages.", "reddit",
     ("reddit_search_posts", "reddit_reply", "reddit_dms", "reddit_reply_to_dm")),
]


def _selected_tools(posted: list[str]) -> list[str]:
    """Normalize the picker's submission for storage.

    Everything ticked is stored as an EMPTY list, which means "all" — so a tool
    added to the registry later is automatically available to instructions that
    never narrowed their selection. A genuine subset is stored verbatim.

    Nothing ticked is NOT the same as everything ticked, even though both look
    like an empty list: it is stored as the always-on tools, which is what the
    agent would get anyway. Collapsing it to "all" would mean unticking every box
    silently turned every tool back on.
    """
    from ..tools.registry import ALWAYS_ON, registered_tool_names

    available = registered_tool_names()
    chosen = [name for name in available if name in set(posted or ())]
    if len(chosen) == len(available):
        return []
    return chosen or [n for n in ALWAYS_ON if n in available]


def _tool_catalog(selected: list[str]) -> list[dict]:
    """The tool picker's model: grouped names, each with its checked state.

    An empty ``selected`` means "all", which is the default and what a brand-new
    instruction gets.
    """
    from ..tools.registry import ALWAYS_ON, registered_tool_names

    available = registered_tool_names()
    chosen = set(selected or available)
    grouped, placed = [], set()
    for title, blurb, platform, names in TOOL_GROUPS:
        rows = [{"name": n, "checked": n in chosen, "always_on": n in ALWAYS_ON}
                for n in names if n in available]
        placed.update(r["name"] for r in rows)
        if rows:
            grouped.append({"title": title, "blurb": blurb, "platform": platform,
                            "tools": rows})

    leftover = [{"name": n, "checked": n in chosen, "always_on": n in ALWAYS_ON}
                for n in available if n not in placed]
    if leftover:
        grouped.append({"title": "Other", "blurb": "", "platform": "", "tools": leftover})
    return grouped


MAX_UPLOAD_BYTES = 25 * 1024 * 1024


def _attach_file(store, instruction_id: str, upload, purpose_value: str, note: str):
    """Store one uploaded file against an instruction. Returns ``(ok, message)``.

    Shared by the create form and the edit page's uploader so a file attached
    while creating an instruction goes through exactly the same extraction,
    size limit and purpose handling — the create form used to have no uploader
    at all, because an attachment needs an instruction id and there is none
    until the row is saved. It is saved first, then the file is attached.
    """
    data = upload.read()
    if not data:
        return False, f"{upload.filename} is empty."
    if len(data) > MAX_UPLOAD_BYTES:
        return False, (f"{upload.filename} is {len(data) // 1024 // 1024}MB; the limit is "
                       f"{MAX_UPLOAD_BYTES // 1024 // 1024}MB.")

    filename = secure_filename(upload.filename) or "upload"
    suffix = filename.rsplit(".", 1)[-1] if "." in filename else "bin"
    content_type = upload.mimetype or ""
    try:
        purpose = AttachmentPurpose(purpose_value or "context")
    except ValueError:
        purpose = AttachmentPurpose.context

    text, extraction_note = attachments.extract_text(data, content_type, filename)
    store.add_instruction_file(InstructionFile(
        instruction_id=instruction_id, filename=filename, content_type=content_type,
        purpose=purpose, asset_path=save_bytes(data, suffix), size_bytes=len(data),
        text=text, note=(note or "").strip() or extraction_note))
    return True, (f"Attached {filename}"
                  + (f" — {len(text):,} characters of text extracted" if text
                     else f" ({extraction_note})" if extraction_note else ""))


def _warn_about_collateral_damage(store, just_connected, platform,
                                  workspace_id: str | None = None) -> None:
    """Did connecting THIS account break the ones already connected?

    One Meta app + one Facebook user = ONE grant. Authorising again replaces it
    wholesale, so connecting a second Instagram account with only its own Page
    ticked strips ``pages_show_list`` / ``pages_read_engagement`` from the grant
    that the *earlier* accounts' page tokens were minted against. They keep
    looking connected and fail hours later with

        … must be granted before impersonating a user's page [code=190]

    on whatever run happens to come next. Checking here turns that into a warning
    on the page you are already looking at, while the dialog is still fresh in
    mind. Best-effort: never blocks or undoes the connection that just succeeded.
    """
    inspect = getattr(platform, "inspect_token", None)
    if inspect is None:
        return

    fresh = just_connected if isinstance(just_connected, list) else [just_connected]
    fresh_ids = {a.id for a in fresh}
    platform_name = fresh[0].platform

    broken = []
    for other in store.list_accounts(workspace_id=workspace_id):
        if other.platform is not platform_name or other.id in fresh_ids:
            continue
        try:
            token, _ = store.get_tokens(other.id)
            info = asyncio.run(inspect(token)) if token else {}
        except Exception as exc:  # noqa: BLE001 - a warning must never break a connect
            logging.getLogger("aismm.dashboard").warning(
                "Could not re-check %s after connecting: %s", other.handle, exc)
            continue
        if not info:
            continue
        required = set(getattr(platform, "REQUIRED_SCOPES", ()) or ())
        if info.get("type") == "USER" or not info.get("is_valid", True) or (
                required and required - set(info.get("scopes", []))):
            broken.append(other.handle or other.external_id)

    if broken:
        flash(f"⚠️ Connecting this account appears to have REVOKED page access for "
              f"{', '.join(broken)} — one Meta app can hold only one grant per Facebook "
              f"user, and authorising again replaces the previous Page selection. Reconnect "
              f"{'them' if len(broken) > 1 else 'it'} and tick EVERY Page you publish to, "
              f"not just the one you are adding.", "error")


def _norm_memory(text: str) -> str:
    return (text or "").replace("\r\n", "\n").strip()


def _save_memory_edit(store, instruction_id: str, form) -> str:
    """Write the memory box only when the operator EDITED it. Returns a warning or "".

    The box is pre-filled, so saving the form to change the note used to write
    the shown memory straight back, undoing anything a run saved meanwhile,
    position included (a rolled-back position is a reposted panel). A POST with
    no ``memory_shown`` (a script, an older page) is taken as written.
    """
    if "memory" not in form:
        return ""
    new = _norm_memory(form.get("memory", ""))
    if "memory_shown" in form and new == _norm_memory(form.get("memory_shown", "")):
        return ""
    old = store.get_state(instruction_id).memory or ""
    store.set_memory(instruction_id, new)
    from ..tools.memory_tool import _POSITION
    if new and _POSITION.search(old) and not _POSITION.search(new):
        # On 2026-12-02 a one-line hand edit with no position or date left the
        # agent to guess where to continue, and it guessed today's page.
        return ("The memory you saved has no POSITION line, so the next run has to guess "
                "where to continue. Add one like the line it replaced, e.g. "
                "'POSITION: 2026-10-07 Episode 3 panels 1 to 3 published'.")
    return ""


def _next_run_info(instruction, store) -> dict:
    """When this instruction next fires, and whether that fire will do anything.

    The scheduler's next fire time is not the same as the next POST: the
    orchestrator skips a ``live`` run whose account is in a publishing cooldown
    (``_run_one``), so showing the raw fire time promised a run that would be
    logged as "Skipping … rate-limited" a minute later. Mirrors that same rule —
    only ``live`` mode is affected, and only when EVERY target account is blocked,
    since one free account still makes the fire worth firing.
    """
    fires_at = scheduler.next_run_for(instruction.id)
    accounts = [a for a in (store.get_account(i) for i in instruction.account_ids) if a]
    # Listed whatever the publish mode, so the operator can always see (and lift)
    # a cooldown — a dry_run instruction still shares its account with live ones.
    info = {"at": fires_at, "blocked_until": None, "skipped": False,
            "cooling": [{"handle": a.handle or a.external_id, "for": cooldown.describe(a)}
                        for a in accounts if cooldown.is_active(a)],
            # Same rule as orchestrator._run_one: an instruction that keeps failing
            # for one reason is tried once a day, not every slot.
            "stuck": stuck.attention(accounts, instruction.id)}
    if fires_at and accounts and len(info["stuck"]) == len(accounts):
        probes = [s["probe_at"] for s in info["stuck"] if s["probe_at"]]
        resume_at = min(probes) if probes else None
        if resume_at and fires_at < resume_at:
            info["skipped"] = True
            info["stuck_until"] = resume_at
            info["at"] = scheduler.next_run_after(instruction.id, resume_at) or fires_at
            return info
    if not fires_at or instruction.publish_mode is not PublishMode.live or not accounts:
        return info

    deadlines = [cooldown.deadline(a) for a in accounts]
    if not all(deadlines):
        return info                      # at least one account can still publish

    blocked_until = max(deadlines)
    if fires_at > blocked_until:
        return info                      # the cooldown clears before that fire

    info["skipped"] = True
    info["blocked_until"] = blocked_until
    info["at"] = scheduler.next_run_after(instruction.id, blocked_until) or fires_at
    return info


# --- overview insights ----------------------------------------------------- #
# The overview is a real dashboard, and its charts are inline SVG computed here:
# no external chart library and no CDN, the same reason the favicon is drawn from
# a path rather than a font — nothing that varies per machine or can fail to load.
# This function does the numbers and the point geometry; the template only lays
# the SVG out. Runs are scanned from a bounded recent sample (the runs table is
# unbounded — see list_runs), which is plenty for a two-week activity chart.
_ACTIVITY_DAYS = 14
_INSIGHT_WINDOW_DAYS = 30
_RECENT_RUN_SAMPLE = 500
_PERFORMANCE_TOP = 5


def _as_utc(value):
    """A tz-aware UTC datetime — SQLite hands back naive ones, Azure ISO strings."""
    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = dt.datetime.fromisoformat(value)
        except ValueError:
            return None
    return value if value.tzinfo else value.replace(tzinfo=dt.timezone.utc)


def _sparkline(values, *, width=720, height=180, pad_x=6, pad_y=16):
    """An area-line chart as SVG geometry (polyline points + a closed area path).

    Returns everything the template needs to render it responsively; a flat/empty
    series still produces a valid baseline so the chart never breaks.
    """
    n = len(values)
    top = max(values) if values else 0
    top = top or 1
    inner_w = width - 2 * pad_x
    inner_h = height - 2 * pad_y
    step = inner_w / max(n - 1, 1)
    pts = []
    for i, value in enumerate(values):
        x = pad_x + (i * step if n > 1 else inner_w / 2)
        y = pad_y + inner_h * (1 - value / top)
        pts.append((round(x, 1), round(y, 1)))
    baseline = height - pad_y
    line = " ".join(f"{x},{y}" for x, y in pts)
    area = ""
    if pts:
        area = (f"M{pts[0][0]},{baseline} "
                + " ".join(f"L{x},{y}" for x, y in pts)
                + f" L{pts[-1][0]},{baseline} Z")
    dots = [{"x": x, "y": y, "value": v} for (x, y), v in zip(pts, values)]
    return {"width": width, "height": height, "line": line, "area": area,
            "dots": dots, "max": top, "baseline": baseline}


def _overview_insights(store, scope) -> dict:
    now = dt.datetime.now(dt.timezone.utc)
    accounts = store.list_accounts(workspace_id=scope)
    instructions = store.list_instructions(workspace_id=scope)
    pending = store.list_staged(pending_only=True, workspace_id=scope)
    runs, _total = store.run_summaries(limit=_RECENT_RUN_SAMPLE, workspace_id=scope,
                                       sort="created_at", descending=True)

    # Per-day activity for the last fortnight, and per-status totals for the month.
    today = now.date()
    days = [today - dt.timedelta(days=offset)
            for offset in range(_ACTIVITY_DAYS - 1, -1, -1)]
    per_day = {day: 0 for day in days}
    window_start = now - dt.timedelta(days=_INSIGHT_WINDOW_DAYS)
    totals = {"published": 0, "staged": 0, "skipped": 0, "failed": 0}
    for run in runs:
        created = _as_utc(run.created_at)
        if created is None:
            continue
        day = created.date()
        if day in per_day:
            per_day[day] += 1
        status = run.status.value if hasattr(run.status, "value") else str(run.status)
        if created >= window_start and status in totals:
            totals[status] += 1

    daily = [{"count": per_day[day],
              "weekday": day.strftime("%a"),
              "date": day.strftime("%b %-d")} for day in days]
    spark = _sparkline([d["count"] for d in daily])

    # Outcome mix over the window, as a stacked bar (label, count, colour token).
    outcome_total = sum(totals.values())
    outcomes = [
        {"label": "Published", "count": totals["published"], "tone": "ok"},
        {"label": "Staged", "count": totals["staged"], "tone": "accent"},
        {"label": "Skipped", "count": totals["skipped"], "tone": "muted"},
        {"label": "Failed", "count": totals["failed"], "tone": "danger"},
    ]

    # Accounts by platform (icons + a mini bar in the template).
    platform_counts: dict[str, int] = {}
    for account in accounts:
        platform_counts[account.platform.value] = \
            platform_counts.get(account.platform.value, 0) + 1
    platforms = [{"name": name, "count": count}
                 for name, count in sorted(platform_counts.items(),
                                           key=lambda kv: (-kv[1], kv[0]))]

    # Recent activity: the last handful of runs, resolved to names for display.
    instr_by_id = {i.id: i for i in instructions}
    acct_by_id = {a.id: a for a in accounts}
    recent = [{"run": run,
               "instruction": instr_by_id.get(run.instruction_id),
               "account": acct_by_id.get(run.account_id)}
              for run in runs[:6]]

    # Performance: the feedback loop made visible. The daily metrics sweep
    # (orchestrator.refresh_metrics) records likes/views/comments on each live
    # post; those numbers otherwise only appear per-run on /runs. Here they're
    # summed across the window and the best posts surfaced, so the whole account's
    # reach reads at a glance. Only countable integers are summed — a ratio
    # (upvote_ratio) or a bool can't be added up, so it's left to the per-post pills.
    published_runs = store.published_run_summaries(since=window_start, workspace_id=scope)
    perf_totals: dict[str, int] = {}
    scored: list[tuple[int, "object"]] = []
    for run in published_runs:
        metrics = run.metrics
        if not metrics:
            continue
        score = 0
        for key, value in metrics.items():
            if isinstance(value, bool) or not isinstance(value, int):
                continue
            perf_totals[key] = perf_totals.get(key, 0) + value
            score += value
        scored.append((score, run))
    scored.sort(key=lambda item: item[0], reverse=True)
    perf_top = [{"run": run,
                 "instruction": instr_by_id.get(run.instruction_id),
                 "account": acct_by_id.get(run.account_id),
                 "pills": _format_metrics(run.metrics)}
                for score, run in scored[:_PERFORMANCE_TOP] if score > 0]
    performance = {
        "pills": _format_metrics(perf_totals),
        "posts_measured": len(scored),
        "top": perf_top,
    }

    # What fires next, soonest first (only enabled, scheduled instructions).
    upcoming = []
    for instruction in instructions:
        if not instruction.enabled or not (instruction.schedule or "").strip():
            continue
        info = _next_run_info(instruction, store)
        fires_at = _as_utc(info.get("at"))
        if fires_at:
            upcoming.append({"instruction": instruction, "at": fires_at, "info": info})
    upcoming.sort(key=lambda item: item["at"])
    upcoming = upcoming[:5]

    published = totals["published"]
    failed = totals["failed"]
    decided = published + failed
    return {
        "accounts": accounts,
        "instructions": instructions,
        "pending": pending,
        "has_accounts": bool(accounts),
        "has_activity": any(d["count"] for d in daily) or bool(runs),
        "enabled_instructions": sum(1 for i in instructions if i.enabled),
        "daily": daily,
        "spark": spark,
        "outcomes": outcomes,
        "outcome_total": outcome_total,
        "platforms": platforms,
        "performance": performance,
        "recent": recent,
        "upcoming": upcoming,
        "totals": totals,
        "published_window": published,
        "runs_week": sum(d["count"] for d in daily[-7:]),
        "success_rate": round(100 * published / decided) if decided else None,
        "window_days": _INSIGHT_WINDOW_DAYS,
        "activity_days": _ACTIVITY_DAYS,
    }


def _parse_datetime_local(value: str) -> dt.datetime | None:
    """Parse an ``<input type="datetime-local">`` value as UTC.

    The value has no timezone ("2026-08-05T09:00") — schedules are documented as
    UTC throughout, so it's read as UTC rather than the browser's local zone. An
    empty or unparseable value clears the field (interval schedules then anchor to
    ``created_at`` instead — see aismm/schedules.py).
    """
    text = (value or "").strip()
    if not text:
        return None
    try:
        parsed = dt.datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed.replace(tzinfo=dt.timezone.utc) if parsed.tzinfo is None else parsed
