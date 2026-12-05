"""The standby side: pull the log, apply it, stay promotable.

**Standbys pull; the active root never pushes.** Three reasons, and all
three matter:

  * It keeps exactly one writer. A pushing root would be reaching into a
    replica's state, and the moment two processes can write a replica's
    log the single-writer property is a convention rather than a fact.
  * A standby measures its own lag honestly. Being told your lag by the
    host you might have to replace is the wrong direction for that
    information.
  * The standby initiates the connection, which is the direction that
    survives a firewall between buildings.

Catching up has two paths and the choice between them is not a
heuristic. A standby whose position is still in the active root's log
follows the log. One whose position predates `firstAvailableIndex` —
because the root compacted past it — **must** take a snapshot; the
entries it wants no longer exist, and reading around the gap would
produce a state that never existed anywhere.

A 409 from `GET /v1/control/log` is exactly that signal, and the
follower's response is to re-snapshot rather than to retry, because
retrying a request for entries that were deleted is a loop.

This runs as a background task with no timer-driven decisions in it.
Nothing here promotes anything: falling behind, losing contact and the
active root vanishing all produce the same behaviour — keep trying, keep
reporting. **Promotion is an operator act**, and a follower that could
promote itself would be the automatic failover the design refuses,
because automatic promotion without quorum is the definition of
split-brain.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import inspect
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import httpx

from . import __version__, tokens
from ._http import _is_loopback, internal_client, machine_route
from .applied import LOG_VERSION, OP_CHANGE_PASSPHRASE, ApplyError
from .state_machine import StateMachine

log = logging.getLogger(__name__)

# One page per pull. Large enough that a standby that was offline for a
# while catches up in a few round trips, small enough that a single
# response is not a surprise on a slow link between buildings.
PAGE_LIMIT = 500

#: A token with less than this left is traded again before it is sent.
TOKEN_REFRESH_MARGIN_SECONDS = 120

#: Row 4: a copy that differs from the root's is replaced at most this often.
#: A copy that still differs after a fresh snapshot says so (`matches`)
#: instead of taking one every two seconds.
RESNAPSHOT_EVERY_SECONDS = 600.0

#: Row 4: after a snapshot that failed, or did not help, the next is taken no
#: sooner than this.
SNAPSHOT_RETRY_SECONDS = 30.0

#: Row 4: the headers a standby and the root say their versions and the
#: copy's digest in (`control.yaml`, `readLog`).
VERSION_HEADER = "Eugene-Plexus-Version"
COPY_DIGEST_HEADER = "Eugene-Plexus-Copy-Digest"
#: Row 5: the log version this standby applies (`applied.LOG_VERSION`).
LOG_VERSION_HEADER = "Eugene-Plexus-Log-Version"
#: control#11: detached Ed25519 signature over the canonical snapshot bytes,
#: signed by the active root's identity key (`controlPublicKey`).
SNAPSHOT_SIGNATURE_HEADER = "Eugene-Plexus-Snapshot-Signature"
_SNAPSHOT_SIGNATURE_DOMAIN = b"eugene-plexus-snapshot-v1\n"


def _snapshot_digest(document: bytes) -> bytes:
    return _SNAPSHOT_SIGNATURE_DOMAIN + hashlib.sha256(document).digest()


def sign_snapshot(control_private_key: str, document: bytes) -> str:
    """Detached Ed25519 signature over canonical snapshot bytes, base64."""
    private = tokens.load_private(control_private_key)
    return base64.b64encode(private.sign(_snapshot_digest(document))).decode("ascii")


def verify_snapshot_signature(control_public_key: str, document: bytes, signature: str) -> bool:
    """True iff `signature` is a valid Ed25519 signature by `control_public_key`
    over `document`."""
    try:
        raw_sig = base64.b64decode(signature.strip(), validate=True)
        public = tokens.load_public(control_public_key)
        public.verify(raw_sig, _snapshot_digest(document))
    except Exception:
        return False
    return True


def _transport_is_authenticated(url: str) -> bool:
    """Whether `url` reaches the active root over TLS (HTTPS or a pinned
    machine-port route) or local loopback (control#11)."""
    try:
        parsed = httpx.URL(url)
    except (httpx.InvalidURL, ValueError, TypeError):
        return False
    if parsed.scheme == "https":
        return True
    if parsed.scheme != "http":
        return False
    if _is_loopback(parsed.host):
        return True
    return machine_route(url) is not None


def _require_authenticated_transport(url: str) -> None:
    """Refuse plain-HTTP replication to a non-loopback host without pinned TLS."""
    if _transport_is_authenticated(url):
        return
    raise ReplicationRefused(
        f"refusing plain-HTTP replication from non-loopback address {url} without "
        "pinned TLS: use an https:// active URL or pin the active root's machine "
        "port in this machine's table"
    )


class ReplicationRefused(Exception):
    """The active root, or this machine's agent, refused the standby: the
    message is theirs, so the status names the observed cause."""


class StandbyToken:
    """The standby's credential (warm-standby.md SB2, SB3).

    It holds the token its agent spawned it with, `sub: standby` and good
    on this machine alone, and trades it at that agent's
    `POST /v1/auth/service-token` for a 15-minute token addressed to
    `control`, which the active root's replication routes accept while
    this node holds the standby grant. Traded again before it runs out.
    The agent mints only what the bundle grants this node, so a node
    that lost the grant gets a refusal here, said in the agent's words.
    """

    def __init__(
        self, *, agent_url: str, spawn_token: str, client: httpx.AsyncClient | None = None
    ) -> None:
        self._agent_url = agent_url.rstrip("/")
        self._spawn_token = spawn_token
        self._client = client or internal_client()
        self._token: str | None = None
        self._expires = 0.0

    async def __call__(self) -> str:
        if self._token is not None and self._expires - time.time() > TOKEN_REFRESH_MARGIN_SECONDS:
            return self._token
        response = await self._client.post(
            f"{self._agent_url}/v1/auth/service-token",
            json={"audience": tokens.RECIPIENT_CONTROL},
            headers={"Authorization": f"Bearer {self._spawn_token}"},
            timeout=10.0,
        )
        if response.status_code != 200:
            raise ReplicationRefused(
                f"this machine's agent gave the standby no token "
                f"({response.status_code}): {_problem_text(response)}"
            )
        body = response.json()
        self._token = str(body["token"])
        self._expires = datetime.fromisoformat(str(body["expiresAt"])).timestamp()
        return self._token

    async def aclose(self) -> None:
        await self._client.aclose()


def _problem_text(response: httpx.Response) -> str:
    """The detail a refusal carries, or its reason phrase."""
    try:
        body = response.json()
    except ValueError:
        return response.reason_phrase or "no reason given"
    if isinstance(body, dict):
        detail = body.get("detail")
        if isinstance(detail, str) and detail:
            return detail
        if isinstance(detail, dict) and isinstance(detail.get("detail"), str):
            return str(detail["detail"])
    return response.reason_phrase or "no reason given"


def _refused(response: httpx.Response, what: str) -> None:
    """Raise the active root's own words when it refuses the standby."""
    if response.status_code in (401, 403):
        raise ReplicationRefused(
            f"the active root refused this standby's {what} "
            f"({response.status_code}): {_problem_text(response)}"
        )


@dataclass
class FollowerStatus:
    """What the standby knows about its own position and its last
    contact. An observation, so it never enters applied state."""

    active_url: str | None = None
    reachable: bool = False
    last_contact_at: str | None = None
    active_applied_index: int | None = None
    local_index: int = 0
    last_error: str | None = None
    matches: bool | None = None
    """Row 4: whether this copy was the root's, byte for byte, at the last
    pull made at the root's index on the root's version. None until one
    was."""

    @property
    def lag_entries(self) -> int | None:
        """How far behind, in entries rather than seconds.

        Entries are what would be lost on a promotion; seconds are not.
        An operator deciding whether to promote needs the first number,
        and `GET /v1/control/status` is where they read it — before a
        failure rather than during one.
        """
        if self.active_applied_index is None:
            return None
        return max(0, self.active_applied_index - self.local_index)


class Follower:
    """Pulls from the active root until told to stop.

    Owns no state of its own beyond its status: the machine applies,
    the machine persists, and this only decides what to ask for next.
    """

    def __init__(
        self,
        machine: StateMachine,
        *,
        active_url: str | None,
        interval_seconds: float,
        token_provider: object | None = None,
        on_passphrase_changed: Callable[[str], None] | None = None,
        before_passphrase_change: Callable[[str], None] | None = None,
    ) -> None:
        self._machine = machine
        self._interval = interval_seconds
        #: Row 5: told the old salt when this copy takes a passphrase change,
        #: from an entry or a snapshot.
        self._on_passphrase_changed = on_passphrase_changed
        #: Row 5: told the salt in effect just before this copy takes a
        #: passphrase change, so a kill between taking it and the cleanup
        #: after it is finished at the next start.
        self._before_passphrase_change = before_passphrase_change
        # See `_http`: shared SSL context, and no proxy between a
        # standby and the active root.
        self._client = internal_client()
        self._token_provider = token_provider
        self._task: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()
        self.status = FollowerStatus(active_url=active_url)
        #: When this copy last replaced itself because it differed (row 4).
        self._resnapshot_at: float | None = None
        #: No snapshot before this (`perf_counter`), after one that failed
        #: or did not help (row 4).
        self._snapshot_after = 0.0

    # ----- lifecycle --------------------------------------------------

    def start(self) -> None:
        if self.status.active_url is None:
            log.warning(
                "this control root is a standby but EUGENE_PLEXUS_CONTROL_ACTIVE_URL is "
                "unset, so it has nothing to replicate from. It will stay at index %d and "
                "must not be promoted.",
                self._machine.state.index,
            )
            return
        self._task = asyncio.create_task(self._run(), name="control-follower")

    @property
    def running(self) -> bool:
        """Whether the pull loop is running now."""
        return self._task is not None and not self._task.done()

    async def pause(self) -> None:
        """Stop pulling and wait until the loop has ended, but keep the
        clients, so `resume` can carry on. A promotion pauses before it
        writes and resumes when it fails (control#16).

        Returns only with no loop running: a loop that a `resume` started
        while this waited is ended too, and a task is forgotten only if it
        is still the one this ended."""
        while self._task is not None:
            task = self._task
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
            if self._task is task:
                self._task = None

    def resume(self) -> None:
        """Pull again after `pause`. Nothing to do while a loop runs, after
        `stop`, or with no active root to follow."""
        if self.running or self._stop.is_set() or self.status.active_url is None:
            return
        self._task = asyncio.create_task(self._run(), name="control-follower")

    async def stop(self) -> None:
        self._stop.set()
        await self.pause()
        await self._client.aclose()
        closer = getattr(self._token_provider, "aclose", None)
        if closer is not None:
            await closer()

    # ----- the loop ---------------------------------------------------

    async def _run(self) -> None:
        while not self._stop.is_set():
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # Never let the loop die. A standby that stopped
                # replicating but kept answering /healthz would be the
                # worst possible failure here: it looks like insurance
                # and is not.
                self.status.reachable = False
                self.status.last_error = f"{type(exc).__name__}: {exc}"
                log.warning("replication tick failed: %s", self.status.last_error)
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self._interval)
            except TimeoutError:
                continue

    async def tick(self) -> None:
        """One pull. Separated from the loop so tests drive it directly.

        Applies whatever arrives, one entry at a time, through the
        machine — which persists each before committing it, so a standby
        killed mid-catch-up restarts from a state that matches what it
        had durably accepted.

        Row 5: a pull that changed the install's salt took a passphrase
        change, and `on_passphrase_changed` hears the old one.
        """
        before = self._machine.state.identity.salt
        try:
            await self._pull()
            # Row 5: copies a passphrase change left on disk, tried again.
            self._machine.compact_pending()
        finally:
            after = self._machine.state.identity.salt
            if (
                before is not None
                and after is not None
                and after != before
                and self._on_passphrase_changed is not None
            ):
                self._on_passphrase_changed(before)

    def _before_change(self, salt: str | None) -> None:
        if salt is not None and self._before_passphrase_change is not None:
            self._before_passphrase_change(salt)

    async def _pull(self) -> None:
        url = self.status.active_url
        if url is None:
            return

        # A standby that has never replicated starts with a snapshot,
        # not with the log. This is not an optimization — the install
        # identity (salt, verifier, the sealed keys) is established
        # *before* index 1 and is therefore in no log entry at all, so a
        # standby that only tailed the log would catch up to the right
        # index holding none of the material a promotion needs. It would
        # look perfectly healthy and be unpromotable, which is the exact
        # failure this component exists to prevent.
        if self._machine.state.identity.salt is None:
            log.info("standby has no install identity yet; bootstrapping from a snapshot")
            if not await self._install_snapshot(url, recovering=True):
                return
            if self._machine.state.identity.salt is None:
                # The root has no identity to give (not initialized): ask
                # again only after a while, not on every pull.
                self._snapshot_after = time.perf_counter() + SNAPSHOT_RETRY_SECONDS
                return

        after = self._machine.state.index
        try:
            page, root_version = await self._get_page(url, after)
        except _Compacted:
            log.info(
                "standby at index %d fell behind the active root's compaction; "
                "re-snapshotting rather than reading around the gap",
                after,
            )
            await self._install_snapshot(url, recovering=False)
            return

        self.status.reachable = True
        self.status.last_contact_at = datetime.now(UTC).isoformat()
        self.status.last_error = None
        reported = page.get("appliedIndex")
        if isinstance(reported, int):
            self.status.active_applied_index = reported

        entries = page.get("entries") or []
        if any(isinstance(e, dict) and e.get("op") == OP_CHANGE_PASSPHRASE for e in entries):
            self._before_change(self._machine.state.identity.salt)
        applied = 0
        for entry in entries:
            try:
                self._machine.accept_replicated(entry)
            except ApplyError as exc:
                # An entry that will not apply is fatal for this
                # replica. Re-snapshot; never skip. Skipping is how two
                # roots end up disagreeing while both report healthy.
                log.error("rejecting replicated entry: %s", exc)
                self.status.last_error = str(exc)
                await self._install_snapshot(url, recovering=True)
                return
            applied += 1

        self.status.local_index = self._machine.state.index
        if applied:
            log.debug(
                "applied %d replicated entr(ies), now at %d",
                applied,
                self._machine.state.index,
            )
        await self._compare(url, page, root_version)

    async def _compare(self, url: str, page: dict[str, Any], root_version: str | None) -> None:
        """Row 4 (LT-OLDSB): is this copy the root's, byte for byte?

        Only when caught up (this copy is at the page's `appliedIndex`) and
        on the root's own version: two versions may write one state in
        different bytes, and comparing them would replace the copy at every
        rolling update. A copy that differs is replaced by a fresh snapshot,
        at most once in `RESNAPSHOT_EVERY_SECONDS`; one that still differs
        after that says so (`matches`), and the root hears it from the
        digest this copy sends on its next pull."""
        digest = page.get("appliedDigest")
        index, own = self._machine.applied_digest()
        if (
            not isinstance(digest, str)
            or root_version != __version__
            or page.get("appliedIndex") != index
        ):
            return
        if own == digest:
            self.status.matches = True
            return
        now = time.perf_counter()
        if self._resnapshot_at is not None and now - self._resnapshot_at < RESNAPSHOT_EVERY_SECONDS:
            self.status.matches = False
            return
        if not self._snapshot_due():
            return
        log.warning("this copy differs from the root at index %d; taking a fresh snapshot", index)
        # The 10 minutes start only once a snapshot was taken (re-review): a
        # failed one is retried after `SNAPSHOT_RETRY_SECONDS`.
        if await self._install_snapshot(url, recovering=False):
            self._resnapshot_at = now

    async def _get_page(self, url: str, after: int) -> tuple[dict[str, Any], str | None]:
        """A log page, and the root's version from its header."""
        _require_authenticated_transport(url)
        _, own = self._machine.applied_digest()
        response = await self._client.get(
            f"{url.rstrip('/')}/v1/control/log",
            params={"after": after, "limit": PAGE_LIMIT},
            headers={**await self._headers(), COPY_DIGEST_HEADER: own},
            timeout=max(5.0, self._interval * 2),
        )
        if response.status_code == 409:
            raise _Compacted()
        _refused(response, "log read")
        response.raise_for_status()
        body = response.json()
        if not isinstance(body, dict):
            raise ValueError("malformed log page")
        return body, response.headers.get(VERSION_HEADER)

    def _snapshot_due(self) -> bool:
        """Whether a snapshot may be taken now (row 4): not within
        `SNAPSHOT_RETRY_SECONDS` of one that failed, or of one taken to
        recover from an entry that would not apply. Says so when not."""
        left = self._snapshot_after - time.perf_counter()
        if left <= 0:
            return True
        self.status.last_error = (
            f"{self.status.last_error or 'the last snapshot did not help'}; "
            f"the next snapshot is taken in {left:.0f} s"
        )
        return False

    async def _install_snapshot(self, url: str, *, recovering: bool) -> bool:
        """Take the root's snapshot, unless one failed lately. Returns
        whether it was taken. A snapshot that fails, or one taken to
        recover from an entry that would not apply (`recovering`), holds
        the next one off for `SNAPSHOT_RETRY_SECONDS`: a root that keeps
        sending what cannot be used is not asked again on every pull."""
        if not self._snapshot_due():
            return False
        try:
            _require_authenticated_transport(url)
            response = await self._client.get(
                f"{url.rstrip('/')}/v1/control/snapshot",
                headers=await self._headers(),
                timeout=max(10.0, self._interval * 4),
            )
            _refused(response, "snapshot read")
            response.raise_for_status()
            raw_bytes = response.content
            document = response.json()
            if not isinstance(document, dict):
                raise ValueError("malformed snapshot")
            signature = response.headers.get(SNAPSHOT_SIGNATURE_HEADER)
            if signature is not None:
                held_key = self._machine.state.identity.controlPublicKey
                doc_key = (
                    document.get("controlPublicKey")
                    if isinstance(document.get("controlPublicKey"), str)
                    else None
                )
                expected_key = held_key or doc_key
                if expected_key is None or not verify_snapshot_signature(
                    expected_key, raw_bytes, signature
                ):
                    raise ApplyError(
                        "refusing snapshot: signature did not verify against this install's "
                        "identity key"
                    )
            offered = document.get("salt")
            if isinstance(offered, str) and offered != self._machine.state.identity.salt:
                self._before_change(self._machine.state.identity.salt)
            self._machine.install_snapshot(document)
        except BaseException:
            self._snapshot_after = time.perf_counter() + SNAPSHOT_RETRY_SECONDS
            raise
        if recovering:
            self._snapshot_after = time.perf_counter() + SNAPSHOT_RETRY_SECONDS
        self.status.local_index = self._machine.state.index
        self.status.reachable = True
        self.status.last_contact_at = datetime.now(UTC).isoformat()
        return True

    async def _headers(self) -> dict[str, str]:
        provider = self._token_provider
        token = provider() if callable(provider) else None
        if inspect.isawaitable(token):
            token = await token
        # Row 4: the root records the version this standby runs; row 5, the
        # log version it applies (every build says the same `__version__`).
        headers = {VERSION_HEADER: __version__, LOG_VERSION_HEADER: str(LOG_VERSION)}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers


class _Compacted(Exception):
    """The entries this standby wants have been compacted away."""
