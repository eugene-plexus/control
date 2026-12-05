"""This root's own state: status, log, snapshot, promote, rotate.

The replication surface. §5 of the M5 design said standbys pull; these
two endpoints are what they pull through, and the direction is
deliberate — it keeps one writer, lets a standby measure its own lag
honestly, and puts the connection in the direction that survives a
firewall between buildings.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, Query, Request, Response, status

from .. import __version__, machine_list, root_tls, security, tokens, trust
from .._generated.models import (
    ControlStatus,
    LogPage,
    NodeRole,
    PromoteRequest,
    Reason,
    SignedMachineList,
    SignedRootTls,
    SignedTrustBundle,
    Snapshot,
    StandbyStatus,
    TrustChange,
)
from ..applied import OP_ROTATE_SIGNING_KEY, standby_node
from ..auth_state import AuthState
from ..dependencies import (
    problem,
    require_authorized,
    require_operator,
    require_replica,
    verify_with_view,
    via_public_sites,
)
from ..replication import SNAPSHOT_SIGNATURE_HEADER, FollowerStatus, sign_snapshot
from ..state_machine import AlreadyActive, StateMachine

log = logging.getLogger(__name__)

router = APIRouter(tags=["control"])


@router.get(
    "/v1/control/status",
    response_model=ControlStatus,
    dependencies=[Depends(require_authorized)],
)
async def control_status(request: Request) -> ControlStatus:
    """The one call that answers "is failover safe right now".

    A standby whose `appliedIndex` trails the active root's cannot be
    promoted without losing whatever it has not applied, and this is
    where an operator sees that **before** deciding rather than after.

    Readable by a session and by a member node's `agent` or `gateway`
    service token: an agent needs the current epoch.
    """
    machine: StateMachine = request.app.state.machine
    state = machine.state
    follower = getattr(request.app.state, "follower", None)

    standbys: list[StandbyStatus] | None = None
    if machine.is_active:
        standbys = _standby_statuses(request)

    return ControlStatus(
        role=NodeRole(machine.role),
        epoch=state.epoch,
        appliedIndex=state.index,
        firstAvailableIndex=machine.first_available_index(),
        standbys=standbys,
        activeUrl=(follower.status.active_url if follower is not None else None),
        initialized=state.identity.salt is not None,
    )


@router.get(
    "/v1/control/log",
    response_model=None,
    responses={200: {"model": LogPage}, 409: {"description": "Entries compacted"}},
)
async def read_log(
    request: Request,
    after: int = Query(..., ge=0, description="Entries with index strictly greater than this."),
    limit: int = Query(100, ge=1, le=1000),
    claims: tokens.Claims = Depends(require_replica),
) -> Response:
    """Pull entries after an index. Gapless, oldest first.

    Returns **409** when `after` predates `firstAvailableIndex` — the
    entries were compacted away and the caller must take a snapshot
    instead. That is a distinct answer from an empty page on purpose: an
    empty page means "you are current", and conflating the two would
    have a standby that fell behind compaction sit there believing it
    was up to date.

    **Entries are transmitted verbatim**, not re-serialized through
    `LogPage`. See `read_snapshot` for why; the short version is that a
    round trip through the response model rewrites values in ways that
    are semantically identical and byte-different, and a replica must
    hold what the writer wrote.

    **An operator session or the standby's own token**: the entries
    include the ones that wrote the install's key material, so this is
    the same door as the snapshot and takes the same credentials. The
    standby's `after` is the index it has applied, which is how this
    root knows its lag (warm-standby.md SB4).
    """
    machine: StateMachine = request.app.state.machine
    # One read of the state for the index and its digest, so the page
    # never pairs one index with another state's digest (row 4).
    applied, digest = machine.applied_digest()
    _heard_from_standby(request, claims, after, root=(applied, digest))
    first_available = machine.first_available_index()

    if after < applied and after + 1 < first_available:
        raise problem(
            status.HTTP_409_CONFLICT,
            "Entries compacted",
            f"Entries after index {after} are no longer in the log; the oldest available "
            f"is {first_available}. Take GET /v1/control/snapshot instead — reading around "
            "a gap would produce a state that never existed anywhere.",
        )

    page = {
        "entries": machine.read_page(after, limit),
        "appliedIndex": applied,
        "firstAvailableIndex": first_available,
        "appliedDigest": digest,
    }
    return Response(
        content=json.dumps(page, sort_keys=True, separators=(",", ":"), ensure_ascii=False),
        media_type="application/json",
        headers={VERSION_HEADER: __version__},
    )


@router.get(
    "/v1/control/snapshot",
    response_model=None,
    responses={200: {"model": Snapshot}},
)
async def read_snapshot(
    request: Request, claims: tokens.Claims = Depends(require_replica)
) -> Response:
    """Applied state as of one index, for bootstrapping a standby.

    Carries the replication set: topology, the node registry, config,
    and the sealed key material. Not the passphrase — that exists only
    in the operator's head — and not per-component secrets, which are
    sealed on the hosts that read them and never travel here.

    **The bytes sent are the bytes compared.** This returns
    `canonical_bytes(state)` verbatim rather than validating it through
    the `Snapshot` response model, and that is deliberate rather than
    lazy: Pydantic normalizes on the way out — `http://host:8079` gains
    a trailing slash, `+00:00` becomes `Z` — so a standby bootstrapped
    through the model would differ from the active root in bytes while
    agreeing in meaning. That is precisely the difference the
    replay-equivalence test exists to catch, and it would arrive as a
    false positive from the transport rather than a true one from the
    logic.

    The contract is still honored and still checked:
    `tests/test_contract_shape.py` asserts this document validates
    against `Snapshot`, which is the assertion that actually matters —
    conformance without letting the serializer rewrite the payload.

    **An operator session or the standby's own token**
    (`require_replica`), which is narrower than every other read here
    and deliberately so. What this returns includes `sealedSigningKey`,
    `salt` and `passphraseVerifier`, so any other holder gains an
    offline attack on the operator's passphrase.
    """
    machine: StateMachine = request.app.state.machine
    document = machine.canonical()
    _heard_from_standby(request, claims, machine.state.index)
    headers: dict[str, str] = {}
    control_private_key = request.app.state.auth_state.control_private_key
    if control_private_key is not None:
        headers[SNAPSHOT_SIGNATURE_HEADER] = sign_snapshot(control_private_key, document)
    return Response(content=document, media_type="application/json", headers=headers)


@router.post(
    "/v1/control/promote",
    response_model=ControlStatus,
    dependencies=[Depends(require_operator)],
)
async def promote(request: Request, body: PromoteRequest) -> ControlStatus:
    """Promote this standby to active. Called **on the standby**.

    The passphrase is required, and that requirement is what resolves
    "does the master key cross a host boundary" in the good direction: a
    standby holds the salt and the verifier but not the key, and
    promotion being manual means the operator is present at the one
    moment it is needed.

    **Refusing to promote is a valid outcome.** A standby that trails
    the active root reports the gap and returns 409, because silently
    promoting a stale root is how an install loses its node registry. So
    does one that cannot say how far behind it is: until its first pull
    since it started (the usual case when the active root died and this
    standby restarted), an unknown lag is not a lag of zero.
    `force` exists for the operator who has decided that losing the tail
    beats staying down — an explicit choice with a name, not a silent
    default.
    """
    # One promotion at a time on one standby: two at once would each pause
    # and resume the follower, and the second would decide on a state the
    # first was changing. The second waits, then finds this root active or
    # the follower as the first left it.
    lock = getattr(request.app.state, "promote_lock", None)
    if lock is None:
        lock = request.app.state.promote_lock = asyncio.Lock()
    async with lock:
        return await _promote(request, body)


async def _promote(request: Request, body: PromoteRequest) -> ControlStatus:
    machine: StateMachine = request.app.state.machine
    auth: AuthState = request.app.state.auth_state
    follower = getattr(request.app.state, "follower", None)
    identity = machine.state.identity

    if machine.is_active:
        raise problem(
            status.HTTP_409_CONFLICT,
            "Already active",
            "This control root is already the active one. Promotion is for a standby.",
        )

    if identity.passphraseVerifier is None:
        raise problem(
            status.HTTP_409_CONFLICT,
            "Nothing replicated",
            "This standby holds no passphrase verifier, which means it has never "
            "successfully replicated from an active root. A standby that cannot prove "
            "its state is worse than no standby — check EUGENE_PLEXUS_CONTROL_ACTIVE_URL "
            "and GET /v1/control/status before promoting.",
        )

    passphrase = body.passphrase.get_secret_value()
    if not security.verify_passphrase(passphrase, identity.passphraseVerifier):
        raise problem(
            status.HTTP_401_UNAUTHORIZED,
            "Wrong passphrase",
            "Passphrase did not match the replicated verifier.",
        )

    reading: FollowerStatus | None = follower.status if follower is not None else None
    lag = reading.lag_entries if reading is not None else None
    if lag is None and not body.force:
        raise problem(
            status.HTTP_409_CONFLICT,
            "How far behind is unknown",
            _unknown_lag_detail(reading, machine.state.index),
        )
    if lag and not body.force:
        raise problem(
            status.HTTP_409_CONFLICT,
            "Standby is behind",
            f"This standby is {lag} entr{'y' if lag == 1 else 'ies'} behind the active "
            f"root (applied {machine.state.index}, active reported "
            f"{follower.status.active_applied_index if follower else 'unknown'}). "
            "Promoting now loses the difference. Re-run with force=true if that is the "
            "trade you want.",
        )

    # Pause replicating before writing: a root that still pulled from its
    # predecessor would accept entries it did not assign, and the single
    # writer would be gone. Paused, not stopped: the unseal and the
    # promote entry below can fail, and a standby that failed to promote
    # must go on following, or it is insurance that is no longer there.
    # The unseal stays inside the pause because a pull could take a
    # passphrase change between it and the promote entry.
    if follower is not None:
        await follower.pause()

    from .auth import unseal_into

    node_name = getattr(request.app.state, "node_name", None)
    replaced = machine.state.epoch
    try:
        unseal_into(auth, machine, passphrase)
        machine.promote(node=node_name)
    except AlreadyActive as exc:
        # Another promotion won; it stops the follower.
        raise problem(
            status.HTTP_409_CONFLICT, "Already active", "This control root is already active."
        ) from exc
    except BaseException as exc:
        # `promote` puts the role back unless its entry is committed, and a
        # snapshot failing after the commit does not raise. Active here means
        # the entry is in the log and something else stopped the request:
        # this root never follows again.
        if machine.is_active:
            if follower is not None:
                await _stop_follower(request, follower)
            raise
        if follower is not None:
            follower.resume()
        if isinstance(exc, OSError):
            raise problem(
                status.HTTP_500_INTERNAL_SERVER_ERROR,
                "Promotion not written",
                f"This standby could not write its promotion ({exc}). It is still a standby "
                "and follows the active root again.",
            ) from exc
        raise
    if follower is not None:
        await _stop_follower(request, follower)

    # Row 4: this root's own machine table from its own records, before
    # anything is pushed, so the pushes and every poll after go over TLS to
    # the keys this copy holds for each node.
    machine_list.install_table(machine.state, node_name)

    # Announce the epoch: a trust bundle at the new epoch, signed with the
    # identity key promotion deliberately preserved (`sealedControlKey`).
    # Agents record it and refuse the old root's lower one. Then where this
    # root is (row 4): its machine list, the pair to each machine on its own.
    # Best-effort; a node that is down takes both when it next pulls, or
    # from the poll this copy now runs.
    trust.mark_token_epochs(request.app, epoch=replaced)
    bundle = request.app.state.trust.sign(machine.state, auth)
    if bundle is None:
        log.warning(
            "promoted without the control identity key in memory; nodes will learn epoch %d "
            "when this root is next unlocked",
            machine.state.epoch,
        )
    else:
        request.app.state.machine_list_push = asyncio.create_task(
            _announce_root(request.app, bundle), name="control-machine-list-push"
        )
    from ..app import start_root_tasks

    start_root_tasks(request.app)

    log.warning(
        "PROMOTED to active control root at epoch %d, applied index %d%s; %s",
        machine.state.epoch,
        machine.state.index,
        " (forced)" if body.force else "",
        _lag_reading(reading),
    )
    return ControlStatus(
        role=NodeRole(machine.role),
        epoch=machine.state.epoch,
        appliedIndex=machine.state.index,
        firstAvailableIndex=machine.first_available_index(),
        standbys=_standby_statuses(request),
        initialized=True,
    )


async def _stop_follower(request: Request, follower: Any) -> None:
    """Stop a promoted root's follower. A follower that fails to close its
    clients does not stop the root from starting: its loop has ended by
    then (`pause`), so the cause is logged and the root goes on."""
    request.app.state.follower = None
    try:
        await follower.stop()
    except Exception as exc:
        log.warning("the promoted root's follower did not close cleanly: %s", exc)


def _lag_reading(reading: FollowerStatus | None) -> str:
    """The lag a promotion went on, and how old that reading was."""
    if reading is None:
        return "lag unknown, replication was not running"
    lag = reading.lag_entries
    said = "lag unknown" if lag is None else f"lag {lag} entr{'y' if lag == 1 else 'ies'}"
    if reading.last_contact_at is None:
        return f"{said}, no contact with the active root since this standby started"
    try:
        age = (datetime.now(UTC) - datetime.fromisoformat(reading.last_contact_at)).total_seconds()
    except ValueError:
        return f"{said}, last contact at {reading.last_contact_at}"
    return f"{said}, read {age:.0f} s before"


def _unknown_lag_detail(status_now: FollowerStatus | None, index: int) -> str:
    """Why this standby cannot say what a promotion would lose: the cause it
    observed, where it is, and the way past (control#16)."""
    if status_now is None:
        return (
            "This standby's replication is not running, so it cannot say what a promotion "
            f"would lose. It last applied entry {index}. Re-run with force=true to promote "
            "anyway."
        )
    if status_now.active_url is None:
        cause = (
            "This standby has no active root to follow (EUGENE_PLEXUS_CONTROL_ACTIVE_URL "
            "is not set), so it cannot say what a promotion would lose."
        )
    else:
        cause = (
            f"This standby has not read the position of the active root at "
            f"{status_now.active_url} since it started, so it cannot say what a promotion "
            "would lose."
        )
    parts = [cause, f"It last applied entry {index}."]
    if status_now.last_contact_at is not None:
        parts.append(f"It last had contact with the active root at {status_now.last_contact_at}.")
    elif status_now.active_url is not None:
        parts.append("It has had no contact with the active root since it started.")
    if status_now.last_error:
        parts.append(f"The last pull failed: {status_now.last_error.rstrip('.')}.")
    parts.append("Re-run with force=true to promote anyway.")
    return " ".join(parts)


@router.post(
    "/v1/control/rotate-key",
    response_model=TrustChange,
    status_code=202,
    dependencies=[Depends(require_operator)],
)
async def rotate_signing_key(request: Request) -> TrustChange:
    """Replace this root's token key. Every session and client key ends.

    The emergency lever for "this root's token key may have leaked". A
    new key is generated, sealed into the log, and published in a trust
    bundle that names only it, so everything the old key signed stops
    verifying on every machine at once. **Nothing private is
    distributed**: node keys are untouched and only the bundle moves.
    Until 2026-09-25 this redistributed the one shared key to every node
    and tracked which were stale; there is no shared key any more.

    **This logs you out.** Sign in again afterwards.
    """
    machine: StateMachine = request.app.state.machine
    auth: AuthState = request.app.state.auth_state
    if not machine.is_active:
        raise problem(
            status.HTTP_409_CONFLICT,
            "Not the active root",
            f"This control root is a {machine.role}; rotation belongs to the active root.",
        )
    master, generation = auth.sealing_key()
    if master is None or auth.control_private_key is None:
        # Checked before minting: a key that could not be sealed, or a
        # bundle that could not be signed, would be a rotation nobody hears of.
        raise problem(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Locked",
            "The master key or this root's identity key is not in memory, so a new token "
            "key could not be sealed or published. Sign in first.",
        )
    new_key = security.generate_signing_key()
    previous = machine.state.identity.signingKeyId or "0"
    key_id = str(int(previous) + 1) if previous.isdigit() else f"{previous}+1"
    machine.append(
        OP_ROTATE_SIGNING_KEY,
        {
            "signingKeyId": key_id,
            # Sealed by the writer, once. A replica stores this string
            # verbatim: sealing is not deterministic, so recomputing it
            # would break replay equivalence.
            "sealedSigningKey": security.seal_b64(new_key, master),
            "rootTokenPublicKey": tokens.public_b64(tokens.load_private(new_key)),
            "reason": "operator",
        },
        # Row 5: refused if the passphrase changed since `master` was read.
        sealed_under=generation,
    )
    auth.set_signing_key(new_key)
    bundle = request.app.state.trust.publish(request.app)
    version = bundle.version if bundle is not None else machine.state.index
    log.warning("token key rotated to generation %s; bundle %d names only it", key_id, version)
    return TrustChange(
        version=version,
        reason=Reason.rotation,
        nodesBehind=trust.nodes_behind(request.app, version),
    )


def _members_only_off_the_network(request: Request, what: str) -> None:
    """A bearer, when sent, must be a member's own `sub: agent` token; and
    through the public node route one is required (J3)."""
    authorization = request.headers.get("authorization")
    if authorization or via_public_sites(request):
        scheme, _, bearer = (authorization or "").partition(" ")
        if scheme.lower() != "bearer" or not bearer.strip():
            raise problem(
                status.HTTP_401_UNAUTHORIZED,
                "Node token required",
                f"Through the public node route {what} is given only to a member "
                "machine presenting its own token.",
            )
        claims = verify_with_view(request, bearer.strip(), classes=(tokens.TYP_SERVICE,))
        if claims.sub != tokens.SUB_AGENT or claims.issuer_node is None:
            raise problem(
                status.HTTP_401_UNAUTHORIZED,
                "Node token required",
                f"Only a member machine's own agent token opens {what} here.",
            )


@router.get("/v1/trust/machines", response_model=SignedMachineList)
async def get_machine_list(request: Request) -> SignedMachineList:
    """Every machine's TLS door and key, signed by this root's identity (LT1).

    The same rules as the bundle, for the same reasons: public on this
    network, a member's token through the public node route, and the last
    list signed while this root is sealed.
    """
    _members_only_off_the_network(request, "the machine list")
    jws = machine_list.signed(request.app)
    if jws is None:
        raise problem(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "No machine list yet",
            "This root has never signed a machine list: it is not initialized, or it has not "
            "been unlocked since it was.",
        )
    return SignedMachineList(jws=jws)


@router.get("/v1/trust/ca", response_class=Response)
async def get_install_ca(
    request: Request, format: str = Query(default="pem", pattern="^(pem|der)$")
) -> Response:
    """The install CA's certificate (LT2), for a device to trust. Public on
    every route: a certificate is not a secret."""
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization

    machine: StateMachine = request.app.state.machine
    pem = machine.state.identity.installCaCertificate
    if not pem:
        raise problem(
            status.HTTP_404_NOT_FOUND,
            "No install CA yet",
            "This root has not made its certificate authority: it has not been unlocked "
            "since it was updated.",
        )
    if format == "der":
        der = x509.load_pem_x509_certificate(pem.encode("ascii")).public_bytes(
            serialization.Encoding.DER
        )
        return Response(
            der,
            media_type="application/pkix-cert",
            headers={"Content-Disposition": 'attachment; filename="eugene-plexus-ca.cer"'},
        )
    return Response(
        pem,
        media_type="application/x-pem-file",
        headers={"Content-Disposition": 'inline; filename="eugene-plexus-ca.pem"'},
    )


@router.get("/v1/trust/bundle", response_model=SignedTrustBundle)
async def get_trust_bundle(request: Request) -> SignedTrustBundle:
    """The signed bundle every node pulls. **Public**: the signature is the credential.

    A sealed root serves the last one it signed, which it keeps on disk,
    so a node pulling during an outage keeps what it has rather than
    learning nothing.

    **Except through the public node route** (J3): there it names every
    machine, key and signed-out session to the internet, so a member's own
    `sub: agent` token is required. A bearer sent on any route must verify.
    Checked against the keys applied state names, which needs no private
    key, so a sealed root still answers its members.
    """
    _members_only_off_the_network(request, "the trust bundle")
    publisher: trust.TrustPublisher = request.app.state.trust
    if publisher.current is None:
        raise problem(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "No trust bundle yet",
            "This root has never signed a trust bundle: it is not initialized, or it has not "
            "been unlocked since it was.",
        )
    return SignedTrustBundle(jws=publisher.current.jws)


@router.get("/v1/trust/tls", response_model=SignedRootTls)
async def get_root_tls(request: Request) -> SignedRootTls:
    """The TLS keys this root's nodes name presents, signed by its identity (J7a).

    Public keys only, so public on purpose: a Job Site fetches it before it
    has any credential, over the connection it is checking.
    """
    watcher: root_tls.RootTls = request.app.state.root_tls
    if watcher.origin is None:
        raise problem(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "No name for machines",
            "This root has no nodes name, so machines outside its network cannot join it. "
            "Its owner sets one in Settings, Container access setup.",
        )
    if not watcher.keys or time.perf_counter() - watcher.checked_at > root_tls.STALE_SECONDS:
        await watcher.probe()
    auth: AuthState = request.app.state.auth_state
    jws = watcher.signed(auth.control_private_key)
    if jws is None:
        raise problem(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "TLS keys unknown",
            (watcher.error or "This root has not yet read the certificate its nodes name presents")
            + ". No machine can join until it can, because a machine accepts only a key "
            "this root has signed.",
        )
    return SignedRootTls(jws=jws)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


async def _announce_root(app: Any, bundle: tokens.TrustBundle) -> dict[str, bool]:
    """After a promotion: the bundle at the new epoch and the signed machine
    list, which names this root, its node and the new epoch, to every node,
    each machine's pair on its own (row 4, `trust.push_pairs`). The epoch
    goes first, so a node takes the list from a root whose epoch it already
    holds; one that takes the list first raises its epoch from the list,
    which the same key signed."""
    jws = machine_list.signed(app)
    if jws is None:
        log.warning(
            "promoted, but no machine list could be signed; nodes keep the address they have"
        )
    taken = await trust.push_pairs(app, bundle, jws)
    log.warning(
        "told %d of %d node(s) where this root is now; the others take it from the next "
        "poll that reaches them, or ask this machine",
        sum(taken.values()),
        len(taken),
    )
    return taken


#: A standby heard from within this many follow intervals is reachable.
STANDBY_HEARD_INTERVALS = 3

#: Row 4: the version of control a standby runs, sent on its pulls, and this
#: root's own on a log page.
VERSION_HEADER = "Eugene-Plexus-Version"
#: Row 4: the digest of the standby's copy at the `after` of a log read.
COPY_DIGEST_HEADER = "Eugene-Plexus-Copy-Digest"
#: Row 5: the log version a standby applies (`applied.LOG_VERSION`).
LOG_VERSION_HEADER = "Eugene-Plexus-Log-Version"


def _log_version(raw: str | None) -> int:
    """A standby's log version from its header: 0 when it sent none (older
    than row 5) or one that is not a number."""
    try:
        return max(0, int((raw or "0").strip()))
    except ValueError:
        return 0


def standby_short_of(app: Any, needed: int) -> str | None:
    """Row 5: the standby's node when its last pull said it applies a log
    version below `needed`, so an op of that version would stop its copy.
    None when there is no standby, or it has not pulled since this root
    started (default built: a change after a leak does not wait for a machine
    that is off; one that comes back older is told by its own copy)."""
    from ..applied import standby_node

    holder = standby_node(app.state.machine.state)
    report = getattr(app.state, "standby_reports", {}).get(holder) if holder else None
    if report is None:
        return None
    return holder if _log_version(str(report.get("logVersion") or 0)) < needed else None


def _heard_from_standby(
    request: Request,
    claims: tokens.Claims,
    applied: int,
    *,
    root: tuple[int, str] | None = None,
) -> None:
    """Record where the standby is, from its own pull (warm-standby.md SB4).
    An operator reading the log is not a standby, and records nothing.

    Row 4: and the version it runs, and, for a log read made at this root's
    own index (`root`, with its digest) by a standby on this root's version,
    whether its copy is this root's. Two versions may write one state in
    different bytes, so another version is not compared; a pull behind this
    root's index says nothing new about the copy."""
    if claims.is_service and claims.sub == tokens.SUB_STANDBY and claims.issuer_node:
        reports: dict[str, dict[str, Any]] = request.app.state.standby_reports
        before = reports.get(claims.issuer_node) or {}
        version = request.headers.get(VERSION_HEADER) or None
        matches = before.get("matches") if before.get("version") == version else None
        copy = request.headers.get(COPY_DIGEST_HEADER)
        if root is not None and copy and version == __version__ and applied == root[0]:
            matches = copy.strip().lower() == root[1]
        reports[claims.issuer_node] = {
            "appliedIndex": applied,
            "at": datetime.now(UTC),
            "seen": time.perf_counter(),
            "version": version,
            "matches": matches,
            "logVersion": _log_version(request.headers.get(LOG_VERSION_HEADER)),
        }


def _standby_statuses(request: Request) -> list[StandbyStatus]:
    """What the active root knows about its standby.

    The node holding the `standby` grant (warm-standby.md), sourced from
    what it last reported when it pulled, not from probing it: the standby
    is the one that can honestly say how far it has applied, and asking it
    would be asking the host that might replace this one to be told its own
    position. `standbyUrls` is no longer read (SB1).
    """
    machine: StateMachine = request.app.state.machine
    name = standby_node(machine.state)
    if name is None:
        return []
    record = machine.state.nodes[name]
    report = getattr(request.app.state, "standby_reports", {}).get(name)
    applied = report.get("appliedIndex") if report else None
    # The install's follow interval: a standby is started with the same
    # setting this root has.
    interval = float(request.app.state.settings.follow_interval_seconds)
    recent = (
        report is not None
        and time.perf_counter() - float(report["seen"]) <= STANDBY_HEARD_INTERVALS * interval
    )
    return [
        StandbyStatus(
            node=name,
            url=record.url,  # type: ignore[arg-type]
            appliedIndex=applied,
            lagEntries=(
                max(0, machine.state.index - int(applied)) if isinstance(applied, int) else None
            ),
            lastContactAt=report["at"] if report else None,
            reachable=recent,
            version=report.get("version") if report else None,
            matches=report.get("matches") if report else None,
            logVersion=_log_version(str(report.get("logVersion") or 0)) if report else None,
        )
    ]
