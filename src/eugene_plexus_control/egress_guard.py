"""Shared SSRF / egress address guard (row 59b, TD-1, TD-4).

Resolves a hostname **once**, classifies **every** returned IP address, and
connects to a checked IP literal so DNS rebinding cannot point a second lookup
at loopback, cloud metadata, or an internal service.

Used across `tool-driver` (remote MCP), `control` (alert webhooks with optional
`allowLanWebhooks`), and `workbench` (memory servers).
"""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Awaitable, Callable, Collection, Iterable
from typing import Any

import anyio
import httpcore

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address

GLOBAL, NETWORK, LOOPBACK, NEVER = 0, 1, 2, 3

#: Metadata services that are not link-local. Refused under every reach.
_METADATA = (
    ipaddress.ip_network("100.100.100.200/32"),
    ipaddress.ip_network("fd00:ec2::254/128"),
)
_NAT64 = ipaddress.ip_network("64:ff9b::/96")

#: Eugene's default component ports (standard, tool-driver, and container +200).
#: Refused on private-network addresses so an SSRF cannot pivot to a peer's
#: local component even when private LAN reach is enabled.
EUGENE_DEFAULT_PORTS: frozenset[int] = frozenset(
    {8079, 8080, 8081, 8082, 8083, 8190, 8279, 8280, 8281, 8282, 8283}
)

#: What a reach allows, by scheme. `internet` has no `http` entry by default:
#: a plain request to the internet would carry a caller's credential in clear.
ALLOWED: dict[tuple[str, str], frozenset[int]] = {
    ("internet", "https"): frozenset({GLOBAL}),
    ("network", "https"): frozenset({GLOBAL, NETWORK}),
    ("network", "http"): frozenset({NETWORK}),
}


class AddressRefused(httpcore.ConnectError):
    """A connection the reach does not allow. `reason` names the rule and the
    address it found, in words a caller can act on."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _plain_kind(address: IPAddress) -> tuple[int, str]:
    if any(address in network for network in _METADATA):
        return NEVER, "a cloud metadata service's address"
    if address.is_unspecified:
        return NEVER, "the unspecified address"
    if address.is_link_local:
        return NEVER, "link-local, where cloud metadata services listen"
    if address.is_multicast:
        return NEVER, "a multicast group"
    if address.is_loopback:
        return LOOPBACK, "this machine's loopback"
    if address.is_reserved:
        return NEVER, "in a reserved range"
    if isinstance(address, ipaddress.IPv6Address) and address.is_site_local:
        return NETWORK, "on a private network"
    if address.is_global:
        return GLOBAL, "on the internet"
    return NETWORK, "on a private network"


def _carried(address: ipaddress.IPv6Address) -> ipaddress.IPv4Address | None:
    """The IPv4 address an IPv6 one carries, for the forms that deliver to it."""
    if address in _NAT64:
        return ipaddress.IPv4Address(int(address) & 0xFFFFFFFF)
    if address.sixtofour is not None:
        return address.sixtofour
    if address.teredo is not None:
        return address.teredo[1]
    return None


def classify(address: IPAddress) -> tuple[int, str]:
    """`(kind, words)`: which class an address is in, and why, for a message."""
    if isinstance(address, ipaddress.IPv6Address):
        mapped = address.ipv4_mapped
        if mapped is not None:
            kind, words = _plain_kind(mapped)
            return kind, f"{words} (it is {mapped}, written as IPv6)"
        packed = int(address)
        if 1 < packed < 2**32:
            return NEVER, "an IPv4-compatible IPv6 address, a form no host uses"
        inner = _carried(address)
        if inner is not None:
            if address in _NAT64:
                kind, words = _plain_kind(inner)
                return kind, f"{words} (NAT64 delivers it to {inner})"
            outer_kind, outer_words = _plain_kind(address)
            inner_kind, inner_words = _plain_kind(inner)
            if inner_kind > outer_kind:
                return inner_kind, f"{inner_words} (it carries {inner})"
            return outer_kind, outer_words
    return _plain_kind(address)


def refusal(
    address: IPAddress,
    reach: str,
    scheme: str,
    *,
    port: int | None = None,
    blocked_ports: Collection[int] = (),
    allow_public_http: bool = False,
    purpose: str = "a remote MCP server",
    network_setting: str = "the owner's Remote MCP setting",
) -> str | None:
    """Why `reach` may not connect to `address` over `scheme`, or None."""
    allowed = ALLOWED.get((reach, scheme))
    if allowed is None:
        if allow_public_http and scheme == "http" and reach == "internet":
            allowed = frozenset({GLOBAL})
        else:
            return f"{scheme} is not allowed under the reach {reach!r}"
    elif allow_public_http and scheme == "http" and reach == "network":
        allowed = frozenset({GLOBAL, NETWORK})
    kind, words = classify(address)
    if kind in (NEVER, LOOPBACK):
        return f"{address} is {words}, and {purpose} is never reached there"
    if kind == NETWORK and port is not None and port in blocked_ports:
        return (
            f"{address}:{port} uses a reserved Eugene Plexus port on a private network, "
            f"and {purpose} is never reached there"
        )
    if kind in allowed:
        return None
    if kind == NETWORK:
        return (
            f"{address} is {words}, and this install allows {purpose} on the internet only "
            f"({network_setting})"
        )
    return (
        f"{address} is {words}, and plain http is allowed only to addresses on this "
        "network: use https"
    )


Resolver = Callable[[str, int], Awaitable[list[IPAddress]]]


async def resolve(host: str, port: int) -> list[IPAddress]:
    """Every address `host` resolves to, in the resolver's order, once each."""
    infos = await anyio.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    found: list[IPAddress] = []
    for _family, _type, _proto, _name, sockaddr in infos:
        text = str(sockaddr[0]).split("%", 1)[0]
        try:
            address = ipaddress.ip_address(text)
        except ValueError:
            continue
        if address not in found:
            found.append(address)
    return found


def check_addresses(
    host: str,
    addresses: Iterable[IPAddress],
    reach: str,
    scheme: str,
    *,
    port: int | None = None,
    blocked_ports: Collection[int] = (),
    allow_public_http: bool = False,
    purpose: str = "a remote MCP server",
    network_setting: str = "the owner's Remote MCP setting",
) -> list[IPAddress]:
    """`addresses`, if every one is allowed; else `AddressRefused` naming one."""
    kept = list(addresses)
    if not kept:
        raise httpcore.ConnectError(f"{host} resolved to no address")
    for address in kept:
        why = refusal(
            address,
            reach,
            scheme,
            port=port,
            blocked_ports=blocked_ports,
            allow_public_http=allow_public_http,
            purpose=purpose,
            network_setting=network_setting,
        )
        if why is not None:
            named = "" if host.strip("[]") == str(address) else f"{host} resolves to {address}: "
            raise AddressRefused(f"{named}{why}")
    return kept


class GuardedBackend(httpcore.AsyncNetworkBackend):
    """httpcore's network backend, with the check before every connection."""

    def __init__(
        self,
        reach: str,
        scheme: str,
        *,
        resolver: Resolver | None = None,
        inner: httpcore.AsyncNetworkBackend | None = None,
        blocked_ports: Collection[int] = (),
        allow_public_http: bool = False,
        purpose: str = "a remote MCP server",
        network_setting: str = "the owner's Remote MCP setting",
    ) -> None:
        self.reach, self.scheme = reach, scheme
        self._resolve = resolver or resolve
        self._inner = inner or httpcore.AnyIOBackend()
        self._blocked_ports = frozenset(blocked_ports)
        self._allow_public_http = allow_public_http
        self._purpose = purpose
        self._network_setting = network_setting

    async def _addresses(self, host: str, port: int, seconds: float | None) -> list[IPAddress]:
        try:
            with anyio.fail_after(seconds):
                return await self._resolve(host, port)
        except TimeoutError:
            raise httpcore.ConnectTimeout(f"{host} did not resolve in time") from None
        except OSError as exc:
            raise httpcore.ConnectError(f"{host} did not resolve ({exc.strerror or exc})") from None

    def checked(
        self, host: str, addresses: Iterable[IPAddress], *, port: int | None = None
    ) -> list[IPAddress]:
        return check_addresses(
            host,
            addresses,
            self.reach,
            self.scheme,
            port=port,
            blocked_ports=self._blocked_ports,
            allow_public_http=self._allow_public_http,
            purpose=self._purpose,
            network_setting=self._network_setting,
        )

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,  # noqa: ASYNC109 - httpcore's interface
        local_address: str | None = None,
        socket_options: Any = None,
    ) -> httpcore.AsyncNetworkStream:
        addresses = self.checked(host, await self._addresses(host, port, timeout), port=port)
        last: Exception | None = None
        for address in addresses:
            try:
                return await self._inner.connect_tcp(
                    str(address), port, timeout, local_address, socket_options
                )
            except (httpcore.ConnectError, httpcore.ConnectTimeout) as exc:
                last = exc
        assert last is not None
        raise last

    async def connect_unix_socket(
        self,
        path: str,
        timeout: float | None = None,  # noqa: ASYNC109 - httpcore's interface
        socket_options: Any = None,
    ) -> httpcore.AsyncNetworkStream:
        raise AddressRefused(f"{self._purpose} is never reached over a Unix socket")

    async def sleep(self, seconds: float) -> None:
        await self._inner.sleep(seconds)


def refused_reason(exc: BaseException) -> str | None:
    """The rule an httpx error came from, when the guard refused it."""
    seen: BaseException | None = exc
    for _ in range(8):
        if seen is None:
            return None
        if isinstance(seen, AddressRefused):
            return seen.reason
        seen = seen.__cause__ or seen.__context__
    return None


__all__ = [
    "ALLOWED",
    "EUGENE_DEFAULT_PORTS",
    "GLOBAL",
    "LOOPBACK",
    "NETWORK",
    "NEVER",
    "AddressRefused",
    "GuardedBackend",
    "IPAddress",
    "Resolver",
    "check_addresses",
    "classify",
    "refusal",
    "refused_reason",
    "resolve",
]
