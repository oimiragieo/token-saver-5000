"""Check that outbound requests go only to public unicast addresses."""

import ipaddress


def normalize_address(
    addr: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    """Return the IPv4 address of an IPv4-mapped IPv6 address, and other addresses unchanged."""
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped
    return addr


def rejection_reason(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> str | None:
    """Return why an address is refused, or None for a public unicast address."""
    addr = normalize_address(addr)
    if addr.is_loopback:
        return "loopback address not allowed"
    if addr.is_link_local:
        return "link-local address not allowed"
    # The ipaddress module treats the deprecated site-local addresses as global.
    if isinstance(addr, ipaddress.IPv6Address) and addr.is_site_local:
        return "site-local address not allowed"
    if addr.is_multicast:
        return "multicast address not allowed"
    if addr.is_unspecified:
        return "unspecified address not allowed"
    if addr.is_private:
        return "private address not allowed"
    if addr.is_reserved:
        return f"reserved IPv{addr.version} address not allowed"
    if not addr.is_global:
        return "non-public address not allowed"
    return None
