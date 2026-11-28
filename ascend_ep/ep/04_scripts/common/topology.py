"""Topology discovery: turn observed host names into the five-state provenance.

The plan can *assume* a layout (`server_size` -> `synthetic`) or be given one
(`user_provided`).  At run time the workers can do better: every rank knows the host it
runs on, and gathering those names is a real observation, not a guess.  This module
turns ``rank -> host`` into ``topology.server_ids`` with ``source: discovered`` and
``verified: true``.

Precedence is deliberate:

* a ``user_provided`` map always wins (the deployment says what the physical layout is;
  the workers only see host names);
* a ``synthetic``/``unknown``/absent map is replaced by the discovered one, because a
  measurement should use the layout it actually ran on.

When every rank reports the same host the result is still a discovery: one server.  It
is recorded as such instead of being confused with "no topology".

## The server-dedup contract is checked here, at planning time

``operators/moonep_server_dedup/backend.py`` refuses to run server dedup unless the
EP group is whole eight-rank boards and every board sits on one server id.  That
check must not be the *first* place a plan learns about a broken map: it runs after
the job has already been launched, on hardware that may be busy.  :func:`server_map`
applies the same static rule to a configuration, and ``common.scheduler`` uses it to
mark the task ``blocked_topology`` before anything is scheduled.

The runtime check stays in the adapter (it also compares the *observed* physical
hosts, which planning cannot know); the planning check is the subset that can be
decided from the declaration alone.
"""

#: States a discovery may replace.
REPLACEABLE = ("synthetic", "unknown", "inferred", None)

#: Raw task status a server-dedup topology violation is recorded as.
BLOCKED_TOPOLOGY = "blocked_topology"

#: Ranks that share one physical board in the server-dedup contract.
RANKS_PER_SERVER = 8


def server_map(config):
    """``(server_ids, reason)``; ``reason`` is set when the map is absent or illegal.

    The rules match what ``operators/moonep_server_dedup/backend.py`` enforces before
    it allocates its buffer:

    * the EP group must contain whole eight-rank boards (``ep_size % 8 == 0``);
    * ``topology.server_ids`` must carry exactly one entry per rank;
    * every contiguous block of eight ranks must land on one server id;
    * the number of distinct server ids must equal ``ep_size // 8``.

    On success it returns ``(server_ids, None)``.  On any violation it returns
    ``(None, reason)`` with a concrete reason, always prefixed with
    :data:`BLOCKED_TOPOLOGY` so the report can classify it without parsing prose.  A
    declared map is never repaired or padded: an ambiguous layout is a blocker.
    """
    distributed = config.get("distributed") or {}
    ep_size = distributed.get("ep_size")
    if type(ep_size) is not int or ep_size < 1:
        return None, (f"{BLOCKED_TOPOLOGY}: the configuration declares no EP size, so "
                      f"the {RANKS_PER_SERVER}-rank board map cannot be checked")
    if ep_size % RANKS_PER_SERVER:
        return None, (f"{BLOCKED_TOPOLOGY}: EP{ep_size} is not a whole number of "
                      f"{RANKS_PER_SERVER}-rank boards; server dedup requires an EP size "
                      f"that is a multiple of {RANKS_PER_SERVER}")
    server_ids = (config.get("topology") or {}).get("server_ids")
    if not server_ids:
        return None, (f"{BLOCKED_TOPOLOGY}: server dedup requires an explicit "
                      f"topology.server_ids map with one server per rank; this EP{ep_size} "
                      f"configuration declares none")
    server_ids = list(server_ids)
    if len(server_ids) != ep_size:
        return None, (f"{BLOCKED_TOPOLOGY}: topology.server_ids has {len(server_ids)} "
                      f"entries for EP{ep_size}; it needs exactly one per rank")
    if any(type(entry) not in (str, int) for entry in server_ids):
        return None, (f"{BLOCKED_TOPOLOGY}: topology.server_ids must be server "
                      f"identifiers (strings or integers)")
    for start in range(0, ep_size, RANKS_PER_SERVER):
        block = server_ids[start:start + RANKS_PER_SERVER]
        if len(set(block)) != 1:
            return None, (f"{BLOCKED_TOPOLOGY}: ranks {start}-"
                          f"{start + RANKS_PER_SERVER - 1} span "
                          f"{len(set(block))} server ids; a dedup group must be one "
                          f"physical board")
    servers = len(set(server_ids))
    expected = ep_size // RANKS_PER_SERVER

    if servers != expected:
        return None, (f"{BLOCKED_TOPOLOGY}: topology.server_ids names {servers} "
                      f"server(s) but EP{ep_size} needs exactly {expected}")
    return server_ids, None


def gather_hosts(dist, size, group=None, hostname=None):
    """``rank -> host`` from the process group, or ``None`` when it cannot be read."""
    if hostname is None:
        import socket

        hostname = socket.gethostname()
    if size <= 1:
        return [hostname]
    if dist is None or not getattr(dist, "is_initialized", lambda: False)():
        return None
    try:
        hosts = [None] * size
        dist.all_gather_object(hosts, hostname, group=group)
    except (RuntimeError, ValueError, TypeError):
        return None
    if len(hosts) != size or any(not isinstance(host, str) or not host for host in hosts):
        return None
    return hosts


def apply_discovered_topology(config, hosts):
    """Return the configuration with a discovered topology, or an unchanged one.

    ``hosts`` is ``rank -> host`` or ``None``.  The input configuration is not mutated.
    """
    current = dict(config.get("topology") or {})
    if (not hosts or len(hosts) != config["distributed"]["ep_size"]
            or any(not isinstance(host, str) or not host for host in hosts)):
        return config
    source = current.get("source")
    if source == "user_provided" or (current.get("server_ids") and source == "discovered"):
        return config
    if source not in REPLACEABLE:
        return config
    order, domains = [], {}
    for host in hosts:
        if host not in domains:
            domains[host] = len(order)
            order.append(host)
    server_ids = [domains[host] for host in hosts]
    counts = {domain: server_ids.count(domain) for domain in set(server_ids)}
    topology = {**current, "source": "discovered", "verified": True,
                "server_ids": server_ids, "server_size": max(counts.values()),
                "host_ids": order, "rank_to_host": list(hosts)}
    return {**config, "topology": topology}
