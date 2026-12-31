import os


def available_memory() -> int:
    """Bytes of RAM usable without swapping, counting reclaimable page cache.

    Prefers /proc/meminfo MemAvailable; SC_AVPHYS_PAGES is only MemFree and
    badly underreports on a machine with a warm page cache.
    """
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        import psutil
        return psutil.virtual_memory().available
    except ImportError:
        pass
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES")


def descendants_rss(pid: int = None) -> int:
    """Summed resident memory of every descendant of `pid` (default: this process), in bytes."""
    pid = os.getpid() if pid is None else pid
    children = {}
    rss = {}
    page = os.sysconf("SC_PAGE_SIZE")
    try:
        entries = os.listdir("/proc")
    except OSError:
        return 0
    for name in entries:
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat") as f:
                stat = f.read()
        except OSError:
            continue
        # The command name may contain spaces and parentheses.
        fields = stat[stat.rfind(")") + 2:].split()
        p = int(name)
        children.setdefault(int(fields[1]), []).append(p)
        rss[p] = int(fields[21]) * page
    total = 0
    stack = list(children.get(pid, ()))
    while stack:
        p = stack.pop()
        total += rss.get(p, 0)
        stack.extend(children.get(p, ()))
    return total
