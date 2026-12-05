"""Notice added, edited and deleted note files by comparing folder snapshots.

Each scan maps every note file to a fingerprint (size, modified time).
Comparing it with the manifest (what the index holds) gives three sets:
    added   = in the folder, not in the manifest
    changed = in both, but the fingerprint differs
    removed = in the manifest, not in the folder
Both are hash maps, so the comparison is O(number of files).

A file is acted on only when it looks the same in two scans in a row. Google
Drive and copy dialogs write files in pieces, and indexing a half-written PDF
would fail or index the wrong text. Waiting one scan interval avoids that.
"""


class ChangeDetector:
    def __init__(self):
        self.previous = None   # last scan: name -> fingerprint

    def detect(self, current, indexed):
        """current: name -> (size, mtime); indexed: name -> (size, mtime) from the manifest.

        Returns (added, changed, removed) lists of names that are stable.
        """
        previous, self.previous = self.previous, dict(current)
        if previous is None:
            return [], [], []          # first scan: nothing to compare stability with
        added, changed, removed = [], [], []
        for name, fingerprint in current.items():
            if previous.get(name) != fingerprint:
                continue               # still being written; check again next scan
            if name not in indexed:
                added.append(name)
            elif indexed[name] != fingerprint:
                changed.append(name)
        for name in indexed:
            if name not in current and name not in previous:
                removed.append(name)
        return sorted(added), sorted(changed), sorted(removed)
