"""Claims: land remembers the realm that ruled it, and that realm's heirs want it back.

A cell held by a realm of kingdom size for `claim_hold_years` remembers it (and when its rule
there last held). A later realm that holds the cell as long takes its place in memory only if
it is at least `claim_replace` as big as the remembered realm was, or once that memory is
`claim_forget_years` old: the rump kingdoms of a broken realm do not efface it (Upper and
Lower Egypt stayed the Two Lands). A realm's claim to its remembered land passes to

    the realm itself, while it lives;
    any state seated inside that land (the successors of a broken realm: the Diadochi, the
        Warring States, Egypt's Intermediate Periods);
    whoever holds the old realm's last capital (the Yuan and the Mandate of Heaven).

A claim is as strong as the share of the old realm's people the claimant already holds,
fading with the years since the land was lost (`claim_fade_years`, oral memory; longer where
writing keeps king lists and chronicles), and halved for a while after each war lost to the
holder. When a claimant seated inside the land holds `claim_restore_share` of its people the
realm is restored: its rulers gain legitimacy and the land remembers them.
"""
import numpy as np


class ClaimMemory:
    def __init__(self, n):
        self.held_by = np.zeros(n, np.int32)       # owner when last checked
        self.held_since = np.zeros(n)              # ... since when
        self.realm = np.zeros(n, np.int32)         # the realm the cell remembers (0 = none)
        self.until = np.zeros(n)                   # ... and the last year it ruled there
        self.size = np.zeros(n)                    # ... and how many people it ruled then (its greatest)
        self.spent = {}                            # (claimant, holder) -> (factor, year): wars lost
        self.restored = {}                         # realm -> year restored

    def update(self, own, year, people, cfg):
        """Note changes of rule (called every decision step)."""
        changed = own != self.held_by
        self.held_by[changed] = own[changed]
        self.held_since[changed] = year
        big = np.zeros(max(len(people), int(own.max()) + 1))
        big[:len(people)] = people
        size = big[own]
        ok = (own > 0) & (year - self.held_since >= cfg.claim_hold_years) & (size >= cfg.claim_min_people)
        same = ok & (self.realm == own)
        self.until[same] = year
        self.size[same] = np.maximum(self.size[same], size[same])
        new = ok & ~same & ((self.realm == 0) | (size >= cfg.claim_replace * self.size)
                            | (year - self.until >= cfg.claim_forget_years))
        self.realm[new] = own[new]
        self.until[new] = year
        self.size[new] = size[new]

    def spend(self, claimant, holder, year, cfg):
        """A war lost to the holder: the claim on its land is spent for a generation or two."""
        f = self.factor(claimant, holder, year, cfg)
        self.spent[(claimant, holder)] = (f * cfg.claim_spent, year)

    def factor(self, claimant, holder, year, cfg):
        f, y = self.spent.get((claimant, holder), (1.0, year))
        return 1 - (1 - f) * np.exp(-(year - y) / cfg.claim_spent_years)

    def claims(self, own, pop, year, records, alive, written, cfg):
        """Claims of every living state on its neighbours' land.

        Returns ({(claimant, holder): strength}, {(claimant, holder): their people in the
        claimed land}, {claimant: set of realms it claims}, {(claimant, realm): share held},
        realm totals)."""
        mem = (self.realm > 0) & (pop > 0)
        if not mem.any():
            return {}, {}, {}, {}, {}
        R = self.realm[mem].astype(np.int64)
        O = own[mem].astype(np.int64)
        P = pop[mem].astype(np.float64)
        age = np.maximum(year - self.until[mem], 0)
        oral = P * np.exp(-age / cfg.claim_fade_years)
        wrote = P * np.exp(-age / cfg.claim_fade_written_years)
        total = {}
        for r, p in zip(*_sums(R, P)):
            total[int(r)] = p
        key = R * 65536 + O
        uk, inv = np.unique(key, return_inverse=True)
        held = np.bincount(inv, weights=P)
        held_oral = np.bincount(inv, weights=oral)
        held_wrote = np.bincount(inv, weights=wrote)
        by_realm = {}                               # realm -> [(holder, people, oral, written)]
        for k, h, a, b in zip(uk, held, held_oral, held_wrote):
            by_realm.setdefault(int(k // 65536), []).append((int(k % 65536), h, a, b))
        # Who claims each remembered realm.
        claimants = {}                              # realm -> set of states
        for r, tot in total.items():
            if tot < cfg.claim_min_people * cfg.claim_min_share:
                continue
            s = set()
            if r in alive:
                s.add(r)
            rec = records[r] if r < len(records) else None
            if rec is not None and 0 < own[rec["capital"]]:
                s.add(int(own[rec["capital"]]))      # holds the old capital
            claimants[r] = s
        for c in alive:                             # seated inside the old realm's land
            cap = records[c]["capital"]
            r = int(self.realm[cap])
            if r and r in claimants:
                claimants[r].add(c)
        strength, inside_people, claimed, share = {}, {}, {}, {}
        for r, states in claimants.items():
            tot = total[r]
            rows = by_realm.get(r, [])
            mine = {h: p for h, p, _, _ in rows}
            for c in states:
                ours = mine.get(c, 0.0) / tot
                share[(c, r)] = ours
                if ours < cfg.claim_from:
                    continue
                claimed.setdefault(c, set()).add(r)
                for h, p, a, b in rows:
                    if h == c or h == 0 or p < cfg.claim_min_held * tot:
                        continue
                    fresh = (b if written[c] else a) / max(p, 1e-9)
                    v = ours * fresh * self.factor(c, h, year, cfg)
                    if v > strength.get((c, h), 0.0):
                        strength[(c, h)] = v
                        inside_people[(c, h)] = p
        return strength, inside_people, claimed, share, total

    def realm_cells(self, claimed_realms):
        if not claimed_realms:
            return np.zeros(len(self.realm), bool)
        return np.isin(self.realm, np.fromiter(claimed_realms, np.int32))


def _sums(keys, weights):
    u, inv = np.unique(keys, return_inverse=True)
    return u, np.bincount(inv, weights=weights)
