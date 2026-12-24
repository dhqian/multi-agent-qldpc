"""Fixed search-protocol configuration.

Defaults follow the SCE paper (arXiv:2606.24808): code-capacity depolarizing
noise, BP(min-sum, 2000 iters) + OSD-CS order 1, P = {0.05, 0.06, 0.07},
N = 2000 Monte-Carlo shots. Everything can be overridden from a TOML file
(read with the stdlib `tomllib`, Python >= 3.11).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import List


@dataclass
class Config:
    # ---- fixed evaluation protocol (must be identical across candidates) ----
    P: List[float] = field(default_factory=lambda: [0.05, 0.06, 0.07])
    N: int = 2000                      # Monte-Carlo shots per physical error rate
    seed: int = 0                      # master RNG seed

    # ---- noise model ----
    # code-capacity depolarizing: each qubit I/X/Y/Z w.p. 1-p, p/3, p/3, p/3.
    # X and Z sectors decoded independently; BP prior per qubit = bp_prior_factor * p.
    bp_prior_factor: float = 2.0 / 3.0  # marginal X- (or Z-) flip probability = 2p/3

    # ---- BP+OSD decoder for the Monte-Carlo decoding gain ----
    bp_method: str = "minimum_sum"     # 'minimum_sum' (SCE) or 'product_sum'
    bp_schedule: str = "parallel"      # 'parallel' or 'serial'
    ms_scaling_factor: float = 1.0     # min-sum scaling factor
    mc_bp_max_iter: int = 2000         # SCE search setting
    mc_osd_method: str = "osd_cs"      # combination sweep
    mc_osd_order: int = 1              # SCE search setting

    # ---- distance probe (codeDistance QDistEvol, REQUIRED) ----
    # d = QDistEvol upper bound; accuracy is set by genCount (not iterCount). For a
    # PROVEN exact distance use qec_score.exact_distance (MILP) instead.
    cd_qdistevol_iters: int = 10000     # QDistEvol total trials (RREF count)
    cd_qdistevol_gencount: int = 1000   # QDistEvol generations; 1000 >> codeDistance
    #                                     default 100 -> much more accurate at the same
    #                                     iterCount

    # ---- novelty factor gamma (Tanner-graph fingerprint, SCE SM S5) ----
    novelty_M: int = 128               # sampled qubit nodes per fingerprint
    novelty_r_max: int = 3             # BFS radius
    novelty_tau: float = 0.01          # gamma = 1 - exp(-eps/tau)  (SCE eq. S6)
    novelty_seed: int = 0              # fixed sampling seed (shared across same n)
    novelty_delta_mode: str = "fixed"  # 'fixed' (tau) or 'median' (archive-adaptive)
    novelty_bliss_dedup: bool = True   # confirm eps~0 with exact BLISS isomorphism
    #                                    before gamma=0 (avoids WL false-duplicates on
    #                                    regular codes); needs python-igraph, else skipped

    # ---- LDPC overall-weight constraint -------------------------------------
    # One authoritative definition:
    #   row = max(max row(Hx), max row(Hz))
    #   col = max_j(colsum(Hx)_j + colsum(Hz)_j)
    #   overall_weight = max(row, col)
    # This is neither a row-only cap nor max(max-col(Hx), max-col(Hz)).
    # 0 disables the cap.
    max_overall_weight: int = 0

    def prior(self, p: float) -> float:
        return self.bp_prior_factor * p

    @classmethod
    def from_toml(cls, path: str) -> "Config":
        import tomllib
        with open(path, "rb") as fh:
            data = tomllib.load(fh)
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict) -> "Config":
        cfg = cls()
        known = set(cfg.__dataclass_fields__.keys())
        # allow either flat keys or a [score] / [protocol] table
        flat = {}
        for k, v in data.items():
            if isinstance(v, dict):
                flat.update(v)
            else:
                flat[k] = v
        if "max_check_weight" in flat:
            raise ValueError(
                "max_check_weight is retired; use max_overall_weight, which caps "
                "max(max-row(H_X/H_Z), max_j[colsum(H_X)_j+colsum(H_Z)_j])")
        for k, v in flat.items():
            if k in known:
                setattr(cfg, k, v)
        cfg.P = [float(x) for x in cfg.P]
        return cfg

    def to_dict(self) -> dict:
        return asdict(self)
