class VictimAPI:
    """Black-box endpoint. n_queries counts ATTACK queries only. labels() is an uncounted, undefended oracle
    used ONLY to score fidelity (never visible to the attacker)."""
    def __init__(self, victim, mode="soft"): self.victim, self.mode, self.n_queries = victim, mode, 0
    def query(self, x, k=3): self.n_queries += len(x); return shape_output(self.victim.probs(x), self.mode, k)
    def query_pool(self, B, idx): return self.query(B["pool_x"][idx])
    def labels(self, x): return self.victim.probs(x).argmax(1)