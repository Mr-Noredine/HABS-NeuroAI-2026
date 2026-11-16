"""
NOESIS-Net : prototype de reference (NumPy pur, sans autograd).

Un reseau a equilibre dont la couche est l'operateur CDLFP de NOESIS v7
(Def. 6.2) : graphe reifie, etat a deux canaux (I, O) par noeud, poids
exogenes w_r dans [0, 1] sur chaque relation, y compris les relations
qui attaquent d'autres relations (ordre superieur).

    e_r = w_r * I_s * I_r                      (l'attaque tire)
    d_r = 1 - w_r * (1 - O_s) * (1 - O_r)      (l'attaque est desactivee)
    A_v = prod_{r -> v} d_r                    (proposition d'acceptation)
    R_v = 1 - prod_{r -> v} (1 - e_r)          (proposition de rejet)

Passe avant  : iteration de Kleene (amortie par lam) depuis le bas relatif,
               les premisses etant clampees par un encodeur appris.
Passe arriere: retropropagation exacte a travers l'iteration deroulee, ou
               differentiation implicite au point fixe (serie de Neumann).

Parametres appris : l'encodeur (donnees -> clamps coherents) et un logit
omega_r par relation, w_r = sigmoid(omega_r). w_r = 0 supprime la relation :
apprendre les poids, c'est apprendre la structure.
"""
import numpy as np
import scipy.sparse as sp

EPS = 1e-12


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


# --------------------------------------------------------------------------
# Topologie
# --------------------------------------------------------------------------
class Topology:
    """Graphe reifie. Noeuds : [premisses | caches | classes | relations]."""

    def __init__(self, P, H, C, src, tgt, order):
        self.P, self.H, self.C = P, H, C
        self.src = np.asarray(src, dtype=np.int64)
        self.tgt = np.asarray(tgt, dtype=np.int64)
        self.order = np.asarray(order, dtype=np.int64)
        self.E = len(self.src)
        self.base = P + H + C
        self.N = self.base + self.E
        self.node = self.base + np.arange(self.E)       # noeud de la relation k
        assert (self.tgt >= P).all(), "une premisse clampee ne peut pas etre cible"
        self.free = np.ones(self.N)
        self.free[:P] = 0.0
        k = np.arange(self.E)
        one = np.ones(self.E)
        shape = (self.N, self.E)
        self.Tm = sp.csr_matrix((one, (self.tgt, k)), shape=shape)   # cible
        self.Sm = sp.csr_matrix((one, (self.src, k)), shape=shape)   # source
        self.Rm = sp.csr_matrix((one, (self.node, k)), shape=shape)  # noeud-relation
        self.fan_in = np.maximum(np.bincount(self.tgt, minlength=self.N), 1)
        self.cls = np.arange(P + H, P + H + C)


def build_topology(P, H, C, recurrent=True, skip=True, meta_per_rel=1,
                   max_order=2, meta_frac=1.0, seed=0):
    """Gabarit generique : attaques denses d'ordre 1, puis meta-attaques
    tirees au hasard (source = premisse ou noeud cache, cible = relation de
    l'ordre precedent). Les poids appris decident ensuite de ce qui subsiste."""
    rng = np.random.default_rng(seed)
    prem = np.arange(P)
    hid = np.arange(P, P + H)
    cls = np.arange(P + H, P + H + C)
    src, tgt, order = [], [], []

    def add(s, t, o):
        src.append(int(s)); tgt.append(int(t)); order.append(o)
        return len(src) - 1

    first = []
    for p in prem:
        for h in hid:
            first.append(add(p, h, 1))
    if recurrent:
        for a in hid:
            for b in hid:
                if a != b:
                    first.append(add(a, b, 1))
    for h in hid:
        for c in cls:
            first.append(add(h, c, 1))
    if skip:
        for p in prem:
            for c in cls:
                first.append(add(p, c, 1))

    base = P + H + C
    pool = np.concatenate([prem, hid])
    prev = first
    for o in range(2, max_order + 1):
        new = []
        for k in prev:
            if rng.random() > meta_frac:
                continue
            for _ in range(meta_per_rel):
                s = rng.choice(pool)
                new.append(add(s, base + k, o))
        prev = new
    return Topology(P, H, C, src, tgt, order)


# --------------------------------------------------------------------------
# Modele
# --------------------------------------------------------------------------
class NoesisNet:
    def __init__(self, d_in, topo, lam=1.0, K=40, tol=1e-7, seed=0,
                 w_init=1.5, meta_init=0.08):
        self.t = topo
        self.d = d_in
        self.lam, self.K, self.tol = lam, K, tol
        rng = np.random.default_rng(seed)
        P = topo.P
        self.Wenc = rng.normal(0, 1.0 / np.sqrt(d_in), size=(d_in, P * 3))
        self.benc = np.zeros(P * 3)
        # poids initiaux petits (~ w_init / fan_in) : regime quasi lineaire
        w0 = np.minimum(0.5, w_init / topo.fan_in[topo.tgt])
        w0 = np.where(topo.order > 1, meta_init, w0)
        self.omega = np.log(w0 / (1 - w0)) + rng.normal(0, 0.3, size=topo.E)

    # ---- parametres -------------------------------------------------------
    def params(self):
        return {"Wenc": self.Wenc, "benc": self.benc, "omega": self.omega}

    def n_params(self):
        return sum(v.size for v in self.params().values())

    @property
    def w(self):
        return sigmoid(self.omega)

    # ---- encodeur : donnees -> clamps coherents (I + O <= 1) --------------
    def encode(self, X):
        z = (X @ self.Wenc + self.benc).reshape(len(X), self.t.P, 3)
        z = z - z.max(axis=2, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=2, keepdims=True)
        return p            # p[..., 0] = I, p[..., 1] = O, p[..., 2] = indecis

    # ---- un pas de l'operateur -------------------------------------------
    def _aggregates(self, I, O, w):
        t = self.t
        Is, Ir = I[:, t.src], I[:, t.node]
        Os, Or = O[:, t.src], O[:, t.node]
        e = w * Is * Ir
        n = w * (1 - Os) * (1 - Or)                 # n = 1 - d
        ome = np.maximum(1 - e, EPS)
        omn = np.maximum(1 - n, EPS)
        A = np.exp((t.Tm @ np.log(omn).T).T)
        R = 1 - np.exp((t.Tm @ np.log(ome).T).T)
        return Is, Ir, Os, Or, ome, omn, A, R

    def _step(self, I, O, w):
        *_, A, R = self._aggregates(I, O, w)
        m, lam = self.t.free, self.lam
        return (I + lam * m * (A - I), O + lam * m * (R - O))

    def _init_state(self, p):
        B = p.shape[0]
        I = np.zeros((B, self.t.N)); O = np.zeros((B, self.t.N))
        I[:, :self.t.P] = p[:, :, 0]
        O[:, :self.t.P] = p[:, :, 1]
        return I, O

    def forward(self, X, w=None, clamps=None, K=None, store=False):
        """Iteration de Kleene depuis le bas relatif. Renvoie l'etat final."""
        w = self.w if w is None else w
        p = self.encode(X) if clamps is None else clamps
        I, O = self._init_state(p)
        traj = [(I, O)]
        K = self.K if K is None else K
        for _ in range(K):
            I2, O2 = self._step(I, O, w)
            delta = max(np.abs(I2 - I).max(), np.abs(O2 - O).max())
            I, O = I2, O2
            if store:
                traj.append((I, O))
            if delta < self.tol:
                break
        return I, O, p, traj

    # ---- lecture ----------------------------------------------------------
    def scores(self, X, alpha=1.0, **kw):
        I, O, *_ = self.forward(X, **kw)
        c = self.t.cls
        return I[:, c] * (1 - O[:, c]) ** alpha, I[:, c], O[:, c]

    def predict(self, X):
        s, _, _ = self.scores(X)
        return s.argmax(axis=1)

    # ---- perte et gradient ------------------------------------------------
    def loss_and_grad(self, X, Y, mode="unroll", neumann=60):
        """Y : one-hot (B, C). Cible : classe vraie IN (1,0), autres OUT (0,1).
        mode = 'unroll'   : retropropagation exacte dans l'iteration deroulee
        mode = 'implicit' : adjoint au point fixe (memoire constante)."""
        t, lam, m = self.t, self.lam, self.t.free
        w = self.w
        B = len(X)
        I, O, p, traj = self.forward(X, store=(mode == "unroll"))
        c = t.cls
        Ic = np.clip(I[:, c], 1e-7, 1 - 1e-7)
        Oc = np.clip(O[:, c], 1e-7, 1 - 1e-7)
        loss = -(Y * np.log(Ic) + (1 - Y) * np.log(1 - Ic)
                 + (1 - Y) * np.log(Oc) + Y * np.log(1 - Oc)).sum() / B
        gI = np.zeros_like(I); gO = np.zeros_like(O)
        gI[:, c] = (-(Y / Ic) + (1 - Y) / (1 - Ic)) / B
        gO[:, c] = (-((1 - Y) / Oc) + Y / (1 - Oc)) / B

        gw = np.zeros(t.E)

        def back(Ik, Ok, gI, gO):
            Is, Ir, Os, Or, ome, omn, A, R = self._aggregates(Ik, Ok, w)
            gA = lam * m * gI
            gR = lam * m * gO
            gl_d = (gA * A)[:, t.tgt]               # d perte / d log d_r
            gl_e = (-gR * (1 - R))[:, t.tgt]        # d perte / d log(1 - e_r)
            g_n = -gl_d / omn
            g_e = -gl_e / ome
            dw = (g_e * Is * Ir + g_n * (1 - Os) * (1 - Or)).sum(axis=0)
            gIs, gIr = g_e * w * Ir, g_e * w * Is
            gOs, gOr = -g_n * w * (1 - Or), -g_n * w * (1 - Os)
            keep = 1 - lam * m
            gI2 = gI * keep + (t.Sm @ gIs.T).T + (t.Rm @ gIr.T).T
            gO2 = gO * keep + (t.Sm @ gOs.T).T + (t.Rm @ gOr.T).T
            return gI2, gO2, dw

        if mode == "unroll":
            for Ik, Ok in reversed(traj[:-1]):
                gI, gO, dw = back(Ik, Ok, gI, gO)
                gw += dw
        else:
            # adjoint au point fixe x* : u = g + J^T u, par serie de Neumann.
            # Les coordonnees clampees recoivent le gradient total des clamps.
            gcI = np.zeros_like(gI); gcO = np.zeros_like(gO)
            uI, uO = gI * m, gO * m
            lam_save = self.lam
            self.lam = lam = 1.0                    # J de l'operateur pur G
            for _ in range(neumann):
                nI, nO, dw = back(I, O, uI, uO)
                gw += dw
                gcI += nI * (1 - m); gcO += nO * (1 - m)
                uI, uO = nI * m, nO * m
                if max(np.abs(uI).max(), np.abs(uO).max()) < 1e-12:
                    break
            self.lam = lam_save
            gI, gO = gcI, gcO

        # gradient vers l'encodeur (softmax a 3 voies par premisse)
        g = np.zeros_like(p)
        g[:, :, 0] = gI[:, :t.P]
        g[:, :, 1] = gO[:, :t.P]
        gz = p * (g - (p * g).sum(axis=2, keepdims=True))
        gz = gz.reshape(B, -1)
        grads = {"Wenc": X.T @ gz, "benc": gz.sum(axis=0),
                 "omega": gw * w * (1 - w)}
        return loss, grads

    # ---- certificat spectral (v7, Def. 8.3 et Thm 8.4) --------------------
    def majorant(self, w=None):
        """Matrice majorante M(w) des sensibilites, de taille 2N x 2N."""
        t = self.t
        w = self.w if w is None else w
        N = t.N
        rows = np.concatenate([t.tgt, t.tgt, N + t.tgt, N + t.tgt])
        cols = np.concatenate([N + t.src, N + t.node, t.src, t.node])
        vals = np.concatenate([w, w, w, w])
        return sp.csr_matrix((vals, (rows, cols)), shape=(2 * N, 2 * N)), rows, cols

    def spectral_radius(self, iters=200):
        """rho(M(w)) et son gradient par rapport a w (vecteurs de Perron).
        Iteration de puissance sur M + Id, car M est bipartie entre canaux."""
        M, rows, cols = self.majorant()
        n = M.shape[0]
        v = getattr(self, "_v", None)
        u = getattr(self, "_u", None)
        if v is None or len(v) != n:
            v = np.ones(n) / np.sqrt(n); u = v.copy()
        MT = M.T.tocsr()
        for _ in range(iters):
            v = M @ v + v; v /= np.linalg.norm(v)
            u = MT @ u + u; u /= np.linalg.norm(u)
        self._v, self._u = v, u
        rho = float(v @ (M @ v))
        uv = float(u @ v)
        E = self.t.E
        if uv < 1e-14:
            return rho, np.zeros(E)
        gM = u[rows] * v[cols] / uv
        return rho, gM.reshape(4, E).sum(axis=0)

    # ---- extraction du squelette booleen ----------------------------------
    def crisp_forward(self, X, thr=0.5):
        """Arrondit poids et premisses, puis execute le noyau booleen exact
        (plus petit point fixe = etiquetage fonde, v7 Thm 4.6)."""
        wb = (self.w > thr).astype(float)
        p = self.encode(X)
        hard = np.zeros_like(p)
        hard[np.arange(p.shape[0])[:, None], np.arange(p.shape[1])[None, :],
             p.argmax(axis=2)] = 1.0
        lam_save, tol_save = self.lam, self.tol
        self.lam, self.tol = 1.0, 0.5
        I, O, *_ = self.forward(X, w=wb, clamps=hard, K=2 * self.t.N + 1)
        self.lam, self.tol = lam_save, tol_save
        return np.rint(I), np.rint(O), wb


# --------------------------------------------------------------------------
# Entrainement
# --------------------------------------------------------------------------
class Adam:
    def __init__(self, params, lr=0.02, b1=0.9, b2=0.999):
        self.lr, self.b1, self.b2, self.k = lr, b1, b2, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params, grads):
        self.k += 1
        for k in params:
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * grads[k]
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * grads[k] ** 2
            mh = self.m[k] / (1 - self.b1 ** self.k)
            vh = self.v[k] / (1 - self.b2 ** self.k)
            params[k] -= self.lr * mh / (np.sqrt(vh) + 1e-8)


def fit(model, X, Y, epochs=200, batch=64, lr=0.02, rho_max=None,
        rho_coef=5.0, l1=0.0, seed=0, mode="unroll", verbose=0,
        Xval=None, yval=None):
    """Descente de gradient par mini-lots.
    rho_max : si fourni, penalise max(0, rho(M) - rho_max)^2, ce qui pousse
              le reseau vers la region certifiee du Thm 8.4 (rho < 1).
    l1      : penalite de parcimonie sur les poids des relations."""
    rng = np.random.default_rng(seed)
    opt = Adam(model.params(), lr=lr)
    n = len(X)
    hist = []
    for ep in range(epochs):
        perm = rng.permutation(n)
        tot = 0.0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            loss, g = model.loss_and_grad(X[idx], Y[idx], mode=mode)
            w = model.w
            if rho_max is not None:
                rho, grho = model.spectral_radius(iters=15)
                if rho > rho_max:
                    g["omega"] += rho_coef * 2 * (rho - rho_max) * grho * w * (1 - w)
            if l1 > 0:
                g["omega"] += l1 * w * (1 - w)
            opt.step(model.params(), g)
            tot += loss * len(idx)
        hist.append(tot / n)
        if verbose and (ep % verbose == 0 or ep == epochs - 1):
            msg = f"  ep {ep:4d}  perte {tot / n:.4f}"
            if Xval is not None:
                msg += f"  val {np.mean(model.predict(Xval) == yval):.3f}"
            print(msg, flush=True)
    return hist
