"""Figure du test verrouillé : resultats/p20v2_test_results.json -> resultats/fig_test.png (aucune donnée individuelle)."""
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

T = json.load(open("resultats/p20v2_test_results.json"))
INK, MUTED, GRID, ACCENT, GREY = "#1f2328", "#59636e", "#d8dee4", "#1c5cab", "#9aa4ae"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": GRID})
fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.4), gridspec_kw={"width_ratios": [1, 1.2]})

rows = [("Prior global", T["KL"]["global prior"], GREY), ("Prior vidéo\n(avis des autres spectateurs)", T["KL"]["video prior only"], GREY), ("Agent personnel", T["KL"]["base agent"], ACCENT)]
for i, (name, v, c) in enumerate(rows):
    a.barh(i, v, height=0.5, color=c); a.text(v + 0.03, i, f"{v:.3f}", va="center", fontweight="bold" if c == ACCENT else "normal")
a.set_yticks(range(3)); a.set_yticklabels([r[0] for r in rows]); a.invert_yaxis(); a.set_xlim(0, 2.3); a.set_xlabel("erreur de prévision du mélange (KL, nats) : plus bas = mieux")
a.set_title("A. Connaître la personne aide", loc="left", fontweight="bold")

P = T["paired_vs_base"]; keys = [("+ gated signals (all 3)", "3 signaux ensemble (test principal)"), ("+ gate alone: hr", "fréquence cardiaque"), ("+ gate alone: blink", "rafales de clignements"), ("+ gate alone: sweat", "sueur"), ("+ same signals ungated", "mêmes signaux, sans porte")]
for i, (k, name) in enumerate(keys):
    lo, hi = P[k]["ci"]; b.plot([lo, hi], [i, i], color=ACCENT, linewidth=2.5, solid_capstyle="round"); b.plot(P[k]["delta"], i, "o", color=ACCENT, markersize=7, markeredgecolor="white", markeredgewidth=1.5)
b.axvline(0, color=MUTED, linewidth=1); b.axvline(-0.01, color="#c0392b", linestyle="--", linewidth=1.2); b.text(-0.0097, 0.5, "seuil fixé à l'avance\n(gain de 0,01)", color="#c0392b", fontsize=8.5, va="center")
b.set_yticks(range(len(keys))); b.set_yticklabels([k[1] for k in keys]); b.invert_yaxis(); b.set_xlim(-0.012, 0.003); b.set_xticks([-0.012, -0.008, -0.004, 0]); b.set_xlabel("variation de l'erreur (nats) : négatif = mieux")
b.set_title("B. Le corps n'ajoute rien", loc="left", fontweight="bold")
for ax in (a, b): ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="x", color=GRID, linewidth=0.7); ax.set_axisbelow(True)
fig.suptitle(f"Test verrouillé, ouvert une seule fois : {T['people']} personnes jamais vues, " + f"{T['trials']:,}".replace(",", " ") + " essais", x=0.01, ha="left", fontsize=11, color=MUTED)
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig("resultats/fig_test.png", dpi=150)
