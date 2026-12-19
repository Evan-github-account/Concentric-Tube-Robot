"""
Builds the IEEE-style paper as Word (.docx) and PDF from paper/results.json.

    .venv\\Scripts\\python.exe paper\\experiments.py      (numbers + figures)
    .venv\\Scripts\\python.exe paper\\build_docx.py        (paper/paper.docx, paper/paper.pdf)

Needs officecli (docx assembly, OMML equations) and Microsoft Word (PDF export).
Text markup inside paragraphs:  $...$ inline math,  \\cite{key} IEEE numeric citation,
**...** bold,  _..._ italic.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
OUT = os.path.join(HERE, "paper.docx")
PDF = os.path.join(HERE, "paper.pdf")
R = json.load(open(os.path.join(HERE, "results.json")))

# US letter, IEEE margins; two columns of 3.5 in with a 0.25 in gap
COL_TW = 5040                      # column width (twips)
BODY = "10pt"
ops: list[dict] = []
cite_order: list[str] = []


# ----------------------------------------------------------------------------- markup
def cite_num(keys: str) -> str:
    nums = []
    for k in [k.strip() for k in keys.split(",")]:
        if k not in cite_order:
            cite_order.append(k)
        nums.append(cite_order.index(k) + 1)
    return ", ".join(f"[{n}]" for n in nums)


def add(parent, typ, **props):
    ops.append({"command": "add", "parent": parent, "type": typ,
                "props": {k: str(v) for k, v in props.items()}})


def rich(text: str, first: dict, size=BODY):
    """Paragraph with inline math, citations, bold and italic."""
    text = re.sub(r"\\cite\{([^}]*)\}", lambda m: cite_num(m.group(1)), text)
    parts = re.split(r"(\$[^$]+\$|\*\*[^*]+\*\*|_[^_\s][^_]*_)", text)
    started = False
    for p in parts:
        if not p:
            continue
        if not started:
            # the paragraph itself carries the first plain run
            plain = p if not (p.startswith("$") or p.startswith("**") or
                              (p.startswith("_") and p.endswith("_") and len(p) > 2)) else ""
            add("/body", "paragraph", text=plain, size=size, **first)
            started = True
            if plain:
                continue
        if p.startswith("$") and p.endswith("$"):
            add("/body/p[last()]", "equation", mode="inline", formula=p[1:-1])
        elif p.startswith("**") and p.endswith("**"):
            add("/body/p[last()]", "run", text=p[2:-2], bold="true", size=size)
        elif p.startswith("_") and p.endswith("_") and len(p) > 2:
            add("/body/p[last()]", "run", text=p[1:-1], italic="true", size=size)
        else:
            add("/body/p[last()]", "run", text=p, size=size)


def para(text, indent=True, **kw):
    first = {"align": "justify", "spaceAfter": "0pt", "spaceBefore": "0pt"}
    if indent:
        first["firstLineIndent"] = "245"
    first.update(kw)
    rich(text, first)


eq_no = [0]


def eq(formula, label=None):
    """Display equation, centered in the column, number flush right."""
    eq_no[0] += 1
    add("/body", "paragraph", text="", spaceBefore="3pt", spaceAfter="3pt")
    add("/body/p[last()]", "tab", pos=COL_TW // 2, val="center")
    add("/body/p[last()]", "tab", pos=COL_TW, val="right")
    add("/body/p[last()]", "run", text="\t")
    add("/body/p[last()]", "equation", mode="inline", formula=formula)
    add("/body/p[last()]", "run", text=f"\t({eq_no[0]})", size=BODY)
    if label:
        EQ[label] = eq_no[0]


EQ: dict = {}
sec_no = [0]
sub_no = [0]
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]


def section(title):
    sec_no[0] += 1
    sub_no[0] = 0
    add("/body", "paragraph", text=f"{ROMAN[sec_no[0] - 1]}. {title}", align="center",
        size=BODY, smallcaps="true", spaceBefore="8pt", spaceAfter="4pt", keepNext="true")


def subsection(title):
    sub_no[0] += 1
    add("/body", "paragraph", text=f"{chr(64 + sub_no[0])}. {title}", italic="true",
        size=BODY, spaceBefore="4pt", spaceAfter="2pt", keepNext="true")


fig_no = [0]


def figure(png, caption, width="8.6cm"):
    fig_no[0] += 1
    add("/body", "picture", src=os.path.join(FIG, png).replace("\\", "/"), width=width)
    ops.append({"command": "set", "path": "/body/p[last()]",
                "props": {"align": "center", "spaceBefore": "6pt", "keepNext": "true"}})
    rich(f"Fig. {fig_no[0]}. " + caption,
         {"align": "justify", "spaceAfter": "8pt", "spaceBefore": "2pt"}, size="8pt")
    return fig_no[0]


tab_no = [0]
tables: list = []


def table(title, rows, col_widths=None, align=None):
    """IEEE table: caption above (TABLE I + title in small caps), 8 pt cells."""
    tab_no[0] += 1
    add("/body", "paragraph", text=f"TABLE {ROMAN[tab_no[0] - 1]}", align="center",
        size="8pt", spaceBefore="8pt", spaceAfter="0pt", keepNext="true")
    add("/body", "paragraph", text=title, align="center", size="8pt", smallcaps="true",
        spaceAfter="3pt", keepNext="true")
    nr, nc = len(rows), len(rows[0])
    props = {"rows": nr, "cols": nc, "width": f"{COL_TW}",
             "border.all": "none", "border.top": "single;6;000000",
             "border.bottom": "single;6;000000"}
    if col_widths:
        props["colWidths"] = ",".join(str(w) for w in col_widths)
    add("/body", "table", **props)
    tables.append((len(tables) + 1, rows, align))
    return tab_no[0]


def fmt(v, d=2):
    return f"{v:.{d}f}"


def sci(v):
    m, e = f"{v:.1e}".split("e")
    return f"{m}e{int(e)}"


# ----------------------------------------------------------------------------- numbers
beam = R["beam"]
eqv = R["equivalence"]
tm = R["timing"]
gr = R["gravity"]
nn = R["neural"]
floor = R.get("symmetry_floor_mm", {})
tubes = R["tubes"]
gh, gu = gr["horizontal"], gr["up"]
nn_free = nn["free"]
nn_sym = nn["horizontal, symmetric net"]
nn_gen = nn["horizontal, general net"]

# ============================================================================= content
# --- title block (single column) ---
add("/body", "paragraph", text="Gravity-Aware Cosserat-Rod Kinematics for Three-Tube "
    "Concentric Tube Robots: Branch-Consistent Solution, Elastic Stability, and Learned "
    "Surrogates", align="center", size="22pt", spaceAfter="10pt")
add("/body", "paragraph", text="First Author, Second Author, and Third Author", align="center",
    size="11pt", spaceAfter="2pt")
add("/body", "paragraph", text="Affiliation, City, Country (e-mail: author@example.com)",
    align="center", size="9pt", italic="true", spaceAfter="12pt")

abstract = (
    "Concentric tube robots (CTRs) are usually described by the torsionally compliant "
    "Cosserat-rod model without external loads. When the robot is mounted horizontally or "
    "obliquely, however, the weight of the tubes bends the backbone and the load-free model "
    "is biased. This paper presents a gravity- and tip-load-aware kinematic model of a "
    "three-tube, six-degree-of-freedom CTR together with the numerical machinery that makes "
    "it a drop-in replacement for the load-free model. The internal force and moment are "
    "carried as states, and the resulting boundary value problem with n + 5 unknowns is "
    "solved by shooting. We prove that the formulation reduces exactly to the load-free model "
    "at zero load, introduce a homotopy that scales the loads together with the "
    "torsion-bending coupling so that the loaded solution stays on the equilibrium branch of "
    "the load-free one, and use the determinant of the full shooting Jacobian as an elastic "
    "stability measure that coincides with the established load-free measure at zero load. "
    f"The model agrees with Euler-Bernoulli beam theory within {abs(beam[0]['diff_pct']):.1f}% "
    f"and with the load-free model within {sci(eqv['max_tip_diff_mm'])} mm at zero load. For a "
    f"representative Nitinol tube set, gravity displaces the tip by {fmt(gh['mean_mm'])} mm on "
    f"average and up to {fmt(gh['max_mm'])} mm in horizontal mounting, at about "
    f"{tm['loaded']['fk_cold_ms'] / tm['free']['fk_cold_ms']:.1f} times the computational "
    "cost. We further show that gravity across the insertion axis breaks the rotational "
    "symmetry exploited by learned forward models and quantify the resulting accuracy floor.")
rich("Abstract\u2014" + abstract, {"align": "justify", "bold": "true", "spaceAfter": "4pt"},
     size="9pt")
rich("Index Terms\u2014Concentric tube robots, continuum robots, Cosserat rod, kinematics, "
     "gravity, elastic stability, neural networks.",
     {"align": "justify", "bold": "true", "italic": "true", "spaceAfter": "10pt"}, size="9pt")
add("/body", "section", type="continuous")           # two-column body from here

# --- I. Introduction ---
section("Introduction")
para("Concentric tube robots consist of nested, precurved superelastic tubes that are "
     "translated and rotated at their bases \\cite{sears2006steerable, webster2009mechanics, "
     "dupont2010design}. The elastic interaction of the tubes determines the shape of the "
     "backbone, which makes CTRs attractive for minimally invasive surgery, where they act as "
     "thin, dexterous needles or manipulators \\cite{burgnerkahrs2015survey, "
     "gilbert2016stateoftheart}. Model-based control, planning, and workspace analysis all "
     "require a forward kinematic model that maps the six joint values of a three-tube robot "
     "to the backbone shape and the tip pose.", indent=False)
para("The most widely used model is the torsionally compliant Cosserat-rod model without "
     "external loads \\cite{dupont2010design, rucker2010equilibrium}. It captures the twisting "
     "of the tubes, which causes the snapping instabilities studied in "
     "\\cite{gilbert2016stability}, and it can be evaluated in about a millisecond. Its "
     "neglect of external loads is justified for a vertical robot, but a CTR is often mounted "
     "horizontally or at an angle, and its tubes are long and slender. For the tube set used "
     "in this paper the weight alone moves the tip by several millimetres. The geometrically "
     "exact model of Rucker et al. \\cite{rucker2010geometrically} includes distributed and "
     "tip loads, but using it in place of the load-free model raises practical questions: "
     "which of several equilibria the solver returns, how elastic stability is measured, and "
     "what the loads mean for data-driven surrogates.")
para("This paper addresses these questions for a three-tube robot. Its contributions are:")
for i, c in enumerate([
    "a formulation of the externally loaded model with the internal moment as a state and a "
    "proof that it reduces exactly to the load-free model when the loads vanish;",
    "a homotopy that scales the loads and the torsion-bending coupling together, so the "
    "loaded solution is found on the same equilibrium branch as the load-free one, and a "
    "branch-consistent selection of stable equilibria;",
    "an elastic stability measure for the loaded model, the determinant of the full shooting "
    "Jacobian, which coincides with the load-free measure at zero load;",
    "a quantification of the gravity-induced tip error over the workspace and of its effect "
    "on rotation-equivariant neural forward models, including an accuracy floor that no such "
    "model can beat;",
    "an open implementation (Python, JIT-compiled integrator, graphical interface) used for "
    "all results."]):
    para(f"{i + 1}) " + c, indent=True)

# --- II. Related work ---
section("Related Work")
para("Early CTR models assumed torsionally rigid tubes and piecewise constant curvature "
     "\\cite{sears2006steerable, webster2010review}. Webster et al. \\cite{webster2009mechanics}"
     " and Dupont et al. \\cite{dupont2010design} showed that torsion must be included to "
     "predict the shape accurately, and Rucker et al. \\cite{rucker2010equilibrium} derived "
     "the load-free equilibrium equations from an energy formulation. The externally loaded, "
     "geometrically exact model \\cite{rucker2010geometrically} adds the force and moment "
     "balance of Cosserat rod theory; it has since been extended to dynamics "
     "\\cite{till2019realtime}. Gilbert et al. \\cite{gilbert2016stability} related elastic "
     "stability to the Jacobian of the shooting problem and proposed a design test for "
     "snap-free tube sets. Data-driven forward and inverse kinematics have been learned from "
     "simulated and measured data \\cite{grassmann2018learning}. In contrast to these works, "
     "we focus on making the loaded model a consistent replacement for the load-free one: same "
     "branch, same stability measure at zero load, and a clear account of what the loads do "
     "to learned surrogates.", indent=False)

# --- III. Kinematic model ---
section("Kinematic Model")
subsection("Robot and Joint Space")
para("Tube $i = 1, 2, 3$ (1 = innermost) has length $L_i$, a straight proximal part and a "
     "precurved distal part of length $L_{c,i}$ with curvature $\\kappa_i$, outer and inner "
     "diameters, bending stiffness $k_{ib} = E_i I_i$ and torsional stiffness "
     "$k_{it} = G_i J_i$. The joints are the base translations $\\beta_i \\le 0$ and the base "
     "rotations $\\alpha_i$. With arc length $s$ measured from the base plate, tube $i$ "
     "occupies $s \\in [0, d_i]$ with $d_i = \\beta_i + L_i$. The tubes may not pass each "
     "other and every outer tube must protrude from the base:", indent=False)
eq(r"\beta_1 \le \beta_2 \le \beta_3 \le 0, \quad d_1 \ge d_2 \ge d_3 \ge d_{min}", "limits")
para("These constraints are a box in the reparameterization "
     "$x_3 = \\beta_3$, $\\beta_i = \\beta_{i+1} - x_i (L_i - L_{i+1})$ with "
     "$x_i \\in [0, 1]$, which lets every solver enforce the joint limits exactly.")
f_sch = figure("schematic.png", "Three-tube CTR with the joint variables, drawn from a "
               "computed load-free shape: each tube is translated ($\\beta_i$) and rotated "
               "($\\alpha_i$) by a carriage behind the base plate; the arc length $s$ starts at "
               "the base plate. External loads of the loaded model: the distributed weight "
               "$\\mathbf{f} = \\rho \\mathbf{g} \\sum A_i$ (here a horizontal mount) and a tip "
               "force and moment.")
para(f"Fig. {f_sch} illustrates these quantities and the loads introduced in "
     "Section III-C.")

subsection("Load-Free Model")
para("The backbone has position $\\mathbf{p}(s)$ and orientation $\\mathbf{R}(s)$ (the "
     "material frame of tube 1) with")
eq(r"\mathbf{p}' = \mathbf{R} \mathbf{e}_3, \quad \mathbf{R}' = \mathbf{R} \hat{\mathbf{u}}",
   "kin")
para("where $\\mathbf{u} = [u_x, u_y, u_{1z}]^T$ is the backbone curvature and $(\\cdot)'$ "
     "denotes $d/ds$. With $\\theta_i = \\psi_i - \\psi_1$ the twist of tube $i$ relative to "
     "tube 1, $K = \\sum_i k_{ib}$ over the tubes present at $s$, and "
     "$\\mathbf{u}^*_i = [\\kappa_i, 0, 0]^T$ on the curved part, the bending curvature and "
     "the torsion follow from \\cite{dupont2010design, rucker2010equilibrium}")
eq(r"\mathbf{u}_{xy} = K^{-1} \sum_i k_{ib} \mathbf{R}_z(\theta_i) \mathbf{u}^*_{i,xy}",
   "bendfree")
eq(r"\psi_i' = u_{iz}, \quad u_{iz}' = \frac{k_{ib}}{k_{it}} (u_{ix} u^*_{iy} - u_{iy} u^*_{ix})",
   "torsion")
para("with $\\mathbf{u}_{i,xy} = \\mathbf{R}_z(\\theta_i)^T \\mathbf{u}_{xy}$. The straight "
     "transmission behind the base plate gives the base condition and the free distal end the "
     "tip condition of every tube:")
eq(r"\psi_i(0) = \alpha_i - \beta_i u_{iz}(0), \quad u_{iz}(d_i) = 0", "bcfree")
para("The $n = 3$ unknown base torsions $u_{iz}(0)$ are found by shooting: ({eq:kin})-({eq:torsion}) are "
     "integrated from the base and a Newton method drives the tip residuals of ({eq:bcfree}) to zero.")

subsection("Model with External Loads")
para("Following \\cite{rucker2010geometrically}, the internal force $\\mathbf{n}(s)$ and "
     "moment $\\mathbf{m}(s)$ of the tube bundle, both in the base frame, obey the static "
     "balance")
eq(r"\mathbf{n}' = -\mathbf{f}, \quad \mathbf{m}' = -\mathbf{p}' \times \mathbf{n}, "
   r"\quad \mathbf{f} = \rho \mathbf{g} \sum_{i \in P(s)} A_i", "balance")
para("where $\\mathbf{f}$ is the weight per unit length of the tubes present at $s$ (cross "
     "sections $A_i$, density $\\rho$, gravity $\\mathbf{g}$ in the base frame). The moment "
     "of the bundle in the backbone frame is $\\sum_i \\mathbf{R}_z(\\theta_i) "
     "\\mathbf{K}_i (\\mathbf{u}_i - \\mathbf{u}^*_i)$; its $xy$ part replaces ({eq:bendfree}) by")
eq(r"\mathbf{u}_{xy} = K^{-1} [ (\mathbf{R}^T \mathbf{m})_{xy} + \sum_i k_{ib} "
   r"\mathbf{R}_z(\theta_i) \mathbf{u}^*_{i,xy} ]", "bendload")
para("while its $z$ part equals the total torsional moment, which fixes the base value of "
     "the moment from the base torsions:")
eq(r"(\mathbf{R}^T \mathbf{m})_z (0) = \sum_i k_{it} u_{iz}(0)", "mz0")
para("The torsion equation ({eq:torsion}) is unchanged because the weight exerts no distributed moment. "
     "At the tip of tube 1, a force $\\mathbf{F}$ and a moment $\\mathbf{M}$ may act:")
eq(r"\mathbf{n}(d_1) = \mathbf{F}, \quad (\mathbf{R}^T \mathbf{m})_{xy}(d_1) = "
   r"(\mathbf{R}^T \mathbf{M})_{xy}, \quad k_{1t} u_{1z}(d_1) = (\mathbf{R}^T \mathbf{M})_z",
   "bctip")
para("The other tubes keep $u_{iz}(d_i) = 0$. The shooting problem now has $n + 5$ "
     "unknowns, the base torsions, the base force and the bending part of the base moment. "
     "They are scaled to order one,")
eq(r"\mathbf{x} = [ L u_{iz}(0), \mathbf{n}(0)/F_s, (\mathbf{R}^T\mathbf{m})_{xy}(0)/M_s ], "
   r"\quad F_s = K/L^2, \quad M_s = K/L", "scaling")
para("with $L = \\max_i L_i$ and $K = \\sum_i k_{ib}$, and the residuals of ({eq:bcfree}) and ({eq:bctip}) are "
     "scaled in the same way. The state $[\\psi, u_z, \\mathbf{p}, \\mathbf{R}, \\mathbf{m}, "
     "\\mathbf{n}]$ has $2n + 18$ components and is integrated with a fixed-step fourth-order "
     "Runge-Kutta scheme on a grid that contains every tube end and every start of a curved "
     "section.")

subsection("Equivalence at Zero Load")
para("**Proposition.** If $\\mathbf{f} = \\mathbf{0}$, $\\mathbf{F} = \\mathbf{M} = "
     "\\mathbf{0}$, every solution of the load-free model ({eq:kin})-({eq:bcfree}) is a solution of the "
     "loaded model ({eq:kin}), ({eq:torsion}), ({eq:balance})-({eq:bctip}) with $\\mathbf{n} \\equiv \\mathbf{m} \\equiv "
     "\\mathbf{0}$.", indent=False)
para("_Proof._ Let $T = \\sum_i k_{it} u_{iz}$. By ({eq:torsion}) and $u^*_{iy} = 0$, "
     "$T' = -\\sum_i k_{ib} \\kappa_i u_{iy}$ with $u_{iy} = -\\sin\\theta_i u_x + "
     "\\cos\\theta_i u_y$. From ({eq:bendfree}), $K u_x = \\sum_i k_{ib}\\kappa_i\\cos\\theta_i$ and "
     "$K u_y = \\sum_i k_{ib} \\kappa_i \\sin\\theta_i$, hence $T' = u_x K u_y - u_y K u_x = "
     "0$. $T$ is also continuous where a tube ends, since $u_{iz}(d_i) = 0$. At the tip only "
     "tube 1 is present and $u_{1z}(d_1) = 0$, so $T \\equiv 0$, and by ({eq:mz0}) "
     "$\\mathbf{m}(0) = \\mathbf{0}$. With $\\mathbf{n}(0) = \\mathbf{0}$ and no loads, ({eq:balance}) "
     "gives $\\mathbf{n} \\equiv \\mathbf{m} \\equiv \\mathbf{0}$, so ({eq:bendload}) reduces to ({eq:bendfree}) "
     "and the conditions ({eq:mz0}), ({eq:bctip}) hold. \u220e", indent=False)
para("The torsional moments of the individual tubes thus cancel in a load-free equilibrium, "
     "and the coupling of torsion into bending contained in ({eq:bendload}) only becomes active under "
     "load.")

subsection("Branch-Consistent Continuation")
para("A CTR can have several equilibria for the same joint values, in particular near a "
     "snap \\cite{gilbert2016stability}. Newton's method started from an arbitrary guess, or "
     "warm-started from an unrelated pose, may therefore converge to an equilibrium that "
     "differs from the load-free prediction by centimetres even when the loads are tiny. We "
     "embed the loaded problem in the homotopy")
eq(r"\mathbf{f} \to \lambda \mathbf{f}, \quad \mathbf{F} \to \lambda \mathbf{F}, \quad "
   r"\mathbf{M} \to \lambda \mathbf{M}, \quad (\mathbf{R}^T \mathbf{m})_z(0) = \lambda "
   r"\sum_i k_{it} u_{iz}(0)", "homotopy")
para("At $\\lambda = 0$ the moment vanishes identically and the problem is exactly the "
     "load-free model, whose solution is the starting point; $\\lambda$ is then raised to 1 "
     "in four steps (twelve if a step fails). The initial force and moment of each step are "
     "taken from the static equilibrium of the current shape,")
eq(r"\mathbf{n}(0) = \mathbf{F} + \int_0^{d_1} \mathbf{f} ds, \quad \mathbf{m}(0) = "
   r"\mathbf{M} + \mathbf{p}(d_1) \times \mathbf{F} + \int_0^{d_1} \mathbf{p} \times "
   r"\mathbf{f} ds", "static")
para("For small joint steps, as in trajectory tracking or IK, the previous solution is used "
     "as a warm start, and the continuation is only run if it fails.")
f_flow = figure("flowchart.png", "Forward solve of the loaded model. Each stage is tried only "
                "if the previous one did not converge; the stability measure is evaluated on "
                "the converged solution, and an unstable equilibrium is replaced by the stable "
                "load-free branch carried to the loads.")
para(f"Fig. {f_flow} summarizes the complete forward solve, including the fallbacks and the "
     "stable-branch selection of Section III-F.")

subsection("Elastic Stability")
para("For the load-free model, Gilbert et al. \\cite{gilbert2016stability} use the "
     "determinant of $\\partial u_{iz}(d_i) / \\partial u_{iz}(0)$: it is one for "
     "non-interacting tubes, decreases towards zero before a snap and is negative on "
     "unstable equilibria. For the loaded model we use")
eq(r"S = \det ( \partial \mathbf{r} / \partial \mathbf{x} )", "stab")
para("where $\\mathbf{r}$ collects the $n + 5$ scaled residuals. Because unknowns and "
     "residuals are scaled by the same factors, $S$ is dimensionless. In all tests at zero "
     f"load, ({{eq:stab}}) agreed with the load-free measure to {sci(eqv['max_S_diff'])}. When the "
     "solver lands on an equilibrium with $S < 0$, the stable branch chosen by the load-free "
     "model is continued to the loads with ({eq:homotopy}), so both models select the same branch.")

# --- IV. IK and learned surrogates ---
section("Inverse Kinematics and Learned Surrogates")
subsection("Inverse Kinematics")
para("Inverse kinematics is solved as a bounded nonlinear least-squares problem in the box "
     "coordinates $\\mathbf{x}$ with a trust-region reflective method "
     "\\cite{branch1999trf} and a finite-difference Jacobian of the chosen model:", indent=False)
eq(r"\min_{\mathbf{x} \in [\mathbf{l}, \mathbf{h}]} \| \mathbf{p}_{tip} - \mathbf{p}_d \|^2 "
   r"+ w_a^2 \| \mathbf{z}_{tip} - \mathbf{z}_d \|^2 + w_S^2 \max(0, S_{min} - S)^2", "ik")
para("The direction term (tip axis $\\mathbf{z}_{tip}$) and the stability term are optional. "
     "For trajectories, a first solve adds a regularization towards the previous solution to "
     "stay on the same branch, and a second solve without it removes the bias. Random restarts "
     "are used if the tolerance (0.1 mm, 0.1 deg) is not met.")
subsection("Neural Forward Model")
para("A multilayer perceptron (three hidden layers of 256 SiLU units \\cite{elfwing2018silu}, "
     "Adam \\cite{kingma2015adam} with cosine learning-rate decay "
     "\\cite{loshchilov2017sgdr}) predicts the tip position, tip direction and $S$. Without "
     "loads across the base $z$ axis, a common rotation $\\delta$ of all tubes rotates the "
     "whole robot,", indent=False)
eq(r"\mathbf{p}_{tip}(\boldsymbol{\alpha} + \delta \mathbf{1}) = \mathbf{R}_z(\delta) "
   r"\mathbf{p}_{tip}(\boldsymbol{\alpha})", "equiv")
para("so the network sees only the relative rotations $\\alpha_2 - \\alpha_1$, "
     "$\\alpha_3 - \\alpha_1$ and predicts in the frame rotated by $-\\alpha_1$; ({eq:equiv}) is then "
     "satisfied exactly. Gravity with a component across $z$ breaks ({eq:equiv}). In that case the "
     "network additionally receives $\\sin\\alpha_1$, $\\cos\\alpha_1$ and predicts in the base "
     "frame. Samples are labeled by rotating the tubes from the aligned configuration to the "
     "target in small steps, which yields one consistent label per joint vector; measured "
     "data without direction or stability are handled by masking those outputs in the loss. "
     "A batched Levenberg-Marquardt method \\cite{marquardt1963} on the network gives a fast "
     "IK that can be refined with the physical model.")
subsection("Accuracy Floor of Symmetric Models")
para("If ({eq:equiv}) does not hold, any rotation-equivariant model has an irreducible error. For "
     "a pose $\\mathbf{q}$ let $\\mathbf{c}(\\delta) = \\mathbf{R}_z(-\\delta) "
     "\\mathbf{p}_{tip}(\\mathbf{q}_\\delta)$, where $\\mathbf{q}_\\delta$ adds $\\delta$ to "
     "all rotations. An equivariant model predicts the same $\\mathbf{c}$ for every "
     "$\\delta$, at best the mean $\\bar{\\mathbf{c}}$, so its RMS error is bounded below by",
     indent=False)
eq(r"e_{sym} = ( E_{\mathbf{q}, \delta} \| \mathbf{c}(\delta) - \bar{\mathbf{c}} \|^2 )^{1/2}",
   "floor")

# --- V. Implementation ---
section("Implementation")
para("The models are implemented in Python; the right-hand sides, the integrator, the "
     "residuals and the Newton iterations are compiled with Numba \\cite{lam2015numba}. The "
     "step size is 1 mm. A Tkinter interface offers tube configuration with the pairwise "
     "snapping design test, the choice of model (load-free, or gravity with a mounting preset "
     "or arbitrary vector, density, tip force and moment), forward and inverse kinematics, "
     "trajectories, workspace sampling colored by $S$, and the neural tools including import "
     "of measured samples. The loaded model is a drop-in replacement: IK, trajectories, "
     "workspace and data generation use whichever model is selected.", indent=False)

# --- VI. Results ---
section("Simulation Results")
para("All results use the tube set of Table I (Nitinol, $E$ = 58 GPa, $\\nu$ = 0.33, "
     "$\\rho$ = 6450 kg/m\u00b3) and were obtained on a laptop CPU with the scripts provided "
     "with the code.", indent=False)
t1 = table("Tube Parameters",
           [["Tube", "L (mm)", "Lc (mm)", "r (mm)", "OD (mm)", "ID (mm)"]] +
           [[str(i + 1), f"{t['L_mm']:g}", f"{t['Lc_mm']:g}", f"{t['r_mm']:g}",
             f"{t['od_mm']:g}", f"{t['id_mm']:g}"] for i, t in enumerate(tubes)])

subsection("Verification")
para("A straight tube 1 protruding 200 mm from the base (tubes 2 and 3 retracted to 1 mm) "
     "was loaded by its weight, by a tip force and by a tip moment. Table II compares the "
     "tip deflection with small-deflection beam theory. The model is about 1-2% stiffer; the "
     "value does not change when the step is reduced to 0.25 mm, so it reflects the stiff "
     "1 mm stub of the outer tubes at the base, not the discretization. At zero load, "
     f"{eqv['n']} random poses gave a largest tip difference of {sci(eqv['max_tip_diff_mm'])} mm "
     f"and a largest difference in $S$ of {sci(eqv['max_S_diff'])} between the two models, "
     "confirming the proposition and the branch consistency.", indent=False)
table("Tip Deflection of a Straight Cantilevered Tube",
      [["Load", "Model (mm)", "Beam (mm)", "Diff."]] +
      [[b["case"], fmt(b["model_mm"], 3), fmt(b["beam_mm"], 3), f"{b['diff_pct']:.1f}%"]
       for b in beam])
bs = R["beam_sweep"]
f_beam = figure("beam_sweep.png", "Tip deflection of the straight cantilevered tube under an "
                "increasing tip force: loaded Cosserat model versus linear beam theory, and the "
                "tip angle (right axis).")
para(f"Fig. {f_beam} extends the test to large loads. Up to 10 mN (17 mm deflection) the model "
     "stays within 2.2% of the linear theory; beyond that the geometrically exact model deflects less, as expected "
     f"for a large-deflection cantilever: at {bs['F_N'][-1] * 1e3:.0f} mN the deflection is "
     f"{fmt(bs['model_mm'][-1], 1)} mm instead of the linear {fmt(bs['linear_mm'][-1], 1)} mm "
     f"({100 * (bs['model_mm'][-1] / bs['linear_mm'][-1] - 1):.0f}%).")

subsection("Computational Cost")
para("Table III lists the cost of one forward evaluation, either from a cold start at a "
     "random pose or warm-started from a nearby pose, and of position IK for "
     f"{20} reachable random targets solved from the home pose. Both models solved all "
     "targets.", indent=False)
table("Computational Cost",
      [["", "Load-free", "With gravity"],
       ["FK, cold start (ms)", fmt(tm["free"]["fk_cold_ms"]), fmt(tm["loaded"]["fk_cold_ms"])],
       ["FK, warm start (ms)", fmt(tm["free"]["fk_warm_ms"]), fmt(tm["loaded"]["fk_warm_ms"])],
       ["IK, median (s)", fmt(tm["free"]["ik_median_s"]), fmt(tm["loaded"]["ik_median_s"])],
       ["IK, max (s)", fmt(tm["free"]["ik_max_s"]), fmt(tm["loaded"]["ik_max_s"])],
       ["IK success", f"{100 * tm['free']['ik_success']:.0f}%",
        f"{100 * tm['loaded']['ik_success']:.0f}%"]])

subsection("Effect of Gravity")
f1 = figure("shapes.png", "Backbone in the y-z plane for three poses, load-free (dashed) and "
            "with gravity along -y (solid), i.e., horizontal mounting. Colors: tube 1 red, "
            "tube 2 blue, tube 3 green; the arrow indicates gravity.")
f2 = figure("gravity_hist.png", "Gravity-induced tip deviation over 400 stable random poses "
            "(S > 0.5). Left: histogram for horizontal mounting (gravity across the insertion "
            "axis) and for a robot pointing up. Right: deviation versus robot length "
            "(horizontal mounting).")
para(f"Fig. {f1} shows typical shapes. Over 400 random stable poses (Fig. {f2}), horizontal "
     f"mounting moved the tip by {fmt(gh['mean_mm'])} mm on average (median "
     f"{fmt(gh['median_mm'])} mm, 95th percentile {fmt(gh['p95_mm'])} mm, maximum "
     f"{fmt(gh['max_mm'])} mm) and tilted the tip axis by {fmt(gh['mean_deg'])} deg on average. "
     f"A robot pointing up is affected far less (mean {fmt(gu['mean_mm'])} mm, maximum "
     f"{fmt(gu['max_mm'])} mm), because the weight acts mostly along the backbone. The "
     "deviation grows with the length of the robot and is dominated by the thin inner tube "
     "when it is extended. In a first run in which each pose was warm-started from the "
     "previous, unrelated pose, one pose converged to a different equilibrium and showed an "
     "apparent deviation of more than 10 mm; solving every pose independently with the "
     "continuation removed it. This illustrates why branch consistency matters when two "
     "models are compared or exchanged.", indent=False)
mo = R["mounting"]
ang_l = mo["angle_deg"]
i90 = ang_l.index(90)
f_mount = figure("mounting.png", "Gravity-induced tip deviation versus mounting angle "
                 "(0 deg: robot pointing up, 90 deg: horizontal, 180 deg: pointing down); "
                 "median and 5-95% band over 60 stable random poses.")
para(f"The mounting angle is varied continuously in Fig. {f_mount}. The median deviation "
     f"grows from {fmt(mo['median_mm'][0])} mm for a robot pointing up to "
     f"{fmt(mo['median_mm'][i90])} mm in horizontal mounting (95th percentile "
     f"{fmt(mo['p95_mm'][i90])} mm) and falls again to {fmt(mo['median_mm'][-1])} mm for a "
     "robot pointing down. The curve is close to the sine of the mounting angle, i.e., the "
     "deviation is caused by the weight component across the backbone; the axial component "
     "has little effect.")
ws = R["workspace"]
f_ws = figure("workspace.png", f"Workspace of {ws['n']} stable random poses (S > 0.5), "
              "colored by the gravity-induced tip deviation in horizontal mounting (gravity "
              "along -y). Left: side view; right: top view.")
para(f"Fig. {f_ws} shows where in the workspace the error occurs (mean "
     f"{fmt(ws['mean_mm'])} mm, maximum {fmt(ws['max_mm'])} mm). The deviation is small near "
     "the base and increases with the height of the tip, i.e., with the extended length of "
     "the thin inner tubes, while it hardly depends on the azimuth in the top view. A "
     "compensation therefore matters most for long reach, which is where a CTR is usually "
     "operated.")

subsection("Gravity and Elastic Stability")
ss = R["stability_sweep"]
f_stab = figure("stability_sweep.png", "Rotation of tube 2 through 360 deg with the curved "
                "sections of tubes 1 and 2 overlapping ($\\beta$ = [-120, -20, -60] mm). Top: "
                "stability measure S; bottom: tip deviation caused by gravity along -y and -x. "
                "The dotted line is the near-snap threshold S = 0.5.")
red_y = 100 * (1 - ss["gravity -y"]["S_min"] / ss["load-free"]["S_min"])
red_x = 100 * (1 - ss["gravity -x"]["S_min"] / ss["load-free"]["S_min"])
para(f"Fig. {f_stab} sweeps the rotation of tube 2 while the curved sections of tubes 1 and 2 "
     "overlap, the classical snapping scenario. The load-free stability measure drops to "
     f"{fmt(ss['load-free']['S_min'], 3)} at $\\alpha_2$ = {ss['load-free']['at_deg']:.0f} deg, "
     "after which the tubes snap and S jumps back. Gravity lowers the minimum to "
     f"{fmt(ss['gravity -y']['S_min'], 3)} (along -y) and {fmt(ss['gravity -x']['S_min'], 3)} "
     f"(along -x), i.e., by {red_y:.0f}% and {red_x:.0f}%, so the weight reduces the stability "
     "margin and brings the snap closer. The tip deviation is largest just before the snap, "
     "where the robot is most compliant, and depends on the direction of gravity relative to "
     "the bending plane. A snap-avoidance constraint evaluated with the load-free model would "
     "therefore be optimistic for a horizontally mounted robot.", indent=False)

subsection("Learned Surrogates")
NN_PARAGRAPH = "NNPLACEHOLDER"
para(NN_PARAGRAPH, indent=False)
table("Neural Forward Models (Validation Split)",
      [["Data / network", "Pos. RMSE (mm)", "Dir. RMSE (deg)", "Floor (mm)"],
       ["Load-free / symmetric", fmt(nn_free["pos_rmse_mm"]), fmt(nn_free["dir_rmse_deg"]),
        fmt(floor.get("free", float("nan")), 3)],
       ["Gravity -y / symmetric", fmt(nn_sym["pos_rmse_mm"]), fmt(nn_sym["dir_rmse_deg"]),
        fmt(floor.get("horizontal", float("nan")), 3)],
       ["Gravity -y / general", fmt(nn_gen["pos_rmse_mm"]), fmt(nn_gen["dir_rmse_deg"]), "0"]])

# --- VII. Discussion ---
section("Discussion")
para("The loaded model costs roughly two to three times as much as the load-free one, which "
     "is acceptable for interactive use, IK and trajectory generation. For a vertical robot "
     "the load-free model remains adequate for this tube set, but for horizontal or oblique "
     "mounting the systematic error of several millimetres is comparable to the accuracy "
     "targets of many surgical tasks and should be modeled. Several limitations remain. "
     "Friction and clearance between the tubes, the weight of the transmission behind the "
     "base plate and loads distributed along the backbone, e.g., from tissue contact, are "
     "not modeled. The stability measure ({eq:stab}) is an extension of the load-free measure "
     "whose agreement at zero load we verified numerically; a full stability analysis under "
     "load is left for future work. All results are in simulation; validation against "
     "measured shapes of a physical robot is the next step, for which the implementation "
     "already supports importing measured joint and tip data.", indent=False)

# --- VIII. Conclusion ---
section("Conclusion")
para("We presented a gravity- and tip-load-aware kinematic model of a three-tube concentric "
     "tube robot that reduces exactly to the standard load-free model at zero load, finds its "
     "solutions on the same equilibrium branch through a load and coupling homotopy, and "
     "provides a compatible elastic stability measure. Gravity displaced the tip of a "
     "representative horizontally mounted robot by up to "
     f"{fmt(gh['max_mm'])} mm, and it breaks the rotational symmetry used by learned forward "
     "models, which bounds the accuracy of symmetric networks from below. The model is a "
     "drop-in replacement in an open implementation for forward and inverse kinematics, "
     "trajectories, workspace analysis and neural surrogates.", indent=False)

# --- References ---
add("/body", "paragraph", text="References", align="center", size=BODY, smallcaps="true",
    spaceBefore="8pt", spaceAfter="4pt", keepNext="true")
REF_MARK = len(ops)


# ----------------------------------------------------------------------------- bib
def bib_entries():
    """Minimal BibTeX reader for references.bib -> IEEE reference strings."""
    src = open(os.path.join(HERE, "references.bib"), encoding="utf-8").read()
    out = {}
    for m in re.finditer(r"@(\w+)\{([^,]+),(.*?)\n\}", src, re.S):
        kind, key, body = m.group(1).lower(), m.group(2).strip(), m.group(3)
        f = {k.lower(): re.sub(r"[{}]", "", v).strip()
             for k, v in re.findall(r"(\w+)\s*=\s*\{(.*?)\},?\s*\n", body + "\n", re.S)}

        def names(s):
            ns = []
            for a in s.split(" and "):
                if "," in a:
                    last, first = a.split(",", 1)[0], a.split(",")[-1]
                    suffix = a.split(",")[1].strip() if a.count(",") == 2 else ""
                else:
                    parts = a.split()
                    last, first, suffix = parts[-1], " ".join(parts[:-1]), ""
                ini = " ".join(p[0] + "." for p in re.split(r"[\s]+", first.strip()) if p)
                ini = re.sub(r"(\w)\.-(\w)", r"\1.-\2.", ini)
                ns.append(f"{ini} {last.strip()}" + (f" {suffix}" if suffix else ""))
            if len(ns) > 2:
                return ", ".join(ns[:-1]) + ", and " + ns[-1]
            return " and ".join(ns)

        a = names(f.get("author", ""))
        t = f.get("title", "")
        if kind == "article":
            s = (f'{a}, "{t}," {f.get("journal", "")}, vol. {f.get("volume", "")}'
                 + (f', no. {f["number"]}' if "number" in f else "")
                 + f', pp. {f.get("pages", "").replace("--", "\u2013")}, {f.get("year", "")}.')
        else:
            s = (f'{a}, "{t}," in {f.get("booktitle", "")}'
                 + (f', pp. {f["pages"].replace("--", chr(8211))}' if "pages" in f else "")
                 + f', {f.get("year", "")}.')
        out[key] = s
    return out


refs = bib_entries()
missing = [k for k in cite_order if k not in refs]
if missing:
    sys.exit(f"missing references: {missing}")
for i, k in enumerate(cite_order):
    add("/body", "paragraph", text=f"[{i + 1}]\t{refs[k]}", size="8pt", align="justify",
        indent="400", hangingIndent="400", spaceAfter="1pt")


# ----------------------------------------------------------------------------- NN text
def nn_text():
    fl = floor
    return (
        "Table IV compares networks trained on 3000 samples generated with each model "
        f"(1000 epochs). On load-free data the symmetric network reached "
        f"{fmt(nn_free['pos_rmse_mm'])} mm. Its accuracy floor ({{eq:floor}}) is "
        f"{fmt(fl.get('free', 0), 3)} mm, i.e., ({{eq:equiv}}) holds exactly. With horizontal gravity "
        f"the floor of any symmetric model rises to {fmt(fl.get('horizontal', 0), 3)} mm, "
        f"while for a robot pointing up it stays at {fmt(fl.get('up', 0), 3)} mm. With the "
        f"training budget used here, the symmetric network ({fmt(nn_sym['pos_rmse_mm'])} mm) "
        f"was still more accurate than the general one ({fmt(nn_gen['pos_rmse_mm'])} mm), "
        "because the network error is well above the floor and the general network must learn "
        "the dependence on the absolute rotation from the same amount of data. The floor "
        "becomes the limiting factor only once the network error approaches it; the symmetric "
        "architecture is then biased, and the general one is required. For measured data from "
        "a robot that is not vertical, the symmetry should not be assumed.")


ops_json = []
for o in ops:
    o = json.loads(json.dumps(o))
    pr = o.get("props", {})
    if pr.get("text") == NN_PARAGRAPH:
        pr["text"] = nn_text()
    if "text" in pr:      # equation references by label, resolved after all equations exist
        pr["text"] = re.sub(r"\{eq:(\w+)\}", lambda m: str(EQ[m.group(1)]), pr["text"])
    ops_json.append(o)
left = [o["props"]["text"] for o in ops_json if "{eq:" in o.get("props", {}).get("text", "")]
if left:
    sys.exit(f"unresolved equation labels: {left[:2]}")


# ----------------------------------------------------------------------------- build
def run(*args, check=True):
    r = subprocess.run(["officecli", *args], capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    if check and r.returncode != 0:
        sys.exit(f"officecli {' '.join(args[:3])} failed:\n{r.stdout}\n{r.stderr}")
    return r.stdout


run("close", OUT, check=False)          # release a resident left from an earlier run
if os.path.exists(OUT):
    os.remove(OUT)
run("create", OUT)
head = [{"command": "set", "path": "/", "props": {"docDefaults.font": "Times New Roman",
                                                   "docDefaults.fontSize": BODY}}]
batch = os.path.join(HERE, "_batch.json")
json.dump(head + ops_json, open(batch, "w", encoding="utf-8"), ensure_ascii=False)
res = run("batch", OUT, "--input", batch, "--json", check=False)
if not res or '"atomicRolledBack": true' in res:
    fails = [m for m in re.findall(r'"error": "([^"]+)"', res)]
    print("\n".join(fails[:10]) or res[-2000:])
    sys.exit("batch failed")
os.remove(batch)

# page set-up: US letter, IEEE margins; title block single column, body two columns
geo = {"pageWidth": "21.59cm", "pageHeight": "27.94cm", "marginTop": "1.9cm",
       "marginBottom": "2.54cm", "marginLeft": "1.59cm", "marginRight": "1.59cm"}
cmds = [{"command": "set", "path": "/section[1]", "props": geo},
        {"command": "set", "path": "/section[2]",
         "props": dict(geo, columns="2", columnSpace="0.635cm")}]
# table cells
for tno, rows, _ in tables:
    for r_i, row in enumerate(rows):
        for c_i, txt in enumerate(row):
            p = {"text": txt, "size": "8pt", "align": "left" if c_i == 0 else "center"}
            if r_i == 0:
                p["bold"] = "false"
            cmds.append({"command": "set",
                         "path": f"/body/tbl[{tno}]/tr[{r_i + 1}]/tc[{c_i + 1}]", "props": p})
    cmds.append({"command": "set", "path": f"/body/tbl[{tno}]/tr[1]/tc[1]",
                 "props": {"border.bottom": "single;4;000000"}})
    for c_i in range(2, len(rows[0]) + 1):
        cmds.append({"command": "set", "path": f"/body/tbl[{tno}]/tr[1]/tc[{c_i}]",
                     "props": {"border.bottom": "single;4;000000"}})
json.dump(cmds, open(batch, "w", encoding="utf-8"), ensure_ascii=False)
res = run("batch", OUT, "--input", batch, "--json", check=False)
os.remove(batch)
if '"atomicRolledBack": true' in res:
    print(res[-3000:])
    sys.exit("layout batch failed")
# the two-column section must start on the same page (continuous break)
run("raw-set", OUT, "/document", "--xpath", "//w:body/w:sectPr/w:pgSz", "--action",
    "insertbefore", "--xml", '<w:type w:val="continuous"/>')
run("add", OUT, "/", "--type", "footer", "--prop", "type=default", "--prop", "align=center",
    "--prop", "size=8pt", "--prop", "field=page")
run("close", OUT)
print(run("validate", OUT, check=False).strip()[:400])


def to_pdf():
    ps = (f"$w = New-Object -ComObject Word.Application; $w.Visible = $false; "
          f"$w.DisplayAlerts = 0; try {{ $d = $w.Documents.Open('{OUT}', $false, $true); "
          f"$d.ExportAsFixedFormat('{PDF}', 17); $d.Close(0) }} finally {{ $w.Quit() }}")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True,
                       text=True)
    if r.returncode != 0:
        print("PDF export failed:", r.stderr[-800:])
    else:
        print("PDF:", PDF)


if "--no-pdf" not in sys.argv:
    to_pdf()
print("DOCX:", OUT, "| equations:", eq_no[0], "| figures:", fig_no[0], "| tables:", tab_no[0],
      "| references:", len(cite_order))
