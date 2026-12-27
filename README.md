Archive: https://doi.org/10.5281/zenodo.25679700 (Concept DOI: https://doi.org/10.5281/zenodo.25679699)

# Unit-gradient rigidity beyond the first-order Sobolev hypothesis

**Peiwei Wu and Qian Peng** · December 27, 2026  
Correspondence to [Peiwei Wu](mailto:z5682221@gmail.com)

[Read the paper](main.pdf) · [LaTeX source](main.tex) · [Verification script](verify.py) · [Citation metadata](CITATION.cff)

## The result

Let $v$ be a distributionally curl-free unit field on an arbitrary open subset of $\mathbb R^n$, with $n\ge 2$ and $m=n-1$. Theorem 1 and Corollary 2 characterize local Lipschitz regularity outside a locally finite set of point vortices. Every convex neighborhood of a vortex inside the domain carries the same signed radial field about that vortex.

The classification is equivalent to local $W^{1,m}$ membership, a vanishing critical oscillation, and a smooth approximation criterion involving the length defect and every order of Hessian minor from $1$ through $m$. Critical $W^{m/q,q}_{\mathrm{loc}}$ regularity suffices for $m<q\le m+2$. In three dimensions this answers [Ignat’s Open Problem 2](https://cml.centre-mersenne.org/item/10.1142/S1793744212300012.pdf#page=12) and covers $W^{1/2,4}_{\mathrm{loc}}$.

For $n\ge 3$, Theorem 6 characterizes the fully symmetric Banach spaces $X$ on normalized volume for which $|Dv|\in X_{\mathrm{loc}}$ forces the classification for every $W^{1,1}_{\mathrm{loc}}$ solution. The exact condition is $t^{-1/m}\notin X$. For Orlicz growth $r^m/(\log r)^\alpha$, Corollary 7 gives the cutoff $\alpha\le 1$.

Theorem 8 counts centers without their signs using averaged increments. Sections 6 and 9 give counterexamples for weak and subcritical hypotheses, omitted minor orders, interior differentiability and boundary regularity. The critical fractional case $q>m+2$ is outside the result. The line measure in (29) concerns the stated cylindrical family. The mass in (22) is computed for a particular smoothing.

## Reproduction

From this directory, run

```sh
tectonic main.tex
python3 -I -B verify.py
```

The script uses the Python standard library and needs no data files. It compares integer polynomial coefficients in dimensions 2 through 5 for the adjugate recurrence, row replacements, Piola cancellations, bordered determinants and the divergence identity behind (7)–(8). Rational tests cover selected transport, geometric, scaling, tail and boundary calculations. Two independent series calculations check the final point and unit-amplitude line coefficients in (30), including the displacement averages.

The proof of the estimates in general dimension, localization, the kinetic limit and the extension and rearrangement arguments is analytic. The planar step uses the kinetic classification of Jabin, Otto and Perthame in the gradient formulation of Bochard and Ignat. The script is a finite set of checks, with no formal verification of the PDE theorem.
