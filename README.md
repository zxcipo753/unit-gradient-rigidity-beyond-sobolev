# Unit-gradient rigidity beyond the first-order Sobolev hypothesis

**Peiwei Wu and Qian Peng** · December 27, 2026  
Corresponding author [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)  
[Zenodo concept DOI 10.5281/zenodo.25679699](https://doi.org/10.5281/zenodo.25679699)

[Paper](main.pdf) · [LaTeX source](main.tex) · [Verification script](verify.py) · [Citation metadata](CITATION.cff)

## The local theorem

Let $m=n-1$ and $p=m+2$ in dimension $n\ge 2$. Consider a measurable unit field $v$ on an open subset of the interior of a smooth Riemannian manifold, with $d(v^\flat)=0$ in distributions. For each small interior ball $B$, transport the vectors in $B_\rho(x)$ to $x$ along minimizing geodesics and denote their mean squared deviation from their mean by $V_\rho(x)$.

**Theorem 1** characterizes rigidity by the condition

$$
\liminf_{\rho\downarrow 0}\rho^{-m}\int_B V_\rho(x)^{p/2}\,d\mathrm{vol}_g(x)=0
$$

on every such ball. This is equivalent to local $W^{1,m}$ regularity of $v$ and to smooth approximation of its local potential with vanishing length defect weighted by Hessian minors. All orders from $1$ through $m$ must be tested on the same sequence. No gradient cap on the approximants is needed.

The potential is locally $C^{1,1}$ outside a locally finite set of centers. At a center $P$ it equals $u(P)+\alpha_P d_g(P,\cdot)$ with a single sign on every minimizing normal star about $P$ in the domain. In Euclidean space this gives the signed radial field on every convex neighborhood. Corollary 3 answers [Ignat’s Open Problem 2](https://cml.centre-mersenne.org/item/10.1142/S1793744212300012.pdf#page=12) in three dimensions and includes $W^{1/2,4}_{\mathrm{loc}}$. In general $W^{m/q,q}_{\mathrm{loc}}$ suffices for $m<q\le m+2$. The strong critical case $q>m+2$ is outside the result.

## Further results

- **Theorem 2 and Sections 9–10.** For $W^{1,1}_{\mathrm{loc}}$ fields with $|\nabla v|\in X_{\mathrm{loc}}$, rigidity on every open subset of a fixed manifold holds exactly when $t^{-1/m}\notin X$. The theorem specifies the symmetry assumptions on the Banach function lattice and uses normalized volume. Tilted tubes give necessity on each metric. For $m>1$ the Orlicz cutoff for growth $r^m/(\log r)^\alpha$ is $\alpha\le 1$.
- **Theorem 9.** Rescaled increments count centers without signs. A different scaling gives a length measure on the axis of the tilted tubes. Equation (39) gives the three-dimensional coefficients.
- **Section 12.** Under the rigidity hypotheses there is a uniform count on each relatively compact Lipschitz domain in the interior. Corollary 10 assumes a complete connected manifold without boundary and a global real potential. Singular solutions have one pole in the noncompact case and two centers in the compact case.
- **Section 13 and Appendix A.** Euclidean examples show the limits of boundary regularity, small weak norms and tests omitting a minor order. The appendix proves flat shear cancellation by adjugate identities. Sections 3–8 give the argument with curvature, using Jacobi fields, a scalar Volterra equation and projection along calibrated segments.

## Reproduction

From the directory containing the five files, run

~~~sh
tectonic -X compile main.tex
python3 -I -B -W error verify.py
~~~

The script uses Python 3.8 or later with the standard library. It checks polynomial identities in Appendix A for dimensions 2–5, the exterior commutator through $m=7$, and Jacobi and Riccati expansions for polynomial curvature data with $m=1,\ldots,4$. It recovers eight Volterra coefficients for each sign and dimension. The backward test checks the signed kernel and $(-\sigma)^m m!$. The prefactor $\sigma$ in (12) cancels in (13) and is checked analytically in Proposition 5.

Further tests cover the entropy flux in constant frames, warped Hessian examples, scaling and tail identities, and rational enclosures of the two coefficients in (39) at unit amplitude. The measure bounds, compactness, function space arguments and classification are proved analytically in the paper.
