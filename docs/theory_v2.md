# Theory of the second-generation hybrids

This note defines two new model families for `gatedphys`, states what can
be shown about them and under which assumptions, and separates those
statements from the empirical hypotheses that the benchmark has to test.
The implementation spec is `DESIGN_V2.md` at the repository root. The
experimental protocol, with the primary outcomes and the analysis plan, is
`docs/protocol_v2.md`; it is fixed before any V2 result exists.

Revision 2 follows an independent review. The main changes are listed at
the end of the protocol file.

## 1. Observations that motivate the design

All numbers in this section come from `results/benchmark/` (five model
seeds on one fixed dataset per task). These results were inspected before
the design was written. They are development evidence for this design and
cannot confirm it.

1. On `heat_exact`, where the prior is exact, the gated hybrid's mean
   weight on the prior is 0.845 on the test split and 0.404 on the OOD
   split, and its OOD NRMSE is 0.128 against 0.045 for the prior alone.
   Its gate is a free function of the inputs, and nothing in the model
   makes it return to the prior outside the training range.
2. On `oscillator_inverse` the residual hybrid ends at zeta = 0.192 and
   omega = 1.93, close to their starting values 0.2 and 1.8 (true 0.08 and
   2.5), while it has the lowest OOD NRMSE (0.053). On `heat_inverse` it
   gives D = 0.0795 (true 0.1).
3. Fits that use the prior alone are biased: omega = 2.667 on the
   oscillator, D = 0.0881 on `heat_inverse`, a = 0.00510 on `battery_sim`
   (cells drawn around 0.0045).
4. With 5 % of the training units on `nasa_battery`, the test NRMSE is
   2.457 for the residual hybrid and 1.265 for the gated hybrid, against
   0.175 for the prior.
5. The prior alone has the lowest OOD NRMSE on 3 of 12 tasks
   (`heat_exact`, `rain_sensor`, `cml_openmesh`).

The design adds four mechanisms: a sparse symbolic term between the prior
and the network (aimed at items 2 and 3), a penalty that discourages the
network from fitting along the directions the parametric part can explain
(item 2), a fixed support kernel that switches the network and the local
gate off away from the training inputs (items 1 and 5), and held-out
shrinkage of the network (item 4). Whether each mechanism has the intended
effect is an empirical question; Section 7 lists the hypotheses.

## 2. Setting and notation

A task gives inputs $x \in \mathbb R^{d}$, targets $y \in \mathbb R^{m}$
and one or more physics priors $P_k(x;\theta_k)$, $k = 1,\dots,K$, with
$P_1$ the task's existing prior. Losses are in standardised target units.
The training inputs $x_1,\dots,x_n$ define

$$
\langle u, v\rangle_n = \frac{1}{n}\sum_{i=1}^n u(x_i)^\top v(x_i),\qquad
\|u\|_n^2 = \langle u,u\rangle_n .
$$

A library is a finite set of named functions $\phi_1,\dots,\phi_p$. It
acts in one of two places.

- Output placement: $S(x;\xi) = \Phi(x)\,\xi$ is added to the prediction.
- Right-hand-side (RHS) placement, for one-step ODE tasks: the library is
  added to the vector field,
  $\dot s = F(s,x,\tau;\theta) + \Phi(s,x,\tau)\,\xi$, and the one-step map
  $M(x;\theta,\xi)$ is the RK4 integral of the augmented field over
  $\Delta t$. The coefficients are then in the units of the governing
  equation.

$M(x;\beta)$, with $\beta = (\theta,\xi)$, is the prior plus the symbolic
term. Its sensitivities at a point $\beta_0$ are
$T(x) = \partial M/\partial\theta$ and $\Psi(x) = \partial M/\partial\xi$.
For an active set $A \subseteq \{1,\dots,p\}$,
$a_A(x) = [T(x), \Psi_A(x)]$ and $G_A = \langle a_A, a_A^\top\rangle_n$.
Under output placement with a prior linear in $\theta$, $M$ is linear in
$\beta$ and $a_A$ does not depend on $\beta_0$. Under RHS placement, or
with a nonlinear prior, $a_A$ is a local derivative.

## 3. The models

### 3.1 Symbolic residual hybrid (`symres`)

$$
\hat y(x) = M(x;\hat\beta) \;+\; \hat\alpha\,\kappa(x)\, f\big([x, M(x;\hat\beta)]\big).
$$

- $M = P + S$, fitted in stage A without the network (Section 4).
- $f$ is an MLP of the existing kind with a zero-initialised last layer,
  trained in stage B with $\hat\beta$ frozen.
- $\kappa(x) \in [0,1]$ is a fixed support kernel (Section 3.3).
- $\hat\alpha \in [0,1]$ is fitted in stage C on calibration units that
  play no other role (Section 3.4).

### 3.2 Support-aware mixture of physics experts (`mixture`)

Each prior gets its own symbolic correction from stage A, giving experts
$E_k = P_k(\cdot;\hat\theta_k) + S_k(\cdot;\hat\xi_k)$. Then

$$
\hat y(x) = \sum_{k=1}^{K} \pi_k(x)\,E_k(x) + \hat\alpha\,\kappa(x)\,f\big([x, \bar E(x)]\big),\qquad
\pi(x) = \kappa(x)\,\operatorname{softmax}\!\big(h(z(x))\big) + \big(1-\kappa(x)\big)\,\bar w ,
$$

with $\bar E = \sum_k \pi_k E_k$, $z = [x, E_1,\dots,E_K]$ in standardised
units, $h$ a gate network of the existing size, and $\bar w$ the global
stacking weights (Wolpert, 1992; Breiman, 1996), fitted on out-of-fold
expert predictions:

$$
\bar w = \arg\min_{w \in \Delta_K} \sum_{i \in \text{train}} \Big\| y_i - \sum_k w_k E_k^{(-f(i))}(x_i)\Big\|^2 ,
$$

where $E_k^{(-f(i))}$ is expert $k$ refitted without the fold that
contains the unit of row $i$.

The seed idea of a gate over all branches, including the symbolic and the
network branch, is kept as the ablation `mixture:convex`, in which the
network is a convex $(K+1)$-th branch. The default keeps the symbolic and
network parts additive, so that the prior stays the base of each expert
and the network has no weight off the support.

### 3.3 Support kernel

Let $R$ be at most 2048 standardised training inputs, $d_k(x)$ the
distance from the standardised $x$ to its $k$-th nearest neighbour in $R$
($k = 10$), and $q > 0$ the 0.99 quantile of the leave-one-out distances
inside $R$. Then

$$
\kappa(x) = \exp\!\Big(-\frac{\big[(d_k(x)/q - 1)_+\big]^2}{2 s^2}\Big),\qquad s = 0.5 .
$$

$\kappa = 1$ inside the 99 % radius, 0.14 at twice the radius and 0.011 at
2.5 times. It has no trainable parameter. Nearest-neighbour distances are
used for out-of-distribution detection (Sun et al., 2022) and distance
awareness for uncertainty (Liu et al., 2020); here the kernel scales the
learned parts of the model. Distances in raw standardised inputs are a
crude measure of support when the input dimension is large; the report
gives the distribution of $\kappa$ per split.

### 3.4 Sample use

All selection steps use only the training and validation units of the
existing splits; the test and OOD splits are never used for fitting or
selection. Inside the training units, $K_f = 5$ unit-level folds are used
for library selection and for the out-of-fold expert predictions of
stacking. The validation units are split by unit into a stopping half
(early stopping of stage B, as the existing families do with the whole
validation split) and a calibration half (only $\hat\alpha$):

$$
\hat\alpha = \operatorname{clip}_{[0,1]}
\frac{\sum_{\text{cal}} \langle \kappa f,\; y - B\rangle}{\sum_{\text{cal}} \|\kappa f\|^2},
$$

with $B = M$ for `symres` and $B = \sum_k\pi_kE_k$ for `mixture`.

### 3.5 Projection penalty

In stage B the loss is

$$
\mathcal L_B = \big\| y - M - \kappa f \big\|_{\mathcal B}^2 + \lambda_\perp\,
c_{\mathcal B}^\top G_A^{+} c_{\mathcal B},\qquad
c_{\mathcal B} = \langle a_A, \kappa f\rangle_{\mathcal B},
$$

on the minibatch $\mathcal B$, with $a_A$ the tangent of the frozen
parametric part on the training rows, $G_A^{+}$ the pseudo-inverse of its
Gram matrix with a rank tolerance, and $\lambda_\perp = 10$. On the whole
training set the penalty would be $\|\Pi_A(\kappa f)\|_n^2$, the squared
norm of the projection of the correction onto the tangent span, which does
not depend on how the span is parameterised or on duplicated columns. The
minibatch version is a biased estimate of it (its expectation adds
$\operatorname{tr}(G_A^{+}\operatorname{Cov}c_{\mathcal B})$), and a finite
weight does not enforce orthogonality. The report gives the share
$\|\Pi_A(\kappa f)\|_n^2/\|\kappa f\|_n^2$ on the training rows after
stage B as a diagnostic.

## 4. Stage A: sparse identification with physical parameters

### 4.1 The linear step and what it inherits

Fix $\beta_0 = (\theta_0, \xi_0)$ and an active set. The local problem is
the regression of $\tilde r = y - M(\cdot;\beta_0) + \Psi\xi_0$ on
$[T, \Psi]$. Let $U$ be an orthonormal basis of the numerical column space
of $T$, from a singular value decomposition with relative tolerance
$10^{-8}$, and $\Pi_\perp = I - UU^\top$. By the Frisch-Waugh-Lovell
theorem, in this fixed, unregularised least squares problem the
coefficient of $\Psi$ in the joint regression equals the coefficient of
$\Pi_\perp\Psi$ in the regression of $\Pi_\perp\tilde r$. This identity is
what allows the physical parameters to be left unpenalised while the
library is thresholded.

The full stage A does more than this step: it thresholds, applies a ridge,
iterates, changes the active set, and refits the nonlinear model. These
operations do not inherit the identity, and the step is local to
$\beta_0$. Stage A is a heuristic search for candidate supports, followed
by a nonlinear least squares fit on each candidate and a cross-validated
choice among them.

### 4.2 Algorithm

1. Discovery. For each threshold $\tau$ in a grid, starting from the
   prior's initial parameters and $\xi = 0$, repeat for a few rounds:
   project as in 4.1; drop library columns whose projected norm is below
   $10^{-3}$ of their raw norm (aliased with a physical parameter, for
   example $\omega$ in the pendulum library when the damping is learnable,
   or $x^3$ for the `duffing` expert whose own parameter spans it); scale
   columns to unit RMS; run STLSQ (Brunton et al., 2016); remove terms
   whose cluster-robust $t$-statistic is below a few-cluster critical
   value; take the joint step in $(\theta,\xi)$, halving it until the
   nonlinear training loss decreases, and stop when no step of length at
   least $2^{-5}$ decreases it. Record the active set reached.
2. Candidates. The distinct active sets found over the grid, plus the
   empty set. Supports need not be nested or monotone in $\tau$, so
   candidates are compared as sets, not by $\tau$.
3. Fit. For each candidate, fit $(\theta,\xi_A)$ by damped Gauss-Newton
   (Levenberg-Marquardt) on the training units, accepting a step only if
   it lowers the loss. The empty candidate is fitted by the same procedure
   with $\theta$ alone.
4. Selection. Unit-level 5-fold cross-validation inside the training
   units: refit each candidate on four folds and score the held-out fold.
   The standard error is computed over units (mean squared error per
   unit). Choose the candidate with the fewest terms whose
   cross-validated error is within one standard error of the minimum.
   Candidates were found on all training units, so their cross-validated
   errors are optimistic; this affects only the choice among candidates.
5. With fewer than 5 training units the library is left empty and only
   $\theta$ is fitted.

## 5. Propositions

Each proposition is stated for the idealised problem in which it holds.
Section 5.7 lists what the implemented procedure does not satisfy.

Assumptions.

- (L) Fixed linear model. $y_i = M_0(x_i) + a_A(x_i)\beta^\star_A + \rho(x_i) + \varepsilon_i$,
  with $a_A$ a fixed design, $\rho$ a deterministic remainder,
  $\mathbb E[\varepsilon_i \mid x_{1:n}] = 0$. Exact under output placement
  with a prior linear in $\theta$; otherwise $\rho$ includes the Taylor
  remainder of the linearisation at $\beta^\star$.
- (S) Fixed active set. $A$ is chosen without using the noise in the rows
  used for estimation (for example on a separate sample).
- (R) Sample rank. $G_A$ is non-singular. This is local, empirical
  identifiability at the design points; it does not imply global
  structural identifiability.
- (H) Homoscedastic independent noise, $\operatorname{Cov}(\varepsilon_i)
  = \sigma^2 I$, independent over $i$.
- (G) Growth. $\|f(x)\| \le c_0 + c_1\|x\|$ for all $x$.

### 5.1 Proposition 1 (bias of the fixed-set fit)

Under (L), (S) and (R), the least squares estimate on $A$ satisfies

$$
\mathbb E\big[\hat\beta_A - \beta^\star_A \mid x_{1:n}\big] = G_A^{-1}\,\langle a_A, \rho\rangle_n .
$$

Proof. The normal equations give
$\hat\beta_A = G_A^{-1}\langle a_A, y - M_0\rangle_n
= \beta^\star_A + G_A^{-1}\langle a_A, \rho\rangle_n + G_A^{-1}\langle a_A,\varepsilon\rangle_n$;
the last term has conditional mean zero.

Consequences, under the same assumptions.

1. The bias vanishes when $\rho$ is orthogonal to the span of $a_A$ in
   $\langle\cdot,\cdot\rangle_n$. "The library cannot represent $\rho$" is
   not the same condition; it has to be checked as orthogonality.
2. With $A = \emptyset$ (prior alone), $\rho$ contains the whole
   discrepancy and the bias of $\hat\theta$ is $G_{TT}^{-1}\langle T,
   \rho\rangle_n$, the omitted-variable bias with all parameter columns
   partialled jointly. Its sign is that of this multivariate expression,
   not of a raw correlation between the discrepancy and one sensitivity.
   For the oscillator, the value is to be computed with both the zeta and
   omega columns (`v2_checks.py`) and compared with the observed fit
   (omega = 2.667); agreement is a development check, not a derivation.
3. If a true library term is removed from $A$, it moves into $\rho$, and
   its effect on $\hat\theta$ is given by the same formula. This is the
   basis of the misspecified-library runs.

The discrepancy problem is the one of Kennedy and O'Hagan (2001): a
discrepancy correlated with the parameter sensitivities biases the
parameters, and a flexible discrepancy model can leave them unidentified
(Brynjarsdóttir and O'Hagan, 2014).

### 5.2 Proposition 2 (fixed tangent, exact orthogonality)

Fix the tangent matrix $a_A$ on the training rows (for instance at the
stage-A estimate) and consider

$$
\min_{\beta_A,\; f \in \mathcal F}\; \|r - a_A\beta_A - f\|_n^2
\quad\text{subject to}\quad \langle a_A, f\rangle_n = 0 ,
$$

for any class $\mathcal F$ of functions. Under (R), every minimiser has
$\hat\beta_A = G_A^{-1}\langle a_A, r\rangle_n$, the estimate without $f$.
Without the constraint, if $\mathcal F$ is closed under adding $a_A\gamma$
for every $\gamma$, then whenever $(\beta_A, f)$ is a minimiser so is
$(\beta_A + \gamma, f - a_A\gamma)$, and $\beta_A$ is not identified.

Proof. For fixed admissible $f$, the minimiser in $\beta_A$ is
$G_A^{-1}\langle a_A, r - f\rangle_n = G_A^{-1}\langle a_A, r\rangle_n$.
The second statement follows because the residual is unchanged.

Scope. The constraint is on a fixed tangent. If the tangent depends on
the parameters being fitted jointly, the stationarity conditions include
the derivatives of the constraint times Lagrange multipliers, and the
conclusion does not follow. In the staged default the parameters are
frozen during stage B, so the network cannot change the stage-A estimate;
this preserves the estimate and says nothing about its accuracy. The
implemented penalty (Section 3.5) is a finite-weight, minibatch version of
the constraint. The joint variant (`symres:joint`) refreshes the tangent
periodically; it is an approximation whose effect is measured, not derived.

The second statement describes a flat direction of the residual hybrid's
objective. That the residual hybrid's parameters stay near their initial
values because of this flat direction and the optimisation path is a
hypothesis consistent with item 2 of Section 1, not an established cause.
APHYNITY (Yin et al., 2021) selects one solution on such a flat set by
minimising the norm of the augmentation; at an exact-fit, differentiable
solution this implies orthogonality of the augmentation to the tangent of
the physical class, but the APHYNITY procedure and the staged
finite-penalty procedure here are different estimators. The same idea of
making the nuisance part orthogonal to the target parameter appears in
partially linear regression (Robinson, 1988) and double machine learning
(Chernozhukov et al., 2018).

### 5.3 Lemma (kernel decay)

Let the reference set $R$ be finite, the standardisation affine with
positive scales, and $q > 0$. Then $d_k(x) \ge \|z(x)\| - r_{\max}$, with
$z(x)$ the standardised input and $r_{\max} = \max_{r \in R}\|r\|$, and
$\|z(x)\| \ge \|x - \mu\|/\max_j s_j$. Hence there are constants
$c, C > 0$ such that, for $\|x\|$ large enough,
$\kappa(x) \le \exp(-c\,\|x\|^2 + C\|x\|)$. Under (G),
$\kappa(x)\,\|f(x)\| \to 0$ as $\|x\| \to \infty$.

Proof. Triangle inequality for each neighbour distance, then the
definition of $\kappa$.

### 5.4 Proposition 3 (error decomposition off the support)

For any $x$, with $m(x) = \mathbb E[y\mid x]$ and the true parameters
$\beta^\star$ of the representation $m = M(\cdot;\beta^\star) + \rho$,

$$
\hat y(x) - m(x) = \big[M(x;\hat\beta) - M(x;\beta^\star)\big] - \rho(x) + \hat\alpha\,\kappa(x)\,f(x).
$$

Under output placement with a prior linear in $\theta$, the first bracket
equals $a_A(x)(\hat\beta_A - \beta^\star_A)$ exactly (plus the
contribution of true terms outside $A$, which then belong to $\rho$).
Otherwise it equals $a_A(x)(\hat\beta_A - \beta^\star_A)$ plus a Taylor
remainder for which no uniform bound far from the data is claimed. By the
lemma the network term vanishes as $\|x\|\to\infty$.

Under (L), (S), (R), (H), exact linearity and an unregularised fit,
$\operatorname{Var}[a_A(x)\hat\beta_A \mid x_{1:n}] = \sigma^2\, a_A(x)
\big(\sum_i a_A(x_i)^\top a_A(x_i)\big)^{-1} a_A(x)^\top$, the leverage of
$x$. This formula does not apply to the selected, thresholded, nonlinear
estimator; it indicates how the parametric part extrapolates when the
assumptions hold approximately.

What this says and does not say. Far from the data, `symres` returns to
$M$ by construction, and its error is then the error of $M$, which depends
on the accuracy of the selected terms and their growth and on $\rho$. A
spurious term with fast growth can make $M$ worse than the prior. The
gated family has no mechanism that returns its gate to the prior; bounds
on its error exist (for instance by the triangle inequality with
$g \in [0,1]$), but they do not involve the prior alone. The OOD splits
of the benchmark are at moderate distances, where $\kappa$ takes
intermediate values; the effect there is an empirical question.

### 5.5 Proposition 4 (mixture weights off the support)

$\|\pi(x) - \bar w\|_1 \le 2\kappa(x)$ for every $x$. If moreover
$\kappa(x)\max_k\|E_k(x)\| \to 0$ and (G) holds, then
$\hat y(x) - \sum_k \bar w_k E_k(x) \to 0$ as $\|x\| \to \infty$. By the
lemma, the condition holds when every expert grows at most polynomially.

Proof. $\pi - \bar w = \kappa(\operatorname{softmax}(h) - \bar w)$ and
both vectors lie on the simplex, so the first claim follows. Then
$\|\sum_k(\pi_k - \bar w_k)E_k\| \le 2\kappa\max_k\|E_k\|$, and the network
term vanishes by the lemma.

### 5.6 Proposition 5 (stacking with fitted experts)

Let $\hat E_k$ be fitted experts and assume the validation noise is
independent of them. This holds for out-of-fold predictions only when the
entire stage A (discovery, candidate set, selection and final fit, started
from the prior's initial values) is rerun without the row's unit, so that
the unit influences neither the selected support nor the initialisation
of its own prediction (`docs/protocol_v2_amendment1.md`, A4). Excluding
the unit from the final fit alone is not sufficient. Write
$b_k(x) = \mathbb E[\hat E_k(x)] - m(x)$ and
$\eta_k(x) = \hat E_k(x) - \mathbb E[\hat E_k(x)]$. The population
stacking risk is

$$
R(w) = \sigma^2 + w^\top (B + V)\, w,\qquad
B_{kl} = \mathbb E[b_k^\top b_l],\quad V_{kl} = \mathbb E[\eta_k^\top \eta_l] .
$$

1. $R$ is convex on the simplex. A vertex $e_j$ is a minimiser if and only
   if $(B+V)_{kj} \ge (B+V)_{jj}$ for every $k$ (first-order condition of
   a convex quadratic on the simplex).
2. If expert $j$ is unbiased ($b_j = 0$), the condition reads
   $V_{kj} \ge V_{jj}$ for every $k$. When the estimation errors of the
   experts are weakly correlated, it fails: a small weight on another
   expert, even a biased one, lowers the risk at first order. A correct
   expert therefore need not receive weight one.
3. As $V \to 0$ (more training data per expert), every limit point of the
   minimisers lies in the set of weights with $\sum_k w_k b_k = 0$ almost
   surely. That set is $\{e_j\}$ only if no other convex combination of
   the biases vanishes.
4. The weights are identified only when the expert predictions are
   affinely independent on the rows; pairwise disagreement is not
   sufficient.

Proof sketch. Expand the square; cross terms with the noise vanish by
independence. Item 1 is the KKT condition. Item 3 follows from continuity
of the minimiser set of $w^\top(B+V)w$ as $V \to 0$.

The finite-sample weights $\bar w$ also carry estimation error. Stacking
targets held-out risk directly, which is the reason to prefer it here over
weights proportional to marginal likelihoods when no expert is exactly
correct (Hoeting et al., 1999; Yao et al., 2018). The local gate is a
mixture of experts in the sense of Jacobs et al. (1991). Reported weights
are weights, not separately identified physical contributions; the report
gives them together with the condition number of the expert-prediction
matrix on the same rows.

### 5.7 Proposition 6 (same-row shrinkage)

On the calibration rows, with $V_{\text{cal}}$ their mean squared error,

$$
V_{\text{cal}}\big(B + \hat\alpha\kappa f\big) \le V_{\text{cal}}(B),
$$

with $B = M$ for `symres` and $B = \sum_k \pi_k E_k$ (the trained local
mixture without its network) for `mixture`. Proof: $\alpha = 0$ is in
$[0,1]$ and $\hat\alpha$ minimises a convex quadratic over $[0,1]$.

This is a statement about the calibration rows only. It is not a guarantee
for the test or OOD splits, and it does not compare with the prior. The
calibration units are used for nothing else, so the optimism of one
scalar is small, but it is not zero, and with few calibration units the
fitted $\hat\alpha$ is noisy.

### 5.8 What the implemented procedure does not satisfy

- The active set is selected on the same training units that estimate
  the coefficients, so (S) fails and Proposition 1 is a heuristic for the
  selected estimator. Post-selection estimates can be biased even when the
  selected set contains the true terms.
- Under RHS placement, a finite coefficient changes the one-step map
  nonlinearly; the decomposition $m = M(\cdot;\beta^\star) + \rho$ is
  exact by definition of $\rho$, but $\rho$ includes the curvature of the
  map, and $a_A$ is a derivative at the fitted point.
- On the one-step ODE tasks the inputs are noisy states (noise sd 0.005
  on states of order 1, 1 % relative on `lotka_volterra`). The regression
  has errors in the variables, which attenuates coefficients of nonlinear
  terms. With these noise levels the attenuation should be small; the
  report states the ratio of input-noise variance to feature variance for
  every selected term.
- Cluster-robust standard errors with few units are unstable and can be
  too small. They are used only as a screening step in discovery, and the
  final choice is by cross-validation.
- (H) fails for multiplicative noise (`lotka_volterra`, `real_gas`).

## 6. Relation to existing methods and the contribution

- SINDy (Brunton et al., 2016) and PDE-FIND (Rudy et al., 2017) regress
  derivatives on a library. Sparse updates of an existing model are
  studied by Quade et al. (2018). Integrating a candidate vector field
  with a Runge-Kutta scheme inside the sparse regression is studied by
  Goyal and Benner (2022). STLSQ convergence is analysed by Zhang and
  Schaeffer (2019); model selection with information criteria by Mangan
  et al. (2017). PySINDy provides the library enumeration and STLSQ (de
  Silva et al., 2020; Kaptanoglu et al., 2022).
- Universal differential equations (Rackauckas et al., 2020) put a
  learned closure in the vector field. The `symres` network acts on the
  output, so the model is a sparse UDE closure followed by an output
  residual.
- APHYNITY (Yin et al., 2021) and constrained physical-statistical models
  (Dona et al., 2022) restrict the learned augmentation to make hybrid
  decompositions identifiable.
- Mixtures of experts (Jacobs et al., 1991; Jordan and Jacobs, 1994),
  Bayesian model averaging (Hoeting et al., 1999) and stacking (Wolpert,
  1992; Breiman, 1996; Yao et al., 2018) supply the gate and the global
  weights.
- PINNs (Raissi et al., 2019). The `pinn` family of this repository is one
  soft-penalty variant and does not represent physics-informed methods in
  general.

Every component has precedents. The contribution is an experimentally
assessed combination: a sparse symbolic closure fitted inside the prior
with unpenalised physical parameters and cross-validated support
selection; a fixed support kernel that switches the network off away from
the data and returns a mixture of physics experts to cross-fitted global
stacking weights; and held-out shrinkage of the network. The protocol
compares it with matched baselines (sparse physics without a network, a
residual with support and shrinkage but no library, global stacking
without a gate) to show which parts carry any effect.

## 7. Hypotheses

The propositions do not imply better accuracy on the benchmark. The
following are empirical hypotheses. The confirmatory ones, with metrics,
margins and the analysis plan, are fixed in `docs/protocol_v2.md`.

- Out of distribution, `symres` is not worse than the residual hybrid,
  and in distribution its cost is small (primary).
- Out of distribution, `mixture` is better than the gated hybrid
  (primary).
- With an exact prior (`heat_exact`), `symres` is equivalent to the prior
  out of distribution.
- With the true term in the library (oracle library), `symres` recovers
  the term and the physical parameters; with the term removed, the
  parameter bias is close to the value of Proposition 1 computed with the
  truth.
- With a mechanism outside every library and expert
  (`pendulum_magnet`), `symres` is not worse than the residual hybrid.
- The matched baselines account for part of any gain; the protocol
  measures how much.

## 8. Expected limits

- Real-data shifts that are not input shifts. On the CML tasks the OOD
  links have frequencies and lengths inside the training range, so
  $\kappa \approx 1$ there. No gain is expected; real-data results are
  exploratory in the protocol.
- Library dependence. Recovery is possible only for terms in the library.
  The oracle libraries are labelled as such in `DESIGN_V2.md`; the heat
  library uses the true switch-on time of the heater and is oracle-informed.
- Collinearity (omega and omega|omega|) inflates coefficient variance and
  can cost recall.
- Distance in raw standardised inputs degrades with dimension.

## References

- Breiman, L. (1996). Stacked regressions. Machine Learning, 24, 49-64.
- Brunton, S. L., Proctor, J. L., Kutz, J. N. (2016). Discovering governing
  equations from data by sparse identification of nonlinear dynamical
  systems. PNAS, 113(15), 3932-3937.
- Brynjarsdóttir, J., O'Hagan, A. (2014). Learning about physical
  parameters: the importance of model discrepancy. Inverse Problems, 30,
  114007.
- Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C.,
  Newey, W., Robins, J. (2018). Double/debiased machine learning for
  treatment and structural parameters. The Econometrics Journal, 21(1),
  C1-C68.
- de Silva, B. M., Champion, K., Quade, M., Loiseau, J.-C., Kutz, J. N.,
  Brunton, S. L. (2020). PySINDy: a Python package for the sparse
  identification of nonlinear dynamical systems from data. Journal of Open
  Source Software, 5(49), 2104.
- Dona, J., Déchelle, M., Gallinari, P., Levy, M. (2022). Constrained
  physical-statistical models for dynamical system identification and
  prediction. ICLR 2022.
- Goyal, P., Benner, P. (2022). Discovery of nonlinear dynamical systems
  using a Runge-Kutta inspired dictionary-based sparse regression
  approach. Proceedings of the Royal Society A, 478, 20210883.
- Hoeting, J. A., Madigan, D., Raftery, A. E., Volinsky, C. T. (1999).
  Bayesian model averaging: a tutorial. Statistical Science, 14(4),
  382-417.
- Jacobs, R. A., Jordan, M. I., Nowlan, S. J., Hinton, G. E. (1991).
  Adaptive mixtures of local experts. Neural Computation, 3(1), 79-87.
- Jordan, M. I., Jacobs, R. A. (1994). Hierarchical mixtures of experts and
  the EM algorithm. Neural Computation, 6(2), 181-214.
- Kaptanoglu, A. A., et al. (2022). PySINDy: a comprehensive Python package
  for robust sparse system identification. Journal of Open Source
  Software, 7(69), 3994.
- Kennedy, M. C., O'Hagan, A. (2001). Bayesian calibration of computer
  models. Journal of the Royal Statistical Society B, 63(3), 425-464.
- Liu, J. Z., Lin, Z., Padhy, S., Tran, D., Bedrax-Weiss, T.,
  Lakshminarayanan, B. (2020). Simple and principled uncertainty
  estimation with deterministic deep learning via distance awareness.
  NeurIPS 2020.
- Mangan, N. M., Kutz, J. N., Brunton, S. L., Proctor, J. L. (2017). Model
  selection for dynamical systems via sparse regression and information
  criteria. Proceedings of the Royal Society A, 473, 20170009.
- Quade, M., Abel, M., Kutz, J. N., Brunton, S. L. (2018). Sparse
  identification of nonlinear dynamics for rapid model recovery. Chaos,
  28, 063116.
- Rackauckas, C., Ma, Y., Martensen, J., Warner, C., Zubov, K., Supekar,
  R., Skinner, D., Ramadhan, A., Edelman, A. (2020). Universal
  differential equations for scientific machine learning. arXiv:2001.04385.
- Raissi, M., Perdikaris, P., Karniadakis, G. E. (2019). Physics-informed
  neural networks. Journal of Computational Physics, 378, 686-707.
- Robinson, P. M. (1988). Root-N-consistent semiparametric regression.
  Econometrica, 56(4), 931-954.
- Rudy, S. H., Brunton, S. L., Proctor, J. L., Kutz, J. N. (2017).
  Data-driven discovery of partial differential equations. Science
  Advances, 3(4), e1602614.
- Sun, Y., Ming, Y., Zhu, X., Li, Y. (2022). Out-of-distribution detection
  with deep nearest neighbors. ICML 2022.
- Wolpert, D. H. (1992). Stacked generalization. Neural Networks, 5(2),
  241-259.
- Yao, Y., Vehtari, A., Simpson, D., Gelman, A. (2018). Using stacking to
  average Bayesian predictive distributions. Bayesian Analysis, 13(3),
  917-1007.
- Yin, Y., Le Guen, V., Dona, J., de Bézenac, E., Ayed, I., Thome, N.,
  Gallinari, P. (2021). Augmenting physical models with deep networks for
  complex dynamics forecasting. ICLR 2021.
- Zhang, L., Schaeffer, H. (2019). On the convergence of the SINDy
  algorithm. Multiscale Modeling and Simulation, 17(3), 948-972.
