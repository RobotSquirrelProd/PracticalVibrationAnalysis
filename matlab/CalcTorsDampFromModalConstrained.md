# MATLAB Function Specification — Constrained Elemental Torsional Damping Identification

## 1. Proposed function name

```matlab
CalcTorsDampFromModalConstrained
```

### Proposed function signature

```matlab
[d_damp_int, d_J_modal, d_zeta_fit, d_u_damp_int, struct_diag, ...
    d_u_zeta_fit] = ...
    CalcTorsDampFromModalConstrained( ...
    d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r, varargin)
```

The function is intended to replace the unconstrained back-solve used by
`CalcTorsDampFromModal` when elemental damping coefficients must remain
physically realizable and may include manufacturer-specified values or
bounds.

---

## 2. Purpose

Determine a physically admissible per-shaft-element internal viscous
damping distribution for a lumped torsional model that best reproduces a
set of target modal damping ratios.

The function shall:

1. Preserve the existing physical torsional model and station discretization.
2. Calculate elemental damping from undamped natural frequencies and mode shapes.
3. Enforce non-negative elemental damping.
4. Allow exact manufacturer-provided damping values or manufacturer lower/upper bounds on selected elements.
5. Allow prior engineering estimates of elemental damping to guide the solution.
6. Optionally regularize damping variation only within user-defined physically homogeneous regions, in proportion to elemental torsional stiffness when stiffness is supplied.
7. Weight modal damping residuals using the relative confidence or uncertainty of each modal damping estimate.
8. Recalculate the achieved modal damping ratios and report the fit error.
9. Diagnose ill-conditioning and weakly identifiable elemental damping directions using SVD.
10. Propagate specified model uncertainties by sequential perturbation, re-solving the same constrained optimization for every perturbation case.
11. Flag any element whose isolated contribution to a mode's reproduced damping ratio approaches or exceeds a documented light-damping validity threshold, since this indicates the classical normal-mode damping assumption may be breaking down even when the aggregate modal fit looks acceptable.

The function shall not use direct matrix inversion to force an exact elemental damping solution when the inverse problem is ill-conditioned.

The program flow is shown in Figure 1 (overall function) and Figure 2 (BVLS solver) in section 9.

---

## 3. Physical formulation

For mode \(r\), the generalized modal damping produced by adjacent elemental viscous dampers is

\[
c_r =
\sum_{i=1}^{N-1}
c_{i,i+1}
\left(
\phi_{i,r}-\phi_{i+1,r}
\right)^2
\]

and the target modal damping coefficient is

\[
c_r =
2\zeta_r\omega_{n,r}J_r
\]

where

\[
J_r =
\boldsymbol{\phi}_r^T
\mathbf J
\boldsymbol{\phi}_r.
\]

Therefore,

\[
\zeta_r =
\sum_{i=1}^{N-1}
\frac{
\left(
\phi_{i,r}-\phi_{i+1,r}
\right)^2
}{
2\omega_{n,r}J_r
}
c_{i,i+1}.
\]

Define the modal-to-elemental damping influence matrix

\[
A_{\zeta,r i} =
\frac{
\left(
\phi_{i,r}-\phi_{i+1,r}
\right)^2
}{
2\omega_{n,r}J_r
}.
\]

Then

\[
\boxed{
\boldsymbol{\zeta}
=
\mathbf A_\zeta
\mathbf c
}
\]

where \(\boldsymbol{\zeta}\) is the modal damping-ratio vector and \(\mathbf c\) is the elemental damping vector.

### Rationale for solving directly in damping-ratio space

The optimization should minimize error in modal damping ratio rather than error in generalized damping coefficient. This avoids unintentionally giving higher-frequency or higher-modal-inertia modes greater influence merely because \(2\omega_{n,r}J_r\) is larger.

---

## 4. Optimization problem

The primary optimization problem shall be

\[
\boxed{
\min_{\mathbf c}
\left[
\left\|
\mathbf W_\zeta
\left(
\mathbf A_\zeta\mathbf c -
\boldsymbol{\zeta}_{target}
\right)
\right\|_2^2
+
\lambda_p^2
\left\|
\mathbf W_p
\left(
\mathbf c-\mathbf c_0
\right)
\right\|_2^2
+
\lambda_s^2
\left\|
\mathbf L\mathbf S^{-1}\mathbf c
\right\|_2^2
\right]
}
\]

subject to

\[
\boxed{
\mathbf c_L \le \mathbf c \le \mathbf c_U
}
\]

where:

- \(\mathbf W_\zeta\) weights modal damping residuals.
- \(\mathbf c_0\) contains prior engineering or manufacturer damping estimates.
- \(\mathbf W_p\) weights confidence in prior damping estimates.
- \(\mathbf L\) is an optional pairwise-difference regularization matrix operating only within physically homogeneous damping regions.
- \(\mathbf S\) is a diagonal matrix of dimensionless relative stiffnesses \(s_i\), defined below. \(\mathbf S=\mathbf I\) when `d_kt` is not supplied.
- \(\lambda_p\) controls prior-value regularization.
- \(\lambda_s\) controls spatial smoothness regularization.
- \(\mathbf c_L\) and \(\mathbf c_U\) are physical lower and upper bounds.

Use a Bounded-Variable Least-Squares (BVLS, Stark & Parker 1995) active-
set solver for the first implementation: an exact, finite-iteration
generalization of the Lawson-Hanson NNLS algorithm (the same one behind
base MATLAB's `lsqnonneg`) to two-sided bounds. This requires no
additional toolbox. Do not implement custom gradient descent, since this
is a convex quadratic constrained least-squares problem with an exact
active-set solution.

### Stiffness-proportional regularization

For a uniform shaft element whose internal damping comes from the shaft
material, stiffness and damping share the same geometry:

\[
k_i = \frac{G I_{p,i}}{L_i},
\qquad
c_i = \frac{\eta I_{p,i}}{L_i}
\qquad\Rightarrow\qquad
\frac{c_i}{k_i} = \frac{\eta}{G}
\]

where \(G\) is the shear modulus and \(\eta\) is the viscous damping
constant of the material. Elements of one material therefore share the
same ratio \(c_i/k_i\), not the same \(c_i\). Where elemental damping is
not known, the regularization should pull a group toward damping that is
proportional to stiffness.

For element \(i\) in regularization group \(g\) with \(n_g\) members,

\[
s_i = \frac{k_i}{\bar k_g},
\qquad
\bar k_g = \frac{1}{n_g}\sum_{j\in g}k_j
\]

so the smoothness term expands to

\[
\boxed{
\lambda_s^2
\sum_{g}\ \sum_{\substack{i<j\\ i,j\in g}}
\left(
\frac{c_i}{s_i}-\frac{c_j}{s_j}
\right)^2
}
\]

Normalizing by the group mean keeps \(s_i\) dimensionless and near 1, so
\(c_i/s_i\) keeps the units of damping and \(\lambda_s\) keeps its
meaning. When every element in a group has the same stiffness,
\(s_i=1\) and the term reduces to the equal-damping form
\((c_i-c_j)^2\).

---

## 5. Required inputs

### `d_MoIp`
- Positive numeric vector.
- Size: \(N\) stations.
- Units: kg-m^2.
- Converted to a column vector internally.

### `d_eigvec`
- Numeric matrix, size \(N \times n_r\).
- Rows = stations.
- Columns = retained elastic modes.
- Rigid-body mode excluded from targeted modes.
- No mass-normalization assumption.

### `d_ft_cpm`
- Positive numeric vector.
- Same number of entries as targeted modes.
- Units: CPM.
- Internally converted using:

```matlab
d_omega_n = 2*pi*(d_ft_cpm/60.0);
```

### `d_zeta_r`
- Non-negative numeric vector.
- Same length as `d_ft_cpm`.
- Units: dimensionless.

Example:

```matlab
d_zeta_r = 0.02*ones(i_n_modes,1);
```

---

## 6. Optional optimization inputs

All optional inputs shall use `inputParser`.

### `d_damp_prior`
- Non-negative numeric vector or empty.
- Size: \(N-1\) physical elements or repository-compatible \(N\)-element vector with trailing zero.
- Units: N-m-s/rad.
- Default: `[]`.

### `d_damp_lb`
- Non-negative numeric vector or empty.
- Size: \(N-1\) or repository-compatible \(N\).
- Units: N-m-s/rad.
- Default: zeros.

Default physical constraint:

\[
c_i \ge 0.
\]

### `d_damp_ub`
- Positive numeric vector or empty.
- Size: \(N-1\) or repository-compatible \(N\).
- Units: N-m-s/rad.
- Default: `Inf`.

Manufacturer range example:

```matlab
d_damp_lb(idx_cpl) = d_cpl_min;
d_damp_ub(idx_cpl) = d_cpl_max;
```

Exact manufacturer value may be imposed with equal lower and upper bounds if supported by the selected solver, otherwise with an equality constraint.

### `d_u_zeta_r`
- Non-negative numeric vector or empty.
- Same size as `d_zeta_r`.
- Units: dimensionless.
- Default: `[]`.

If supplied, construct modal weights from inverse uncertainty, with an explicit floor to avoid infinite weight when uncertainty is zero.

### `d_mode_weight`
- Non-negative numeric vector or empty.
- Same size as `d_zeta_r`.
- Default: `[]`.

If both `d_u_zeta_r` and `d_mode_weight` are provided, reject the input as ambiguous.

### `d_damp_prior_weight`
- Non-negative numeric vector or empty.
- Size: \(N-1\).
- Default: `[]`.

### `d_lambda_prior`
- Non-negative scalar.
- Default: `0`.

### `d_lambda_smooth`
- Non-negative scalar.
- Default: `0`.

### `i_reg_group`
- Integer vector or empty.
- Size: \(N-1\).
- Default: `[]`.

Every pair of elements sharing the same nonzero group ID is regularized toward equal damping, or toward equal damping-to-stiffness ratio when `d_kt` is supplied, not only adjacent array positions, so one physically homogeneous region can span non-adjacent elements (for example two bearing supports bracketing an interposed, differently-grouped structure). Do not smooth across couplings, gear meshes, rotor-forging boundaries, or other physical discontinuities.

Preferred behavior: require `i_reg_group` whenever `d_lambda_smooth > 0`.

### `d_kt`
- Non-negative numeric vector or empty.
- Size: \(N-1\) physical elements or repository-compatible \(N\)-element vector with trailing zero.
- Units: N-m/rad. Any consistent stiffness unit gives the same result, because only stiffness ratios within a group are used.
- Default: `[]`.

Elemental torsional stiffness used to scale the smoothness term (section 4). It has no effect when `d_lambda_smooth = 0`, and it does not affect elements with group ID 0.

- If omitted, grouped elements are regularized toward equal damping.
- If supplied, every grouped element must have positive, finite stiffness.
- To apply stiffness-proportional damping to all elements whose damping is unknown, give those elements one shared group ID.

### `d_zeta_local_thresh`
- Non-negative scalar.
- Units: dimensionless.
- Default: `0.15`.

Documented light-damping validity limit used solely to flag, per element per mode, when a single damper's isolated contribution to a mode's reproduced damping ratio approaches or exceeds the range where the classical (proportional) normal-mode damping assumption underlying section 3 becomes questionable. This threshold must be confirmed by validation testing, the same as the SVD conditioning threshold in section 10.

---

## 7. Optional uncertainty inputs retained from the existing function

### `d_u_MoIp`
Absolute uncertainty in station polar mass moment of inertia, kg-m^2.

### `d_u_eigvec`
Absolute uncertainty in each retained mode-shape entry.

### `d_u_ft_cpm`
Absolute uncertainty in each targeted natural frequency, CPM.

---

## 8. Outputs

### `d_damp_int`
- Numeric row vector.
- Size: \(N\).
- Units: N-m-s/rad.
- Entries 1 through \(N-1\) are physical.
- Entry \(N\) is padded with zero for repository compatibility.

### `d_J_modal`
- Numeric column vector.
- Modal generalized inertia:

\[
J_r = \boldsymbol{\phi}_r^T\mathbf J\boldsymbol{\phi}_r.
\]

### `d_zeta_fit`
- Numeric column vector.
- Reproduced modal damping ratios:

\[
\hat{\boldsymbol{\zeta}} = \mathbf A_\zeta\mathbf c.
\]

### `d_u_damp_int`
- Numeric row vector.
- Same padding convention as `d_damp_int`.
- Sequential-perturbation uncertainty estimate.

### `d_u_zeta_fit`
- Numeric column vector.
- One entry per targeted mode.
- Sequential-perturbation uncertainty estimate for `d_zeta_fit`, computed
  from the same perturbation cases as `d_u_damp_int` (each case's own
  perturbed `A_zeta` applied to that case's own re-solved `c`, not the
  nominal `A_zeta`).
- Appended LAST (6th output) so pre-existing 5-output callers are
  unaffected.

### `struct_diag`
Recommended fields:

```matlab
struct_diag.d_A_zeta
struct_diag.d_G
struct_diag.d_singular_values
struct_diag.d_condition_number
struct_diag.d_rank
struct_diag.d_v_min
struct_diag.d_zeta_target
struct_diag.d_zeta_fit
struct_diag.d_u_zeta_fit
struct_diag.d_zeta_residual
struct_diag.d_zeta_residual_rel
struct_diag.d_rmse_zeta
struct_diag.d_max_abs_zeta_error
struct_diag.d_max_rel_zeta_error
struct_diag.d_cost_modal
struct_diag.d_cost_prior
struct_diag.d_cost_smooth
struct_diag.d_cost_total
struct_diag.d_exitflag
struct_diag.struct_output
struct_diag.d_active_lb
struct_diag.d_active_ub
struct_diag.d_lambda_prior
struct_diag.d_lambda_smooth
struct_diag.d_reg_scale
struct_diag.d_zeta_elem_contrib
struct_diag.d_zeta_local_thresh
struct_diag.d_zeta_elem_contrib_max
struct_diag.i_zeta_elem_contrib_max_mode
struct_diag.i_zeta_elem_contrib_max_elem
struct_diag.b_local_damping_flag
struct_diag.d_active_set_change_count
struct_diag.b_active_set_changed
struct_diag.i_n_active_set_changes
```

`d_reg_scale` is the \(N-1\) element vector of relative stiffnesses \(s_i\)
applied to the smoothness term (section 4). It is 1 for ungrouped elements,
and for every element when `d_kt` is omitted or `d_lambda_smooth = 0`.

`d_zeta_elem_contrib` is the \(n_r \times (N-1)\) matrix of per-element, per-mode
contributions to the reproduced damping ratio, `d_A_zeta .* d_damp_int_elem.'`
(elementwise, not the matrix product used to form `d_zeta_fit`). Because
`d_A_zeta` and `d_damp_int_elem` are both non-negative, each row of
`d_zeta_elem_contrib` sums to `d_zeta_fit(r)` and no single entry can exceed
it, so this is a well-defined partition of each mode's reproduced damping
ratio among the elements that produce it. `d_zeta_elem_contrib_max` and its
mode/element indices identify the single largest entry; `b_local_damping_flag`
is true when that entry meets or exceeds `d_zeta_local_thresh`.

`d_active_set_change_count`/`b_active_set_changed`/`i_n_active_set_changes`
are populated by the sequential perturbation procedure in section 13 and
flag elements whose `d_u_damp_int` entry may not be a valid RSS uncertainty
estimate because that element's bound-active status changed under at least
one perturbation case.

---

## 9. Core algorithm

### Program flow

**Figure 1. Overall program flow of `CalcTorsDampFromModalConstrained`**

```mermaid
flowchart TD
    A(["Start: inertia, mode shapes, frequencies, target damping ratios, options"]) --> B{"Step 1: Inputs valid?"}
    B -- No --> X(["Stop with error"])
    B -- Yes --> C["Step 2: Build modal inertia and influence matrices"]
    C --> D["Step 3: Build mode weights"]
    D --> E["Step 4: Build prior rows<br/>(none if d_lambda_prior = 0)"]
    E --> F{"Step 5: Is d_lambda_smooth > 0?"}
    F -- No --> I
    F -- Yes --> G["Set relative stiffness s within each group<br/>s = k / group mean k<br/>(s = 1 if d_kt is omitted)"]
    G --> H["Build a scaled difference row for every pair in each group"]
    H --> I["Step 6: Stack modal, prior, and smoothness rows"]
    I --> J["Step 7: Solve with BVLS<br/>(Figure 2)"]
    J --> K["Check the nominal solution, warn if needed: convergence, modal fit, conditioning, upper bounds, local damping"]
    K --> L{"Any nonzero input uncertainty left to perturb?"}
    L -- Yes --> M["Perturb one input up, then down"]
    M --> N["For each case: rebuild influence matrix, re-solve with BVLS, and count active-bound changes"]
    N --> O["Add the mean absolute change, squared, to the running sums"]
    O --> L
    L -- No --> P["Take square roots of the sums (RSS)<br/>Warn if any active bound changed"]
    P --> Q(["Return damping, fitted damping ratios, uncertainties, and diagnostics"])
```

**Figure 2. BVLS solver flow (`localBVLS`)**

```mermaid
flowchart TD
    A(["Start: A, b, lower and upper bounds"]) --> B["Set every element to its lower bound<br/>Elements with equal bounds stay fixed"]
    B --> C{"Iteration limit exceeded?"}
    C -- Yes --> Y(["Return bound-feasible result<br/>exit flag = 0"])
    C -- No --> D["Calculate the gradient of the fit for elements held at a bound"]
    D --> E{"Would releasing any element improve the fit?"}
    E -- No --> Z(["Return optimal result<br/>exit flag = 1"])
    E -- Yes --> F["Free the element with the largest gradient"]
    F --> G{"Any free elements?"}
    G -- No --> C
    G -- Yes --> H["Solve ordinary least squares for the free elements only"]
    H --> I{"All free elements within bounds?"}
    I -- Yes --> J["Accept the solution"]
    J --> C
    I -- No --> K["Move toward the solution until the first element reaches a bound"]
    K --> L["Fix that element at the bound"]
    L --> G
```

### Step 1 — Validate and normalize inputs

```matlab
i_n_modes = numel(d_ft_cpm);
i_n_stations = numel(d_MoIp);
i_n_elem = i_n_stations - 1;
```

Verify dimensions, bounds, nonzero targeted natural frequencies, and regularization-group size.

### Step 2 — Calculate modal inertia and influence matrices

For each mode:

```matlab
d_phi = d_eigvec(:,idx_mode);

d_J_modal(idx_mode) = ...
    d_phi.' * d_J_mat * d_phi;

d_G(idx_mode,:) = ...
    (diff(d_phi).^2).';

d_A_zeta(idx_mode,:) = ...
    d_G(idx_mode,:) / ...
    (2*d_omega_n(idx_mode)*d_J_modal(idx_mode));
```

Retain `d_G` for identifiability diagnostics and `d_A_zeta` for optimization.

### Step 3 — Construct modal weighting matrix

Equal weighting by default:

```matlab
d_W_zeta = eye(i_n_modes);
```

Otherwise use uncertainty-derived or user-specified weights.

### Step 4 — Construct prior regularization

If enabled:

```matlab
d_A_prior = ...
    d_lambda_prior * d_W_prior;

d_b_prior = ...
    d_lambda_prior * d_W_prior * d_damp_prior;
```

### Step 5 — Construct within-group equality regularization matrix

For each nonzero group ID, calculate the relative stiffness of its members (ones when `d_kt` is omitted):

```matlab
d_reg_scale(idx_members) = ...
    d_kt(idx_members) / mean(d_kt(idx_members));
```

Then add a scaled difference row for every pair of elements sharing that ID (not only adjacent array positions), so a physically homogeneous region can span non-adjacent elements:

```matlab
d_row(idx_i) =  d_lambda_smooth / d_reg_scale(idx_i);
d_row(idx_j) = -d_lambda_smooth / d_reg_scale(idx_j);
```

### Step 6 — Build augmented least-squares system

```matlab
d_A_aug = [
    d_W_zeta*d_A_zeta
    d_A_prior
    d_A_smooth
    ];

d_b_aug = [
    d_W_zeta*d_zeta_r
    d_b_prior
    d_b_smooth
    ];
```

### Step 7 — Solve

```matlab
d_damp_int_elem = localBVLS( ...
    d_A_aug, ...
    d_b_aug, ...
    d_damp_lb, ...
    d_damp_ub, ...
    struct_options ...
    );
```

`localBVLS` is a self-contained Bounded-Variable Least-Squares active-set
solver (base MATLAB only, no `Aeq`/`beq` equality-constraint mechanism);
exact manufacturer values are imposed purely via `d_damp_lb(idx) ==
d_damp_ub(idx)`, and such elements are permanently excluded from the
solver's free set. Figure 2 shows the solver logic.

---

## 10. SVD and identifiability diagnostics

```matlab
[d_U, d_S, d_V] = svd(d_G, 'econ');

d_singular_values = diag(d_S);

d_condition_number = ...
    d_singular_values(1) / d_singular_values(end);

d_v_min = d_V(:,end);
```

SVD is diagnostic only. Do not automatically remove singular directions or alter the physical model.

Suggested initial warning threshold:

```matlab
cond(d_G) > 1e4
```

This threshold must be confirmed by validation testing.

---

## 11. Solution verification

After optimization:

```matlab
d_zeta_fit = ...
    d_A_zeta*d_damp_int_elem;

d_zeta_residual = ...
    d_zeta_fit - d_zeta_r;

d_rmse_zeta = sqrt( ...
    mean(d_zeta_residual.^2) ...
    );

d_max_abs_zeta_error = ...
    max(abs(d_zeta_residual));
```

The same sequential-perturbation procedure used for `d_u_damp_int` (see
section 13) shall also accumulate `d_u_zeta_fit`, the RSS uncertainty of
`d_zeta_fit`. Each perturbation case must recompute its own `zeta_fit`
using that case's own re-solved `c` and that case's own (perturbed)
`A_zeta` (not the nominal `A_zeta`), since both the influence matrix and
the elemental solution change together under perturbation.

Relative error shall be calculated only where target damping is nonzero.

The function shall warn when the target damping cannot be reproduced within a documented tolerance.

### Local (elemental) damping ratio validity check

The classical normal-mode damping assumption behind section 3 requires the
overall damping to remain light and the modes to remain well separated. A
good `d_rmse_zeta` fit does not guarantee this holds, since a single
heavily-damped element (for example a manufacturer-bounded coupling) can
dominate one mode's damping while contributing to an otherwise unremarkable
total. After solving for `d_damp_int_elem`, compute the per-element,
per-mode contribution matrix

```matlab
d_zeta_elem_contrib = ...
    d_A_zeta .* d_damp_int_elem.';

[d_zeta_elem_contrib_max, i_idx_max] = ...
    max(d_zeta_elem_contrib(:));

[i_zeta_elem_contrib_max_mode, i_zeta_elem_contrib_max_elem] = ...
    ind2sub(size(d_zeta_elem_contrib), i_idx_max);
```

and warn when `d_zeta_elem_contrib_max >= d_zeta_local_thresh`, reporting the
offending mode/element pair. This flags the assumption itself, independent
of whether the aggregate modal fit or the SVD conditioning diagnostics look
acceptable.

---

## 12. Positive-semidefinite damping verification

The serial torsional damping matrix is

\[
\mathbf C_d =
\sum_{i=1}^{N-1}
c_i
\mathbf l_i\mathbf l_i^T,
\qquad
\mathbf l_i = \mathbf e_i-\mathbf e_{i+1}.
\]

With all \(c_i \ge 0\), \(\mathbf C_d\) should be positive semidefinite.

An optional diagnostic may verify the minimum eigenvalue of the symmetrized damping matrix is non-negative within numerical tolerance.

---

## 13. Sequential perturbation uncertainty

Preserve the existing sequential perturbation framework, but every perturbation shall re-run the same constrained regularized optimization. Figure 1 (section 9) shows where this loop sits in the program flow.

Perturb:

1. `d_MoIp`
2. `d_eigvec`
3. `d_ft_cpm`
4. optionally `d_zeta_r`

For each case:

1. Rebuild `d_J_modal`.
2. Rebuild `d_G`.
3. Rebuild `d_A_zeta`.
4. Re-solve with identical bounds, weights, priors, regularization groups, stiffness scaling, and regularization strengths.
5. Compare the perturbed active set (which elements sit at `d_damp_lb`/`d_damp_ub` within tolerance) against the nominal active set recorded in `struct_diag.d_active_lb`/`struct_diag.d_active_ub`, and record any element whose active/inactive status differs.
6. Accumulate the elemental damping changes using the existing root-sum-square procedure.
7. Accumulate the reproduced modal damping ratio changes (this case's `A_zeta*c` versus the nominal `d_zeta_fit`) via the same root-sum-square procedure, yielding `d_u_zeta_fit`.

The RSS accumulation in steps 6 and 7 assumes a locally linear response to each perturbed input. That assumption is invalid for any element counted in step 5, because pinning at (or releasing from) a bound makes the constrained solve piecewise, not smooth, in that input. Therefore active-set tracking is a required diagnostic, not optional:

```matlab
d_active_set_change_count = ...
    zeros(i_n_elem,1);

for idx_pert = 1:i_n_pert_cases
    b_active_pert = ...
        (d_damp_int_elem_pert(:,idx_pert) <= d_damp_lb + d_tol_active) | ...
        (d_damp_int_elem_pert(:,idx_pert) >= d_damp_ub - d_tol_active);

    d_active_set_change_count = ...
        d_active_set_change_count + ...
        double(b_active_pert ~= b_active_nominal);
end

b_active_set_changed = d_active_set_change_count > 0;
i_n_active_set_changes = sum(d_active_set_change_count);
```

Warn with `CalcTorsDampFromModalConstrained:UnstablePerturbationActiveSet` when `i_n_active_set_changes > 0`, and report `d_active_set_change_count`/`b_active_set_changed` in `struct_diag` so a caller can see exactly which elements' `d_u_damp_int` entries are affected. Monte Carlo verification is recommended, in addition to this warning, whenever `b_active_set_changed` is true for an element of interest.

---

## 14. Manufacturer damping handling

### Exact value

Use equal bounds or an equality constraint.

### Bounded value

```matlab
d_damp_lb(idx_cpl) = d_cpl_min;
d_damp_ub(idx_cpl) = d_cpl_max;
```

### Prior estimate with uncertainty

```matlab
d_damp_prior(idx_cpl) = d_cpl_nom;
d_damp_prior_weight(idx_cpl) = 1/d_u_cpl;
```

---

## 15. Regularization philosophy

Regularization must correspond to a documented physical assumption.

Appropriate:
- neighboring stations in one uniform rotor forging,
- multiple stations discretizing one homogeneous shaft section,
- slowly varying damping within one material region.

Inappropriate:
- smoothing across flexible couplings,
- smoothing across gear meshes,
- smoothing across different materials or damping mechanisms,
- smoothing only to make the numerical result visually convenient.

Regularization shall be opt-in.

Supply `d_kt` when a group contains elements of different length or diameter and the damping is expected to come from the shaft material. Omit it, or separate the elements into different groups, when the damping comes mainly from shrink fits, windings, joints, or other mechanisms that do not scale with shaft stiffness.

---

## 16. Default behavior

Recommended defaults:

```matlab
d_damp_lb       = zeros(i_n_elem,1);
d_damp_ub       = inf(i_n_elem,1);
d_lambda_prior  = 0;
d_lambda_smooth = 0;
d_kt            = [];
d_mode_weight   = ones(i_n_modes,1);
```

The default problem is therefore:

\[
\boxed{
\min_{\mathbf c \ge 0}
\left\|
\mathbf A_\zeta\mathbf c -
\boldsymbol{\zeta}_{target}
\right\|_2^2
}
\]

No smoothing or prior bias is silently applied.

---

## 17. Warnings and errors

Recommended identifiers:

```matlab
CalcTorsDampFromModalConstrained:IllConditioned
CalcTorsDampFromModalConstrained:PoorModalFit
CalcTorsDampFromModalConstrained:ActiveUpperBound
CalcTorsDampFromModalConstrained:InvalidRegGroup
CalcTorsDampFromModalConstrained:InvalidStiffness
CalcTorsDampFromModalConstrained:InvalidElementVectorSize
CalcTorsDampFromModalConstrained:InvalidBounds
CalcTorsDampFromModalConstrained:AmbiguousModeWeight
CalcTorsDampFromModalConstrained:LocalDampingAssumptionViolated
CalcTorsDampFromModalConstrained:UnstablePerturbationActiveSet
```

Zero-valued lower-bound activity should normally be reported in diagnostics rather than warned.

---

## 18. Recommended diagnostic plots

Plotting should remain outside this computational function. `struct_diag` shall contain enough information to plot:

1. singular value spectrum,
2. weakest right singular vector,
3. target versus reproduced modal damping,
4. elemental damping with bounds,
5. prior versus optimized damping,
6. elemental damping uncertainty,
7. active-bound map,
8. modal residual versus mode number,
9. per-element/per-mode local damping ratio contribution (`d_zeta_elem_contrib`) against `d_zeta_local_thresh`.

---

## 19. Example call

```matlab
[d_damp_int, d_J_modal, d_zeta_fit, ...
    d_u_damp_int, struct_diag, ...
    d_u_zeta_fit] = ...
    CalcTorsDampFromModalConstrained( ...
    d_MoIp, ...
    d_eigvec, ...
    d_ft_cpm, ...
    d_zeta_r, ...
    'd_damp_prior', d_damp_prior, ...
    'd_damp_lb', d_damp_lb, ...
    'd_damp_ub', d_damp_ub, ...
    'd_u_zeta_r', d_u_zeta_r, ...
    'd_damp_prior_weight', d_damp_prior_weight, ...
    'd_lambda_prior', 1.0, ...
    'd_lambda_smooth', 0.1, ...
    'i_reg_group', i_reg_group, ...
    'd_kt', d_kt, ...
    'd_u_MoIp', d_u_MoIp, ...
    'd_u_eigvec', d_u_eigvec, ...
    'd_u_ft_cpm', d_u_ft_cpm);
```

---

## 20. Required verification tests

A `matlab.unittest` suite shall include at least:

1. **Known exact realizable solution** — recover known positive elemental damping.
2. **Negative unconstrained solution** — verify the new function remains non-negative and reports fit error.
3. **Exact manufacturer damping** — verify fixed coupling value is honored.
4. **Manufacturer bounds** — verify bounded value remains inside limits.
5. **Ill-conditioned system** — verify SVD diagnostics and warning.
6. **Regularization groups** — verify smoothing does not cross physical boundaries.
7. **Zero regularization** — verify agreement with direct bounded least squares.
8. **Modal weighting** — verify higher-confidence mode receives smaller residual.
9. **Uncertainty propagation** — verify nonzero uncertainty is propagated and zero uncertainty returns zero, for both `d_u_damp_int` and `d_u_zeta_fit`.
10. **Repository padding convention** — verify the final damping and uncertainty entries are zero.
11. **Local damping assumption flag** — verify `CalcTorsDampFromModalConstrained:LocalDampingAssumptionViolated` is raised, and `b_local_damping_flag` is true, when a single element's contribution to a mode's damping ratio is forced (for example via `d_damp_lb`/`d_damp_ub`) at or above `d_zeta_local_thresh`, and verify no warning/flag occurs for a case comfortably below it.
12. **Perturbation active-set stability** — verify `CalcTorsDampFromModalConstrained:UnstablePerturbationActiveSet` is raised, `b_active_set_changed` is true for the affected element, and `d_active_set_change_count` is nonzero, when a perturbation case is constructed to push an element on/off an active bound; verify all three stay at their zero/false defaults when no perturbation case changes the active set.
13. **Stiffness-proportional regularization** — verify strong smoothing with unequal `d_kt` gives equal damping-to-stiffness ratios within a group and leaves elements outside the group unchanged.
14. **Equal-stiffness equivalence** — verify that supplying equal `d_kt` within each group gives the same result as omitting `d_kt`.
15. **Invalid stiffness input** — verify an error for a wrong-length `d_kt` and for zero stiffness on a grouped element.

---

## 21. Developer notes

1. The function identifies a best physically admissible damping distribution, not a mathematically unique physical truth.
2. Poor elemental identifiability can remain even when modal damping fit is excellent.
3. Manufacturer-provided damping values and bounds should improve identifiability.
4. SVD diagnostics remain required even though `d_G` is not inverted.
5. Non-negative damping is required for passive viscous elemental dampers.
6. Exact modal-damping agreement shall not be preferred over a physically admissible solution.
7. Regularization parameters must be documented and verified through sensitivity studies.
8. Preserve repository compatibility with an \(N\)-element returned damping vector having an unused trailing zero.
9. The first implementation uses undamped mode shapes. A later nonlinear extension may recompute damped eigenvalues and mode shapes if needed for high damping.
10. No additional MATLAB toolbox is required; the bound-constrained solve uses a self-contained BVLS active-set implementation (base MATLAB only).
11. A good aggregate modal fit (`d_rmse_zeta`) does not by itself confirm the classical normal-mode damping assumption in section 3 still holds; the `d_zeta_elem_contrib`/`d_zeta_local_thresh` check in section 11 exists specifically to catch a single dominant, heavily-damped element (most likely under a manufacturer-imposed bound or exact value) that the aggregate fit and the SVD conditioning diagnostics would not otherwise reveal.
12. The sequential-perturbation RSS uncertainty procedure assumes a smooth, locally linear response to each perturbed input; this assumption fails for any element whose active-bound status changes during perturbation, so `d_active_set_change_count`/`b_active_set_changed` must be computed and surfaced unconditionally rather than left as an optional Monte Carlo suggestion.
13. Stiffness-proportional regularization assumes the grouped elements share one material and that internal material damping dominates. It sets the damping ratio between elements, not the overall damping level, which is still determined by the modal targets, priors, and bounds.
14. `d_kt` is held at its nominal value during sequential perturbation, so `d_u_damp_int` and `d_u_zeta_fit` do not include stiffness uncertainty in the regularization scaling.
15. Update Figures 1 and 2 (section 9) whenever the order of operations or the solver logic changes.

---

## 22. Acceptance criteria

The implementation is acceptable when:

1. No physical elemental damping coefficient violates its bounds.
2. Reproduced modal damping ratios are returned and quantitatively compared with targets.
3. Poor modal fit is reported rather than forcing a nonphysical exact solution.
4. SVD/conditioning diagnostics identify weakly determined damping distributions.
5. Exact or bounded manufacturer damping information is honored.
6. Regularization is applied only where explicitly requested.
7. Sequential perturbation uses the same constrained optimization as the nominal solution.
8. Unit tests cover realizable, non-realizable, ill-conditioned, bounded, weighted, and uncertainty cases.
9. Any single element whose isolated contribution to a mode's reproduced damping ratio meets or exceeds `d_zeta_local_thresh` is flagged via `b_local_damping_flag` and a documented warning, independent of the aggregate modal fit quality.
10. Every sequential-perturbation case is checked for active-bound status changes relative to the nominal solution, with the count and affected elements surfaced in `struct_diag` and flagged via a documented warning whenever any occur.
