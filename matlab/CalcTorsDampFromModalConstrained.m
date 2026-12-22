%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Copyright 2026 Robot Squirrel Productions.
%
%          (\_   _/)
%          ( o   o )
%          (  ^_^  )
%             \_/_
%
% Confidential and proprietary computer code and data.
%
% Copyright 2026 Robot Squirrel Productions.  All rights reserved. This
% computer code is proprietary to Robot Squirrel Productions and/or its
% affiliate(s) and may be covered by patents. It may not be used,
% disclosed, modified, transferred, or reproduced without prior written
% consent.
%
% ABOUT
% Constrained, regularized drop-in replacement for CalcTorsDampFromModal:
% back-solves a per-shaft-element internal damping vector, d_damp_int,
% that best reproduces a set of target modal damping ratios (d_zeta_r)
% for a lumped torsional system, subject to physical bounds (default
% d_damp_int >= 0), optional manufacturer-supplied exact/bounded values,
% an optional prior/regularization pull toward engineering estimates, and
% optional pairwise-difference smoothing within user-declared physically
% homogeneous regions (toward damping proportional to stiffness when d_kt
% is supplied, otherwise toward equal damping). See Dynamical_Torsional/CalcTorsDampConstrained.md
% for the full specification this function implements.
%
% Unlike CalcTorsDampFromModal (unconstrained backslash solve, which can
% return non-physical negative damping and has no mechanism for
% manufacturer-supplied values or bounds), this function solves the same
% modal-to-elemental influence relationship
%
%   zeta = A_zeta * c
%
% (see DEVELOPER NOTES for the derivation) as a bound-constrained,
% regularized linear least-squares problem via a self-contained BVLS
% (Bounded-Variable Least-Squares, Stark & Parker 1995) active-set
% solver, so the solution is always physically admissible by
% construction. BVLS is the same class of exact, finite-iteration active-
% set method used internally by toolbox solvers for box-constrained
% least squares (a two-sided-bound generalization of the Lawson-Hanson
% NNLS algorithm behind base MATLAB's lsqnonneg); it requires no
% additional toolbox.
%
% EXAMPLE
% [d_damp_int, d_J_modal, d_zeta_fit, d_u_damp_int, struct_diag, ...
%     d_u_zeta_fit] = ...
%     CalcTorsDampFromModalConstrained(d_MoIp, d_eigvec, d_ft_cpm, ...
%     d_zeta_r, 'd_damp_lb', d_damp_lb, 'd_damp_ub', d_damp_ub, ...
%     'd_damp_prior', d_damp_prior, 'd_lambda_prior', 1.0);
%
% INPUT
% d_MoIp (REQUIRED, POSITIVE NUMERIC VECTOR) - Polar mass moment of
%   inertia per station, kg-m^2, N elements (N stations).
% d_eigvec (REQUIRED, NUMERIC MATRIX) - Undamped mode shape matrix, N
%   rows (one per station, matching d_MoIp), with at least
%   numel(d_ft_cpm) columns.
% d_ft_cpm (REQUIRED, POSITIVE NUMERIC VECTOR) - Natural frequency of
%   each targeted mode, CPM.
% d_zeta_r (REQUIRED, NON-NEGATIVE NUMERIC VECTOR) - Target damping ratio
%   for each targeted mode, unitless, same length as d_ft_cpm.
% d_damp_prior (PARAMETER, NON-NEGATIVE NUMERIC VECTOR OR EMPTY) - Prior
%   engineering/manufacturer damping estimate, N-m-s/rad, N-1 elements
%   or an N-element vector with a zero trailing pad. Required when
%   d_lambda_prior > 0. Default: [] (no prior term).
% d_damp_lb (PARAMETER, NON-NEGATIVE NUMERIC VECTOR OR EMPTY) - Lower
%   bound per element, N-m-s/rad, same sizing convention as
%   d_damp_prior. Default: zeros (c_i >= 0).
% d_damp_ub (PARAMETER, NON-NEGATIVE NUMERIC VECTOR OR EMPTY) - Upper
%   bound per element, N-m-s/rad, same sizing convention as
%   d_damp_prior. Default: Inf. An exact manufacturer value is imposed
%   by setting d_damp_lb(idx)==d_damp_ub(idx) for that element.
% d_u_zeta_r (PARAMETER, NON-NEGATIVE NUMERIC VECTOR OR EMPTY) -
%   Uncertainty of each target d_zeta_r entry. If supplied (and
%   d_mode_weight is not), used both to build inverse-uncertainty modal
%   weights (with a floor to avoid infinite weight) AND as the
%   sequential-perturbation delta for d_zeta_r. Mutually exclusive with
%   d_mode_weight. Default: [].
% d_mode_weight (PARAMETER, NON-NEGATIVE NUMERIC VECTOR OR EMPTY) -
%   Direct per-mode weight on the modal-damping residual. Mutually
%   exclusive with d_u_zeta_r. Default: [] (equal weighting).
% d_damp_prior_weight (PARAMETER, NON-NEGATIVE NUMERIC VECTOR OR EMPTY) -
%   Per-element weight (confidence) on the prior term, same sizing
%   convention as d_damp_prior. Default: [] (equal weighting when
%   d_lambda_prior > 0).
% d_lambda_prior (PARAMETER, NON-NEGATIVE SCALAR) - Prior-term
%   regularization strength. Default: 0 (prior term disabled;
%   d_damp_prior is not required).
% d_lambda_smooth (PARAMETER, NON-NEGATIVE SCALAR) - Smoothness-term
%   regularization strength. Default: 0 (smoothing disabled; i_reg_group
%   is not required).
% i_reg_group (PARAMETER, INTEGER VECTOR OR EMPTY) - Region/group ID per
%   element, N-1 elements. EVERY pair of elements sharing the same
%   nonzero group ID is regularized toward equal damping (or toward equal
%   damping-to-stiffness ratio when d_kt is supplied), not only adjacent
%   array positions, so one physically homogeneous region can span
%   non-adjacent elements (0 = never smoothed). Required whenever
%   d_lambda_smooth > 0. Default: [].
% d_kt (PARAMETER, NON-NEGATIVE NUMERIC VECTOR OR EMPTY) - Torsional
%   stiffness per element, N-m/rad, same sizing convention as
%   d_damp_prior. Scales the smoothness term so grouped elements are
%   pulled toward damping proportional to stiffness. Only stiffness
%   ratios within a group matter, so any consistent unit may be used.
%   Every grouped element must have positive, finite stiffness. Has no
%   effect when d_lambda_smooth is 0. Default: [] (equal damping).
% d_zeta_local_thresh (PARAMETER, NON-NEGATIVE SCALAR) - Documented
%   light-damping validity threshold used only to flag when a single
%   element's isolated contribution to a mode's reproduced damping ratio
%   approaches or exceeds this value (see
%   struct_diag.b_local_damping_flag). Default: 0.15.
% d_u_MoIp (PARAMETER, NON-NEGATIVE NUMERIC VECTOR OR EMPTY) -
%   Uncertainty for each entry of d_MoIp, kg-m^2. Default: zeros.
% d_u_eigvec (PARAMETER, NON-NEGATIVE NUMERIC MATRIX OR EMPTY) -
%   Uncertainty for each entry of d_eigvec, same size as d_eigvec.
%   Default: zeros.
% d_u_ft_cpm (PARAMETER, NON-NEGATIVE NUMERIC VECTOR OR EMPTY) -
%   Uncertainty for each entry of d_ft_cpm, CPM. Default: zeros.
%
% OUTPUT
% d_damp_int (NUMERIC) - Per-shaft-element internal damping vector, N
%   elements, N-m-s/rad, trailing element padded with 0 (matches
%   CalcTorsDampFromModal / CalcRayleighStiffDamping convention).
% d_J_modal (NUMERIC) - Modal (generalized) inertia of each targeted
%   mode, kg-m^2.
% d_zeta_fit (NUMERIC) - Reproduced modal damping ratio of each targeted
%   mode (A_zeta * d_damp_int(1:end-1).').
% d_u_damp_int (NUMERIC) - Sequential-perturbation uncertainty estimate
%   for d_damp_int, same padding convention. NOTE: because the
%   constrained solve is only piecewise linear in its inputs (bounds can
%   become active/inactive under perturbation), check
%   struct_diag.b_active_set_changed before trusting this RSS estimate
%   for a flagged element.
% struct_diag (STRUCT) - Diagnostic fields; see
%   Dynamical_Torsional/CalcTorsDampConstrained.md section 8 for the
%   full field list and description.
% d_u_zeta_fit (NUMERIC) - Sequential-perturbation uncertainty estimate
%   for d_zeta_fit, one entry per targeted mode, same RSS/active-set-
%   change caveat as d_u_damp_int (check struct_diag.b_active_set_changed
%   before trusting an affected mode's entry). Appended LAST (6th
%   output) so pre-existing 5-output callers are unaffected.
%
% DEVELOPER NOTES
% Derivation: for mode r, c_r = sum_i c_i*(phi_i,r - phi_i+1,r)^2 is the
% generalized damping produced by adjacent elemental dampers, and the
% target is c_r = 2*zeta_r*omega_r*J_r with J_r = phi_r'*diag(d_MoIp)*phi_r.
% Dividing through by 2*omega_r*J_r gives the modal-to-elemental
% damping-ratio influence matrix A_zeta(r,i) = (phi_i,r-phi_i+1,r)^2 /
% (2*omega_r*J_r), so zeta = A_zeta*c. Solving directly in damping-ratio
% space (rather than generalized-damping-coefficient space, as
% CalcTorsDampFromModal does) avoids giving higher-frequency/higher-
% inertia modes disproportionate influence purely because 2*omega_r*J_r
% is larger for them.
%
% This formulation assumes classical (proportional-like) normal-mode
% damping: the reported zeta is only physically meaningful to the extent
% damping stays light and modes stay well separated. struct_diag.
% b_local_damping_flag / d_zeta_local_thresh is a diagnostic (not a hard
% limit) on this assumption; a later nonlinear extension may recompute
% damped eigenvalues directly if this becomes a concern.
%
% Stiffness scaling: for a uniform element with internal material damping,
% k = G*Ip/L and c = eta*Ip/L, so elements of one material share the same
% c/k rather than the same c. The smoothness term therefore penalizes
% (c_i/s_i - c_j/s_j) with s_i = k_i/mean(k in the group), which keeps s
% near 1 and so preserves the meaning of d_lambda_smooth. This does not
% apply where damping comes mainly from fits, windings, or joints. d_kt is
% held at its nominal value during sequential perturbation.
%
% Exact manufacturer values are imposed only via equal lower/upper bounds
% (d_Aeq/d_beq equality constraints are not separately exposed as
% parameters); this keeps the signature simple and is sufficient for
% every manufacturer-handling case in the specification. localBVLS
% permanently excludes any lb(i)==ub(i) element from its free set so
% such an element can never be perturbed off its fixed value by the
% active-set iteration.
%
% When every element's upper bound is Inf (the default), localBVLS's
% active-set iteration is identical to base MATLAB's lsqnonneg; this
% equivalence is exploited as an independent cross-check in
% CalcTorsDampFromModalConstrained_Tests.m.
%
% d_u_zeta_r is deliberately dual-purpose: it both derives the modal
% weighting matrix (when d_mode_weight is not supplied) and supplies the
% sequential-perturbation delta for d_zeta_r, mirroring how d_u_MoIp /
% d_u_eigvec / d_u_ft_cpm each serve as their own perturbation delta.
%
% d_damp_int is guaranteed non-negative under the default bounds; if the
% modal fit is poor (see struct_diag.d_rmse_zeta / the PoorModalFit
% warning) this means the requested target damping ratios cannot be
% reproduced by a physically admissible damping distribution, not that
% the solver failed.
%
% Requires only base MATLAB (no additional toolbox).
%
% B. Howard and Claude
% 4 Sep 2026
%
function [d_damp_int, d_J_modal, d_zeta_fit, d_u_damp_int, struct_diag,...
    d_u_zeta_fit] = CalcTorsDampFromModalConstrained(...
    d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r, varargin)

% Fixed (non-parameterized) tolerances/thresholds, documented here rather
% than exposed as inputs; see CalcTorsDampConstrained.md sections 10/11
% for rationale. These must be confirmed by validation testing.
d_cond_thresh = 1e4;
d_zeta_fit_rel_tol = 0.05;
d_zeta_weight_floor = 1e-6;
d_active_tol = 1e-6;

% Instantiate the parser
p = inputParser;

% Validation rules
validVectorPosNum = @(x) assert(isnumeric(x) && isvector(x) && all(x > 0),...
    'Must be a positive numeric vector quantity');
validVectorNonNegNum = @(x) assert(isnumeric(x) && isvector(x) &&...
    all(x >= 0), 'Must be a non-negative numeric vector quantity');
validMatrixNum = @(x) assert(isnumeric(x) && ismatrix(x),...
    'Must be a numeric matrix quantity');
validMatrixNonNegNumOrEmpty = @(x) assert(isempty(x) ||...
    (isnumeric(x) && ismatrix(x) && all(x(:) >= 0)),...
    'Must be a non-negative numeric matrix quantity');
validVectorNonNegNumOrEmpty = @(x) assert(isempty(x) ||...
    (isnumeric(x) && isvector(x) && all(x >= 0)),...
    'Must be a non-negative numeric vector quantity');
validVectorIntOrEmpty = @(x) assert(isempty(x) ||...
    (isnumeric(x) && isvector(x) && all(x == fix(x))),...
    'Must be an integer numeric vector quantity');
validNonNegScalar = @(x) assert(isnumeric(x) && isscalar(x) && (x >= 0),...
    'Must be a non-negative numeric scalar quantity');

% Define the inputs
addRequired(p, 'd_MoIp', validVectorPosNum)
addRequired(p, 'd_eigvec', validMatrixNum)
addRequired(p, 'd_ft_cpm', validVectorPosNum)
addRequired(p, 'd_zeta_r', validVectorNonNegNum)
addParameter(p, 'd_damp_prior', [], validVectorNonNegNumOrEmpty)
addParameter(p, 'd_damp_lb', [], validVectorNonNegNumOrEmpty)
addParameter(p, 'd_damp_ub', [], validVectorNonNegNumOrEmpty)
addParameter(p, 'd_u_zeta_r', [], validVectorNonNegNumOrEmpty)
addParameter(p, 'd_mode_weight', [], validVectorNonNegNumOrEmpty)
addParameter(p, 'd_damp_prior_weight', [], validVectorNonNegNumOrEmpty)
addParameter(p, 'd_lambda_prior', 0, validNonNegScalar)
addParameter(p, 'd_lambda_smooth', 0, validNonNegScalar)
addParameter(p, 'i_reg_group', [], validVectorIntOrEmpty)
addParameter(p, 'd_kt', [], validVectorNonNegNumOrEmpty)
addParameter(p, 'd_zeta_local_thresh', 0.15, validNonNegScalar)
addParameter(p, 'd_u_MoIp', [], validVectorNonNegNumOrEmpty)
addParameter(p, 'd_u_eigvec', [], validMatrixNonNegNumOrEmpty)
addParameter(p, 'd_u_ft_cpm', [], validVectorNonNegNumOrEmpty)

% Parse the inputs
parse(p, d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r, varargin{:});

% Bring the inputs into the function
d_MoIp = p.Results.d_MoIp(:);
d_eigvec = p.Results.d_eigvec;
d_ft_cpm = p.Results.d_ft_cpm(:);
d_zeta_r = p.Results.d_zeta_r(:);
d_damp_prior_in = p.Results.d_damp_prior;
d_damp_lb_in = p.Results.d_damp_lb;
d_damp_ub_in = p.Results.d_damp_ub;
d_u_zeta_r = p.Results.d_u_zeta_r(:);
d_mode_weight = p.Results.d_mode_weight(:);
d_damp_prior_weight_in = p.Results.d_damp_prior_weight;
d_lambda_prior = p.Results.d_lambda_prior;
d_lambda_smooth = p.Results.d_lambda_smooth;
i_reg_group_in = p.Results.i_reg_group;
d_kt_in = p.Results.d_kt;
d_zeta_local_thresh = p.Results.d_zeta_local_thresh;
d_u_MoIp = p.Results.d_u_MoIp(:);
d_u_eigvec = p.Results.d_u_eigvec;
d_u_ft_cpm = p.Results.d_u_ft_cpm(:);

i_n_modes = numel(d_ft_cpm);
i_n_stations = numel(d_MoIp);
i_n_elem = (i_n_stations - 1);

% The mode shape matrix must have one row per station and at least one
% column per targeted mode
assert(size(d_eigvec, 1) == i_n_stations,...
    'd_eigvec must have one row per station (numel(d_MoIp)).')
assert(size(d_eigvec, 2) >= i_n_modes,...
    'd_eigvec must have at least numel(d_ft_cpm) columns.')
assert(numel(d_zeta_r) == i_n_modes,...
    'd_zeta_r must be the same length as d_ft_cpm.')

% Default to no uncertainty (skips the sequential perturbation below)
if isempty(d_u_MoIp)
    d_u_MoIp = zeros(i_n_stations, 1);
end
if isempty(d_u_eigvec)
    d_u_eigvec = zeros(size(d_eigvec));
end
if isempty(d_u_ft_cpm)
    d_u_ft_cpm = zeros(i_n_modes, 1);
end

assert(numel(d_u_MoIp) == i_n_stations,...
    'd_u_MoIp must be the same length as d_MoIp.')
assert(isequal(size(d_u_eigvec), size(d_eigvec)),...
    'd_u_eigvec must be the same size as d_eigvec.')
assert(numel(d_u_ft_cpm) == i_n_modes,...
    'd_u_ft_cpm must be the same length as d_ft_cpm.')
if ~isempty(d_u_zeta_r)
    assert(numel(d_u_zeta_r) == i_n_modes,...
        'd_u_zeta_r must be the same length as d_zeta_r.')
end
if ~isempty(d_mode_weight)
    assert(numel(d_mode_weight) == i_n_modes,...
        'd_mode_weight must be the same length as d_zeta_r.')
end

% d_u_zeta_r (uncertainty-derived weighting) and d_mode_weight (direct
% weighting) are two ways of specifying the same thing
if ~isempty(d_u_zeta_r) && ~isempty(d_mode_weight)
    error('CalcTorsDampFromModalConstrained:AmbiguousModeWeight',...
        'Supply either d_u_zeta_r or d_mode_weight, not both.')
end

% Normalize the N-1/N-with-trailing-zero sizing convention shared by
% d_damp_prior, d_damp_lb, d_damp_ub, d_damp_prior_weight, and d_kt
d_damp_lb = localNormalizeElemVector(d_damp_lb_in, i_n_elem,...
    zeros(i_n_elem, 1), 'd_damp_lb');
d_damp_ub = localNormalizeElemVector(d_damp_ub_in, i_n_elem,...
    inf(i_n_elem, 1), 'd_damp_ub');
d_damp_prior = localNormalizeElemVector(d_damp_prior_in, i_n_elem,...
    zeros(i_n_elem, 1), 'd_damp_prior');
d_damp_prior_weight = localNormalizeElemVector(d_damp_prior_weight_in,...
    i_n_elem, ones(i_n_elem, 1), 'd_damp_prior_weight');
d_kt = localNormalizeElemVector(d_kt_in, i_n_elem,...
    ones(i_n_elem, 1), 'd_kt');

if any(d_damp_lb > d_damp_ub)
    error('CalcTorsDampFromModalConstrained:InvalidBounds',...
        'd_damp_lb must not exceed d_damp_ub for any element.')
end

if (d_lambda_prior > 0) && isempty(d_damp_prior_in)
    error('CalcTorsDampFromModalConstrained:InvalidBounds',...
        'd_damp_prior is required when d_lambda_prior > 0.')
end

if (d_lambda_smooth > 0) && isempty(i_reg_group_in)
    error('CalcTorsDampFromModalConstrained:InvalidRegGroup',...
        'i_reg_group is required when d_lambda_smooth > 0.')
end
if isempty(i_reg_group_in)
    i_reg_group = zeros(i_n_elem, 1);
else
    i_reg_group = i_reg_group_in(:);
    assert(numel(i_reg_group) == i_n_elem,...
        'i_reg_group must have N-1 elements (numel(d_MoIp)-1).')
end

b_grouped = (i_reg_group ~= 0);
if (d_lambda_smooth > 0) &&...
        any((d_kt(b_grouped) <= 0) | ~isfinite(d_kt(b_grouped)))
    error('CalcTorsDampFromModalConstrained:InvalidStiffness',...
        ['d_kt must be positive and finite for every element with a ',...
        'nonzero i_reg_group ID.'])
end

% Build the modal inertia matrix and convert to rad/s
d_J_mat = diag(d_MoIp);
d_omega_n = (2 * pi * (d_ft_cpm / 60.0));

% Step 2 - nominal modal inertia / influence matrices
[d_J_modal, d_G, d_A_zeta] = localBuildModalMatrices(...
    d_eigvec, d_omega_n, d_J_mat, i_n_modes, i_n_elem);

% Step 3 - modal weighting matrix
if ~isempty(d_mode_weight)
    d_W_zeta = diag(d_mode_weight);
elseif ~isempty(d_u_zeta_r)
    d_W_zeta = diag(1 ./ max(d_u_zeta_r, d_zeta_weight_floor));
else
    d_W_zeta = eye(i_n_modes);
end

% Step 4 - prior regularization rows (empty when disabled)
if d_lambda_prior > 0
    d_W_prior = diag(d_damp_prior_weight);
    d_A_prior = (d_lambda_prior * d_W_prior);
    d_b_prior = (d_lambda_prior * d_W_prior * d_damp_prior);
else
    d_A_prior = zeros(0, i_n_elem);
    d_b_prior = zeros(0, 1);
end

% Step 5 - within-group regularization rows (empty when disabled). EVERY
% pair of elements sharing the same nonzero i_reg_group ID is
% regularized toward equal c/s, not just adjacent array positions, so a
% physically homogeneous region can span non-adjacent elements (for
% example two bearing supports bracketing an interposed,
% differently-grouped structure). s is the stiffness relative to the
% group mean, or 1 when d_kt is not supplied (equal damping).
d_A_smooth = zeros(0, i_n_elem);
d_reg_scale = ones(i_n_elem, 1);
if d_lambda_smooth > 0
    i_groups = unique(i_reg_group(i_reg_group ~= 0));
    for idx_group = 1:numel(i_groups)
        idx_members = find(i_reg_group == i_groups(idx_group));
        d_reg_scale(idx_members) =...
            (d_kt(idx_members) / mean(d_kt(idx_members)));
        for idx_a = 1:(numel(idx_members) - 1)
            for idx_b = (idx_a + 1):numel(idx_members)
                d_row = zeros(1, i_n_elem);
                d_row(idx_members(idx_a)) =...
                    (d_lambda_smooth / d_reg_scale(idx_members(idx_a)));
                d_row(idx_members(idx_b)) =...
                    (-d_lambda_smooth / d_reg_scale(idx_members(idx_b)));
                d_A_smooth = [d_A_smooth; d_row]; %#ok<AGROW>
            end
        end
    end
end
d_b_smooth = zeros(size(d_A_smooth, 1), 1);

% BVLS solver options, shared by the nominal solve and every
% sequential-perturbation re-solve
struct_options = struct(...
    'd_tol', 1e-10,...
    'i_max_outer_iter', (10 * (i_n_elem + 1)));

% Step 6/7 - solve the nominal bound-constrained regularized problem
[d_damp_int_elem, d_exitflag, struct_output] = localSolveConstrained(...
    d_A_zeta, d_zeta_r, d_W_zeta, d_A_prior, d_b_prior, d_A_smooth,...
    d_b_smooth, d_damp_lb, d_damp_ub, struct_options);

if d_exitflag ~= 1
    warning('CalcTorsDampFromModalConstrained:SolverDidNotConverge',...
        ['The BVLS active-set solver did not certify optimality ',...
        'within %d iterations; d_damp_int remains bound-feasible but ',...
        'may not be optimal.'], struct_options.i_max_outer_iter)
end

% Section 11 - solution verification
d_zeta_fit = (d_A_zeta * d_damp_int_elem);
d_zeta_residual = (d_zeta_fit - d_zeta_r);
d_rmse_zeta = sqrt(mean(d_zeta_residual.^2));
d_max_abs_zeta_error = max(abs(d_zeta_residual));

b_nonzero_target = (d_zeta_r ~= 0);
d_zeta_residual_rel = nan(i_n_modes, 1);
d_zeta_residual_rel(b_nonzero_target) =...
    (d_zeta_residual(b_nonzero_target) ./ d_zeta_r(b_nonzero_target));
if any(b_nonzero_target)
    d_max_rel_zeta_error = max(abs(d_zeta_residual_rel(b_nonzero_target)));
else
    d_max_rel_zeta_error = NaN;
end

if ~isnan(d_max_rel_zeta_error) &&...
        (d_max_rel_zeta_error > d_zeta_fit_rel_tol)
    warning('CalcTorsDampFromModalConstrained:PoorModalFit',...
        ['Reproduced modal damping ratios differ from the targets by ',...
        'up to %.1f%%, exceeding the documented %.1f%% tolerance; the ',...
        'requested targets may not be realizable by a physically ',...
        'admissible damping distribution.'],...
        (100 * d_max_rel_zeta_error), (100 * d_zeta_fit_rel_tol))
end

% Section 10 - SVD / identifiability diagnostics (on d_G, not d_A_zeta)
[~, d_S, d_V] = svd(d_G, 'econ');
d_singular_values = diag(d_S);
d_rank = rank(d_G);
d_v_min = d_V(:, end);
d_condition_number = (d_singular_values(1) / d_singular_values(end));

if d_condition_number > d_cond_thresh
    warning('CalcTorsDampFromModalConstrained:IllConditioned',...
        ['Modal-to-elemental influence matrix condition number ',...
        '(%.3g) exceeds the documented threshold (%.3g); some ',...
        'elemental damping directions are weakly identifiable.'],...
        d_condition_number, d_cond_thresh)
end

% Active-bound diagnostics (nominal). Zero-valued lower-bound activity is
% expected/common (default c_i >= 0) and is reported in diagnostics only.
[d_active_lb, d_active_ub] = localActiveSet(d_damp_int_elem,...
    d_damp_lb, d_damp_ub, d_active_tol);

if any(d_active_ub)
    warning('CalcTorsDampFromModalConstrained:ActiveUpperBound',...
        ['%d element(s) are pinned at their upper damping bound; ',...
        'the requested target damping ratios may require more ',...
        'damping than allowed.'], sum(d_active_ub))
end

% Section 11 continued - local (elemental) damping ratio validity check
d_zeta_elem_contrib = (d_A_zeta .* d_damp_int_elem.');
[d_zeta_elem_contrib_max, i_idx_max] = max(d_zeta_elem_contrib(:));
[i_zeta_elem_contrib_max_mode, i_zeta_elem_contrib_max_elem] =...
    ind2sub(size(d_zeta_elem_contrib), i_idx_max);
b_local_damping_flag = (d_zeta_elem_contrib_max >= d_zeta_local_thresh);

if b_local_damping_flag
    warning(...
        'CalcTorsDampFromModalConstrained:LocalDampingAssumptionViolated',...
        ['Element %d contributes %.4f to mode %d''s reproduced ',...
        'damping ratio in isolation, at or above the documented ',...
        'light-damping validity threshold (%.4f); the classical ',...
        'normal-mode damping assumption may not hold for this mode.'],...
        i_zeta_elem_contrib_max_elem, d_zeta_elem_contrib_max,...
        i_zeta_elem_contrib_max_mode, d_zeta_local_thresh)
end

% Section 12 - optional positive-semidefinite damping diagnostic
d_Cd = zeros(i_n_stations);
for idx_elem = 1:i_n_elem
    d_l = zeros(i_n_stations, 1);
    d_l(idx_elem) = 1;
    d_l(idx_elem + 1) = -1;
    d_Cd = (d_Cd + (d_damp_int_elem(idx_elem) * (d_l * d_l.')));
end
d_cd_min_eig = min(eig((d_Cd + d_Cd.') / 2));

% Section 13 - sequential perturbation, with required active-set-change
% tracking (see localPerturbAndSolve)
d_damp_int_elem_var = zeros(i_n_elem, 1);
d_zeta_fit_var = zeros(i_n_modes, 1);
d_active_set_change_count = zeros(i_n_elem, 1);

for idx_stat = 1:i_n_stations
    if d_u_MoIp(idx_stat) == 0
        continue
    end

    d_MoIp_pert = d_MoIp;
    d_MoIp_pert(idx_stat) = (d_MoIp(idx_stat) + d_u_MoIp(idx_stat));
    [d_elem_plus, d_zeta_fit_plus, d_active_set_change_count] =...
        localPerturbAndSolve(d_eigvec, d_omega_n, diag(d_MoIp_pert),...
        i_n_modes, i_n_elem, d_zeta_r, d_W_zeta, d_A_prior, d_b_prior,...
        d_A_smooth, d_b_smooth, d_damp_lb, d_damp_ub, struct_options,...
        d_active_lb, d_active_ub, d_active_tol, d_active_set_change_count);

    d_MoIp_pert = d_MoIp;
    d_MoIp_pert(idx_stat) = (d_MoIp(idx_stat) - d_u_MoIp(idx_stat));
    [d_elem_minus, d_zeta_fit_minus, d_active_set_change_count] =...
        localPerturbAndSolve(d_eigvec, d_omega_n, diag(d_MoIp_pert),...
        i_n_modes, i_n_elem, d_zeta_r, d_W_zeta, d_A_prior, d_b_prior,...
        d_A_smooth, d_b_smooth, d_damp_lb, d_damp_ub, struct_options,...
        d_active_lb, d_active_ub, d_active_tol, d_active_set_change_count);

    d_damp_int_elem_var = d_damp_int_elem_var + (((...
        abs(d_elem_plus - d_damp_int_elem) +...
        abs(d_elem_minus - d_damp_int_elem)) / 2.0) .^ 2);
    d_zeta_fit_var = d_zeta_fit_var + (((...
        abs(d_zeta_fit_plus - d_zeta_fit) +...
        abs(d_zeta_fit_minus - d_zeta_fit)) / 2.0) .^ 2);
end

for idx_mode = 1:i_n_modes
    for idx_stat = 1:i_n_stations
        if d_u_eigvec(idx_stat, idx_mode) == 0
            continue
        end

        d_eigvec_pert = d_eigvec;
        d_eigvec_pert(idx_stat, idx_mode) =...
            (d_eigvec(idx_stat, idx_mode) + d_u_eigvec(idx_stat, idx_mode));
        [d_elem_plus, d_zeta_fit_plus, d_active_set_change_count] =...
            localPerturbAndSolve(d_eigvec_pert, d_omega_n, d_J_mat,...
            i_n_modes, i_n_elem, d_zeta_r, d_W_zeta, d_A_prior, d_b_prior,...
            d_A_smooth, d_b_smooth, d_damp_lb, d_damp_ub, struct_options,...
            d_active_lb, d_active_ub, d_active_tol,...
            d_active_set_change_count);

        d_eigvec_pert = d_eigvec;
        d_eigvec_pert(idx_stat, idx_mode) =...
            (d_eigvec(idx_stat, idx_mode) - d_u_eigvec(idx_stat, idx_mode));
        [d_elem_minus, d_zeta_fit_minus, d_active_set_change_count] =...
            localPerturbAndSolve(d_eigvec_pert, d_omega_n, d_J_mat,...
            i_n_modes, i_n_elem, d_zeta_r, d_W_zeta, d_A_prior, d_b_prior,...
            d_A_smooth, d_b_smooth, d_damp_lb, d_damp_ub, struct_options,...
            d_active_lb, d_active_ub, d_active_tol,...
            d_active_set_change_count);

        d_damp_int_elem_var = d_damp_int_elem_var + (((...
            abs(d_elem_plus - d_damp_int_elem) +...
            abs(d_elem_minus - d_damp_int_elem)) / 2.0) .^ 2);
        d_zeta_fit_var = d_zeta_fit_var + (((...
            abs(d_zeta_fit_plus - d_zeta_fit) +...
            abs(d_zeta_fit_minus - d_zeta_fit)) / 2.0) .^ 2);
    end

    if d_u_ft_cpm(idx_mode) ~= 0
        d_omega_n_pert = d_omega_n;
        d_omega_n_pert(idx_mode) = (2 * pi *...
            ((d_ft_cpm(idx_mode) + d_u_ft_cpm(idx_mode)) / 60.0));
        [d_elem_plus, d_zeta_fit_plus, d_active_set_change_count] =...
            localPerturbAndSolve(d_eigvec, d_omega_n_pert, d_J_mat,...
            i_n_modes, i_n_elem, d_zeta_r, d_W_zeta, d_A_prior, d_b_prior,...
            d_A_smooth, d_b_smooth, d_damp_lb, d_damp_ub, struct_options,...
            d_active_lb, d_active_ub, d_active_tol,...
            d_active_set_change_count);

        d_omega_n_pert = d_omega_n;
        d_omega_n_pert(idx_mode) = (2 * pi *...
            ((d_ft_cpm(idx_mode) - d_u_ft_cpm(idx_mode)) / 60.0));
        [d_elem_minus, d_zeta_fit_minus, d_active_set_change_count] =...
            localPerturbAndSolve(d_eigvec, d_omega_n_pert, d_J_mat,...
            i_n_modes, i_n_elem, d_zeta_r, d_W_zeta, d_A_prior, d_b_prior,...
            d_A_smooth, d_b_smooth, d_damp_lb, d_damp_ub, struct_options,...
            d_active_lb, d_active_ub, d_active_tol,...
            d_active_set_change_count);

        d_damp_int_elem_var = d_damp_int_elem_var + (((...
            abs(d_elem_plus - d_damp_int_elem) +...
            abs(d_elem_minus - d_damp_int_elem)) / 2.0) .^ 2);
        d_zeta_fit_var = d_zeta_fit_var + (((...
            abs(d_zeta_fit_plus - d_zeta_fit) +...
            abs(d_zeta_fit_minus - d_zeta_fit)) / 2.0) .^ 2);
    end

    if ~isempty(d_u_zeta_r) && (d_u_zeta_r(idx_mode) ~= 0)
        d_zeta_r_pert = d_zeta_r;
        d_zeta_r_pert(idx_mode) =...
            (d_zeta_r(idx_mode) + d_u_zeta_r(idx_mode));
        [d_elem_plus, d_zeta_fit_plus, d_active_set_change_count] =...
            localPerturbAndSolve(d_eigvec, d_omega_n, d_J_mat,...
            i_n_modes, i_n_elem, d_zeta_r_pert, d_W_zeta, d_A_prior,...
            d_b_prior, d_A_smooth, d_b_smooth, d_damp_lb, d_damp_ub,...
            struct_options, d_active_lb, d_active_ub, d_active_tol,...
            d_active_set_change_count);

        d_zeta_r_pert = d_zeta_r;
        d_zeta_r_pert(idx_mode) =...
            max((d_zeta_r(idx_mode) - d_u_zeta_r(idx_mode)), 0);
        [d_elem_minus, d_zeta_fit_minus, d_active_set_change_count] =...
            localPerturbAndSolve(d_eigvec, d_omega_n, d_J_mat,...
            i_n_modes, i_n_elem, d_zeta_r_pert, d_W_zeta, d_A_prior,...
            d_b_prior, d_A_smooth, d_b_smooth, d_damp_lb, d_damp_ub,...
            struct_options, d_active_lb, d_active_ub, d_active_tol,...
            d_active_set_change_count);

        d_damp_int_elem_var = d_damp_int_elem_var + (((...
            abs(d_elem_plus - d_damp_int_elem) +...
            abs(d_elem_minus - d_damp_int_elem)) / 2.0) .^ 2);
        d_zeta_fit_var = d_zeta_fit_var + (((...
            abs(d_zeta_fit_plus - d_zeta_fit) +...
            abs(d_zeta_fit_minus - d_zeta_fit)) / 2.0) .^ 2);
    end
end

d_u_damp_int_elem = sqrt(d_damp_int_elem_var);
d_u_zeta_fit = sqrt(d_zeta_fit_var);

b_active_set_changed = (d_active_set_change_count > 0);
i_n_active_set_changes = sum(d_active_set_change_count);

if i_n_active_set_changes > 0
    warning(...
        'CalcTorsDampFromModalConstrained:UnstablePerturbationActiveSet',...
        ['%d element(s) changed active-bound status across %d ',...
        'sequential-perturbation case(s); the reported d_u_damp_int ',...
        'entries for those elements are not a valid RSS uncertainty ',...
        'estimate (see struct_diag.b_active_set_changed). Monte ',...
        'Carlo verification is recommended for those elements.'],...
        sum(b_active_set_changed), i_n_active_set_changes)
end

% Pad with a trailing 0 to match this repo's N-element d_kt /
% CalcRayleighStiffDamping / CalcTorsDampFromModal convention
d_damp_int = [d_damp_int_elem.', 0];
d_u_damp_int = [d_u_damp_int_elem.', 0];

% Assemble diagnostics
d_cost_modal = sum((d_W_zeta * d_zeta_residual).^2);
d_cost_prior = sum((d_A_prior * d_damp_int_elem - d_b_prior).^2);
d_cost_smooth = sum((d_A_smooth * d_damp_int_elem - d_b_smooth).^2);
d_cost_total = (d_cost_modal + d_cost_prior + d_cost_smooth);

struct_diag = struct(...
    'd_A_zeta', d_A_zeta,...
    'd_G', d_G,...
    'd_singular_values', d_singular_values,...
    'd_condition_number', d_condition_number,...
    'd_rank', d_rank,...
    'd_v_min', d_v_min,...
    'd_zeta_target', d_zeta_r,...
    'd_zeta_fit', d_zeta_fit,...
    'd_u_zeta_fit', d_u_zeta_fit,...
    'd_zeta_residual', d_zeta_residual,...
    'd_zeta_residual_rel', d_zeta_residual_rel,...
    'd_rmse_zeta', d_rmse_zeta,...
    'd_max_abs_zeta_error', d_max_abs_zeta_error,...
    'd_max_rel_zeta_error', d_max_rel_zeta_error,...
    'd_cost_modal', d_cost_modal,...
    'd_cost_prior', d_cost_prior,...
    'd_cost_smooth', d_cost_smooth,...
    'd_cost_total', d_cost_total,...
    'd_exitflag', d_exitflag,...
    'struct_output', struct_output,...
    'd_active_lb', d_active_lb,...
    'd_active_ub', d_active_ub,...
    'd_lambda_prior', d_lambda_prior,...
    'd_lambda_smooth', d_lambda_smooth,...
    'd_reg_scale', d_reg_scale,...
    'd_zeta_elem_contrib', d_zeta_elem_contrib,...
    'd_zeta_local_thresh', d_zeta_local_thresh,...
    'd_zeta_elem_contrib_max', d_zeta_elem_contrib_max,...
    'i_zeta_elem_contrib_max_mode', i_zeta_elem_contrib_max_mode,...
    'i_zeta_elem_contrib_max_elem', i_zeta_elem_contrib_max_elem,...
    'b_local_damping_flag', b_local_damping_flag,...
    'd_active_set_change_count', d_active_set_change_count,...
    'b_active_set_changed', b_active_set_changed,...
    'i_n_active_set_changes', i_n_active_set_changes,...
    'd_cd_min_eig', d_cd_min_eig);

return

% ABOUT
% Normalizes the N-1 (physical elements) / N (repository-convention,
% trailing zero pad) sizing ambiguity shared by d_damp_prior, d_damp_lb,
% d_damp_ub, d_damp_prior_weight, and d_kt into a single N-1 column
% vector.
%
% INPUT
% x          (REQUIRED, NUMERIC VECTOR OR EMPTY) Raw parsed input.
% i_n_elem   (REQUIRED, POSITIVE INTEGER) Number of shaft elements
%            (N-1).
% d_default  (REQUIRED, NUMERIC VECTOR) Value to use when x is empty,
%            already sized i_n_elem.
% str_name   (REQUIRED, CHAR) Parameter name, used in error messages.
%
% OUTPUT
% d_out (NUMERIC) N-1 element column vector.
function d_out = localNormalizeElemVector(x, i_n_elem, d_default, str_name)

if isempty(x)
    d_out = d_default;
    return
end

x = x(:);

if numel(x) == i_n_elem
    d_out = x;
    return
end

if numel(x) == (i_n_elem + 1)
    assert(x(end) == 0,...
        '%s has N elements but its trailing (unused) entry is not 0.',...
        str_name)
    d_out = x(1:end-1);
    return
end

error('CalcTorsDampFromModalConstrained:InvalidElementVectorSize',...
    '%s must have %d (N-1) or %d (N, trailing zero) elements.',...
    str_name, i_n_elem, (i_n_elem + 1))

% ABOUT
% Calculates the per-mode modal inertia, elemental influence (d_G), and
% modal-to-elemental damping-ratio influence matrix (d_A_zeta) shared by
% the nominal solve and every sequential-perturbation re-solve.
%
% INPUT
% d_eigvec_p (REQUIRED, NUMERIC MATRIX) Mode shape matrix.
% d_omega_n_p (REQUIRED, NUMERIC VECTOR) Natural frequency, rad/s.
% d_J_mat_p  (REQUIRED, NUMERIC MATRIX) Diagonal polar mass moment of
%            inertia matrix.
% i_n_modes  (REQUIRED, POSITIVE INTEGER) Number of targeted modes.
% i_n_elem   (REQUIRED, POSITIVE INTEGER) Number of shaft elements.
%
% OUTPUT
% d_J_modal (NUMERIC) Modal inertia, one entry per mode.
% d_G       (NUMERIC) Elemental influence matrix, i_n_modes x i_n_elem.
% d_A_zeta  (NUMERIC) Modal-to-elemental damping-ratio influence matrix,
%           i_n_modes x i_n_elem.
function [d_J_modal, d_G, d_A_zeta] = localBuildModalMatrices(...
    d_eigvec_p, d_omega_n_p, d_J_mat_p, i_n_modes, i_n_elem)

d_J_modal = zeros(i_n_modes, 1);
d_G = zeros(i_n_modes, i_n_elem);
d_A_zeta = zeros(i_n_modes, i_n_elem);

for idx_mode = 1:i_n_modes
    d_phi = d_eigvec_p(:, idx_mode);
    d_J_modal(idx_mode) = (d_phi.' * d_J_mat_p * d_phi);
    d_G(idx_mode, :) = (diff(d_phi).^2).';
    d_A_zeta(idx_mode, :) = (d_G(idx_mode, :) /...
        (2 * d_omega_n_p(idx_mode) * d_J_modal(idx_mode)));
end

return

% ABOUT
% Builds the augmented, weighted least-squares system (modal fit + prior
% + smoothness rows) and solves it via localBVLS subject to the
% elemental damping bounds.
%
% INPUT
% d_A_zeta_p    (REQUIRED, NUMERIC MATRIX) Modal-to-elemental influence
%               matrix for this case.
% d_zeta_target (REQUIRED, NUMERIC VECTOR) Target modal damping ratios
%               for this case.
% d_W_zeta      (REQUIRED, NUMERIC MATRIX) Modal weighting matrix.
% d_A_prior     (REQUIRED, NUMERIC MATRIX) Prior regularization rows
%               (0 rows when disabled).
% d_b_prior     (REQUIRED, NUMERIC VECTOR) Prior regularization target.
% d_A_smooth    (REQUIRED, NUMERIC MATRIX) Smoothness regularization rows
%               (0 rows when disabled).
% d_b_smooth    (REQUIRED, NUMERIC VECTOR) Smoothness regularization
%               target (always zeros).
% d_lb          (REQUIRED, NUMERIC VECTOR) Elemental lower bounds.
% d_ub          (REQUIRED, NUMERIC VECTOR) Elemental upper bounds.
% struct_options (REQUIRED, STRUCT) localBVLS solver options (d_tol,
%               i_max_outer_iter).
%
% OUTPUT
% d_c            (NUMERIC) Solved elemental damping vector.
% d_exitflag     (NUMERIC) localBVLS exit flag (1 = converged, 0 = hit
%                the iteration cap).
% struct_output  (STRUCT) localBVLS output diagnostics.
function [d_c, d_exitflag, struct_output] = localSolveConstrained(...
    d_A_zeta_p, d_zeta_target, d_W_zeta, d_A_prior, d_b_prior,...
    d_A_smooth, d_b_smooth, d_lb, d_ub, struct_options)

d_A_aug = [(d_W_zeta * d_A_zeta_p); d_A_prior; d_A_smooth];
d_b_aug = [(d_W_zeta * d_zeta_target); d_b_prior; d_b_smooth];

[d_c, d_exitflag, struct_output] = localBVLS(d_A_aug, d_b_aug, d_lb, d_ub,...
    struct_options);

return

% ABOUT
% Bounded-Variable Least-Squares (BVLS): solves min ||A*x-b||^2 subject
% to lb <= x <= ub using only base MATLAB. This is the classic Lawson-
% Hanson NNLS active-set algorithm (the same one behind base MATLAB's
% lsqnonneg) generalized to two-sided bounds, per Stark & Parker, "Bound-
% Constrained Least Squares: an Algorithm and Applications", 1995. It is
% an exact, finite-iteration method (not an iterative approximation), so
% it is not the "custom gradient descent" this function's specification
% otherwise discourages.
%
% Every lb(i)==ub(i) element is treated as permanently fixed and never
% enters the free set, which is how exact manufacturer damping values
% are honored (see CalcTorsDampConstrained.md section 14). Because lb is
% always finite for this function's use (elemental damping bounds
% default to 0, never -Inf), the algorithm starts at x = lb.
%
% INPUT
% d_A   (REQUIRED, NUMERIC MATRIX) Least-squares system matrix.
% d_b   (REQUIRED, NUMERIC VECTOR) Least-squares target vector.
% d_lb  (REQUIRED, NUMERIC VECTOR) Elemental lower bounds (finite).
% d_ub  (REQUIRED, NUMERIC VECTOR) Elemental upper bounds (may be Inf).
% struct_options (REQUIRED, STRUCT) Fields d_tol (non-negative scalar
%       feasibility/optimality tolerance) and i_max_outer_iter (positive
%       integer active-set iteration cap).
%
% OUTPUT
% d_x           (NUMERIC) Solved, bound-feasible vector.
% d_exitflag    (NUMERIC) 1 if the active-set iteration converged, 0 if
%               it hit i_max_outer_iter first (d_x is still bound-
%               feasible, just not certified optimal).
% struct_output (STRUCT) Field i_iterations (outer active-set iteration
%               count) and message.
function [d_x, d_exitflag, struct_output] = localBVLS(...
    d_A, d_b, d_lb, d_ub, struct_options)

i_n = size(d_A, 2);
d_tol = struct_options.d_tol;
i_max_outer_iter = struct_options.i_max_outer_iter;

% Elements with an exact (equal lb/ub) manufacturer value are never
% eligible to be freed
b_fixed_eq = (d_lb == d_ub);

d_x = d_lb(:);
b_free = false(i_n, 1);

i_iter_outer = 0;
b_converged = false;

while ~b_converged
    i_iter_outer = (i_iter_outer + 1);
    if i_iter_outer > i_max_outer_iter
        break
    end

    % Dual (gradient) variables at the current, feasible x
    d_w = (d_A.' * (d_b - (d_A * d_x)));

    % Among bound (non-free, non-fixed) elements, find the one whose own
    % optimality condition is violated by the largest amount
    d_violation = -inf(i_n, 1);
    for idx = 1:i_n
        if b_free(idx) || b_fixed_eq(idx)
            continue
        end
        if (d_x(idx) <= (d_lb(idx) + d_tol)) && (d_w(idx) > d_tol)
            d_violation(idx) = d_w(idx);
        elseif (d_x(idx) >= (d_ub(idx) - d_tol)) && (d_w(idx) < -d_tol)
            d_violation(idx) = -d_w(idx);
        end
    end

    [d_max_violation, idx_release] = max(d_violation);
    if d_max_violation <= d_tol
        b_converged = true;
        break
    end

    b_free(idx_release) = true;

    % Inner loop: solve the unconstrained LS problem on the free set,
    % backing off to the nearest violated bound (and re-solving on the
    % smaller free set) whenever that solve is itself infeasible
    b_inner_done = false;
    while ~b_inner_done
        idx_free = find(b_free);
        if isempty(idx_free)
            b_inner_done = true;
            continue
        end

        d_b_reduced = d_b;
        idx_bound = find(~b_free);
        if ~isempty(idx_bound)
            d_b_reduced = (d_b_reduced -...
                (d_A(:, idx_bound) * d_x(idx_bound)));
        end
        d_x_free_trial = (d_A(:, idx_free) \ d_b_reduced);

        b_violates_lb = (d_x_free_trial < (d_lb(idx_free) - d_tol));
        b_violates_ub = (d_x_free_trial > (d_ub(idx_free) + d_tol));
        b_violates = (b_violates_lb | b_violates_ub);

        if ~any(b_violates)
            d_x(idx_free) = d_x_free_trial;
            b_inner_done = true;
            continue
        end

        % Largest step (0 to 1) from the current feasible x toward the
        % infeasible trial solution before any free variable first
        % crosses its own bound
        d_x_free_current = d_x(idx_free);
        d_step = ones(numel(idx_free), 1);
        for idx_k = 1:numel(idx_free)
            d_denom = (d_x_free_current(idx_k) - d_x_free_trial(idx_k));
            if b_violates_lb(idx_k)
                d_step(idx_k) = ((d_x_free_current(idx_k) -...
                    d_lb(idx_free(idx_k))) / d_denom);
            elseif b_violates_ub(idx_k)
                d_step(idx_k) = ((d_x_free_current(idx_k) -...
                    d_ub(idx_free(idx_k))) / d_denom);
            end
        end
        [d_alpha, idx_min] = min(d_step);
        d_alpha = max(min(d_alpha, 1), 0);

        d_x(idx_free) = (d_x_free_current +...
            (d_alpha * (d_x_free_trial - d_x_free_current)));

        idx_pin = idx_free(idx_min);
        if b_violates_lb(idx_min)
            d_x(idx_pin) = d_lb(idx_pin);
        else
            d_x(idx_pin) = d_ub(idx_pin);
        end
        b_free(idx_pin) = false;
    end
end

if b_converged
    d_exitflag = 1;
else
    d_exitflag = 0;
end

struct_output.i_iterations = i_iter_outer;
struct_output.message = 'BVLS (Stark & Parker) active-set solve.';

return

% ABOUT
% Determines which elements sit at their lower/upper damping bound
% within a fixed absolute tolerance.
%
% INPUT
% d_c   (REQUIRED, NUMERIC VECTOR) Elemental damping vector.
% d_lb  (REQUIRED, NUMERIC VECTOR) Elemental lower bounds.
% d_ub  (REQUIRED, NUMERIC VECTOR) Elemental upper bounds.
% d_tol (REQUIRED, NON-NEGATIVE SCALAR) Absolute activity tolerance,
%       N-m-s/rad.
%
% OUTPUT
% b_active_lb (LOGICAL) True where the element sits at its lower bound.
% b_active_ub (LOGICAL) True where the element sits at its upper bound.
function [b_active_lb, b_active_ub] = localActiveSet(d_c, d_lb, d_ub, d_tol)

b_active_lb = ((~isinf(d_lb)) & ((d_c - d_lb) <= d_tol));
b_active_ub = ((~isinf(d_ub)) & ((d_ub - d_c) <= d_tol));

return

% ABOUT
% Rebuilds the modal-to-elemental influence matrix for one
% sequential-perturbation case, re-solves the same constrained,
% regularized problem, and accumulates any active-bound status change
% relative to the nominal solution (see CalcTorsDampConstrained.md
% section 13).
%
% INPUT
% d_eigvec_p     (REQUIRED, NUMERIC MATRIX) Perturbed mode shape matrix.
% d_omega_n_p    (REQUIRED, NUMERIC VECTOR) Perturbed natural frequency,
%                rad/s.
% d_J_mat_p      (REQUIRED, NUMERIC MATRIX) Perturbed (or nominal)
%                diagonal polar mass moment of inertia matrix.
% i_n_modes      (REQUIRED, POSITIVE INTEGER) Number of targeted modes.
% i_n_elem       (REQUIRED, POSITIVE INTEGER) Number of shaft elements.
% d_zeta_target_p (REQUIRED, NUMERIC VECTOR) Target modal damping ratios
%                for this case (nominal, unless d_zeta_r itself is the
%                perturbed quantity).
% d_W_zeta, d_A_prior, d_b_prior, d_A_smooth, d_b_smooth, d_lb, d_ub,
% struct_options - held identical to the nominal solve.
% d_active_lb_nom, d_active_ub_nom (REQUIRED, LOGICAL VECTOR) Nominal
%                active-bound status, for comparison.
% d_tol          (REQUIRED, NON-NEGATIVE SCALAR) Active-bound tolerance.
% d_active_set_change_count (REQUIRED, NUMERIC VECTOR) Running per-
%                element change count, incremented and returned.
%
% OUTPUT
% d_c_pert (NUMERIC) Solved elemental damping vector for this
%          perturbation case.
% d_zeta_fit_pert (NUMERIC) Reproduced modal damping ratio for this
%          perturbation case, using this case's own (perturbed)
%          d_A_zeta_p, not the nominal d_A_zeta.
% d_active_set_change_count (NUMERIC) Updated running change count.
function [d_c_pert, d_zeta_fit_pert, d_active_set_change_count] =...
    localPerturbAndSolve(...
    d_eigvec_p, d_omega_n_p, d_J_mat_p, i_n_modes, i_n_elem,...
    d_zeta_target_p, d_W_zeta, d_A_prior, d_b_prior, d_A_smooth,...
    d_b_smooth, d_lb, d_ub, struct_options, d_active_lb_nom,...
    d_active_ub_nom, d_tol, d_active_set_change_count)

[~, ~, d_A_zeta_p] = localBuildModalMatrices(...
    d_eigvec_p, d_omega_n_p, d_J_mat_p, i_n_modes, i_n_elem);

d_c_pert = localSolveConstrained(d_A_zeta_p, d_zeta_target_p, d_W_zeta,...
    d_A_prior, d_b_prior, d_A_smooth, d_b_smooth, d_lb, d_ub,...
    struct_options);

d_zeta_fit_pert = (d_A_zeta_p * d_c_pert);

[b_active_lb_p, b_active_ub_p] = localActiveSet(d_c_pert, d_lb, d_ub, d_tol);
b_changed = ((b_active_lb_p ~= d_active_lb_nom) |...
    (b_active_ub_p ~= d_active_ub_nom));

d_active_set_change_count = (d_active_set_change_count + double(b_changed));
