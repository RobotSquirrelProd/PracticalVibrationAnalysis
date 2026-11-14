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
% Back-solve a per-shaft-element internal damping vector, d_damp_int, that
% reproduces a set of target modal damping ratios (d_zeta_r) for a lumped
% torsional system, given its undamped mode shapes and natural
% frequencies.
%
% Unlike Rayleigh (stiffness-proportional) damping, this does not assume
% any particular scaling of the damping matrix, so it can independently
% target a different damping ratio for each mode. For each targeted mode
% r, the modal inertia J_r = phi_r' * diag(d_MoIp) * phi_r gives the
% required modal damping coefficient b_r = 2 * zeta_r * omega_r * J_r.
% Assuming lumped dampers act only between adjacent stations (mirroring
% the tridiagonal stiffness assembly used elsewhere in this repo), the
% contribution of element damper j to mode r is (phi_r(j+1) -
% phi_r(j))^2, giving a linear system A_c * d_damp_int = d_b_c that is
% solved (in a least-squares sense via backslash when over/under
% determined) for the per-element damping vector.
%
% This is a generalization of, and alternative to,
% CalcRayleighStiffDamping.m: stiffness-proportional Rayleigh damping
% (C = beta*K) guarantees a single non-negative scalar solution but only
% lets you target one mode's damping ratio directly (every other mode's
% ratio is then fixed at zeta_r = beta*omega_r/2, i.e. proportional to
% that mode's natural frequency, not equal across modes); this function
% lets every targeted mode hit its own, independently-chosen damping
% ratio, at the cost of no positivity guarantee on the resulting
% per-element coefficients (see DEVELOPER NOTES / third-party review
% discussion). The two solutions coincide only when the target d_zeta_r
% vector passed to this function is itself proportional to natural
% frequency (matching what stiffness-proportional Rayleigh damping would
% have produced); an arbitrary, non-proportional set of target ratios
% cannot be reproduced by stiffness-proportional damping alone (full
% Rayleigh damping, C = alpha*J + beta*K, can match any two chosen modes
% exactly via alpha and beta together, but not more than two in
% general).
%
% EXAMPLE
% [d_damp_int, d_J_modal, d_b_c, d_u_damp_int, d_zeta_fit, struct_diag] =...
%     CalcTorsDampFromModal(d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r,...
%     'd_u_MoIp', d_u_MoIp, 'd_u_eigvec', d_u_eigvec,...
%     'd_u_ft_cpm', d_u_ft_cpm);
%
% INPUT
% d_MoIp (REQUIRED, POSITIVE NUMERIC VECTOR) - Polar mass moment of
%   inertia per station, kg-m^2, N elements (N stations).
% d_eigvec (REQUIRED, NUMERIC MATRIX) - Undamped mode shape matrix, N
%   rows (one per station, matching d_MoIp), with at least
%   numel(d_ft_cpm) columns. Column idx is the mode shape (eigenvector)
%   associated with d_ft_cpm(idx); such as the d_eigvec output of
%   CalcForcedTorsResp / CalcFreeFreeTorsResp.
% d_ft_cpm (REQUIRED, POSITIVE NUMERIC VECTOR) - Natural frequency of
%   each targeted mode, in CPM (cycles/min).
% d_zeta_r (REQUIRED, NON-NEGATIVE NUMERIC VECTOR) - Target damping ratio
%   for each targeted mode, unitless, same length as d_ft_cpm.
% d_u_MoIp (PARAMETER, NON-NEGATIVE NUMERIC VECTOR) - Uncertainty for
%   each entry of d_MoIp, kg-m^2, same length as d_MoIp (absolute
%   uncertainty). Defaults to all zeros (no polar-mass-moment
%   contribution to d_u_damp_int).
% d_u_eigvec (PARAMETER, NON-NEGATIVE NUMERIC MATRIX) - Uncertainty for
%   each entry of d_eigvec, same size as d_eigvec (absolute uncertainty,
%   applied independently to each station/mode entry). Defaults to all
%   zeros (no mode-shape contribution to d_u_damp_int).
% d_u_ft_cpm (PARAMETER, NON-NEGATIVE NUMERIC VECTOR) - Uncertainty for
%   each entry of d_ft_cpm, CPM, same length as d_ft_cpm (absolute
%   uncertainty). Defaults to all zeros (no natural-frequency
%   contribution to d_u_damp_int).
%
% OUTPUT
% d_damp_int (NUMERIC) - Per-shaft-element internal damping vector, N
%   elements (one per station, matching d_MoIp), N-m-s/rad, with the
%   trailing element padded with 0 to match this repo's d_kt /
%   CalcRayleighStiffDamping convention (only the first N-1 elements are
%   physically meaningful). Solved via backslash, so is an exact
%   solution only when the number of targeted modes equals the number of
%   elements (N-1); otherwise it is a least-squares fit and the
%   reproduced damping ratios should be verified downstream (e.g. by
%   re-running the damped eigenproblem).
% d_J_modal (NUMERIC) - Modal (generalized) inertia of each targeted
%   mode, kg-m^2, same length as d_ft_cpm.
% d_b_c (NUMERIC) - Required modal damping coefficient of each targeted
%   mode, N-m-s/rad, same length as d_ft_cpm.
% d_u_damp_int (NUMERIC) - Uncertainty in d_damp_int, N elements, same
%   padding convention (trailing element 0). Estimated via sequential
%   perturbation (Figliola & Beasley eq. 5.12-5.15): each station's +/-
%   perturbed d_MoIp (from d_u_MoIp), each d_eigvec entry's +/- perturbed
%   value (from d_u_eigvec), and each targeted mode's +/- perturbed
%   natural frequency (from d_u_ft_cpm) are swapped in one at a time,
%   d_damp_int is re-solved, and the resulting deltas are root-sum-
%   squared across all perturbation cases. All zero if d_u_MoIp,
%   d_u_eigvec, and d_u_ft_cpm are all left at their defaults.
% d_zeta_fit (NUMERIC) - Reproduced modal damping ratio of each targeted
%   mode, unitless, same length as d_ft_cpm (A_c*d_damp_int_elem,
%   converted back to damping-ratio units). Equals d_zeta_r to numerical
%   precision only when the system is square (see d_damp_int); otherwise
%   compare against d_zeta_r to gauge the least-squares fit quality.
% struct_diag (STRUCT) - Diagnostic field d_zeta_residual, the signed
%   difference d_zeta_fit - d_zeta_r, unitless, same length as d_ft_cpm.
%
% DEVELOPER NOTES
% d_damp_int is NOT guaranteed to be non-negative. A negative entry is
% non-physical (a damper cannot inject energy) and indicates the
% requested combination of mode shapes / target damping ratios cannot be
% realized by real, passive, adjacent-station dampers alone; calling
% code should check for this (see third-party review notes recorded
% alongside this function's introduction).
%
% d_u_damp_int does NOT include contributions from uncertainty in
% d_zeta_r; only d_MoIp, d_eigvec, and d_ft_cpm are perturbed.
%
% B. Howard and Claude
% 30 Aug 2026
%
function [d_damp_int, d_J_modal, d_b_c, d_u_damp_int, d_zeta_fit,...
    struct_diag] = CalcTorsDampFromModal(...
    d_MoIp, d_eigvec, d_ft_cpm, d_zeta_r, varargin)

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

% Define the inputs
addRequired(p, 'd_MoIp', validVectorPosNum)
addRequired(p, 'd_eigvec', validMatrixNum)
addRequired(p, 'd_ft_cpm', validVectorPosNum)
addRequired(p, 'd_zeta_r', validVectorNonNegNum)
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
d_u_MoIp = p.Results.d_u_MoIp(:);
d_u_eigvec = p.Results.d_u_eigvec;
d_u_ft_cpm = p.Results.d_u_ft_cpm(:);

i_n_modes = numel(d_ft_cpm);
i_n_stations = numel(d_MoIp);
i_n_elem = (i_n_stations - 1);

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

% The mode shape matrix must have one row per station and at least one
% column per targeted mode
assert(size(d_eigvec, 1) == i_n_stations,...
    'd_eigvec must have one row per station (numel(d_MoIp)).')
assert(size(d_eigvec, 2) >= i_n_modes,...
    'd_eigvec must have at least numel(d_ft_cpm) columns.')
assert(numel(d_zeta_r) == i_n_modes,...
    'd_zeta_r must be the same length as d_ft_cpm.')
assert(numel(d_u_MoIp) == i_n_stations,...
    'd_u_MoIp must be the same length as d_MoIp.')
assert(isequal(size(d_u_eigvec), size(d_eigvec)),...
    'd_u_eigvec must be the same size as d_eigvec.')
assert(numel(d_u_ft_cpm) == i_n_modes,...
    'd_u_ft_cpm must be the same length as d_ft_cpm.')

% Warn if the linear system is not square: fewer elements than targeted
% modes leaves no exact solution (least-squares fit only); more elements
% than targeted modes leaves the system under-determined (backslash will
% return a minimum-norm particular solution, not a unique one)
if i_n_elem ~= i_n_modes
    warning('CalcTorsDampFromModal:NonSquareSystem',...
        ['Number of targeted modes (%d) does not equal the number ',...
        'of shaft elements (%d); d_damp_int is a least-squares fit, ',...
        'not an exact solution. Verify reproduced damping ratios ',...
        'downstream.'], i_n_modes, i_n_elem)
end

% Build the modal inertia matrix
d_J_mat = diag(d_MoIp);

% Convert targeted natural frequencies from CPM to rad/s
d_omega_n = (2 * pi * (d_ft_cpm / 60.0));

d_A_c = zeros(i_n_modes, i_n_elem);
d_b_c = zeros(i_n_modes, 1);
d_J_modal = zeros(i_n_modes, 1);

for idx_mode = 1:i_n_modes

    d_phi = d_eigvec(:, idx_mode);

    % Modal inertia, kg-m^2.
    d_J_modal(idx_mode) = (d_phi' * d_J_mat * d_phi);

    % Required modal damping coefficient, N-m-s/rad.
    d_b_c(idx_mode) = (2 * d_zeta_r(idx_mode) *...
        d_omega_n(idx_mode) * d_J_modal(idx_mode));

    % Contribution of each shaft-element damper to this mode.
    d_A_c(idx_mode, :) = (diff(d_phi).^2).';
end

% Solve (least-squares, if over/under determined) for the per-element
% internal damping vector
d_damp_int_elem = (d_A_c \ d_b_c);

% Reproduced modal damping ratio, and its residual against the target
d_zeta_fit = ((d_A_c * d_damp_int_elem) ./ (2 * d_omega_n .* d_J_modal));
struct_diag.d_zeta_residual = (d_zeta_fit - d_zeta_r);

% Sequential perturbation (Figliola & Beasley eq. 5.12-5.15): swap in
% each station's +/- perturbed d_MoIp (d_u_MoIp), each d_eigvec entry's
% +/- perturbed value (d_u_eigvec), and each targeted mode's +/-
% perturbed natural frequency (d_u_ft_cpm) one at a time, re-solve for
% d_damp_int_elem, and root-sum-square the resulting deltas across all
% perturbation cases
d_damp_int_elem_var = zeros(i_n_elem, 1);

for idx_stat = 1:i_n_stations

    if d_u_MoIp(idx_stat) == 0
        continue
    end

    d_MoIp_pert = d_MoIp;
    d_MoIp_pert(idx_stat) = (d_MoIp(idx_stat) + d_u_MoIp(idx_stat));
    d_elem_plus = localSolveDampIntElem(d_eigvec, d_ft_cpm,...
        d_zeta_r, diag(d_MoIp_pert), i_n_modes, i_n_elem);

    d_MoIp_pert = d_MoIp;
    d_MoIp_pert(idx_stat) = (d_MoIp(idx_stat) - d_u_MoIp(idx_stat));
    d_elem_minus = localSolveDampIntElem(d_eigvec, d_ft_cpm,...
        d_zeta_r, diag(d_MoIp_pert), i_n_modes, i_n_elem);

    d_damp_int_elem_var = d_damp_int_elem_var + (((...
        abs(d_elem_plus - d_damp_int_elem) +...
        abs(d_elem_minus - d_damp_int_elem)) / 2.0) .^ 2);
end

for idx_mode = 1:i_n_modes

    for idx_stat = 1:i_n_stations

        if d_u_eigvec(idx_stat, idx_mode) == 0
            continue
        end

        d_eigvec_pert = d_eigvec;
        d_eigvec_pert(idx_stat, idx_mode) = (d_eigvec(idx_stat, idx_mode)...
            + d_u_eigvec(idx_stat, idx_mode));
        d_elem_plus = localSolveDampIntElem(d_eigvec_pert, d_ft_cpm,...
            d_zeta_r, d_J_mat, i_n_modes, i_n_elem);

        d_eigvec_pert = d_eigvec;
        d_eigvec_pert(idx_stat, idx_mode) = (d_eigvec(idx_stat, idx_mode)...
            - d_u_eigvec(idx_stat, idx_mode));
        d_elem_minus = localSolveDampIntElem(d_eigvec_pert, d_ft_cpm,...
            d_zeta_r, d_J_mat, i_n_modes, i_n_elem);

        d_damp_int_elem_var = d_damp_int_elem_var + (((...
            abs(d_elem_plus - d_damp_int_elem) +...
            abs(d_elem_minus - d_damp_int_elem)) / 2.0) .^ 2);
    end

    if d_u_ft_cpm(idx_mode) == 0
        continue
    end

    d_ft_cpm_pert = d_ft_cpm;
    d_ft_cpm_pert(idx_mode) = (d_ft_cpm(idx_mode) + d_u_ft_cpm(idx_mode));
    d_elem_plus = localSolveDampIntElem(d_eigvec, d_ft_cpm_pert,...
        d_zeta_r, d_J_mat, i_n_modes, i_n_elem);

    d_ft_cpm_pert = d_ft_cpm;
    d_ft_cpm_pert(idx_mode) = (d_ft_cpm(idx_mode) - d_u_ft_cpm(idx_mode));
    d_elem_minus = localSolveDampIntElem(d_eigvec, d_ft_cpm_pert,...
        d_zeta_r, d_J_mat, i_n_modes, i_n_elem);

    d_damp_int_elem_var = d_damp_int_elem_var + (((...
        abs(d_elem_plus - d_damp_int_elem) +...
        abs(d_elem_minus - d_damp_int_elem)) / 2.0) .^ 2);
end

d_u_damp_int_elem = sqrt(d_damp_int_elem_var);

% Pad with a trailing 0 to match this repo's N-element d_kt /
% CalcRayleighStiffDamping convention (row vector, last entry unused)
d_damp_int = [d_damp_int_elem.', 0];
d_u_damp_int = [d_u_damp_int_elem.', 0];

% A negative damping coefficient is non-physical
if any(d_damp_int_elem < 0)
    warning('CalcTorsDampFromModal:NegativeDamping',...
        ['Solved d_damp_int contains negative (non-physical) ',...
        'element(s); the requested mode shapes / target damping ',...
        'ratios cannot be realized by passive adjacent-station ',...
        'dampers alone.'])
end

return

% ABOUT
% Rebuilds and solves the A_c*d_damp_int_elem=b_c linear system (mirrors
% the main solve above) for one sequential-perturbation case, so that
% logic only needs to be written once.
%
% INPUT
% d_eigvec_p (REQUIRED, NUMERIC MATRIX) Perturbed mode shape matrix.
% d_ft_cpm_p (REQUIRED, NUMERIC VECTOR) Perturbed natural frequency
%            vector, CPM.
% d_zeta_r   (REQUIRED, NUMERIC VECTOR) Nominal (unperturbed) target
%            damping ratios.
% d_J_mat    (REQUIRED, NUMERIC MATRIX) Nominal (unperturbed) diagonal
%            polar mass moment of inertia matrix.
% i_n_modes  (REQUIRED, POSITIVE INTEGER) Number of targeted modes.
% i_n_elem   (REQUIRED, POSITIVE INTEGER) Number of shaft elements.
%
% OUTPUT
% d_damp_int_elem_p (NUMERIC) Per-element internal damping vector solved
%            for this perturbed case.
function d_damp_int_elem_p = localSolveDampIntElem(...
    d_eigvec_p, d_ft_cpm_p, d_zeta_r, d_J_mat, i_n_modes, i_n_elem)

d_omega_n_p = (2 * pi * (d_ft_cpm_p / 60.0));
d_A_c_p = zeros(i_n_modes, i_n_elem);
d_b_c_p = zeros(i_n_modes, 1);

for idx_mode_p = 1:i_n_modes

    d_phi_p = d_eigvec_p(:, idx_mode_p);
    d_J_modal_p = (d_phi_p' * d_J_mat * d_phi_p);
    d_b_c_p(idx_mode_p) = (2 * d_zeta_r(idx_mode_p) *...
        d_omega_n_p(idx_mode_p) * d_J_modal_p);
    d_A_c_p(idx_mode_p, :) = (diff(d_phi_p).^2).';
end

d_damp_int_elem_p = (d_A_c_p \ d_b_c_p);

return
