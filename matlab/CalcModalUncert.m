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
% For each mode, scans a set of perturbed mode shapes (e.g. from a
% resistance/parameter sweep) and, using the sliding-window MAC
% (calcPiecewiseMAC.m) to score each perturbation against the nominal
% mode shape, keeps only the worst-scoring (lowest-MAC) perturbation.
% The per-station absolute difference between the nominal and that
% worst-case perturbed mode shape becomes an estimated per-entry mode
% shape uncertainty, suitable for use as the 'd_u_eigvec' input to
% CalcTorsDampFromModal.m.
%
% DEPENDENCIES
% This function requires calcPiecewiseMAC.m (Modal Analysis / Library)
% to be on the MATLAB path.
%
% EXAMPLE
% d_u_eigvec = CalcModalUncert(...
%     d_eigvec, d_ft_cpm, d_mat_eig_sorted_delR, i_mac_window_len);
%
% INPUT
% d_eigvec               (REQUIRED, NUMERIC MATRIX) Nominal mode shape
%                        matrix, N rows (one per station), with at least
%                        numel(d_ft_cpm) columns. Column idx is the mode
%                        shape associated with d_ft_cpm(idx).
% d_ft_cpm               (REQUIRED, POSITIVE NUMERIC VECTOR) Natural
%                        frequency of each targeted mode; only numel()
%                        is used (to set the number of modes scanned).
% d_mat_eig_sorted_delR  (REQUIRED, NUMERIC 3-D ARRAY) Perturbed mode
%                        shapes, size
%                        [n_pert_steps, N, numel(d_ft_cpm)]:
%                        d_mat_eig_sorted_delR(idx_pert,:,idx_mode) is
%                        the idx_pert-th perturbation of the idx_mode-th
%                        mode shape.
% i_mac_window_len       (REQUIRED, POSITIVE INTEGER) Sliding window
%                        width, in stations, passed through to
%                        calcPiecewiseMAC.
%
% OUTPUT
% d_u_eigvec             (NUMERIC) Estimated per-entry mode shape
%                        uncertainty, same size as d_eigvec. Columns
%                        beyond numel(d_ft_cpm) (if any) are left at
%                        zero, since only the targeted modes are scanned.
%
% B. Howard
% 3 Sep 2026
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function d_u_eigvec = CalcModalUncert(...
    d_eigvec, d_ft_cpm, d_mat_eig_sorted_delR, i_mac_window_len)

% Instantiate the parser
p = inputParser;

% Validation rules
validMatrixNum = @(x) assert(isnumeric(x) && ismatrix(x),...
    'Must be a numeric matrix quantity');
validVectorPosNum = @(x) assert(isnumeric(x) && isvector(x) && all(x > 0),...
    'Must be a positive numeric vector quantity');
validArray3DNum = @(x) assert(isnumeric(x) && (ndims(x) <= 3),...
    'Must be a numeric array with at most 3 dimensions');
validScalarPosInt = @(x) assert(isnumeric(x) && isscalar(x) &&...
    (x > 0) && (mod(x, 1) == 0), 'Must be a positive integer scalar');

% Define the inputs
addRequired(p, 'd_eigvec', validMatrixNum)
addRequired(p, 'd_ft_cpm', validVectorPosNum)
addRequired(p, 'd_mat_eig_sorted_delR', validArray3DNum)
addRequired(p, 'i_mac_window_len', validScalarPosInt)

% Parse the inputs
parse(p, d_eigvec, d_ft_cpm, d_mat_eig_sorted_delR, i_mac_window_len);

% Bring the inputs into the function
d_eigvec = p.Results.d_eigvec;
d_ft_cpm = p.Results.d_ft_cpm(:);
d_mat_eig_sorted_delR = p.Results.d_mat_eig_sorted_delR;
i_mac_window_len = p.Results.i_mac_window_len;

n_modes = numel(d_ft_cpm);
[n_pert_steps, ~, ~] = size(d_mat_eig_sorted_delR);
d_u_eigvec = zeros(size(d_eigvec));
for idx_mode = 1:n_modes

    % Set the initial MAC value to an ideal match
    d_mac_final = 1.0;

    % Iterate over the perturbation steps in the mode shapes
    for idx_pert = 1:n_pert_steps

        % Calculate the piece-wise MAC for this iteration
        d_y = d_eigvec(:,idx_mode);
        d_y_pert = d_mat_eig_sorted_delR(idx_pert,:,idx_mode)';
        d_mac = calcPiecewiseMAC(...
            d_y,...
            d_y_pert,...
            i_mac_window_len);

        % Is it the smallest yet?
        if( d_mac < d_mac_final )

            d_mac_final = d_mac;
            d_u_eigvec(:,idx_mode) = abs( abs(d_y) - abs(d_y_pert) );

        end

    end

end
clear idx_mode idx_pert d_mac_final d_y d_y_pert

return
