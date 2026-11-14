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
% Extracts the stiffness and damping sub-blocks from a lumped torsional
% state-space "A" matrix (as assembled by CalcForcedTorsResp.m /
% FormA-style construction, A = [0, I; -M^-1*K, -M^-1*C]) and renders
% each as a 3-D bar plot (row/column vs. value), one bar per matrix
% entry. This is a visual diagnostic: a well-decoupled (modally
% orthogonal) system shows large diagonal bars and near-zero off-
% diagonal bars, while significant off-diagonal bars flag cross-coupling
% between stations. Each panel's title also reports a relative asymmetry
% measure, norm(K-K.','fro')/norm(K,'fro') (and the same for C); a
% passive, reciprocal system's stiffness/damping matrices should be
% symmetric, so a nonzero value flags a modeling error.
%
% d_A only carries the mass-normalized sub-blocks (M^-1*K, M^-1*C), so
% the polar mass moment of inertia vector, d_MoIp, is also required to
% un-normalize them (K = M*(M^-1*K), C = M*(M^-1*C)) back into the true
% stiffness and damping matrices before plotting.
%
% EXAMPLE
% [h_fig, d_mat_stiff, d_mat_damp] = VisSystemMatrices(d_A, d_MoIp);
%
% INPUT
% d_A         (REQUIRED, NUMERIC SQUARE MATRIX) State-space "A" matrix
%             with an even number of rows/columns (2*i_pmm), in the block
%             form produced by CalcForcedTorsResp.m: top-left block all
%             zero, top-right block the identity, bottom-left block
%             -M^-1*K, bottom-right block -M^-1*C.
% d_MoIp      (REQUIRED, POSITIVE NUMERIC VECTOR) Polar mass moment of
%             inertia per station, i_pmm elements, matching the M used
%             to build d_A (e.g. the d_MoIp output of
%             CalcForcedTorsResp.m).
% b_no_plots  (PARAMETER, LOGICAL) Defaults to false. Set to true to skip
%             figure creation (e.g. for automated testing) and only
%             return the extracted matrices.
%
% OUTPUT
% h_fig       (MATLAB FIGURE HANDLE) Handle to the 2-panel figure (empty
%             when b_no_plots is true).
% d_mat_stiff (NUMERIC MATRIX) Stiffness matrix, K, i_pmm-by-i_pmm.
% d_mat_damp  (NUMERIC MATRIX) Damping matrix, C, i_pmm-by-i_pmm.
%
% B. Howard
% 4 Sep 2026
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function [h_fig, d_mat_stiff, d_mat_damp] = VisSystemMatrices(...
    d_A, d_MoIp, varargin)

% Instantiate the parser
p = inputParser;

% Validation rules
validMatrixSquareEven = @(x) assert(isnumeric(x) && ismatrix(x) &&...
    (size(x, 1) == size(x, 2)) && (mod(size(x, 1), 2) == 0) &&...
    (size(x, 1) > 0),...
    'Must be a square numeric matrix with a positive, even number of rows/columns');
validVectorPosNum = @(x) assert(isnumeric(x) && isvector(x) && all(x > 0),...
    'Must be a positive numeric vector quantity');

% Define the inputs
addRequired(p, 'd_A', validMatrixSquareEven)
addRequired(p, 'd_MoIp', validVectorPosNum)
addParameter(p, 'b_no_plots', false, @islogical)

% Parse the inputs
parse(p, d_A, d_MoIp, varargin{:});

% Bring the inputs into the function
d_A = p.Results.d_A;
d_MoIp = p.Results.d_MoIp(:);
b_no_plots = p.Results.b_no_plots;

i_pmm = size(d_A, 1) / 2;
idx_theta = 1:i_pmm;
idx_theta_dot = (i_pmm + 1):(2 * i_pmm);

assert(numel(d_MoIp) == i_pmm, 'VisSystemMatrices:MismatchedMoIpLength',...
    'd_MoIp must have one element per station (size(d_A,1)/2).')

% Confirm d_A follows the expected block layout before trusting the
% extracted sub-blocks (top-left zero, top-right identity)
d_tol_block = 1e-9;
assert(max(max(abs(d_A(idx_theta, idx_theta)))) < d_tol_block,...
    'VisSystemMatrices:UnexpectedTopLeftBlock',...
    'Top-left block of d_A must be all zero.')
assert(max(max(abs(d_A(idx_theta, idx_theta_dot) - eye(i_pmm)))) <...
    d_tol_block, 'VisSystemMatrices:UnexpectedTopRightBlock',...
    'Top-right block of d_A must be the identity matrix.')

% Extract the mass-normalized sub-blocks, then un-normalize back to the
% true stiffness and damping matrices
d_M = diag(d_MoIp);
d_mat_stiff = -d_M * d_A(idx_theta_dot, idx_theta);
d_mat_damp = -d_M * d_A(idx_theta_dot, idx_theta_dot);
clear idx_theta idx_theta_dot d_tol_block d_M

h_fig = [];
if( ~b_no_plots )

    h_fig = figure('Name', 'System Matrices', 'Position', [100 100 1100 500]);

    subplot(1, 2, 1)
    localPlotMatrixBar3(d_mat_stiff, 'Stiffness Matrix, K', 'K')

    subplot(1, 2, 2)
    localPlotMatrixBar3(d_mat_damp, 'Damping Matrix, C', 'C')

    sgtitle('System Matrix Off-Diagonal Coupling (Modal Orthogonality Check)')

end

return

% Renders one matrix as a row/column 3-D bar plot for visual inspection
% of off-diagonal (cross-station coupling) terms, with a relative
% asymmetry measure (Frobenius norm of the skew part, normalized by the
% matrix's own Frobenius norm) in the panel title -- a passive,
% reciprocal system's stiffness/damping matrices should be symmetric, so
% a nonzero value here flags a modeling error.
function localPlotMatrixBar3(d_mat, str_title, str_zlabel)

d_norm_mat = norm(d_mat, 'fro');
if d_norm_mat > 0
    d_asymmetry = (norm(d_mat - d_mat.', 'fro') / d_norm_mat);
else
    d_asymmetry = 0;
end

bar3(d_mat)
grid on
box on
xlabel('Column')
ylabel('Row')
zlabel(str_zlabel)
title(sprintf('%s (asymmetry = %.2e)', str_title, d_asymmetry))
%view(3)
view(40,30)

return
