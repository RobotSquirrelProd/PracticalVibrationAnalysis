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
% Calculate a stiffness-proportional (Rayleigh) internal damping vector,
% d_damp_int = beta * d_tors_stiff, that gives a targeted damping ratio
% for a single specified mode of a lumped torsional system.
%
% Since the damping matrix is a scalar multiple of the stiffness matrix,
% it is classically proportional to stiffness, so every mode decouples
% exactly and mode r has damping ratio zeta_r = beta * wn_r / 2. Solving
% for beta at the targeted mode gives beta = 2 * zeta / wn.
%
% d_tors_stiff is expected to follow this repo's convention of trailing
% element(s) padded with 0 (see CalcForcedTorsResp.m /
% CalcFreeFreeTorsResp.m), so multiplying by beta leaves those padded
% entries at 0 automatically.
%
% EXAMPLE
% d_damp_int = CalcRayleighStiffDamping(d_tors_stiff, d_ft_cpm,...
%     d_damping_ratio);
%
% To target a mode other than the first:
% d_damp_int = CalcRayleighStiffDamping(d_tors_stiff, d_ft_cpm,...
%     d_damping_ratio, 'i_mode', 2);
%
% INPUT
% d_tors_stiff (REQUIRED, NUMERIC) - Internal torsional stiffness vector,
%   one element per station, with trailing padding of 0 per this repo's
%   lumped-parameter convention.
% d_ft_cpm (REQUIRED, POSITIVE NUMERIC) - Natural frequency vector, in
%   CPM (cycles/min), such as the d_ft_cpm output of CalcForcedTorsResp.
% d_damping_ratio (REQUIRED, NON-NEGATIVE SCALAR) - Target damping ratio
%   (zeta) for the targeted mode, unitless.
% i_mode (PARAMETER, POSITIVE INTEGER SCALAR) - Index into d_ft_cpm of
%   the mode to target. Defaults to 1 (the first/lowest mode).
%
% OUTPUT
% d_damp_int (NUMERIC) - Stiffness-proportional internal damping vector,
%   same size as d_tors_stiff.
% d_beta (NON-NEGATIVE SCALAR) - The Rayleigh stiffness-proportional
%   coefficient used to build d_damp_int.
%
% B. Howard and Claude
% 29 Aug 2026
%
function [d_damp_int, d_beta] = CalcRayleighStiffDamping(d_tors_stiff,...
    d_ft_cpm, d_damping_ratio, varargin)

% Instantiate the parser
p = inputParser;

% Validation rules
validVectorNum = @(x) assert(isnumeric(x) && isvector(x),...
    'Must be a numeric vector quantity');
validVectorPosNum = @(x) assert(isnumeric(x) && isvector(x) && all(x > 0),...
    'Must be a positive numeric vector quantity');
validScalarNonNegNum = @(x) assert(isnumeric(x) && isscalar(x) && (x >= 0),...
    'Must be a non-negative scalar numeric quantity');
validScalarPosInt = @(x) assert(isnumeric(x) && isscalar(x) &&...
    (x > 0) && (mod(x, 1) == 0),...
    'Must be a positive integer scalar quantity');

% Define the inputs
addRequired(p, 'd_tors_stiff', validVectorNum)
addRequired(p, 'd_ft_cpm', validVectorPosNum)
addRequired(p, 'd_damping_ratio', validScalarNonNegNum)
addParameter(p, 'i_mode', 1, validScalarPosInt)

% Parse the inputs
parse(p, d_tors_stiff, d_ft_cpm, d_damping_ratio, varargin{:});

% Bring the inputs into the function
d_tors_stiff = p.Results.d_tors_stiff;
d_ft_cpm = p.Results.d_ft_cpm;
d_damping_ratio = p.Results.d_damping_ratio;
i_mode = p.Results.i_mode;

% The targeted mode must actually exist in the frequency vector
assert(i_mode <= length(d_ft_cpm),...
    'i_mode exceeds the number of natural frequencies in d_ft_cpm.')

% Convert the targeted natural frequency from CPM to rad/s
d_ft_rad = (2 * pi * (d_ft_cpm(i_mode) / 60.0));

% Solve for the Rayleigh stiffness-proportional coefficient
d_beta = (2 * d_damping_ratio / d_ft_rad);

% Build the stiffness-proportional damping vector
d_damp_int = (d_beta * d_tors_stiff);

return
