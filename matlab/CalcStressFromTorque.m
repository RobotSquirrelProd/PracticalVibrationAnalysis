% Copyright 2024 Robot Squirrel Productions.  All rights reserved. This
% computer code is proprietary to Robot Squirrel Productions and/or its
% affiliate(s) and may be covered by patents. It may not be used,
% disclosed, modified, transferred, or reproduced without prior written
% consent.
%
% ABOUT
% This function calculates the surface stress at the out fibers for a given
% torque. The function assumes a linear, isotropic, and homogenous shaft
% properties. When stress, tau, is a maximum this function returns the
% strain at the shaft surface. For a shaft in pure torsion this will be the
% principal stresses.
%
% The formula is τmax = (ro T) / Ip
% Where:
% ro     Outer radius
% T      Torque
% Ip     Polar moment of inertia
% See Roark's 7th edition, Chapter 10, equations 10.1-1ff. 
%
% The companion Mathematica worksheet, "GeometricProperties.nb", has
% details on the derivation and sample calculations.
%
% EXAMPLE
% taumax = CalcStressFromTorque(d_ro, d_Tq, d_Ip)
%
% INPUT
% d_ro (REQUIRED, POSITIVE SCALAR) - Distance to outer fiber on the shaft. 
%   This function does not convert units so it must match the polar moment
%   of inertia (Ip) units.
% d_Tq (REQUIRED, NUMERIC SCALAR) - Torque applied to the shaft,
%   engineering units to match the polar moment of inertia (Ip) units.
% d_Ip (REQUIRED, POSITIVE SCALAR) - Area polar moment of inertia. This has
%   units of length^4.
%
% OUTPUT
% d_taumax (NUMERIC SCALAR) - Torsional shear stress.
%
% B. Howard
% 24 Aug 2024
%
function d_taumax = CalcStressFromTorque(d_ro, d_Tq, d_Ip, varargin)

% Instantiate the parser
p = inputParser;

% Validation rules
validScalarPosNum = @(x) assert(isnumeric(x) && isscalar(x) && (x > 0),...
    'Must be a positive scalar numeric quantity');

% Define the inputs
addRequired(p, 'd_ro', validScalarPosNum)
addRequired(p, 'd_Tq', @isnumeric)
addRequired(p, 'd_Ip', validScalarPosNum)

% Parse the inputs
parse(p, d_ro, d_Tq, d_Ip, varargin{:});

% Bring the inputs into the function
d_ro = p.Results.d_ro;
d_Tq = p.Results.d_Tq;
d_Ip = p.Results.d_Ip;

% Perform the calculation
d_taumax = ( d_ro * d_Tq )/d_Ip;

return