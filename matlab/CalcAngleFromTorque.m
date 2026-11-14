% Copyright 2024 Robot Squirrel Productions.  All rights reserved. This
% computer code is proprietary to Robot Squirrel Productions and/or its
% affiliate(s) and may be covered by patents. It may not be used,
% disclosed, modified, transferred, or reproduced without prior written
% consent.
%
% ABOUT
% Given shaft section properties and applied torque, this function returns
% the total angle of twist in radians.
% 
% The companion Mathematica worksheet ("GeometricProperties.nb") has
% pictures and defintions of the terms used in this function. This code
% follows the nomenclature defined in 2529RS0011
%
% EXAMPLE
% d_phi = CalcAngleFromTorque(d_G, d_Ip, d_L, d_T);
%
% INPUT
% d_G (REQUIRED, POSITIVE SCALAR) - Shear modulus of elasticity, in
%   engineering units of Pascal or psi. This function does not convert
%   units so it must match length and torque units.
% d_Ip (REQUIRED, POSITIVE SCALAR) - Shaft section polar moment of inertia,
%   with engineering units of m4 or in4.
% d_L (REQUIRED, NON-NEGATIVE SCALAR) - Shaft section length, engineering units
%   of m or in.
% d_T (REQUIRED, NUMERIC) - Torque applied to shaft section, N-m or ft-lbs 
%
% OUPUT
% d_phi (SCALAR) - Angle of twist, radians 
%
% B. Howard
% 20 Aug 2024
%
function d_phi = CalcAngleFromTorque(d_G, d_Ip, d_L, d_T, varargin)

% Instantiate the parser
p = inputParser;

% Validation rules
validScalarPosNum = @(x) assert(isnumeric(x) && isscalar(x) && (x > 0),...
    'Must be a positive scalar numeric quantity');
validScalarNonNegNum = @(x) assert(isnumeric(x) && isscalar(x) && (x >= 0),...
    'Must be a positive scalar numeric quantity');

% Define the inputs
addRequired(p, 'd_G', validScalarPosNum)
addRequired(p, 'd_Ip', validScalarPosNum)
addRequired(p, 'd_L', validScalarNonNegNum)
addRequired(p, 'd_T', @isnumeric)

% Parse the inputs
parse(p, d_G, d_Ip, d_L, d_T, varargin{:});

% Bring the inputs into the function
d_G = p.Results.d_G;
d_Ip = p.Results.d_Ip;
d_L = p.Results.d_L;
d_T = p.Results.d_T;

% Perform the calculation
d_phi = (d_L * d_T  ) / ( d_G * d_Ip );

return