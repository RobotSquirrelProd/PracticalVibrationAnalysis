% Copyright 2024 Robot Squirrel Productions.  All rights reserved. This
% computer code is proprietary to Robot Squirrel Productions and/or its
% affiliate(s) and may be covered by patents. It may not be used,
% disclosed, modified, transferred, or reproduced without prior written
% consent.
%
% ABOUT
% Calculate the polar moment of inertia for a circular cross-section.
% 
% The companion Mathematica worksheet ("CalcPolarMomentCirc.nb") has
% pictures and defintions of the terms used in this function. This code
% follows the nomenclature defined in 2529RS0011.
%
% EXAMPLE
% For a solid circle neglecting uncertainty:
% d_Ip = CalcPolarMomentCirc(d_ro)
% 
% For a hollow circle neglecting uncertainty:
% d_Ip = CalcPolarMomentCirc(d_ro, 'd_ri', d_ri)
%
% For a hollow circle *with* uncertainty:
% [ d_Ip, d_u_Ip] = CalcPolarMomentCirc(d_ro, 'd_ri', d_ri,...
%    'd_u_ro', d_u_ro, 'd_u_ri', d_u_ri);
%
% INPUT
% d_ro (REQUIRED, POSITIVE SCALAR) - Outer radius of circular section.
% d_ri (PARAMETER, NON-NEGATIVE SCALAR) - Inner radius of the circular 
%   section. d_ri must have the same units as d_ro. This defaults to 0 
%   indicating a solid shaft.
% d_u_ro (PARAMETER, POSITIVE SCALAR, 2 ELEMENTS) - Uncertainty pair for 
%   the outer radius of circular section: [-u_min +u_max]. Defaults to [].
% d_u_ri (PARAMETER, POSITIVE SCALAR, 2 ELEMENTS) - Uncertainty pair for 
%   the inner radius of circular section: [-u_min +u_max]. Set this to 
%   '[]' or to [0 0] for solid shaft. Defaults to [].
%
% OUTPUT
% d_Ip (POSITIVE SCALAR) - Polar moment of inertia. This value has unit^4,
%   where units are the length units of d_ro and d_ri.
% d_u_Ip (POSITIVE SCALAR) - Uncertainty in the polar moment of inertia
%   calculation. This has the same units as d_Ip (absolute uncertainty)
%
% B. Howard
% 20 Aug 2024
%
function [ d_Ip, d_u_Ip] = CalcPolarMomentCirc(d_ro, varargin)

% Instantiate the parser
p = inputParser;

% Validation rules
validScalarPosNum = @(x) assert(isnumeric(x) && isscalar(x) && (x > 0),...
    'Must be a positive scalar numeric quantity');
validScalarNonNegNum = @(x) assert(isnumeric(x) && isscalar(x) && (x >= 0),...
    'Must be a positive scalar numeric quantity');
validNumericUnc = @(x) assert( ~isempty(x) || ( isnumeric(x) && length(x) == 2 ),...
    'Must be a numeric vector quantity with exactly 2 elements');

% Define the inputs
addRequired(p, 'd_ro', validScalarPosNum)
addParameter(p, 'd_ri',0 , validScalarNonNegNum)
addParameter(p, 'd_u_ro',[] , validNumericUnc)
addParameter(p, 'd_u_ri',[] , validNumericUnc)

% Parse the inputs
parse(p, d_ro, varargin{:});

% Bring the inputs into the function
d_ro = p.Results.d_ro;
d_ri = p.Results.d_ri;
d_u_ro = p.Results.d_u_ro;
d_u_ri = p.Results.d_u_ri;

% Validate inputs
assert( d_ro >= d_ri,...
    'd_ro must be greater than or equal d_ri')

% The code allows the inner radius uncertainties to be null, convert this
% to [ 0 0 ] so the calc path can be the same
if ( isempty(d_u_ri) && length( d_u_ro)==2 )
    d_u_ri = [0 0];
end
assert( length(d_u_ro) == length(d_u_ri),...
    'Uncertainty vectors must have the same number of elements')

% Determine calculation path
b_calc_unc = false;
if ( length( d_u_ro) == 2 )
    
    % We will need to perform the calculations
    b_calc_unc = true;

end
% Perform the calculation for polar moment...easy peasy.
d_Ip = 0.5 * pi * ( d_ro^4 - d_ri^4 );

% if we must, perform the uncertainty calculations. Not easy or peasy.
d_u_Ip = 0;
if ( b_calc_unc )
    
    % Get the average uncertainty for the outer radius
    d_u_ro_scalar = mean(abs(d_u_ro));

    % This is a compact form combining the sensitivity index from the
    % partial deriviate and the absolute uncertainty for  the outer radius.
    d_th_r_o = ( +4 * pi * pi * (d_ro^6) * d_u_ro_scalar * d_u_ro_scalar );

    % Get the average uncertainty for the outer radius
    d_u_ri_scalar = mean(abs(d_u_ri));

    % This is a compact form combining the sensitivity index from the
    % partial deriviate and the absolute uncertainty for  the inner radius.
    d_th_r_i = ( +4 * pi * pi * (d_ri^6) * d_u_ri_scalar * d_u_ri_scalar );

    % Calculate the uncertainty
    d_u_Ip = sqrt( d_th_r_i + d_th_r_o);

end

return