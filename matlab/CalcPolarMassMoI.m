% Copyright 2024 Robot Squirrel Productions.  All rights reserved. This
% computer code is proprietary to Robot Squirrel Productions and/or its
% affiliate(s) and may be covered by patents. It may not be used,
% disclosed, modified, transferred, or reproduced without prior written
% consent.
%
% ABOUT
% Calculate the polar mass moment of inertia (MoI), given a polar area
% moment of inertia.
% 
% The companion Mathematica worksheet ("CalcPolarMassMoI.nb") has
% pictures and defintions of the terms used in this function. This code
% follows the nomenclature defined in 2529RS0011.
%
% EXAMPLE
% This call performs the calculation, but ignores uncertainty:
% d_MoIp = CalcPolarMassMoI(d_Ip, d_dens, d_len);
%
% A more complete call that also returns the uncertainty:
% [d_MoIp, d_u_MoIp] = CalcPolarMassMoI(d_Ip, d_dens, d_len,...
%     'd_u_Ip', d_u_Ip,...
%     'd_u_dens', d_u_dens,...
%     'd_u_len', d_u_len);
%
%
% INPUT
% d_Ip (REQUIRED, POSITIVE SCALAR) - Polar moment of inertia. This value 
%   has units of length^4.
% d_dens (REQUIRED, POSITIVE SCALAR) - Density, in units of 
%   mass/length^3.
% d_len (REQUIRED, POSITIVE SCALAR) - Section length.
% d_u_Ip (PARAMETER, NON-NEGATIVE SCALAR) - Uncertainty for the polar
%   area moment of inertia. Defaults to [] forcing code to skip the
%   uncertainty calculations. Know that it is disappointed in you.
% d_u_dens (PARAMETER, NON-NEGATIVE SCALAR) - Uncertainty for the material 
%   density. Defaults to [].
% d_u_len (PARAMETER, POSITIVE SCALAR, 2 ELEMENTS) - Uncertainty pair for 
%   the section length: [-u_min +u_max] since most drawings set their
%   tolerances this way. Set this to '[]' or to [0 0] for solid shaft.
%   Defaults to [].
%
% OUPUT
% d_MoIp (POSITIVE SCALAR ) - Polar mass moment of inertia. This value has
%   units of of mass-dist^2 or force-dist-sec^2.
% d_u_MoIp (POSITIVE SCALAR ) - Uncertainty in the polar mass moment of
%   inertia calculation. This has the same units as d_MoIp (absolute 
%   uncertainty)
%
% B. Howard
% 7 Sep 2024
%
function [d_MoIp, d_u_MoIp] = CalcPolarMassMoI(d_Ip, d_dens, d_len,...
    varargin)

% Instantiate the parser
p = inputParser;

% Validation rules
validScalarPosNum = @(x) assert(isnumeric(x) && isscalar(x) && (x > 0),...
    'Must be a positive scalar numeric quantity');
validScalarNonNegNum = @(x) assert(isnumeric(x) && isscalar(x) && (x >= 0),...
    'Must be a positive scalar numeric quantity');
validNumericUnc = @(x) assert( ~isempty(x) && isnumeric(x) && length(x) == 2,...
    'Must be a numeric vector quantity with exactly 2 elements');

% Define the inputs
addRequired(p, 'd_Ip', validScalarPosNum)
addRequired(p, 'd_dens' , validScalarPosNum)
addRequired(p, 'd_len' , validScalarPosNum)
addParameter(p, 'd_u_Ip',[] , validScalarNonNegNum)
addParameter(p, 'd_u_dens',[] , validScalarNonNegNum)
addParameter(p, 'd_u_len',[] , validNumericUnc)

% Parse the inputs
parse(p, d_Ip, d_dens, d_len, varargin{:});

% Bring the inputs into the function
d_Ip = p.Results.d_Ip;
d_dens = p.Results.d_dens;
d_len = p.Results.d_len;
d_u_Ip = p.Results.d_u_Ip;
d_u_dens = p.Results.d_u_dens;
d_u_len = p.Results.d_u_len;

% Determine calculation path
b_calc_unc = false;

% Validate inputs, first checking that we have all the valid uncertainty
% structures.
if ~isempty(d_u_Ip)  

    % Since the first arguement has uncertainty values, the next two must
    % also as well.
    assert( ~isempty ( d_u_dens ),...
        'The density uncertainty, d_u_dens, cannot be empty.' )
    assert( ~isempty ( d_u_len ),...
        'The length uncertainty, d_u_len, cannot be empty.' )

    % We will need to perform the calculations
    b_calc_unc = true;

end

% Perform the cal culation for polar mass MoI..
d_MoIp = ( d_Ip * d_dens * d_len );

% If we must, perform the uncertainty calculations. Not easy or peasy.
d_u_MoIp = 0;
if ( b_calc_unc )

    % Get the average uncertainty for the outer radius
    d_u_len_scalar = mean(abs(d_u_len));
    
    % See the Mathematica worksheet "CalcPolarMassMoI.nb" for each of the
    % derivation of each of these terms.
    d_term_01 = ( d_Ip * d_Ip * d_len * d_len * d_u_dens * d_u_dens );
    d_term_02 = ( d_Ip * d_Ip * d_u_len_scalar * d_u_len_scalar * d_dens * d_dens );
    d_term_03 = ( d_u_Ip * d_u_Ip * d_len * d_len * d_dens * d_dens );

    % Calculate the uncertainty
    d_u_MoIp = sqrt( d_term_01 + d_term_02 + d_term_03);

end

return