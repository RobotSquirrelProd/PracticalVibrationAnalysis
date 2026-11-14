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
% All rights reserved. This computer code is proprietary to Robot Squirrel
% Productions and/or its affiliate(s) and may be covered by patents. It may
% not be used, disclosed, modified, transferred, or reproduced without
% prior written consent.
%
% ABOUT
% Given shaft diameters and maximum surface shear stress, return the torque.
%
% EXAMPLE
% [d_tq, j_polar] = CalcTorqueFromStress(out_dia, inn_dia, tau_max)
%
% INPUT
% out_dia (REQUIRED, SCALAR) - Outside diameter. Inches or meters
% inn_dia (REQUIRED, SCALAR) - Inside diameter. Inches or meters
% tau_max (REQUIRED, SCALAR) - Maximum shear stress at the surface. psi or
%   pascals
%
% OUTPUT
% d_tq     (SCALAR) - Torque, lbf-in or newton-meters
% j_polar  (SCALAR) - Polar second moment of area, in^4 or m^4
%     
% Brian Howard
% June, 2026

function [d_tq, j_polar] = CalcTorqueFromStress(out_dia, inn_dia, tau_max)

j_polar = CalcPolarMomentCirc(...
    out_dia/2.0,...
    'd_ri', inn_dia/2.0...
    );

% Torque is derived from the shear stress at the outer surface; see
% "CalcTorqueFromStress.pdf"
d_tq = (2 * j_polar * tau_max) / out_dia;

return