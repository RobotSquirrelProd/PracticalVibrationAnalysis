% Copyright 2024 Robot Squirrel Productions.  All rights reserved. This
% computer code is proprietary to Robot Squirrel Productions and/or its
% affiliate(s) and may be covered by patents. It may not be used,
% disclosed, modified, transferred, or reproduced without prior written
% consent.
%
% ABOUT
% This test harness excercises the polar mass moment of inertia (MoI)
% calcualtin
%
% DEVELOPMENT NOTES
% This test harness has a companion Mathematica sheet,
% "CalcPolarMassMoI.nb" that provides the equations and test results.
% 
% This file has been structured to run in MATLAB's unit test environment:
%   runtests CalcPolarMassMoI_Testharness
%
% Last run: 8 Sep 2024
% Totals:
%    6 Passed, 0 Failed, 0 Incomplete.
%    0.031521 seconds testing time.
% 
% The MATLAB test environment requires each section of code inside the main
% comment header to run independently. For this reason, some code pieces
% repeat.

%%
% Save off the script name and reset the workspace
str_script = mfilename;

clearvars
close all
clc

%%
% Test 1 - Excercise function with unique SI values, but no
% uncertainties.
idx_test = 1;
str_test_title = ['Test ' num2str(idx_test, '%02.0f')];

% Inputs (lengths in units of meters):
d_Ip = 2.001;
d_dens = 0.1002;
d_len = 1.5005;

% Call the function to calculate the polar mass moment of inertia
d_MoIp = CalcPolarMassMoI(d_Ip, d_dens, d_len);

% Validate the results
d_val =  0.3008505501;
assert( abs( d_MoIp - d_val) < 1e-15,...
    [str_test_title ' failed to find correct polar mass MoI'])

disp ([str_test_title ' complete.'])

%%
% Test 2 - Excercise function with unique SI values and also include the
% uncertainties.
idx_test = 2;
str_test_title = ['Test ' num2str(idx_test, '%02.0f')];

% Inputs (lengths in units of meters):
d_Ip = 2.0;
d_dens = 0.1;
d_len = 1.5;
d_u_Ip = 0.2;
d_u_dens = 0.01;
d_u_len = [-0.15 0.15];

% Call the function to calculate the polar mass moment of inertia
[d_MoIp, d_u_MoIp] = CalcPolarMassMoI(d_Ip, d_dens, d_len,...
    'd_u_Ip', d_u_Ip,...
    'd_u_dens', d_u_dens,...
    'd_u_len', d_u_len);

% Validate the results
d_val = 0.300;
assert( abs( d_MoIp - d_val ) < 1e-15,...
    [str_test_title ' failed to find correct polar mass MoI'])
d_val = 0.0519615242270663;
assert( abs( d_u_MoIp - d_val ) < 1e-15,...
    [str_test_title ' failed to find correct polar mass MoI'])

disp ([str_test_title ' complete.'])

%%
% Test 3 - Excercise function with unique USCS values, but no
% uncertainties.
idx_test = 3;
str_test_title = ['Test ' num2str(idx_test, '%02.0f')];

% Inputs (lengths in units of inches):
d_gc = 386.088582677165;
d_Ip = 90.6102170252506;
d_dens = 0.2836/d_gc;
d_len = 3.74015748031496;

% Call the function to calculate the polar mass moment of inertia
d_MoIp = CalcPolarMassMoI(d_Ip, d_dens, d_len);

% Validate the results
d_val = 0.248935208974961;
assert( abs( d_MoIp - d_val) < 1e-15,...
    [str_test_title ' failed to find correct polar mass MoI'])

disp ([str_test_title ' complete.'])

%%
% Test 4 - Excercise function with unique USCS values and also include the
% uncertainties.
idx_test = 4;
str_test_title = ['Test ' num2str(idx_test, '%02.0f')];

% Inputs (lengths in units of meters):
d_gc = 386.088582677165;
d_Ip = 90.6102170252506;
d_dens = 0.2836/d_gc;
d_len = 3.74015748031496;
d_u_Ip = 0.9;
d_u_dens = 0.02/d_gc;
d_u_len = [-0.03 0.03];

% Call the function to calculate the polar mass moment of inertia
[d_MoIp, d_u_MoIp] = CalcPolarMassMoI(d_Ip, d_dens, d_len,...
    'd_u_Ip', d_u_Ip,...
    'd_u_dens', d_u_dens,...
    'd_u_len', d_u_len);

% Validate the results
d_val = 0.248935208974961;
assert( abs( d_MoIp - d_val ) < 1e-15,...
    [str_test_title ' failed to find correct polar mass MoI'])
d_val = 0.0178407331552704;
assert( abs( d_u_MoIp - d_val ) < 1e-15,...
    [str_test_title ' failed to find correct polar mass MoI'])

disp ([str_test_title ' complete.'])

%%
% Housekeeping and closeout
close all
disp('All tests completed successfully')