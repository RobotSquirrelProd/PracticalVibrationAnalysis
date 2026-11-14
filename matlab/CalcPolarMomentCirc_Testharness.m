% Copyright 2024 Robot Squirrel Productions.  All rights reserved. This
% computer code is proprietary to Robot Squirrel Productions and/or its
% affiliate(s) and may be covered by patents. It may not be used,
% disclosed, modified, transferred, or reproduced without prior written
% consent.
%
% ABOUT
% This test harness excercises the calculation of polar moment of inertia
% for a circular section. 
%
% DEVELOPMENT NOTES
% This test harness has a companion Mathematica sheet,
% "CalcPolarMomentCirc.nb" that provides the equations and test resutls.
% 
% This file has been structured to run in MATLAB's unit test environment:
%   runtests CalcPolarMomentCirc_Testharness
%
% Last run: 7 Sep 2024
% Totals:
%    6 Passed, 0 Failed, 0 Incomplete.
%    0.033644 seconds testing time.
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
% Test 1 - First calibration point, small test rig solid shaft
idx_test = 1;
str_test_title = ['Test ' num2str(idx_test, '%02.0f')];

% This test case evaluates the stress for the first calibration point on
% the small test rig assuming the shaft is solid.

% Inputs (lengths in units of inches):
d_ro = ( 3.15/2.0 );

% Call the function to calculate the polar moment of inertia
d_Ip = CalcPolarMomentCirc(d_ro);

% Validate the results
d_val =  9.66589581052471;
assert( abs( d_Ip - d_val) < 1e-15,...
    [str_test_title ' failed to find correct polar moment'])

disp ([str_test_title ' complete.'])

%%
% Test 2 - First calibration point, small test rig hollow shaft
idx_test = 2;
str_test_title = ['Test ' num2str(idx_test, '%02.0f')];

% This test case evaluates the stress for the first calibration point on
% the small test rig assuming a hollow shaft.

% Inputs (lengths in units of inches):
d_ri = ( 2.75/2.0 );
d_ro = ( 3.15/2.0 );

% Call the function to calculate the polar moment of inertia
d_Ip = CalcPolarMomentCirc(d_ro, 'd_ri', d_ri);

% Validate the results
d_val = 4.051142631666292;
assert( abs( d_Ip - d_val) < 1e-15,...
    [str_test_title ' failed to find correct polar moment'])

disp ([str_test_title ' complete.'])

%%
% Test 3 - First calibration point, small test rig solid shaft with
% uncertainty calculations
idx_test = 3;
str_test_title = ['Test ' num2str(idx_test, '%02.0f')];

% This test case evaluates the stress for the first calibration point on
% the small test rig assuming the shaft is solid.

% Inputs (lengths in units of millimeters) with symmetric tolerances.
d_ro = ( 40.005 );
d_u_ro = [-0.13 0.13];

% Call the function to calculate the polar moment of inertia
[ d_Ip, d_u_Ip] = CalcPolarMomentCirc(d_ro, 'd_u_ro', d_u_ro);

% Validate the results
d_val =  4.02324959291577 * 10^6;
assert( abs( d_Ip - d_val) < 5e-10,...
    [str_test_title ' failed to find correct polar moment'])
d_val =  52295.7077444369;
assert( abs( d_u_Ip - d_val) < 5e-11,...
    [str_test_title ' failed to find correct polar moment uncertainty'])

disp ([str_test_title ' complete.'])

%%
% Test 4 - Small test rig solid hollow shaft with uncertainty calculations
idx_test = 4;
str_test_title = ['Test ' num2str(idx_test, '%02.0f')];

% This test case evaluates the stress for the first calibration point on
% the small test rig assuming the shaft is solid.

% Inputs (lengths in units of millimeters) with symmetric tolerances.
d_ri = ( 34.925 );
d_ro = ( 40.005 );
d_u_ro = [-0.13 0.13];
d_u_ri = [-0.23 0.23];

% Call the function to calculate the polar moment of inertia
[ d_Ip, d_u_Ip] = CalcPolarMomentCirc(d_ro, 'd_ri', d_ri,...
    'd_u_ro', d_u_ro, 'd_u_ri', d_u_ri);

% Validate the results
d_val =  1.6862128728874 * 10^6;
assert( abs( d_Ip - d_val) < 2e-9,...
    [str_test_title ' failed to find correct polar moment'])
d_val = 80776.2012455968;
assert( abs( d_u_Ip - d_val) < 5e-11,...
    [str_test_title ' failed to find correct polar moment uncertainty'])

disp ([str_test_title ' complete.'])

%%
% Test 5 - First station from the adjustable speed drive, metric
idx_test = 5;
str_test_title = ['Test ' num2str(idx_test, '%02.0f')];

% Inputs (lengths in units of millimeters) with symmetric tolerances.
d_ri = ( 0.000 );
d_ro = ( 70.00 );
d_u_ro = ( [-(0.005 * 25.4) (0.005 * 25.4)] / 2.0 );
d_u_ri = [0.00 0.00];

% Call the function to calculate the polar moment of inertia
[ d_Ip, d_u_Ip] = CalcPolarMomentCirc(d_ro, 'd_ri', d_ri,...
    'd_u_ro', d_u_ro, 'd_u_ri', d_u_ri);

% Validate the results
d_val =  3.77148198063455 * 10^7;
assert( abs( d_Ip - d_val) < 4e-8,...
    [str_test_title ' failed to find correct polar moment'])
d_val = 136850.917583025;
assert( abs( d_u_Ip - d_val) < 2e-10,...
    [str_test_title ' failed to find correct polar moment uncertainty'])

disp ([str_test_title ' complete.'])



%%
% Housekeeping and closeout
close all
disp('All tests completed successfully')